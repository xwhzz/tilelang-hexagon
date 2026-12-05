/*!
 * \file tl/hexagon/transform/unswitch_invariant_selects.cc
 * \brief Unswitch an innermost loop on the scalar condition of a vector select
 * that does not change in it.
 *
 * A map often picks between two vector values on a scalar that is fixed for
 * the whole loop: the first of several partial sums stores its value, the
 * others add it to the accumulator,
 *
 *   acc[i, j] = if_then_else(part == 0, v, acc[i, j] + v)
 *
 * The C codegen prints the select as `c ? a : b`, which evaluates one arm.
 * LLVM cannot speculate the arm that loads, so it branches inside the loop,
 * and it does not software-pipeline a loop that is not one basic block: on
 * v79, an int8 GEMM epilogue of this form took 16 packets a row, against 8.5
 * for the same map without the select.
 *
 * This pass rewrites
 *
 *   for i: S(select(c, a, b))   =>   if c: for i: S(a) else: for i: S(b)
 *
 * when the select is of vector lanes and outside any loop nested in this one,
 * the loop has no call with side effects, and c is a scalar that reads no
 * memory and uses neither the loop variable nor a variable bound inside the
 * loop. (A buffer the loop does not store to may still share bytes with one it
 * does, through a view of the same arena.) So the innermost loop around the
 * select is the one copied.
 * Each loop is unswitched on at most two conditions, so that a body is copied
 * at most four times.
 *
 * Runs after VectorizeLoop, which forms the vector selects, and after
 * HoistIfThenElse, which would lift the new conditions out of the grid loop
 * (MaterializeGrid then finds two launches), before MaterializeGrid.
 */

#include "hexagon/op/builtin.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/op_attr_types.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include "tir/transforms/ir_utils.h"

#include <unordered_set>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr int kMaxConditions = 2;

// The condition and arms of a select or an if_then_else call, if expr is one.
// A vector select on one scalar has that scalar broadcast as its condition.
bool AsSelect(const PrimExpr &expr, PrimExpr *cond, PrimExpr *a, PrimExpr *b) {
  if (const auto *select = expr.as<SelectNode>()) {
    *cond = select->condition;
    *a = select->true_value;
    *b = select->false_value;
  } else if (const auto *call = expr.as<CallNode>();
             call && call->op.same_as(builtin::if_then_else())) {
    *cond = call->args[0];
    *a = call->args[1];
    *b = call->args[2];
  } else {
    return false;
  }
  if (const auto *broadcast = cond->as<BroadcastNode>())
    *cond = broadcast->value;
  return true;
}

// What a loop body binds, and whether it can be copied.
struct BodyInfo {
  std::unordered_set<const VarNode *> bound;
  bool copyable = true;
};

BodyInfo Inspect(const Stmt &body) {
  BodyInfo info;
  PostOrderVisit(body, [&](const ObjectRef &node) {
    if (node.as<WhileNode>()) {
      info.copyable = false;
    } else if (const auto *bind = node.as<BindNode>()) {
      info.bound.insert(bind->var.get());
    } else if (const auto *let = node.as<LetNode>()) {
      info.bound.insert(let->var.get());
    } else if (const auto *call = node.as<CallNode>()) {
      if (call->op.same_as(builtin::address_of()) ||
          call->op.same_as(builtin::tvm_access_ptr()) ||
          SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kReadState)
        info.copyable = false;
    }
  });
  return info;
}

bool IsInvariant(const PrimExpr &cond, const Var &loop_var,
                 const BodyInfo &info) {
  if (!cond.dtype().is_bool() || !cond.dtype().is_scalar())
    return false;
  bool invariant = true;
  PostOrderVisit(cond, [&](const ObjectRef &node) {
    if (const auto *var = node.as<VarNode>()) {
      if (var == loop_var.get() || info.bound.count(var))
        invariant = false;
    } else if (node.as<BufferLoadNode>()) {
      invariant = false;
    } else if (const auto *call = node.as<CallNode>()) {
      if (SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kPure)
        invariant = false;
    }
  });
  return invariant;
}

// The first invariant condition of a vector select in the loop's own body,
// outside any loop it contains: the innermost loop around a select
// unswitches on it.
class ConditionFinder : public StmtExprVisitor {
public:
  ConditionFinder(const Var &loop_var, const BodyInfo &info)
      : loop_var_(loop_var), info_(info) {}

  Optional<PrimExpr> found;

private:
  void VisitStmt_(const ForNode *) final {}
  void VisitStmt_(const WhileNode *) final {}

  void VisitExpr(const PrimExpr &expr) final {
    if (found.defined())
      return;
    PrimExpr cond, a, b;
    if (AsSelect(expr, &cond, &a, &b) && expr.dtype().lanes() > 1 &&
        IsInvariant(cond, loop_var_, info_)) {
      found = cond;
      return;
    }
    StmtExprVisitor::VisitExpr(expr);
  }

  const Var &loop_var_;
  const BodyInfo &info_;
};

Optional<PrimExpr> FindCondition(const Stmt &body, const Var &loop_var,
                                 const BodyInfo &info) {
  ConditionFinder finder(loop_var, info);
  finder(body);
  return finder.found;
}

// Takes one arm of every select on the condition.
class ArmTaker : public StmtExprMutator {
public:
  ArmTaker(PrimExpr cond, bool value) : cond_(cond), value_(value) {}

private:
  PrimExpr VisitExpr(const PrimExpr &expr) final {
    PrimExpr cond, a, b;
    if (AsSelect(expr, &cond, &a, &b) && ExprDeepEqual()(cond, cond_))
      return VisitExpr(value_ ? a : b);
    return StmtExprMutator::VisitExpr(expr);
  }

  PrimExpr cond_;
  bool value_;
};

// Gives every buffer a copy of a loop body declares a Buffer object of its own.
// ConvertSSA renames the variables the copies bind, but keeps the Buffer of a
// DeclBuffer whose data and shape it does not rename: a view of a buffer
// allocated outside the loop would then be declared once in each copy, which is
// not SSA ("buffer ... has already been defined").
class BufferRenewer : public StmtExprMutator {
private:
  Buffer VisitBufferDef(const Buffer &buffer, bool alloc_data) final {
    Buffer fresh = StmtExprMutator::VisitBufferDef(buffer, alloc_data);
    fresh = Buffer(make_object<BufferNode>(*fresh.get()));
    buffer_remap_.Set(buffer, fresh);
    return fresh;
  }
};

class Unswitcher : public StmtExprMutator {
private:
  Stmt VisitStmt_(const ForNode *op) final {
    Stmt stmt = StmtExprMutator::VisitStmt_(op);
    const auto *loop = stmt.as<ForNode>();
    if (!loop || loop->thread_binding.defined() ||
        loop->annotations.count(tl::attr::kHexagonNumWorkers))
      return stmt;
    return Unswitch(GetRef<For>(loop), kMaxConditions);
  }

  Stmt Unswitch(const For &loop, int budget) {
    if (budget == 0)
      return loop;
    BodyInfo info = Inspect(loop->body);
    if (!info.copyable)
      return loop;
    Optional<PrimExpr> cond = FindCondition(loop->body, loop->loop_var, info);
    if (!cond.defined())
      return loop;
    auto version = [&](bool value) {
      For copy = loop;
      Stmt body = ArmTaker(cond.value(), value)(loop->body);
      copy.CopyOnWrite()->body = value ? body : BufferRenewer()(body);
      return Unswitch(copy, budget - 1);
    };
    return IfThenElse(cond.value(), version(true), version(false));
  }
};

} // namespace

namespace transform {

tvm::transform::Pass UnswitchInvariantSelects() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &) -> PrimFunc {
    Stmt body = Unswitcher()(func->body);
    if (!body.same_as(func->body))
      // The versions of a loop bind the same variables; give each its own.
      func.CopyOnWrite()->body = ConvertSSA(body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.hexagon.UnswitchInvariantSelects", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.hexagon.transform.UnswitchInvariantSelects",
                        UnswitchInvariantSelects);
}

} // namespace transform
} // namespace tl
} // namespace tvm
