/*!
 * \file tl/hexagon/transform/lower_math.cc
 * \brief Lower fp16/fp32 math intrinsics to the HVX math builtins.
 *
 * Runs before layout inference, which plans the vector width of every
 * T.Parallel loop. TVM does not mark every math intrinsic vectorizable
 * (tirx.rsqrt, tirx.erf), and its default lowering has no vector form, so the
 * fp16/fp32 intrinsics become Hexagon builtins that vectorize and print as the
 * hvx_math.h functions. FP32 intrinsics with only a scalar libm rule expose
 * that call to the vectorizer so the corresponding map stays scalar.
 *
 * Under tl.enable_fast_math they become the fast variants instead, and a float
 * division becomes hexagon_div_fast, or by a constant a multiply by its
 * reciprocal: fp16-grade accuracy (hvx_math.h).
 */

#include "hexagon/op/builtin.h"
#include "op/builtin.h" // kEnableFastMath

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/ir/op.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op_attr_types.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

bool HexagonFloat(DataType t) {
  t = t.element_of();
  return t.is_float() && (t.bits() == 16 || t.bits() == 32);
}

const Op *HexagonMathOp(const CallNode *call, bool fast) {
  // Built on first use: the Ops are registered by static initializers. Each
  // intrinsic, its builtin and its fast builtin; fabs is exact either way.
  struct Entry {
    Op from, accurate, fast;
  };
  static const std::vector<Entry> ops = {
      {Op::Get("tirx.exp"), hexagon_exp(), hexagon_exp_fast()},
      {Op::Get("tirx.exp2"), hexagon_exp2(), hexagon_exp2_fast()},
      {Op::Get("tirx.log"), hexagon_log(), hexagon_log_fast()},
      {Op::Get("tirx.log2"), hexagon_log2(), hexagon_log2_fast()},
      {Op::Get("tirx.sqrt"), hexagon_sqrt(), hexagon_sqrt_fast()},
      {Op::Get("tirx.rsqrt"), hexagon_rsqrt(), hexagon_rsqrt_fast()},
      {Op::Get("tirx.tanh"), hexagon_tanh(), hexagon_tanh_fast()},
      {Op::Get("tirx.sigmoid"), hexagon_sigmoid(), hexagon_sigmoid_fast()},
      {Op::Get("tirx.erf"), hexagon_erf(), hexagon_erf_fast()},
      {Op::Get("tirx.fabs"), hexagon_fabs(), hexagon_fabs()},
  };
  if (!HexagonFloat(call->dtype))
    return nullptr;
  for (const auto &entry : ops) {
    if (call->op.same_as(entry.from))
      return fast ? &entry.fast : &entry.accurate;
  }
  return nullptr;
}

class MathLowerer : public StmtExprMutator {
public:
  explicit MathLowerer(bool fast) : fast_(fast) {}

private:
  Stmt VisitStmt_(const BindNode *op) final {
    Stmt result = StmtExprMutator::VisitStmt_(op);
    const auto *bind = result.as<BindNode>();
    if (bind->var.dtype() == DataType::Int(32))
      bounds_.const_int_bound.Update(bind->var,
                                     bounds_.const_int_bound(bind->value),
                                     /*allow_override=*/true);
    return result;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    if (call->op.same_as(builtin::shift_right()) &&
        call->dtype == DataType::Int(32) && !call->args[1].as<IntImmNode>() &&
        !call->args[1].as<BufferLoadNode>()) {
      // TVM bounds a shift by shifting the endpoints on the host. For
      // computed counts outside the word width this can underestimate the
      // result and erase a saturation even when every runtime count is valid.
      // Expose the legal range before Simplify, preserving every valid count.
      auto range = bounds_.const_int_bound(call->args[1]);
      if (range->min_value < 0 || range->max_value >= 32)
        return right_shift(call->args[0], bitwise_and(call->args[1], 31));
    }
    if (const Op *math = HexagonMathOp(call.get(), fast_))
      return Call(call->dtype, *math, call->args);
    const auto *op_node = call->op.as<OpNode>();
    if (call->dtype != DataType::Float(32) || !op_node)
      return call;
    static const auto rules =
        Op::GetAttrMap<FLowerIntrinsic>("default.FLowerIntrinsic");
    Op intrinsic = GetRef<Op>(op_node);
    if (auto lower = rules.get(intrinsic, nullptr); lower != nullptr) {
      // A target rule takes precedence over the default in LowerIntrin.
      for (const char *key : {"hexagon.FLowerIntrinsic", "hexagon.FLegalize"}) {
        if (Op::HasAttrMap(key) &&
            Op::GetAttrMap<FLowerIntrinsic>(key).count(intrinsic))
          return call;
      }
      PrimExpr lowered = lower(call);
      if (const auto *libm = lowered.as<CallNode>();
          libm && libm->op.same_as(builtin::call_pure_extern()))
        return lowered;
    }
    return call;
  }

  PrimExpr VisitExpr_(const DivNode *op) final {
    PrimExpr div = StmtExprMutator::VisitExpr_(op);
    const auto *node = div.as<DivNode>();
    if (!fast_ || node == nullptr || !HexagonFloat(node->dtype))
      return div;
    // By a constant: a multiply by its reciprocal, as fast math does anyway.
    if (const auto *c = node->b.as<FloatImmNode>())
      return node->a * make_const(node->dtype, 1.0 / c->value);
    return Call(node->dtype, hexagon_div_fast(), {node->a, node->b});
  }

  arith::Analyzer bounds_;
  bool fast_;
};

} // namespace

namespace transform {

tvm::transform::Pass LowerMath() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &ctx) -> PrimFunc {
    bool fast = ctx->GetConfig<Bool>(kEnableFastMath, Bool(false)).value();
    func.CopyOnWrite()->body = MathLowerer(fast)(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.hexagon.LowerMath", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.hexagon.transform.LowerMath", LowerMath);
}

} // namespace transform
} // namespace tl
} // namespace tvm
