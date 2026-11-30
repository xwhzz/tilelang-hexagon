/*!
 * \file tl/hexagon/transform/lower_window_loads.cc
 * \brief Lower vector loads of small windows, or of two interleaved runs, to
 * loads and a lane shuffle.
 *
 * A map over a Crouton tile runs in the tile's physical order, where register
 * lane 2c + e holds row 2q + e and column c of a row pair. A vector of the
 * rows' values then reads [r0, r1, r0, r1, ...], a vector of the columns'
 * values [c0, c0, c1, c1, ...], and a vector of a row-major matrix's elements
 * at the same rows and columns two runs, one of each row, interleaved. The
 * vectorizer accepts such loads on Hexagon (DetectVectorWindow) and leaves
 * them as per-lane gathers. This pass loads the window, or each run, and
 * shuffles the lanes: tl_hvx_load_replicate copies the window over the
 * register with the delta network, tl_hvx_load_repeat repeats each element by
 * shuffling the register with itself, and tl_hvx_load_interleave shuffles the
 * two runs together.
 *
 * It also lowers byte narrowings of halfwords shifted right by eight: to the
 * packed high bytes (tl_hvx_high_bytes), or, for the rounded product of a
 * value widened from at most eight bits, (a * b + 128) >> 8, to one rounding
 * multiply per register (tl_hvx_mul_round_high_bytes).
 *
 * Runs after VectorizeLoop, on flattened buffers.
 */

#include "hexagon/op/builtin.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <optional>
#include <string>
#include <unordered_map>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

constexpr int kRegisterBytes = 128;

// One lane of a vector expression, as a scalar expression. `ok` turns false
// on a vector node it cannot take apart, such as a vector load or a shuffle.
class LaneValue : public ExprMutator {
public:
  explicit LaneValue(int lane) : lane_(lane) {}
  bool ok = true;

private:
  PrimExpr VisitExpr_(const RampNode *op) final {
    PrimExpr base = VisitExpr(op->base);
    return base + VisitExpr(op->stride) * make_const(base.dtype(), lane_);
  }
  PrimExpr VisitExpr_(const BroadcastNode *op) final {
    return VisitExpr(op->value);
  }
  PrimExpr VisitExpr_(const CastNode *op) final {
    return cast(op->dtype.element_of(), VisitExpr(op->value));
  }
  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    ok = ok && op->dtype.lanes() == 1;
    return GetRef<PrimExpr>(op);
  }
  PrimExpr VisitExpr_(const CallNode *op) final {
    ok = ok && op->dtype.lanes() == 1;
    return GetRef<PrimExpr>(op);
  }
  PrimExpr VisitExpr_(const ShuffleNode *op) final {
    ok = false;
    return GetRef<PrimExpr>(op);
  }

  int lane_;
};

struct Window {
  const Op *op;
  int period;
  PrimExpr first;
  int64_t stride = 0; // interleave: the elements between the runs
};

// The window a vector index reads: every lane's offset from lane 0 is a
// constant, l % period (replicate), l / period (repeat), or
// (l % 2) * stride + l / 2 (interleave).
std::optional<Window> WindowOf(const PrimExpr &index, arith::Analyzer *analyzer,
                               int bits) {
  int lanes = index.dtype().lanes();
  std::vector<int64_t> offsets(lanes);
  PrimExpr first;
  for (int l = 0; l < lanes; ++l) {
    LaneValue lane(l);
    PrimExpr value = analyzer->Simplify(lane(index));
    if (!lane.ok)
      return std::nullopt;
    if (l == 0) {
      first = value;
      continue;
    }
    PrimExpr offset = analyzer->Simplify(value - first);
    const auto *imm = offset.as<IntImmNode>();
    if (imm == nullptr)
      return std::nullopt;
    offsets[l] = imm->value;
  }
  for (int period = 2; period < lanes; period *= 2) {
    bool replicate = true, repeat = true;
    for (int l = 0; l < lanes; ++l) {
      replicate = replicate && offsets[l] == l % period;
      repeat = repeat && offsets[l] == l / period;
    }
    if (replicate)
      return Window{&hexagon_load_replicate(), period, first};
    if (repeat)
      return Window{&hexagon_load_repeat(), period, first};
  }
  if ((bits == 4 || bits == 8) && lanes >= 8 && lanes <= 128) {
    int stride = bits == 4 ? 8 : 128;
    bool groups = true;
    for (int l = 0; l < lanes; ++l)
      groups &= offsets[l] == l / 4 * stride + l % 4;
    if (groups &&
        (bits == 8 ||
         (analyzer->CanProveEqual(floormod(first, 256), floormod(first, 8)) &&
          analyzer->CanProveEqual(floormod(first, 4), 0))))
      return Window{&hexagon_load_groups(), 4, first, stride};
  }
  bool interleave = lanes > 2 && offsets[1] > 0;
  for (int l = 0; interleave && l < lanes; ++l)
    interleave = offsets[l] == l % 2 * offsets[1] + l / 2;
  if (interleave)
    return Window{&hexagon_load_interleave(), 2, first, offsets[1]};
  return std::nullopt;
}

// An int16 vector widened from at most eight bits: Cast(int16, x).
bool WidenedFromByte(const PrimExpr &value) {
  const auto *cast = value.as<CastNode>();
  if (!cast || cast->dtype != DataType::Int(16, 128))
    return false;
  DataType from = cast->value.dtype();
  return (from.is_int() || from.is_uint()) && from.bits() <= 8 &&
         from.lanes() == 128;
}

bool IsConstVector(const PrimExpr &value, int64_t expected) {
  const auto *broadcast = value.as<BroadcastNode>();
  return is_const_int(broadcast ? broadcast->value : value, expected);
}

class WindowLoadLowerer : public StmtExprMutator {
private:
  // (a * b + 128) >> 8 narrowed to bytes, with a widened from at most eight
  // bits: one rounding multiply of a * 128 and b per register, no add
  // (tl_hvx_mul_round_high_bytes). a * 128 fits in int16, and a widened
  // nibble window looks the scaled values up directly.
  std::optional<PrimExpr> MulRoundHighBytes(DataType dtype,
                                            const PrimExpr &value) {
    if (value.dtype() != DataType::Int(16, 128))
      return std::nullopt;
    const auto *add = value.as<AddNode>();
    if (!add)
      return std::nullopt;
    PrimExpr product = add->a, rounding = add->b;
    if (!IsConstVector(rounding, 128))
      std::swap(product, rounding);
    const auto *mul = product.as<MulNode>();
    if (!IsConstVector(rounding, 128) || !mul)
      return std::nullopt;
    PrimExpr a = Resolve(mul->a), b = mul->b;
    if (!WidenedFromByte(a)) {
      a = Resolve(mul->b);
      b = mul->a;
    }
    if (!WidenedFromByte(a))
      return std::nullopt;
    PrimExpr scaled = VisitExpr(a);
    const auto *call = scaled.as<CallNode>();
    if (call && call->op.same_as(hexagon_load_widened_nibbles()) &&
        call->args.size() == 2) {
      scaled = Call(
          call->dtype, call->op,
          {call->args[0], call->args[1], make_const(DataType::Int(32), 7)});
    } else {
      scaled = scaled * make_const(scaled.dtype(), 128);
    }
    return Call(dtype, hexagon_mul_round_high_bytes(),
                {TypeAnnotation(dtype.element_of()), scaled, VisitExpr(b)});
  }

  PrimExpr VisitExpr_(const CastNode *op) final {
    // Packing the high bytes implements a narrowing cast of a halfword
    // shifted right by eight, for either signedness and any input expression.
    if ((op->dtype.is_int() || op->dtype.is_uint()) && op->dtype.bits() == 8 &&
        op->dtype.lanes() == 128 && op->value.dtype().bits() == 16) {
      const auto *shift = op->value.as<CallNode>();
      if (shift && shift->op.same_as(builtin::shift_right())) {
        const auto *amount = shift->args[1].as<BroadcastNode>();
        if (is_const_int(amount ? amount->value : shift->args[1], 8)) {
          if (auto rounded = MulRoundHighBytes(op->dtype, shift->args[0]))
            return rounded.value();
          return Call(op->dtype, hexagon_high_bytes(),
                      {TypeAnnotation(op->dtype.element_of()),
                       VisitExpr(shift->args[0])});
        }
      }
    }
    const auto *load = op->value.as<BufferLoadNode>();
    if (load && load->dtype.bits() == 4 && load->dtype.lanes() == 128 &&
        op->dtype.bits() >= 8 && !load->predicate &&
        load->indices.size() == 1 && !load->indices[0].as<RampNode>()) {
      auto window = WindowOf(load->indices[0], &analyzer_, 4);
      if (window && window->op == &hexagon_load_groups()) {
        // One aligned register contains two four-nibble windows for each row.
        // Keep the selector separate so adjacent iterations share the lookup.
        PrimExpr first = window->first;
        PrimExpr base = analyzer_.Simplify(floordiv(first, 256) * 256);
        PrimExpr high = analyzer_.Simplify(floordiv(floormod(first, 8), 4));
        PrimExpr ptr = Call(DataType::Handle(), builtin::address_of(),
                            {BufferLoad(load->buffer, {base})});
        return cast(op->dtype,
                    Call(DataType::Int(16, 128), hexagon_load_widened_nibbles(),
                         {ptr, high}));
      }
    }
    return StmtExprMutator::VisitExpr_(op);
  }

  PrimExpr VisitExpr_(const BufferLoadNode *op) final {
    PrimExpr expr = StmtExprMutator::VisitExpr_(op);
    const auto *load = expr.as<BufferLoadNode>();
    int lanes = load->dtype.lanes();
    int bytes = (load->dtype.bits() * lanes + 7) / 8;
    if (lanes == 1 || load->predicate || load->indices.size() != 1 ||
        load->indices[0].as<RampNode>() || bytes > 4 * kRegisterBytes)
      return expr;
    std::optional<Window> window =
        WindowOf(load->indices[0], &analyzer_, load->buffer->dtype.bits());
    if (!window ||
        (bytes > 2 * kRegisterBytes &&
         !(bytes == 4 * kRegisterBytes &&
           window->op == &hexagon_load_repeat() && window->period == 4)))
      return expr;
    // A window, or a run, that starts on a multiple of its size lies in one
    // aligned block (buffers start on whole registers).
    int elements = window->op == &hexagon_load_replicate()
                       ? window->period
                       : lanes / window->period;
    PrimExpr size = make_const(window->first.dtype(), elements);
    bool aligned = analyzer_.CanProveEqual(floormod(window->first, size), 0) &&
                   window->stride % elements == 0;
    PrimExpr ptr = Call(DataType::Handle(), builtin::address_of(),
                        {BufferLoad(load->buffer, {window->first})});
    if (window->op == &hexagon_load_groups())
      return Call(load->dtype, *window->op,
                  {Integer(load->buffer->dtype.bits()), Integer(lanes), ptr});
    Array<PrimExpr> args = {StringImm(std::to_string(window->period)),
                            StringImm(std::to_string(lanes)),
                            StringImm(aligned ? "true" : "false"), ptr};
    if (window->op == &hexagon_load_interleave())
      args.push_back(make_const(DataType::Int(32), window->stride));
    return Call(load->dtype, *window->op, args);
  }

  Stmt VisitStmt_(const ForNode *op) final {
    analyzer_.Bind(op->loop_var, Range::FromMinExtent(op->min, op->extent));
    // A later iteration may follow a store; a binding outside the loop may
    // precede one.
    bound_.clear();
    Stmt result = StmtExprMutator::VisitStmt_(op);
    bound_.clear();
    return result;
  }

  Stmt VisitStmt_(const WhileNode *op) final {
    bound_.clear();
    Stmt result = StmtExprMutator::VisitStmt_(op);
    bound_.clear();
    return result;
  }

  // A value widened from a byte and bound to a variable. Its uses up to the
  // next statement that may write memory recompute it from the same bytes.
  Stmt VisitStmt_(const BindNode *op) final {
    Stmt result = StmtExprMutator::VisitStmt_(op);
    // A variable bound again (a macro instantiated twice) replaces its own
    // entry and invalidates the values that read it.
    for (auto it = bound_.begin(); it != bound_.end();) {
      if (it->first == op->var.get() ||
          UsesVar(it->second,
                  [&](const VarNode *v) { return v == op->var.get(); }))
        it = bound_.erase(it);
      else
        ++it;
    }
    if (WidenedFromByte(op->value))
      bound_.emplace(op->var.get(), op->value);
    return result;
  }

  Stmt VisitStmt_(const BufferStoreNode *op) final {
    Stmt result = StmtExprMutator::VisitStmt_(op);
    bound_.clear();
    return result;
  }

  Stmt VisitStmt_(const EvaluateNode *op) final {
    Stmt result = StmtExprMutator::VisitStmt_(op);
    bound_.clear();
    return result;
  }

  PrimExpr Resolve(const PrimExpr &value) const {
    if (const auto *var = value.as<VarNode>())
      if (auto it = bound_.find(var); it != bound_.end())
        return it->second;
    return value;
  }

  std::unordered_map<const VarNode *, PrimExpr> bound_;
  arith::Analyzer analyzer_;
};

} // namespace

tvm::transform::Pass LowerWindowLoads() {
  using namespace tirx::transform;
  auto pass_func = [](PrimFunc f, const IRModule &, const PassContext &) {
    f.CopyOnWrite()->body = WindowLoadLowerer()(f->body);
    return f;
  };
  return CreatePrimFuncPass(pass_func, 0, "tl.hexagon.LowerWindowLoads", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.hexagon.transform.LowerWindowLoads",
                        LowerWindowLoads);
}

} // namespace tl
} // namespace tvm
