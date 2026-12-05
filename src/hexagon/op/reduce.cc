/*!
 * \file tl/hexagon/op/reduce.cc
 * \brief Hexagon implementation of tl.reduce.
 *
 * One HVX thread reduces in place: the source and destination are shared
 * buffers or fragments, which are both VTCM, or locals. Float sums accumulate
 * in fp32 and integers in the destination type; the result rounds once. Max
 * and min are exact, so outer-axis fp16 reductions can finish in fp16 before
 * widening once to combine with an fp32 destination value.
 *
 * Reducing the innermost axis is one tl_hvx_reduce_rows call (hvx_reduce.h)
 * per consecutive run of rows: it reduces blocks of rows with HVX transpose
 * trees and stores whole blocks of results. Along any other axis the outputs
 * are contiguous instead: a block of them accumulates in registers while the
 * loop walks the reduced axis. A whole Crouton matrix reduces along its rows
 * or its columns in one tl_crouton_reduce call (crouton.h), register by
 * register.
 */

#include "op/reduce.h"

#include "backend/common/op/reduce.h"
#include "backend/common/target_utils.h"
#include "hexagon/layout/crouton.h"
#include "hexagon/layout/panel.h"
#include "hexagon/op/builtin.h"
#include "hexagon/op/utils.h"
#include "layout/layout.h"
#include "op/utils.h"

#include <tvm/arith/analyzer.h>
#include <tvm/ir/transform.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt.h>

#include <algorithm>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace hexagon {

// One HVX register.
constexpr int kVectorBits = 1024;

bool InPlace(const Buffer &buffer) {
  return IsVTCMBuffer(buffer) || IsLocalBuffer(buffer, /*allow_var=*/true);
}

bool Supported(DataType t) {
  return (t.is_float() && (t.bits() == 16 || t.bits() == 32)) ||
         ((t.is_int() || t.is_uint()) && t.bits() >= 8 && t.bits() <= 32);
}

PrimExpr As(DataType t, PrimExpr e) {
  return e.dtype() == t ? e : Cast(t, std::move(e));
}

DataType AccType(const ReduceOpNode &op) {
  DataType dst = op.dst->dtype;
  if (!dst.is_float()) {
    // Integer sums of magnitudes wrap at the output width for either sign.
    return op.type->IsAbsSum() ? DataType::UInt(dst.bits()) : dst;
  }
  bool exact = !op.type->IsSum() && !op.type->IsAbsSum();
  if (exact && op.src->dtype == DataType::Float(16) &&
      (op.clear || dst == DataType::Float(16)))
    return DataType::Float(16);
  return DataType::Float(32);
}

Stmt Loop(const Var &var, PrimExpr extent, ForKind kind, Stmt body) {
  return For(var, make_zero(DataType::Int(32)), cast(DataType::Int(32), extent),
             kind, std::move(body));
}

class ReduceLowering {
public:
  ReduceLowering(const ReduceOpNode &op, const LayoutMap &layout_map,
                 const Target &target)
      : op_(op), layout_map_(layout_map),
        ndim_(static_cast<int>(op.srcRegion_->region.size())),
        src_t_(op.src->dtype), dst_t_(op.dst->dtype), acc_t_(AccType(op)) {
    // The vectorized loops fill whole registers with their narrowest type.
    int bits = std::min(src_t_.bits(), acc_t_.bits());
    if (!Innermost())
      bits = std::min(bits, dst_t_.bits());
    lanes_ = kVectorBits / bits;
    // A source-only max/min preserves the fp32 destination without widening
    // every source row. Start at the first row to preserve all-NaN inputs.
    // Scalar comparisons have ordering-sensitive NaN behavior, so require
    // contiguous vector lanes and retain the original scalar paths.
    arith::Analyzer analyzer;
    bool vectorize =
        !tvm::transform::PassContext::Current()
             ->GetConfig<Bool>("tirx.disable_vectorize", Bool(false))
             .value();
    bool hvx_vectors =
        target->GetAttr<Integer>("min_vector_bits", Integer(0))
                .value()
                ->value == kVectorBits &&
        target->GetAttr<Integer>("max_vector_bits", Integer(0))
                .value()
                ->value >= kVectorBits &&
        target->GetAttr<Bool>("supports_unaligned_vector_access", Bool(false))
            .value();
    combine_after_ =
        vectorize && hvx_vectors && !Innermost() && !op.clear &&
        (op.type->IsMax() || op.type->IsMin()) &&
        src_t_ == DataType::Float(16) && dst_t_ == DataType::Float(32) &&
        RowMajor(op.src, layout_map) && RowMajor(op.dst, layout_map) &&
        analyzer.CanProveEqual(Stride(op.src, ndim_ - 1), 1) &&
        analyzer.CanProveEqual(
            Stride(op.dst, static_cast<int>(op.dst->shape.size()) - 1), 1) &&
        analyzer.CanProve(Extent(op.dim) > 0);
    acc_ =
        decl_buffer({lanes_}, combine_after_ ? src_t_ : acc_t_, "acc", "local");
    res_ = decl_buffer({1}, acc_t_, "res", "local");
  }

  Stmt Lower(arith::Analyzer *analyzer) {
    for (int d = 0; d < ndim_; ++d)
      vars_.emplace_back("i" + std::to_string(d), DataType::Int(32));
    if (auto layout = layout_map_.Get(op_.src)) {
      if (const auto *panel = layout.value().as<PanelLayoutNode>())
        return PanelSum(*panel, analyzer);
    }
    if (auto crouton = CroutonReduce())
      return *crouton;
    if (Innermost()) {
      if (RowMajor(op_.src, layout_map_) && RowMajor(op_.dst, layout_map_)) {
        PrimExpr stride = analyzer->Simplify(Stride(op_.src, op_.dim));
        if (is_one(stride))
          return RowReduce(analyzer, 1);
        // A scalar register pair can gather at least two byte or halfword
        // operands from a fixed-stride row.
        const auto *step = stride.as<IntImmNode>();
        bool nonnegative =
            op_.type->IsAbsMax() || op_.type->IsAbsSum() ||
            (src_t_.is_uint() && (op_.type->IsSum() || op_.type->IsMax()));
        if (step && (step->value == 2 || step->value == 4) &&
            (src_t_.is_int() || src_t_.is_uint()) &&
            step->value * src_t_.bytes() <= 4 && acc_t_.is_uint() &&
            nonnegative)
          return RowReduce(analyzer, step->value);
      }
      return ScalarRowReduce();
    }
    // Loops over the outputs: every axis but the reduced one and the innermost
    // one, which ColumnReduce walks itself.
    Stmt body = ColumnReduce();
    for (int d = ndim_ - 2; d >= 0; --d) {
      if (d != op_.dim)
        body = Loop(vars_[d], Extent(d), ForKind::kSerial, body);
    }
    return SeqStmt({AllocBuffer(acc_), AllocBuffer(res_), body});
  }

private:
  // A row-major layout remaps a private tile into compact physical storage.
  // An unannotated view keeps its declared strides.
  PrimExpr Stride(const Buffer &buffer, int axis) const {
    if (!buffer->strides.empty() && !layout_map_.count(buffer))
      return buffer->strides[axis];
    PrimExpr stride = make_const(DataType::Int(32), 1);
    for (size_t d = axis + 1; d < buffer->shape.size(); ++d)
      stride = stride * buffer->shape[d];
    return stride;
  }

  bool Innermost() const { return op_.dim == ndim_ - 1; }
  PrimExpr Extent(int d) const { return op_.srcRegion_->region[d]->extent; }

  // Merge adjacent axes while both buffers advance by a constant pitch from
  // each logical row to the next, including across an outer-axis boundary.
  Stmt RowReduce(arith::Analyzer *analyzer, int col_stride) {
    int rows_axis = ndim_ - 2;
    PrimExpr one = make_const(DataType::Int(32), 1);
    PrimExpr rows = rows_axis >= 0 ? Extent(rows_axis) : one;
    PrimExpr cols = Extent(op_.dim);
    // Reducing the innermost axis preserves the row axes with or without
    // keepdim.
    PrimExpr src_stride = rows_axis >= 0 ? Stride(op_.src, rows_axis) : cols;
    PrimExpr dst_stride = rows_axis >= 0 ? Stride(op_.dst, rows_axis) : one;
    int first_axis = std::max(rows_axis, 0);
    while (first_axis > 0 && !op_.src->data.same_as(op_.dst->data)) {
      int d = first_axis - 1;
      PrimExpr extent = Extent(d);
      if (!analyzer->CanProveEqual(extent, 1)) {
        // Keep the helper's signed 32-bit row count in range.
        PrimExpr count =
            cast(DataType::Int(64), rows) * cast(DataType::Int(64), extent);
        if (!analyzer->CanProve(rows > 0) || !analyzer->CanProve(extent > 0) ||
            !analyzer->CanProve(count <= std::numeric_limits<int32_t>::max()))
          break;
        if (analyzer->CanProveEqual(rows, 1)) {
          src_stride = Stride(op_.src, d);
          dst_stride = Stride(op_.dst, d);
        } else if (!analyzer->CanProveEqual(Stride(op_.src, d),
                                            rows * src_stride) ||
                   !analyzer->CanProveEqual(Stride(op_.dst, d),
                                            rows * dst_stride)) {
          break;
        }
        if (!analyzer->CanProve(dst_stride > 0))
          break;
        rows = cast(DataType::Int(32), count);
      }
      first_axis = d;
    }
    std::vector<std::pair<int, PrimExpr>> first_row;
    for (int d = first_axis; d <= rows_axis; ++d)
      first_row.emplace_back(d, make_zero(DataType::Int(32)));
    Array<PrimExpr> dst_indices = Output(first_row);
    BufferLoad first =
        Downcast<BufferLoad>(Source(make_zero(DataType::Int(32)), first_row));
    bool packed = col_stride != 1;
    if (packed) {
      int group = 8 / (col_stride * src_t_.bytes());
      if (!RowsAligned(first, src_stride, 8))
        return ScalarRowReduce();
      if (analyzer->CanProveEqual(cols, group) &&
          analyzer->CanProveEqual(rows, 1)) {
        // End the source lifetime before storing the result, so the VTCM
        // planner can reuse its storage. Read through the last selected lane.
        PrimExpr ptr =
            Call(DataType::Handle(), builtin::address_of(), {Source(0)});
        PrimExpr word = Call(acc_t_, hexagon_reduce_strided_word(),
                             {StringImm(KindName()), TypeAnnotation(acc_t_),
                              StringImm(std::to_string(col_stride)), ptr});
        Stmt body = SeqStmt(
            {BufferStore(res_, word, {0}), Store({}, BufferLoad(res_, {0}))});
        for (int d = ndim_ - 2; d >= 0; --d)
          body = Loop(vars_[d], Extent(d), ForKind::kSerial, body);
        return SeqStmt({AllocBuffer(res_), body});
      }
      if (analyzer->CanProve(cols < group) ||
          (IsLocalBuffer(op_.src) && analyzer->CanProveEqual(cols, group)))
        return ScalarRowReduce();
    }
    std::string access = packed ? std::to_string(col_stride)
                         : RowsAligned(first, src_stride) ? "true"
                                                          : "false";
    Stmt body = Evaluate(
        Call(DataType::Void(),
             packed ? hexagon_reduce_strided_rows() : hexagon_reduce_rows(),
             {StringImm(KindName()), TypeAnnotation(acc_t_), StringImm(access),
              Call(DataType::Handle(), builtin::address_of(),
                   {BufferLoad(op_.dst, dst_indices)}),
              Call(DataType::Handle(), builtin::address_of(), {first}),
              cast(DataType::Int(32), rows), cast(DataType::Int(32), cols),
              cast(DataType::Int(32), src_stride),
              cast(DataType::Int(32), dst_stride), Bool(op_.clear)}));
    for (int d = first_axis - 1; d >= 0; --d)
      body = Loop(vars_[d], Extent(d), ForKind::kSerial, body);
    return body;
  }

  Stmt PanelSum(const PanelLayoutNode &panel, arith::Analyzer *analyzer) const {
    ICHECK(ndim_ == 2 && op_.dim == 1 &&
           (op_.type->IsSum() || op_.type->IsAbsSum()) && panel.lane == 4 &&
           (src_t_ == DataType::Int(8) || src_t_ == DataType::UInt(8)) &&
           dst_t_ == DataType::Int(32) && RowMajor(op_.dst, layout_map_) &&
           analyzer->CanProveEqual(Stride(op_.dst, 0), 1))
        << "Hexagon panel reduction supports a whole 8-bit matrix summed along "
           "K into contiguous int32 rows";
    for (int d = 0; d < ndim_; ++d) {
      auto r = op_.srcRegion_->region[d];
      ICHECK(is_zero(r->min) &&
             analyzer->CanProveEqual(r->extent, op_.src->shape[d]))
          << "Hexagon panel sum requires a whole source matrix";
    }
    PrimExpr zero = Integer(0);
    auto address = [](Buffer b, Array<PrimExpr> at) {
      return Call(DataType::Handle(), builtin::address_of(),
                  {BufferLoad(b, at)});
    };
    return Evaluate(Call(
        DataType::Void(), hexagon_panel_sum(),
        {Bool(panel.paired), address(op_.dst, Output({{0, zero}})),
         address(op_.src, {zero, zero}), Integer(panel.Rows()),
         Integer(panel.Cols()), Bool(op_.clear), Bool(op_.type->IsAbsSum())}));
  }

  // A whole Crouton matrix reduced along its rows or its columns into a
  // row-major vector: one tl_crouton_reduce call.
  std::optional<Stmt> CroutonReduce() const {
    Optional<Layout> layout = layout_map_.Get(op_.src);
    const auto *crouton =
        layout ? layout.value().as<CroutonLayoutNode>() : nullptr;
    if (!crouton || crouton->bits != 16 || ndim_ != 2 ||
        src_t_ != DataType::Float(16) || !acc_t_.is_float() ||
        !RowMajor(op_.dst, layout_map_))
      return std::nullopt;
    arith::Analyzer analyzer;
    for (int d = 0; d < ndim_; ++d) {
      const Range &r = op_.srcRegion_->region[d];
      if (!is_zero(r->min) ||
          !analyzer.CanProveEqual(r->extent, op_.src->shape[d]))
        return std::nullopt;
    }
    // Reducing the matrix's columns leaves one result per row.
    bool rows = op_.dim == crouton->ColAxis();
    int keep = 1 - op_.dim;
    bool keepdim = static_cast<int>(op_.dstRegion_->region.size()) == ndim_;
    int dst_axis = keepdim || keep < op_.dim ? keep : keep - 1;
    PrimExpr zero = make_zero(DataType::Int(32));
    PrimExpr dst = Call(DataType::Handle(), builtin::address_of(),
                        {BufferLoad(op_.dst, Output({{keep, zero}}))});
    PrimExpr tiles = Call(DataType::Handle(), builtin::address_of(),
                          {BufferLoad(op_.src, {zero, zero})});
    auto i32 = [](int64_t v) { return make_const(DataType::Int(32), v); };
    return Evaluate(Call(
        DataType::Void(), hexagon_crouton_reduce(),
        {StringImm(KindName()), TypeAnnotation(acc_t_),
         StringImm(rows ? "true" : "false"),
         StringImm(crouton->column_tiles ? "true" : "false"), dst, tiles,
         i32(crouton->RowTiles()), i32(crouton->ColTiles()),
         cast(DataType::Int(32), Stride(op_.dst, dst_axis)), Bool(op_.clear)}));
  }

  // Whether every row from `first` on starts on a register boundary. The
  // buffers start on one: VTCM arena buffers and stack arrays are 128-byte
  // aligned.
  bool RowsAligned(const BufferLoad &first, const PrimExpr &row_stride,
                   int alignment = 128) const {
    PrimExpr offset = cast(DataType::Int(64), op_.src->elem_offset);
    for (size_t d = 0; d < first->indices.size(); ++d)
      offset = offset + cast(DataType::Int(64), first->indices[d]) *
                            cast(DataType::Int(64), Stride(op_.src, d));
    PrimExpr bytes = make_const(DataType::Int(64), src_t_.bytes());
    PrimExpr line = make_const(DataType::Int(64), alignment);
    arith::Analyzer analyzer;
    return analyzer.CanProve(floormod(offset * bytes, line) == 0) &&
           analyzer.CanProve(
               floormod(cast(DataType::Int(64), row_stride) * bytes, line) ==
               0);
  }

  // An innermost-axis reduction over buffers in other layouts: one element at
  // a time, through the layouts.
  Stmt ScalarRowReduce() {
    Var k("k", DataType::Int(32));
    Stmt body = SeqStmt(
        {BufferStore(res_, Init(), {0}),
         Loop(k, Extent(op_.dim), ForKind::kSerial,
              BufferStore(res_, Accumulate(BufferLoad(res_, {0}), Source(k)),
                          {0})),
         Store({}, BufferLoad(res_, {0}))});
    for (int d = ndim_ - 2; d >= 0; --d)
      body = Loop(vars_[d], Extent(d), ForKind::kSerial, body);
    // Let clang keep tiny strided tiles in registers across the output rows.
    // The unroll pass counts the whole nest and leaves larger tiles looped.
    body =
        AttrStmt(Integer(0), "pragma_auto_unroll_max_step", Integer(16), body);
    body = AttrStmt(Integer(0), "pragma_unroll_explicit", Bool(true), body);
    return SeqStmt({AllocBuffer(res_), body});
  }

  // Reduces an outer axis for one row of outputs along the innermost axis.
  Stmt ColumnReduce() {
    int last = ndim_ - 1;
    PrimExpr reduced = Extent(op_.dim);
    PrimExpr extent = Extent(last);
    PrimExpr blocks = floordiv(extent, lanes_);
    PrimExpr full = blocks * lanes_;

    // Blocks of whole registers.
    Var j0("j0", DataType::Int(32)), k("k", DataType::Int(32));
    auto in_block = [&](const Var &v) { return j0 * lanes_ + v; };
    PrimExpr first = make_const(DataType::Int(32), combine_after_ ? 1 : 0);
    Array<Stmt> block;
    block.push_back(Lanes(
        [&](const Var &v) {
          std::vector<std::pair<int, PrimExpr>> at{{last, in_block(v)}};
          return combine_after_ ? Source(make_zero(DataType::Int(32)), at)
                                : Start(at);
        },
        acc_));
    block.push_back(Loop(k, reduced - first, ForKind::kSerial,
                         Lanes(
                             [&](const Var &v) {
                               return Accumulate(
                                   BufferLoad(acc_, {v}),
                                   Source(k + first, {{last, in_block(v)}}));
                             },
                             acc_)));
    Var v("v", DataType::Int(32));
    std::vector<std::pair<int, PrimExpr>> output{{last, in_block(v)}};
    PrimExpr value = BufferLoad(acc_, {v});
    if (combine_after_)
      value = Combine(BufferLoad(op_.dst, Output(output)), As(dst_t_, value));
    block.push_back(
        Loop(v, lanes_, ForKind::kVectorized, Store(output, value)));

    // The tail, one output at a time.
    Var j("j", DataType::Int(32)), kt("k", DataType::Int(32));
    std::vector<std::pair<int, PrimExpr>> at{{last, full + j}};
    Array<Stmt> tail;
    tail.push_back(BufferStore(res_, Start(at), {0}));
    tail.push_back(Loop(
        kt, reduced, ForKind::kSerial,
        BufferStore(res_, Accumulate(BufferLoad(res_, {0}), Source(kt, at)),
                    {0})));
    tail.push_back(Store(at, BufferLoad(res_, {0})));

    return SeqStmt(
        {Loop(j0, blocks, ForKind::kSerial, SeqStmt::Flatten(block)),
         Loop(j, extent - full, ForKind::kSerial, SeqStmt::Flatten(tail))});
  }

  // `acc[v] = value(v)` for every lane v, as a vectorized loop.
  template <typename F> Stmt Lanes(F value, const Buffer &acc) const {
    Var v("v", DataType::Int(32));
    return Loop(v, lanes_, ForKind::kVectorized,
                BufferStore(acc, value(v), {v}));
  }

  // The source element at `reduced` on the reduced axis, and at the loop
  // variables or `at` elsewhere.
  PrimExpr Source(PrimExpr reduced,
                  const std::vector<std::pair<int, PrimExpr>> &at = {}) const {
    Array<PrimExpr> indices;
    for (int d = 0; d < ndim_; ++d) {
      PrimExpr i = d == op_.dim ? reduced : Index(d, at);
      indices.push_back(op_.srcRegion_->region[d]->min + i);
    }
    return BufferLoad(op_.src, indices);
  }

  // The destination indices of the output at the loop variables, or at `at`.
  Array<PrimExpr>
  Output(const std::vector<std::pair<int, PrimExpr>> &at) const {
    bool keepdim = static_cast<int>(op_.dstRegion_->region.size()) == ndim_;
    Array<PrimExpr> indices;
    for (int d = 0; d < ndim_; ++d) {
      if (d == op_.dim && !keepdim)
        continue;
      indices.push_back(d == op_.dim ? make_zero(DataType::Int(32))
                                     : Index(d, at));
    }
    for (size_t d = 0; d < indices.size(); ++d)
      indices.Set(d, op_.dstRegion_->region[d]->min + indices[d]);
    return indices;
  }

  PrimExpr Index(int d, const std::vector<std::pair<int, PrimExpr>> &at) const {
    for (const auto &[axis, value] : at) {
      if (axis == d)
        return value;
    }
    return vars_[d];
  }

  // Where a column accumulation starts: the identity, or the destination.
  PrimExpr Start(const std::vector<std::pair<int, PrimExpr>> &at) const {
    if (op_.clear)
      return Init();
    return As(acc_t_, BufferLoad(op_.dst, Output(at)));
  }

  // Stores a result; a row result combines with the destination unless
  // cleared, while a column accumulation started from it.
  Stmt Store(const std::vector<std::pair<int, PrimExpr>> &at,
             PrimExpr value) const {
    Array<PrimExpr> indices = Output(at);
    if (!op_.clear && Innermost())
      value = Combine(As(acc_t_, BufferLoad(op_.dst, indices)), value);
    return BufferStore(op_.dst, As(dst_t_, value), indices);
  }

  PrimExpr Init() const {
    return As(acc_t_, backend::reduce::MakeInitValue(op_));
  }

  // Unsigned accumulators need the source magnitude before conversion. Work
  // in unsigned words so INT_MIN is representable and subword subtraction
  // cannot be promoted to signed int by the C++ backend.
  PrimExpr AbsOperand(DataType acc, PrimExpr x) const {
    if (!acc.is_uint())
      x = As(acc, x);
    if (x.dtype().is_float())
      return Call(x.dtype(), hexagon_fabs(), {x});
    if (x.dtype().is_uint())
      return x;
    if (acc.is_uint()) {
      PrimExpr bits = As(DataType::UInt(32), x);
      return Select(x < make_zero(x.dtype()), -bits, bits);
    }
    return Max(x, -x);
  }

  // An accumulator with one source element.
  PrimExpr Accumulate(PrimExpr acc, PrimExpr x) const {
    if (op_.type->IsAbsSum() || op_.type->IsAbsMax())
      x = AbsOperand(acc.dtype(), x);
    x = As(acc.dtype(), x);
    return Combine(std::move(acc), std::move(x));
  }

  // Two partial results.
  PrimExpr Combine(PrimExpr a, PrimExpr b) const {
    const ReduceType &type = op_.type;
    if (type->IsSum() || type->IsAbsSum())
      return a + b;
    if (type->IsMax() || type->IsAbsMax())
      return Max(a, b);
    if (type->IsMin())
      return Min(a, b);
    if (type->IsBitAnd())
      return a & b;
    if (type->IsBitOr())
      return a | b;
    ICHECK(type->IsBitXor());
    return a ^ b;
  }

  // The TL_REDUCE_* constant of hvx_reduce.h.
  std::string KindName() const {
    const ReduceType &type = op_.type;
    if (type->IsSum())
      return "TL_REDUCE_SUM";
    if (type->IsMax())
      return "TL_REDUCE_MAX";
    if (type->IsMin())
      return "TL_REDUCE_MIN";
    if (type->IsAbsSum())
      return "TL_REDUCE_ABSSUM";
    if (type->IsAbsMax())
      return "TL_REDUCE_ABSMAX";
    if (type->IsBitAnd())
      return "TL_REDUCE_AND";
    if (type->IsBitOr())
      return "TL_REDUCE_OR";
    ICHECK(type->IsBitXor());
    return "TL_REDUCE_XOR";
  }

  const ReduceOpNode &op_;
  const LayoutMap &layout_map_;
  int ndim_;
  DataType src_t_, dst_t_, acc_t_;
  int lanes_ = 1;
  bool combine_after_ = false;
  Buffer acc_, res_;
  std::vector<Var> vars_;
};

struct Reduce {
  static Stmt Lower(const ReduceOpNode &op, const LowerArgs &lower_args,
                    arith::Analyzer *analyzer) {
    if (!InPlace(op.src) || !InPlace(op.dst)) {
      LOG(FATAL) << "Hexagon reduce reads and writes shared, fragment or "
                    "local buffers, got `"
                 << op.src.scope() << "` and `" << op.dst.scope() << "`";
    }
    if (!Supported(op.src->dtype) || !Supported(op.dst->dtype)) {
      LOG(FATAL) << "Hexagon reduce supports float16, float32 and 8 to 32-bit "
                    "integers, got "
                 << op.src->dtype << " to " << op.dst->dtype;
    }
    if (op.nan_propagate) {
      LOG(FATAL) << "Hexagon reduce does not propagate NaN: HVX max and min "
                    "return the other operand";
    }
    return ReduceLowering(op, lower_args.layout_map, lower_args.target)
        .Lower(analyzer);
  }
};

} // namespace hexagon

namespace {

bool MatchHexagonReduceTarget(Target target) { return TargetIsHexagon(target); }

bool RegisterHexagonReduce() {
  RegisterReduceImpl(ReduceImpl{
      "hexagon.Reduce",
      MatchHexagonReduceTarget,
      hexagon::Reduce::Lower,
  });
  return true;
}

const bool hexagon_reduce_registered = RegisterHexagonReduce();

} // namespace

} // namespace tl
} // namespace tvm
