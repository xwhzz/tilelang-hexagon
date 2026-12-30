/*
 * \file codegen_hexagon.cc
 */
#include "codegen_hexagon.h"
#include "arith/pattern_match.h"
#include "backend/common/codegen/codegen_utils.h"
#include "hexagon/op/builtin.h"
#include "hexagon/op/utils.h" // kGridVTCMScope
#include "op/builtin.h"
#include "support/check.h"
#include "transform/common/attr.h"
#include "transform/common/storage_size.h"

#include <tvm/arith/pattern.h>
#include <tvm/ir/op.h>
#include <tvm/ir/transform.h>
#include <tvm/runtime/logging.h>
#include <tvm/tirx/analysis.h>
#include <tvm/tirx/stmt_functor.h>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace tvm {
namespace codegen {

using namespace ffi;

TVM_REGISTER_PASS_CONFIG_OPTION("tl.hexagon_disable_dma_load_only", Bool);
// Print loops marked hexagon.outline in place, as if unmarked.
TVM_REGISTER_PASS_CONFIG_OPTION("tl.hexagon_disable_outline", Bool);

namespace {

// A Hexagon builtin printed as a call to its runtime template function, with
// the call's arguments in order.
struct HexagonBuiltin {
  Op op;
  const char *function;
  // The template header that defines the function, which the kernel includes.
  const char *header;
  bool uses_hmx;
  // Takes the tile program's DMA queue (tl_dma_async) as the first argument.
  bool on_dma_queue = false;
  // Returns a kernel status, which the statement returns on failure.
  bool returns_status = false;
  // Prints only the first `printed_args` arguments (-1: all). The others are
  // dependency-only operands for compiler analyses.
  int printed_args = -1;
  // Prints the first `template_args` arguments as template arguments: a string
  // as its text, an integer or boolean as its value, a type annotation as its
  // type.
  int template_args = 0;
};

const std::vector<HexagonBuiltin> &HexagonBuiltins() {
  // Built on first use: the Ops are registered by static initializers in
  // other translation units.
  static const std::vector<HexagonBuiltin> builtins = {
      {tl::hexagon_dma_submit(), "tl_hexagon_dma_async_submit", "dma.h", false,
       true, true},
      {tl::hexagon_dma_commit(), "tl_hexagon_dma_async_commit", "dma.h", false,
       true, true},
      {tl::hexagon_dma_wait(), "tl_hexagon_dma_async_wait", "dma.h", false,
       true, true, 1},
      {tl::hexagon_cache_writeback(), "tl_hexagon_cache_writeback", "dma.h",
       false, false, true},
      {tl::hexagon_exp(), "tl_hvx_exp", "hvx_math.h", false},
      {tl::hexagon_exp2(), "tl_hvx_exp2", "hvx_math.h", false},
      {tl::hexagon_log(), "tl_hvx_log", "hvx_math.h", false},
      {tl::hexagon_log2(), "tl_hvx_log2", "hvx_math.h", false},
      {tl::hexagon_sqrt(), "tl_hvx_sqrt", "hvx_math.h", false},
      {tl::hexagon_rsqrt(), "tl_hvx_rsqrt", "hvx_math.h", false},
      {tl::hexagon_tanh(), "tl_hvx_tanh", "hvx_math.h", false},
      {tl::hexagon_sigmoid(), "tl_hvx_sigmoid", "hvx_math.h", false},
      {tl::hexagon_erf(), "tl_hvx_erf", "hvx_math.h", false},
      {tl::hexagon_load_groups(), "tl_hvx_load_groups", "hvx_lanes.h", false,
       false, false, -1, 2},
      {tl::hexagon_load_widened_nibbles(), "tl_hvx_load_widened_nibbles",
       "hvx_lanes.h", false},
      {tl::hexagon_high_bytes(), "tl_hvx_high_bytes", "hvx_lanes.h", false,
       false, false, -1, 1},
      {tl::hexagon_mul_round_high_bytes(), "tl_hvx_mul_round_high_bytes",
       "hvx_lanes.h", false, false, false, -1, 1},
      {tl::hexagon_panel_sum(), "tl_panel_sum", "hvx_reduce.h", false, false,
       false, -1, 1},
      {tl::hexagon_panel_sum_accumulate(), "tl_panel_sum_accumulate",
       "hvx_reduce.h", false},
      {tl::hexagon_fabs(), "tl_hvx_fabs", "hvx_math.h", false},
      {tl::hexagon_exp_fast(), "tl_hvx_exp_fast", "hvx_math.h", false},
      {tl::hexagon_exp2_fast(), "tl_hvx_exp2_fast", "hvx_math.h", false},
      {tl::hexagon_log_fast(), "tl_hvx_log_fast", "hvx_math.h", false},
      {tl::hexagon_log2_fast(), "tl_hvx_log2_fast", "hvx_math.h", false},
      {tl::hexagon_sqrt_fast(), "tl_hvx_sqrt_fast", "hvx_math.h", false},
      {tl::hexagon_rsqrt_fast(), "tl_hvx_rsqrt_fast", "hvx_math.h", false},
      {tl::hexagon_tanh_fast(), "tl_hvx_tanh_fast", "hvx_math.h", false},
      {tl::hexagon_sigmoid_fast(), "tl_hvx_sigmoid_fast", "hvx_math.h", false},
      {tl::hexagon_erf_fast(), "tl_hvx_erf_fast", "hvx_math.h", false},
      {tl::hexagon_div_fast(), "tl_hvx_div_fast", "hvx_math.h", false},
      {tl::hexagon_try_div_map(), "tl_hvx_try_div_map", "hvx_math.h", false},
      {tl::hexagon_reduce_rows(), "tl_hvx_reduce_rows", "hvx_reduce.h", false,
       false, false, -1, 3},
      {tl::hexagon_reduce_strided_word(), "tl_reduce_strided_word",
       "hvx_reduce.h", false, false, false, -1, 3},
      {tl::hexagon_reduce_strided_rows(), "tl_reduce_strided_rows",
       "hvx_reduce.h", false, false, false, -1, 3},
      {tl::hexagon_crouton_reduce(), "tl_crouton_reduce", "crouton.h", false,
       false, false, -1, 4},
      {tl::hexagon_crouton_sum_accumulate(), "tl_crouton_sum_accumulate",
       "crouton.h", false},
      {tl::hexagon_crouton_sum_pair(), "tl_crouton_sum_pair", "crouton.h",
       false},
      {tl::hexagon_crouton_sum_finish(), "tl_crouton_sum_finish", "crouton.h",
       false},
      {tl::hexagon_load_lanes(), "tl_hvx_load_lanes", "hvx_lanes.h", false,
       false, false, -1, 1},
      {tl::hexagon_broadcast_lane(), "tl_hvx_broadcast_lane", "hvx_lanes.h",
       false, false, false, -1, 2},
      {tl::hexagon_load_replicate(), "tl_hvx_load_replicate", "hvx_lanes.h",
       false, false, false, -1, 3},
      {tl::hexagon_load_repeat(), "tl_hvx_load_repeat", "hvx_lanes.h", false,
       false, false, -1, 3},
      {tl::hexagon_load_interleave(), "tl_hvx_load_interleave", "hvx_lanes.h",
       false, false, false, -1, 3},
      {tl::hexagon_crouton_window_max(), "tl_crouton_window_max", "crouton.h",
       false},
      {tl::hexagon_crouton_copy(), "tl_crouton_copy", "crouton.h", false, false,
       false, -1, 2},
      {tl::hexagon_crouton_bias_tiles(), "tl_crouton_bias_tiles", "crouton.h",
       false, false, false, -1, 3},
      {tl::hexagon_crouton_move_tiles(), "tl_crouton_move_tiles", "crouton.h",
       false, false, false, -1, 1},
      {tl::hexagon_crouton_tile_store(), "tl_crouton_tile_store", "crouton.h",
       false, false, false, -1, 4},
      {tl::hexagon_hmx_gemm(), "tl_hexagon_hmx_gemm", "hmx_gemm.h", true, false,
       false, -1, 4},
      {tl::hexagon_hmx_gemm_int(), "tl_hexagon_hmx_gemm_int", "hmx_gemm_int.h",
       true, false, false, -1, 2},
      {tl::hexagon_hmx_gemm_int_requant(), "tl_hexagon_hmx_gemm_int_requant",
       "hmx_gemm_int.h", true, false, false, -1, 2},
      {tl::hexagon_hmx_gemm_blockscaled(), "tl_hexagon_hmx_gemm_blockscaled",
       "hmx_gemm.h", true, false, false, -1, 6},
      {tl::hexagon_hvx_gemm(), "tl_hvx_gemm", "hvx_gemm.h", false, false, false,
       -1, 11},
      {tl::hexagon_hvx_gemm_weight(), "tl_hvx_gemm_weight", "hvx_gemm.h", false,
       false, false, -1, 7},
      {tl::hexagon_hvx_gemm_weight_row_pairs(), "tl_hvx_gemm_weight_row_pairs",
       "hvx_gemm.h", false, false, false, -1, 2},
      {tl::hexagon_hvx_gemm_int(), "tl_hvx_gemm_int", "hvx_gemm.h", false,
       false, false, -1, 8},
      {tl::hexagon_hvx_gemm_int_scaled(), "tl_hvx_gemm_int_scaled",
       "hvx_gemm.h", false, false, false, -1, 10},
      {tl::hexagon_exclusive_pointer(), "tl_exclusive", "common.h", false},
  };
  return builtins;
}

const HexagonBuiltin *FindHexagonBuiltin(const CallNode *call) {
  for (const auto &builtin : HexagonBuiltins()) {
    if (call->op.same_as(builtin.op))
      return &builtin;
  }
  return nullptr;
}

bool IsHexagonHMXIntrinsic(const CallNode *call) {
  const HexagonBuiltin *builtin = FindHexagonBuiltin(call);
  return builtin != nullptr && builtin->uses_hmx;
}

// A parallel loop that MaterializeGrid made from a T.Kernel(num_workers=) grid.
bool IsWorkerLoop(const ForNode *loop) {
  return loop->kind == ForKind::kParallel &&
         loop->annotations.count(tl::attr::kHexagonNumWorkers);
}

// The local IEEE feature belongs to the function that evaluates floating
// operations, not its dispatcher. Copies of floating data need no arithmetic
// feature; giving it to a pure DMA/HMX worker prevents otherwise compatible
// runtime helpers from inlining. Unknown calls remain conservative because a
// void result does not imply that their template bodies contain no arithmetic.
class FloatingArithmeticScope : public tirx::StmtExprVisitor {
public:
  bool Check(const Stmt &body) {
    VisitStmt(body);
    return found_;
  }

private:
  bool found_ = false;

  void VisitStmt_(const ForNode *op) final {
    if (IsWorkerLoop(op)) {
      // The bounds are evaluated by the caller. The worker body is checked
      // independently when its lambda is emitted.
      VisitExpr(op->min);
      VisitExpr(op->extent);
    } else {
      StmtExprVisitor::VisitStmt_(op);
    }
  }

  void VisitExpr(const PrimExpr &expr) final {
    if (found_)
      return;
    // Include scalar operations: clang can vectorize a scalar or unrolled
    // loop after TIR lowering. Ramp is arithmetic too (base + stride * lane).
    if (expr.dtype().is_float() && !expr.as<FloatImmNode>() &&
        !expr.as<VarNode>() && !expr.as<BufferLoadNode>() &&
        !expr.as<BroadcastNode>() && !expr.as<ShuffleNode>() &&
        !expr.as<CallNode>()) {
      found_ = true;
      return;
    }
    StmtExprVisitor::VisitExpr(expr);
  }

  void VisitExpr_(const CastNode *op) final {
    found_ |= op->value.dtype().is_float();
    ExprVisitor::VisitExpr_(op);
  }

#define TL_CHECK_FLOAT_OPERANDS(Node)                                          \
  void VisitExpr_(const Node *op) final {                                      \
    found_ |= op->a.dtype().is_float() || op->b.dtype().is_float();            \
    ExprVisitor::VisitExpr_(op);                                               \
  }
  TL_CHECK_FLOAT_OPERANDS(EQNode)
  TL_CHECK_FLOAT_OPERANDS(NENode)
  TL_CHECK_FLOAT_OPERANDS(LTNode)
  TL_CHECK_FLOAT_OPERANDS(LENode)
  TL_CHECK_FLOAT_OPERANDS(GTNode)
  TL_CHECK_FLOAT_OPERANDS(GENode)
  TL_CHECK_FLOAT_OPERANDS(AndNode)
  TL_CHECK_FLOAT_OPERANDS(OrNode)
#undef TL_CHECK_FLOAT_OPERANDS

  void VisitExpr_(const NotNode *op) final {
    found_ |= op->a.dtype().is_float();
    ExprVisitor::VisitExpr_(op);
  }

  void VisitExpr_(const CallNode *op) final {
    static const Op &type_annotation = Op::Get("tirx.type_annotation");
    if (op->op.same_as(type_annotation))
      return;
    if (op->op.same_as(builtin::address_of())) {
      if (const auto *load = op->args[0].as<BufferLoadNode>()) {
        for (const auto &index : load->indices)
          VisitExpr(index);
        return;
      }
    }
    // Preserve the audited instruction policy of data movement/conversion,
    // resource, and HMX helpers. Recurse into their arguments: an index or a
    // value computed by generic floating arithmetic still needs IEEE.
    static const std::vector<Op> without_arithmetic = {
        builtin::reinterpret(),
        builtin::handle_add_byte_offset(),
        tl::hexagon_exclusive_pointer(),
        tl::hexagon_dma_queue(),
        tl::hexagon_dma_submit(),
        tl::hexagon_dma_commit(),
        tl::hexagon_dma_wait(),
        tl::hexagon_cache_writeback(),
        tl::hexagon_crouton_window_max(),
        tl::hexagon_crouton_copy(),
        tl::hexagon_crouton_move_tiles(),
        tl::hexagon_crouton_tile_store(),
        tl::hexagon_hmx_gemm(),
        tl::hexagon_hmx_gemm_int(),
        tl::hexagon_hmx_gemm_int_requant(),
        tl::hexagon_hmx_gemm_blockscaled(),
        tl::sync_grid()};
    for (const auto &safe : without_arithmetic) {
      if (op->op.same_as(safe)) {
        ExprVisitor::VisitExpr_(op);
        return;
      }
    }
    // In particular, keep reduce_rows/crouton_reduce: they return void but
    // inline floating operations. Do not infer arithmetic policy from the
    // return type of an unknown intrinsic or external call either.
    found_ = true;
  }
};

bool UsesFloatingArithmetic(const Stmt &body) {
  return FloatingArithmeticScope().Check(body);
}

bool IsSharedScope(const std::string &scope) {
  return scope == "shared" || scope == "shared.dyn" || scope == "shared.tmem";
}

// VTCM shared by the programs of a launch: whole HMX tiles each.
constexpr int64_t kGridAlignment = 2048;

size_t ConstantElements(const tirx::Buffer &buffer) {
  size_t elems = 1;
  for (const auto &dim : buffer->shape) {
    const auto *imm = dim.as<IntImmNode>();
    ICHECK(imm) << "Can only handle constant size allocation for now";
    elems *= static_cast<size_t>(imm->value);
  }
  ICHECK_GT(elems, 0) << "Can only handle constant size allocation";
  return elems;
}

int64_t ConstantBytes(const tirx::Buffer &buffer) {
  return tl::GetBufferStorageSizeBytes(
      static_cast<int64_t>(ConstantElements(buffer)), buffer->dtype);
}

// The bytes of the VTCM arena of the tile program in `body`: its one shared
// allocation (VerifyVTCMArena), or 0.
int64_t VtcmArenaBytes(const Stmt &body) {
  int64_t bytes = 0;
  tirx::PostOrderVisit(body, [&bytes](const ffi::ObjectRef &node) {
    const auto *alloc = node.as<AllocBufferNode>();
    if (alloc && IsSharedScope(GetPtrStorageScope(alloc->buffer->data)))
      bytes += ConstantBytes(alloc->buffer);
  });
  return bytes;
}

bool UsesHMX(const Stmt &body, bool *other_bias) {
  bool found = false;
  tirx::PostOrderVisit(body, [&](const ffi::ObjectRef &node) {
    if (const auto *attr = node.as<AttrStmtNode>())
      *other_bias |= attr->attr_key == tirx::attr::pragma_import_c;
    if (const auto *call = node.as<CallNode>()) {
      bool hmx = IsHexagonHMXIntrinsic(call);
      found |= hmx;
      *other_bias |= (hmx && !call->op.same_as(tl::hexagon_hmx_gemm_int())) ||
                     call->op.same_as(builtin::call_extern()) ||
                     call->op.same_as(builtin::call_pure_extern()) ||
                     !call->op.as<OpNode>();
    }
  });
  return found;
}

// Whether the tile programs of `body` meet at T.sync_grid barriers.
bool UsesGridSync(const Stmt &body) {
  bool found = false;
  tirx::PostOrderVisit(body, [&found](const ffi::ObjectRef &node) {
    if (const auto *call = node.as<CallNode>())
      found |= call->op.same_as(tl::sync_grid());
  });
  return found;
}

bool IsManagedDMA(const CallNode *call) {
  return call->op.same_as(tl::hexagon_dma_queue()) ||
         call->op.same_as(tl::hexagon_dma_submit()) ||
         call->op.same_as(tl::hexagon_dma_commit()) ||
         call->op.same_as(tl::hexagon_dma_wait());
}

bool IsIntegerScalar(const PrimExpr &value) {
  return value.dtype().is_scalar() &&
         (value.dtype().is_int() || value.dtype().is_uint());
}

bool IsBooleanTemplate(const PrimExpr &value) {
  if (const auto *n = value.as<IntImmNode>())
    return n->value == 0 || n->value == 1;
  const auto *text = value.as<StringImmNode>();
  return text && (text->value == "true" || text->value == "false");
}

bool IsLaneTemplate(const PrimExpr &value) {
  if (const auto *n = value.as<IntImmNode>())
    return n->value > 0 && n->value <= 128;
  const auto *text = value.as<StringImmNode>();
  if (!text || text->value.empty() || text->value.size() > 3 ||
      text->value.data()[0] == '0')
    return false;
  int n = 0;
  for (size_t i = 0; i < text->value.size(); ++i) {
    char c = text->value.data()[i];
    if (c < '0' || c > '9')
      return false;
    n = n * 10 + c - '0';
  }
  return n > 0 && n <= 128;
}

bool IsScalarBufferAddress(const PrimExpr &expr) {
  // LowerIntrin turns the planner's access_ptr into address_of of a flat,
  // scalar BufferLoad before this emitter sees it. No custom pointer call.
  const auto *call = expr.as<CallNode>();
  if (!call || !call->op.same_as(builtin::address_of()) ||
      call->args.size() != 1)
    return false;
  const auto *load = call->args[0].as<BufferLoadNode>();
  return load && load->dtype.is_scalar() && load->indices.size() == 1 &&
         load->indices[0].dtype().is_scalar();
}

// These backend helpers operate on their typed tensor operands, not the DMA
// engine or its private completion records. Do not infer this from an Op's
// effect annotation: even a pure external call could name the C++ context.
// Template strings are printed as C++ text, so check their exact grammar too.
bool IsKnownNonDMAOperation(const CallNode *call) {
  const auto &a = call->args;
  if (call->op.same_as(builtin::handle_add_byte_offset()))
    return a.size() == 2 && call->dtype.is_handle() &&
           a[0].dtype().is_handle() && !a[0].as<StringImmNode>() &&
           IsIntegerScalar(a[1]);
  // Integer bit operators print as plain C operators on their operands, like
  // the arithmetic around them (a parity `tile & 1`, a lane `i & 3`).
  if (call->op.same_as(builtin::shift_right()) ||
      call->op.same_as(builtin::shift_left()) ||
      call->op.same_as(builtin::bitwise_and()) ||
      call->op.same_as(builtin::bitwise_or()) ||
      call->op.same_as(builtin::bitwise_xor()))
    return a.size() == 2 && IsIntegerScalar(a[0]) && IsIntegerScalar(a[1]) &&
           call->dtype == a[0].dtype();
  if (call->op.same_as(builtin::bitwise_not()))
    return a.size() == 1 && IsIntegerScalar(a[0]) &&
           call->dtype == a[0].dtype();
  if (call->op.same_as(tl::hexagon_exclusive_pointer()))
    return a.size() == 1 && call->dtype.is_handle() &&
           a[0].dtype().is_handle() && !a[0].as<StringImmNode>();
  if (call->op.same_as(tl::hexagon_try_div_map()))
    return a.size() == 4 && call->dtype == DataType::Bool() &&
           std::all_of(a.begin(), a.begin() + 3, IsScalarBufferAddress) &&
           a[3].as<IntImmNode>();
  if (call->op.same_as(tl::hexagon_exp()))
    return a.size() == 1 && call->dtype.is_float() &&
           call->dtype == a[0].dtype();

  int booleans = 0, arity = 0;
  if (call->op.same_as(tl::hexagon_hmx_gemm())) {
    booleans = 4;
    arity = 16;
  } else if (call->op.same_as(tl::hexagon_hmx_gemm_int())) {
    booleans = 2;
    arity = 14;
  } else if (call->op.same_as(tl::hexagon_hmx_gemm_int_requant())) {
    booleans = 2;
    arity = 15;
  } else if (call->op.same_as(tl::hexagon_crouton_window_max())) {
    arity = 9;
  } else if (call->op.same_as(tl::hexagon_crouton_bias_tiles())) {
    if (a.size() != 16 || !call->dtype.is_void())
      return false;
    for (int i = 0; i < 3; ++i)
      if (!IsBooleanTemplate(a[i]))
        return false;
    for (int i = 3; i < 16; ++i) {
      bool ptr = i == 3 || i == 8 || i == 15;
      if (a[i].as<StringImmNode>() ||
          (ptr ? !a[i].dtype().is_handle() : !IsIntegerScalar(a[i])))
        return false;
    }
    return true;
  } else if (call->op.same_as(tl::hexagon_crouton_copy())) {
    booleans = 2;
    arity = 12;
  }
  if (arity) {
    if (a.size() != static_cast<size_t>(arity) || !call->dtype.is_void())
      return false;
    for (int i = 0; i < booleans; ++i)
      if (!IsBooleanTemplate(a[i]))
        return false;
    // The remaining arguments are typed runtime operands; a string here
    // would be emitted as raw expression text by the common C emitter.
    for (int i = booleans; i < arity; ++i) {
      const bool predicate =
          ((arity == 16 && i == 13) || (arity == 14 && i == 11)) &&
          a[i].dtype().is_bool() && a[i].dtype().is_scalar();
      if (a[i].as<StringImmNode>() ||
          (!a[i].dtype().is_handle() && !IsIntegerScalar(a[i]) && !predicate))
        return false;
    }
    return true;
  }
  if (call->op.same_as(tl::hexagon_crouton_reduce())) {
    if (a.size() != 10 || !call->dtype.is_void())
      return false;
    const auto *kind = a[0].as<StringImmNode>();
    const auto *type = a[1].as<CallNode>();
    if (!kind ||
        (kind->value != "TL_REDUCE_SUM" && kind->value != "TL_REDUCE_MAX" &&
         kind->value != "TL_REDUCE_MIN") ||
        !type || !type->op.same_as(Op::Get("tirx.type_annotation")) ||
        !type->args.empty() || !type->dtype.is_float() ||
        !type->dtype.is_scalar() ||
        (type->dtype.bits() != 16 && type->dtype.bits() != 32) ||
        !IsBooleanTemplate(a[2]) || !IsBooleanTemplate(a[3]))
      return false;
    for (size_t i = 4; i < a.size(); ++i) {
      const bool predicate =
          i == 9 && a[i].dtype().is_bool() && a[i].dtype().is_scalar();
      if (a[i].as<StringImmNode>() ||
          (!a[i].dtype().is_handle() && !IsIntegerScalar(a[i]) && !predicate))
        return false;
    }
    return true;
  }
  if (call->op.same_as(tl::hexagon_load_lanes()))
    return a.size() == 3 && IsLaneTemplate(a[0]) && a[1].dtype().is_handle() &&
           !a[1].as<StringImmNode>() && IsIntegerScalar(a[2]) &&
           !call->dtype.is_handle();
  if (call->op.same_as(tl::hexagon_broadcast_lane()))
    return a.size() == 4 && IsLaneTemplate(a[0]) && IsLaneTemplate(a[1]) &&
           !a[2].dtype().is_handle() && IsIntegerScalar(a[3]) &&
           !call->dtype.is_handle();
  return false;
}

// PlanDMAQueue's dependency-only wait arguments can retain the compiler's
// VTCM pointer expression. They are not printed or evaluated by the helper.
// Keep arbitrary expressions out even though the module checks all calls.
bool IsDMAWaitDependency(const PrimExpr &value) {
  if (value.as<VarNode>())
    return true;
  const auto *call = value.as<CallNode>();
  if (!call || !IsKnownNonDMAOperation(call))
    return false;
  if (call->op.same_as(tl::hexagon_exclusive_pointer()))
    return IsDMAWaitDependency(call->args[0]);
  return call->op.same_as(builtin::handle_add_byte_offset()) &&
         call->args[0].as<VarNode>();
}

// The generated queue has no TIR handle. Opaque calls or custom expression
// text could nevertheless name its C++ local or manipulate the DMA engine.
// Keep the whole function generic when such a call occurs, even outside the
// queue's tile-program scope.
bool HasOnlyManagedDMACalls(const Stmt &body) {
  bool safe = true;
  PostOrderVisit(body, [&safe](const ObjectRef &node) {
    if (const auto *attr = node.as<AttrStmtNode>())
      safe &= attr->attr_key != tirx::attr::pragma_import_c;
    if (const auto *call = node.as<CallNode>()) {
      safe &= IsManagedDMA(call) || call->op.same_as(builtin::address_of()) ||
              call->op.same_as(Op::Get("tirx.type_annotation")) ||
              IsKnownNonDMAOperation(call);
    }
  });
  return safe;
}

// PlanDMAQueue declares one queue before the tile program's execution. Arena
// merging can prepend storage declarations and typed pointer bindings.
bool IsDMAStorageDeclaration(const Stmt &stmt) {
  if (const auto *alloc = stmt.as<AllocBufferNode>()) {
    if (!IsSharedScope(GetPtrStorageScope(alloc->buffer->data)))
      return false;
    for (const PrimExpr &extent : alloc->buffer->shape) {
      const auto *n = extent.as<IntImmNode>();
      if (!n || n->value <= 0)
        return false;
    }
    return true;
  }
  if (const auto *bind = stmt.as<BindNode>())
    return bind->var.dtype().is_handle() && IsDMAWaitDependency(bind->value);
  return false;
}

// Only direct
// Evaluate calls can use its implicit C++ context: never a stored, returned,
// let-bound or nested expression. Inspect every branch, not sampled paths.
class LoadOnlyDMAScope : public StmtExprVisitor {
public:
  bool Check(const Stmt &body) {
    const auto *seq = body.as<SeqStmtNode>();
    if (!seq || seq->seq.empty())
      return false;
    size_t start = 0;
    while (start < seq->seq.size() && IsDMAStorageDeclaration(seq->seq[start]))
      ++start;
    if (start == seq->seq.size())
      return false;
    const auto *first = seq->seq[start].as<EvaluateNode>();
    queue_ = first ? first->value.as<CallNode>() : nullptr;
    if (!queue_ || !queue_->op.same_as(tl::hexagon_dma_queue()))
      return false;
    VisitStmt(body);
    return safe_ && queues_ == 1 && submits_ > 0;
  }

private:
  bool safe_ = true;
  int queues_ = 0, submits_ = 0;
  const CallNode *queue_ = nullptr;
  const CallNode *statement_ = nullptr;

  void VisitStmt_(const EvaluateNode *op) final {
    const auto *outer = statement_;
    statement_ = op->value.as<CallNode>();
    StmtExprVisitor::VisitStmt_(op);
    statement_ = outer;
  }

  void VisitStmt_(const AttrStmtNode *op) final {
    safe_ &= op->attr_key != tl::attr::kTileProgramScope;
    StmtExprVisitor::VisitStmt_(op);
  }

  void VisitExpr_(const CallNode *call) final {
    if (IsManagedDMA(call)) {
      // Check each occurrence, including a shared IR node used both as a
      // statement and as an expression elsewhere.
      safe_ &= call == statement_ && call->dtype == DataType::Int(32);
      if (call->op.same_as(tl::hexagon_dma_queue())) {
        ++queues_;
        safe_ &= call == queue_ && call->args.size() == 2;
        for (const PrimExpr &arg : call->args) {
          const auto *n = arg.as<IntImmNode>();
          safe_ &= n && n->value > 0 && n->value <= 256;
        }
      } else if (call->op.same_as(tl::hexagon_dma_submit())) {
        ++submits_;
        if (call->args.size() != 7) {
          safe_ = false;
        } else {
          const auto *direction = call->args[6].as<IntImmNode>();
          safe_ &= direction &&
                   (direction->value == 0 || direction->value == 3) &&
                   IsScalarBufferAddress(call->args[0]) &&
                   IsScalarBufferAddress(call->args[1]);
          for (size_t i = 2; i < 6; ++i)
            safe_ &= call->args[i].dtype().is_scalar() &&
                     (call->args[i].dtype().is_int() ||
                      call->args[i].dtype().is_uint());
        }
      } else if (call->op.same_as(tl::hexagon_dma_commit())) {
        safe_ &= call->args.empty();
      } else {
        const auto *pending =
            call->args.empty() ? nullptr : call->args[0].as<IntImmNode>();
        safe_ &= pending && pending->value >= 0;
        for (size_t i = 1; i < call->args.size(); ++i)
          safe_ &= IsDMAWaitDependency(call->args[i]);
      }
    }
    StmtExprVisitor::VisitExpr_(call);
  }
};

// A loop nest that only computes on memory: no DMA, HMX, cache, sync or
// external call, no VTCM arena or tile program of its own, nothing that
// returns a status. Hexagon's vector helpers (hvx_math.h, hvx_lanes.h,
// hvx_reduce.h, crouton.h, hvx_gemm.h) inline into it.
bool IsComputeNest(const ForNode *loop) {
  bool compute = true;
  PostOrderVisit(GetRef<Stmt>(loop), [&](const ObjectRef &node) {
    if (const auto *inner = node.as<ForNode>()) {
      compute &= !IsWorkerLoop(inner);
    } else if (const auto *attr = node.as<AttrStmtNode>()) {
      compute &= attr->attr_key != tl::attr::kTileProgramScope &&
                 attr->attr_key != tirx::attr::pragma_import_c;
    } else if (const auto *alloc = node.as<AllocBufferNode>()) {
      std::string scope = GetPtrStorageScope(alloc->buffer->data);
      compute &= !IsSharedScope(scope) && scope != tl::hexagon::kGridVTCMScope;
    } else if (node.as<AssertStmtNode>()) {
      compute = false;
    } else if (const auto *call = node.as<CallNode>()) {
      if (const HexagonBuiltin *builtin = FindHexagonBuiltin(call)) {
        compute &= !builtin->uses_hmx && !builtin->on_dma_queue &&
                   !builtin->returns_status &&
                   !call->op.same_as(tl::hexagon_exclusive_pointer());
      } else if (!call->op.as<OpNode>() || call->op.same_as(tl::sync_grid()) ||
                 call->op.same_as(tl::hexagon_dma_queue()) ||
                 SideEffect(GetRef<PrimExpr>(call)) >
                     CallEffectKind::kReadState) {
        compute = false;
      }
    }
  });
  return compute;
}

// A pointer computed from other pointers and integers alone, which a function
// can form again from them: no memory read but the address of an element.
class PointerArithmetic : public tirx::ExprVisitor {
public:
  bool Check(const PrimExpr &value) {
    VisitExpr(value);
    return pure_;
  }

private:
  bool pure_ = true;
  void VisitExpr_(const BufferLoadNode *op) final { pure_ = false; }
  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::address_of())) {
      const auto *load = op->args[0].as<BufferLoadNode>();
      if (!load) {
        pure_ = false;
        return;
      }
      for (const PrimExpr &index : load->indices)
        VisitExpr(index);
      return;
    }
    pure_ &= op->op.same_as(builtin::handle_add_byte_offset()) ||
             op->op.same_as(builtin::reinterpret());
    ExprVisitor::VisitExpr_(op);
  }
};

} // namespace

CodeGenTileLangHexagon::CodeGenTileLangHexagon() {}

void CodeGenTileLangHexagon::CheckManagedCalls(const IRModule &module) {
  for (const auto &[gvar, base] : module->functions) {
    const auto *func = base.as<PrimFuncNode>();
    if (!func || !HasOnlyManagedDMACalls(func->body)) {
      has_only_managed_calls_ = false;
      break;
    }
  }
  outline_ = !tvm::transform::PassContext::Current()
                  ->GetConfig<Bool>("tl.hexagon_disable_outline", Bool(false))
                  .value();
  dma_load_only_module_ =
      has_only_managed_calls_ &&
      !tvm::transform::PassContext::Current()
           ->GetConfig<Bool>("tl.hexagon_disable_dma_load_only", Bool(false))
           .value();
}

void CodeGenTileLangHexagon::Init(bool output_ssa) {
  preamble_stream_ << "// tilelang Hexagon (cDSP) kernel\n";
  headers_.insert("common.h");
  CodeGenC::Init(output_ssa);
  restrict_keyword_ = "__restrict__";
}

void CodeGenTileLangHexagon::EmitPreamble_(std::ostream &os) const {
  // What the session that runs the kernel acquires for it (the skel's open,
  // runtime/fastrpc.py): HMX, or the VTCM alone.
  if (has_only_managed_calls_) {
    // The Session can trust the per-module resource declarations only when
    // none of the combined sources introduce opaque C or external calls.
    os << "// compute resources: "
       << (uses_hmx_ || uses_vtcm_ || uses_cooperative_ ? "managed" : "none")
       << "\n";
  }
  if (uses_hmx_)
    os << "#define TL_HEXAGON_USES_HMX 1\n";
  if (uses_vtcm_)
    os << "#define TL_HEXAGON_USES_VTCM 1\n";
  if (uses_cooperative_)
    os << "#define TL_HEXAGON_USES_COOPERATIVE 1\n";
  for (const std::string &header : headers_)
    os << "#include <tl_templates/hexagon/" << header << ">\n";
  os << "\n";
  // A Session can compile this kernel separately, and include just its
  // generated resource requirements in the process-wide dispatcher.
  if (HasImportedSource())
    os << "// TL_HEXAGON_IMPORTED_SOURCE\n";
}

void CodeGenTileLangHexagon::PrintFuncPrefix(std::ostream &os) { // NOLINT(*)
  // Generated kernels are compiled as C++ by hexagon-clang++; keep the entry
  // symbol C-linkage so the (C) FastRPC skel can call it without mangling.
  os << "#ifdef __cplusplus\n"
     << "extern \"C\"\n"
     << "#endif\n";
}

void CodeGenTileLangHexagon::PrintType(DataType t,
                                       std::ostream &os) { // NOLINT(*)
  int lanes = t.lanes();
  if (t.is_handle()) {
    ICHECK_EQ(lanes, 1) << "does not support vector types";
    os << "void*";
    return;
  }
  if (t.is_void()) {
    os << "void";
    return;
  }
  if (t == DataType::Bool()) {
    os << "bool";
    return;
  }
  bool fail = false;
  if (t.is_float()) {
    switch (t.bits()) {
    case 16:
      os << "half"; // backed by native __fp16 in tl_templates/hexagon/common.h
      break;
    case 32:
      os << "float";
      break;
    case 64:
      os << "double";
      break;
    default:
      fail = true;
      break;
    }
    if (!fail && lanes == 1)
      return;
    if (!fail && (lanes >= 2 && lanes <= 128)) {
      os << lanes;
      return;
    }
  } else if ((t.is_uint() || t.is_int()) && t.bits() == 4) {
    // Two 4-bit elements share a byte, the first in its low nibble: pointers
    // and whole registers are of bytes (scalars are not addressable).
    ICHECK(lanes == 1 || lanes % 2 == 0)
        << "Cannot convert type " << t << " to Hexagon C type";
    PrintType(t.with_bits(8).with_lanes(std::max(lanes / 2, 1)), os);
    return;
  } else if (t.is_uint() || t.is_int()) {
    if (t.is_uint()) {
      os << 'u';
    }
    switch (t.bits()) {
    case 8:
      os << "int8_t";
      break;
    case 16:
      os << "int16_t";
      break;
    case 32:
      os << "int32_t";
      break;
    case 64:
      os << "int64_t";
      break;
    case 1:
      os << "int32_t";
      break;
    default:
      fail = true;
      break;
    }
    if (!fail && lanes == 1)
      return;
    if (!fail && (lanes >= 2 && lanes <= 128)) {
      os << lanes;
      return;
    }
  }
  LOG(FATAL) << "Cannot convert type " << t << " to Hexagon C type";
}

void CodeGenTileLangHexagon::ReserveHexagonNames(const PrimFunc &f) {
  ReserveKeywordsAsUnique();
  auto reserve = [this](const char *names) {
    std::istringstream words(names);
    for (std::string name; words >> name;)
      name_supply_->ReserveName(name);
  };
  // The kernel is C++: a variable named `new` or `this` does not compile.
  reserve("alignas alignof and and_eq asm auto bitand bitor bool catch char8_t "
          "char16_t char32_t class compl concept const consteval constexpr "
          "constinit const_cast co_await co_return co_yield decltype delete "
          "dynamic_cast explicit export false friend inline mutable namespace "
          "new noexcept not not_eq nullptr operator or or_eq private "
          "protected public reinterpret_cast requires signed sizeof static "
          "static_assert static_cast template this thread_local throw true "
          "try typeid typename using virtual volatile wchar_t xor xor_eq");
  // The types the codegen prints (PrintType) and the templates use: a
  // variable named `half` shadows the type, and the next `half x = ...` in its
  // scope does not parse. tl_templates/hexagon/common.h defines `half`, and
  // `<T>N` for each of these scalar types and lane counts (TL_DEFINE_VEC).
  static const char *const kVectorScalars[] = {
      "float",   "half",    "double",   "int8_t",   "int16_t", "int32_t",
      "int64_t", "uint8_t", "uint16_t", "uint32_t", "uint64_t"};
  for (const char *scalar : kVectorScalars) {
    name_supply_->ReserveName(scalar);
    for (int lanes = 2; lanes <= 128; lanes *= 2)
      name_supply_->ReserveName(std::string(scalar) + std::to_string(lanes));
  }
  reserve("size_t ptrdiff_t intptr_t uintptr_t std vec_type tl_mask_lane "
          "HVX_Vector HVX_VectorPair HVX_VectorPred HVX_UVector "
          "HVX_UVectorPair tl_hvx_u32 tl_hvx_uvector tl_hvx_vec tl_hvx_reg "
          "tl_hvx_lanes tl_hvx_lanes_of tl_if_h128 tl_worker_fn");
  // The template functions and macros the codegen prints: the builtins', and
  // those it prints itself.
  for (const HexagonBuiltin &builtin : HexagonBuiltins())
    name_supply_->ReserveName(builtin.function);
  reserve("tl_cooperative_checkpoint tl_cooperative_dma_scope "
          "tl_cooperative_parallel_for tl_escape tl_exclusive tl_grid_sync "
          "tl_hexagon_dma_async_context tl_hexagon_dma_compact_commit "
          "tl_hexagon_dma_compact_load_context tl_hexagon_dma_compact_submit "
          "tl_hexagon_dma_compact_wait tl_hmx_worker_scope tl_hvx_div "
          "tl_hvx_round_half "
          "tl_hvx_vec_loadu tl_hvx_vec_storeu tl_load_nibble tl_parallel_for "
          "tl_vec_max tl_vec_min tl_vec_opaque tl_vec_ramp tl_vec_select "
          "tl_vtcm_arena tl_vtcm_shared_high_water tl_vtcm_worker_arenas "
          "tl_worker_scope TL_OK TL_ERR_VTCM TL_ERR_HMX TL_ERR_DMA "
          "TL_ERR_GRID TL_ERR_RESOURCE TL_REDUCE_SUM TL_REDUCE_MAX "
          "TL_REDUCE_MIN");
  // And the external functions the kernel calls by name.
  tirx::PostOrderVisit(f->body, [this](const ffi::ObjectRef &node) {
    const auto *call = node.as<CallNode>();
    if (call && !call->args.empty() &&
        (call->op.same_as(builtin::call_extern()) ||
         call->op.same_as(builtin::call_pure_extern()))) {
      if (const auto *name = call->args[0].as<StringImmNode>())
        name_supply_->ReserveName(name->value);
    }
  });
}

void CodeGenTileLangHexagon::AddFunction(const PrimFunc &f) {
  // Clear previous generated state and reserve the names the generated code
  // relies on.
  this->InitFuncState(f);
  vector_row_exclusions_.clear();
  ReserveHexagonNames(f);
  arena_bound_ = false;
  // Lay out the global.vtcm buffers from the VTCM base, in order.
  grid_offsets_.clear();
  grid_bytes_ = 0;
  tirx::PostOrderVisit(f->body, [this](const ffi::ObjectRef &node) {
    const auto *alloc = node.as<AllocBufferNode>();
    if (!alloc ||
        GetPtrStorageScope(alloc->buffer->data) != tl::hexagon::kGridVTCMScope)
      return;
    grid_offsets_[alloc->buffer->data.get()] = grid_bytes_;
    int64_t bytes = ConstantBytes(alloc->buffer);
    grid_bytes_ +=
        (bytes + kGridAlignment - 1) / kGridAlignment * kGridAlignment;
  });

  auto global_symbol = f->GetAttr<String>(tvm::attr::kGlobalSymbol);
  ICHECK(global_symbol)
      << "CodeGenTileLangHexagon: Expect PrimFunc to have the global_symbol "
         "attribute";
  function_names_.push_back(global_symbol.value());
  function_symbol_ = global_symbol.value();
  exclusive_vars_.clear();
  pointer_values_.clear();
  in_outlined_ = false;

  bool no_alias = f->HasNonzeroAttr(tirx::attr::kNoAlias);
  // A worker's lambda takes the arguments' pointers as objects of their own
  // only when they do not alias (BindOuterVars).
  exclusive_params_.clear();

  dma_in_scope_ = false;
  in_cooperative_ = false;
  dma_load_only_ = false;
  in_dma_program_ = false;
  auto target = f->GetAttr<Target>(tvm::attr::kTarget);
  String mcpu = target.has_value()
                    ? target.value()->GetAttr<String>("mcpu").value_or("")
                    : "";
  dma_load_only_function_ =
      dma_load_only_module_ &&
      (mcpu == "hexagonv73" || mcpu == "hexagonv75" || mcpu == "hexagonv79") &&
      HasOnlyManagedDMACalls(f->body);
  // Names the runtime calls bind; reserve them before the parameters so no
  // parameter can take them.
  for (const char *name :
       {"tl_dma_async", "tl_cooperative_dma", "tl_status", "tl_arena"})
    name_supply_->ReserveName(name);

  for (size_t i = 0; i < f->params.size(); ++i) {
    tirx::Var v = f->params[i];
    AllocVarID(v.get());
    if (no_alias && v.dtype().is_handle())
      exclusive_params_.insert(v);
    if (v.dtype().is_handle()) {
      if (auto *ptr = v->type_annotation.as<PointerTypeNode>()) {
        if (auto *prim = ptr->element_type.as<PrimTypeNode>()) {
          RegisterHandleType(v.get(), prim->dtype);
        }
      }
    }
  }

  if (auto may_alias =
          f->GetAttr<Array<tirx::Var>>(tl::attr::kNonRestrictParams)) {
    for (const tirx::Var &v : may_alias.value())
      exclusive_params_.erase(v);
  }

  // The kernel entry returns an int32 status (TL_OK = 0); the skel maps a
  // nonzero status to AEE_EFAILED. LowerDeviceKernelLaunch leaves the device
  // function void, so the codegen declares the status type and emits the
  // returns itself.
  this->PrintFuncPrefix(stream);
  if (UsesFloatingArithmetic(f->body))
    stream << "TL_HEXAGON_IEEE_ARITHMETIC\n";
  stream << "int32_t";
  this->PrintExtraAttrs(f, stream);
  stream << " " << static_cast<std::string>(global_symbol.value()) << "(";
  for (size_t i = 0; i < f->params.size(); ++i) {
    tirx::Var v = f->params[i];
    if (i != 0)
      stream << ", ";
    if (v.dtype().is_handle()) {
      auto it = alloc_storage_scope_.find(v.get());
      if (it != alloc_storage_scope_.end())
        PrintStorageScope(it->second, stream);
      CodeGenC::PrintType(GetType(v), stream);
      if (exclusive_params_.count(v))
        PrintRestrict(v, stream);
    } else {
      CodeGenC::PrintType(GetType(v), stream);
    }
    stream << ' ' << GetVarID(v.get());
  }
  stream << ") {\n";
  this->PreFunctionBody(f);
  int func_scope = this->BeginScope();
  this->PrintStmt(f->body);
  this->PrintIndent();
  this->stream << "return TL_OK;\n";
  this->EndScope(func_scope);
  this->PrintIndent();
  this->stream << "}\n\n";
}

void CodeGenTileLangHexagon::PrintWorkerLoop(const ForNode *op) {
  ICHECK(!in_worker_) << "Hexagon worker loops cannot nest";
  ICHECK(is_zero(op->min)) << "Hexagon worker loop `" << op->loop_var
                           << "` must start at 0";
  int64_t num_workers =
      op->annotations.Get(tl::attr::kHexagonNumWorkers)->cast<Integer>()->value;
  int64_t arena_bytes = VtcmArenaBytes(op->body);

  // tl_parallel_for runs the body once per tile program, on the worker pool.
  // Each worker gets a private VTCM arena; a worker that issues HMX enables
  // it for its thread (tl_hmx_worker_scope). Each program declares its own
  // DMA queue. Programs that meet at T.sync_grid run coresident, one per
  // worker.
  std::string extent = PrintExpr(op->extent);
  worker_changes_int_bias_ = false;
  bool hmx = UsesHMX(op->body, &worker_changes_int_bias_);
  bool grid_sync = UsesGridSync(op->body);
  bool cooperative = false;
  if (auto value = op->annotations.Get(tl::attr::kHexagonCooperative))
    cooperative = value->cast<Integer>()->value != 0;
  if (cooperative) {
    ICHECK(grid_sync) << "Cooperative launch lost its checkpoints";
    headers_.insert("cooperative.h");
    uses_cooperative_ = true;
    uses_vtcm_ = true;
  }
  headers_.insert(hmx ? "hmx.h" : "worker.h");
  // The status is a declaration, not an if condition: hexagon-clang 19
  // asserts on a #pragma (InterleaveMaps' unroll counts) inside a lambda that
  // the tentative parse of a condition caches.
  PrintIndent();
  stream << "{\n";
  int block = BeginScope();
  PrintIndent();
  stream << "int32_t tl_status = ";
  if (cooperative) {
    stream << "tl_cooperative_parallel_for<" << (hmx ? "true" : "false") << ">";
  } else {
    stream << "tl_parallel_for";
  }
  if (!cooperative && (hmx || grid_sync)) {
    stream << '<' << (hmx ? "tl_hmx_worker_scope" : "tl_worker_scope");
    stream << (grid_sync ? ", true>" : ">");
  }
  stream << "(" << extent << ", " << num_workers << ", ";
  if (arena_bytes > 0) {
    stream << "tl_vtcm_worker_arenas(" << arena_bytes << "u";
    if (grid_bytes_ > 0)
      stream << ", " << grid_bytes_ << "u";
    stream << "), ";
  }
  stream << "[&](";
  PrintType(op->loop_var.dtype(), stream);
  stream << ' ' << AllocVarID(op->loop_var.get());
  if (arena_bytes > 0)
    stream << ", uint8_t *tl_arena";
  stream << ")";
  if (UsesFloatingArithmetic(op->body))
    stream << " TL_HEXAGON_IEEE_ARITHMETIC";
  stream << " -> int32_t {\n";
  int scope = BeginScope();
  in_worker_ = true;
  in_cooperative_ = cooperative;
  worker_program_ = op->loop_var;
  auto outer = BindOuterVars(op);
  PrintStmt(op->body);
  PrintIndent();
  stream << "return TL_OK;\n";
  for (const auto &[var, id] : outer) {
    var_idmap_[var] = id;
    exclusive_vars_.erase(var);
  }
  in_worker_ = false;
  worker_changes_int_bias_ = false;
  in_cooperative_ = false;
  worker_program_ = std::nullopt;
  EndScope(scope);
  PrintIndent();
  stream << "});\n";
  PrintIndent();
  stream << "if (tl_status)\n";
  PrintIndent();
  stream << "  return tl_status;\n";
  EndScope(block);
  PrintIndent();
  stream << "}\n";
}

std::vector<std::pair<const tirx::VarNode *, std::string>>
CodeGenTileLangHexagon::BindOuterVars(const ForNode *op) {
  std::vector<std::pair<const tirx::VarNode *, std::string>> outer;
  for (const tirx::Var &var : tirx::UndefinedVars(op->body, {op->loop_var})) {
    auto it = var_idmap_.find(var.get());
    if (it == var_idmap_.end())
      continue;
    std::string id = name_supply_->FreshName(it->second + "_w");
    PrintIndent();
    PrintType(GetType(var), stream);
    if (exclusive_params_.count(var) || grid_offsets_.count(var.get())) {
      stream << ' ' << id << " = (";
      PrintType(GetType(var), stream);
      stream << ")tl_exclusive(" << it->second << ");\n";
      PrintIndent();
      stream << "tl_escape(" << id << ");\n";
      exclusive_vars_.insert(var.get());
    } else {
      stream << " const " << id << " = " << it->second << ";\n";
    }
    outer.emplace_back(var.get(), it->second);
    it->second = id;
  }
  return outer;
}

void CodeGenTileLangHexagon::VisitStmt_(const AllocBufferNode *op) {
  std::string vid = AllocVarID(op->buffer->data.get());
  size_t constant_size = ConstantElements(op->buffer);

  this->PrintIndent();
  auto grid = grid_offsets_.find(op->buffer->data.get());
  if (grid != grid_offsets_.end()) {
    // VTCM all the programs share, outside the worker loop: one binding,
    // which the programs' lambdas capture. It shares no memory with the
    // arenas or the other grid buffers.
    ICHECK(!in_worker_) << "global.vtcm buffer `" << op->buffer->name
                        << "` is allocated inside a tile program";
    headers_.insert("vtcm.h");
    uses_vtcm_ = true;
    PrintType(op->buffer->dtype, stream);
    stream << "* " << vid << " = (";
    PrintType(op->buffer->dtype, stream);
    stream << "*)tl_exclusive(tl_vtcm_arena() + " << grid->second << ");\n";
  } else if (IsSharedScope(GetPtrStorageScope(op->buffer->data))) {
    // VTCM-backed: the HMX matrix engine reads operands from VTCM (mxmem) and
    // HVX wants its scratch there, so a `shared` tile cannot live on the stack.
    // MergeSharedMemoryAllocations laid out the tile program's shared buffers
    // in this one arena, which starts at the kernel's VTCM base or, in a
    // worker, at the worker's slice (tl_arena).
    ICHECK(!arena_bound_) << "A Hexagon tile program has one VTCM arena";
    arena_bound_ = true;
    headers_.insert("vtcm.h");
    uses_vtcm_ = true;
    PrintType(op->buffer->dtype, stream);
    stream << "* " << vid << " = (";
    PrintType(op->buffer->dtype, stream);
    stream << "*)";
    if (in_worker_)
      stream << "tl_arena";
    else if (grid_bytes_ > 0)
      stream << "(tl_vtcm_arena() + " << grid_bytes_ << ")";
    else
      stream << "tl_vtcm_arena()";
    stream << ";\n";
    // Publish the kernel's VTCM usage for embedding/export capacity checks.
    // Worker arenas are sized by tl_parallel_for instead.
    if (!in_worker_) {
      this->PrintIndent();
      stream << "tl_vtcm_shared_high_water = "
             << grid_bytes_ + ConstantBytes(op->buffer) << "u;\n";
    }
  } else {
    // Stack-local scratch. Whole-register vector accesses to it are aligned
    // vmem, which drops the low address bits, so align it like a register.
    PrintType(op->buffer->dtype, stream);
    stream << ' ' << vid << '[' << constant_size
           << "] __attribute__((aligned(128)));\n";
    if (!op->annotations.count(tirx::attr::kVolatile))
      exclusive_vars_.insert(op->buffer->data.get());
  }
  RegisterHandleType(op->buffer->data.get(), op->buffer->dtype);
  if (op->annotations.count(tirx::attr::kVolatile))
    vector_row_exclusions_.insert(op->buffer->data);
}

void CodeGenTileLangHexagon::VisitStmt_(const BindNode *op) {
  CodeGenC::VisitStmt_(op);
  const auto *call = op->value.as<CallNode>();
  if (op->var.dtype().is_handle()) {
    if (call && call->op.same_as(tl::hexagon_exclusive_pointer()))
      exclusive_vars_.insert(op->var.get());
    else
      pointer_values_[op->var.get()] = op->value;
  }
  if (in_cooperative_ && call &&
      call->op.same_as(tl::hexagon_exclusive_pointer())) {
    // A checkpoint accesses the whole arena through its base. Publish each
    // otherwise-exclusive slice so LLVM retains accesses across that call.
    PrintIndent();
    stream << "tl_escape(" << GetVarID(op->var.get()) << ");\n";
  }
}

void CodeGenTileLangHexagon::VisitExpr_(const FloatImmNode *op,
                                        std::ostream &os) { // NOLINT(*)
  if (op->dtype == DataType::Float(32) && std::isfinite(op->value)) {
    // Deserialized FloatImm nodes can bypass the constructor's range check.
    TVM_FFI_CHECK_LE(std::abs(op->value), std::numeric_limits<float>::max(),
                     ValueError)
        << "Literal value " << op->value << " exceeds the float32 range";
    std::string literal =
        FlexibleHexFormat(static_cast<float>(op->value)) + "f";
    MarkConst(literal);
    os << literal;
  } else {
    CodeGenTileLangCBase::VisitExpr_(op, os);
  }
}

void CodeGenTileLangHexagon::VisitExpr_(const BroadcastNode *op,
                                        std::ostream &os) { // NOLINT(*)
  // Emit ((float4)(v)) — the vec_type broadcast ctor in common.h fills all
  // lanes from one value.  (Repeating the value would form a comma expression,
  // which hexagon-clang rejects under -Werror=unused-value.)
  //
  // A widened float scalar broadcasts first and widens as a vector:
  // hexagon-clang 19 crashes ("Hexagon generate widening vector float
  // instructions") on a float splat of a converted fp16 scalar times a widened
  // fp16 vector of whole registers, as in `acc += float(x[i]) * float(w[i,
  // j])`.
  if (const auto *cast = op->value.as<CastNode>()) {
    DataType from = cast->value.dtype();
    if (from.is_float() && op->dtype.is_float() && from.is_scalar() &&
        from.bits() < op->dtype.bits() &&
        from.bits() * op->dtype.lanes() % 1024 == 0) {
      os << "((";
      PrintType(op->dtype, os);
      os << ")((";
      PrintType(from.with_lanes(op->dtype.lanes()), os);
      os << ")(" << PrintExpr(cast->value) << ")))";
      return;
    }
  }
  std::string v = PrintExpr(op->value);
  os << "((";
  PrintType(op->dtype, os);
  os << ")(" << v << "))";
}

// The scalar half exp helper returns float because the SDK's __fp16 is a
// storage type. Restore the operand and result types at the call boundary.
// A direct widening can keep the rounded value in an fp32 register.
bool CodeGenTileLangHexagon::PrintScalarHalfExp(const CallNode *op, bool widen,
                                                std::ostream &os) {
  if (!op || !op->op.same_as(tl::hexagon_exp()) ||
      op->dtype != DataType::Float(16))
    return false;
  const HexagonBuiltin &builtin = *FindHexagonBuiltin(op);
  headers_.insert(builtin.header);
  ICHECK_EQ(op->args.size(), 1U);
  os << (widen ? "tl_hvx_round_half(" : "static_cast<half>(")
     << builtin.function << "(static_cast<half>(" << PrintExpr(op->args[0])
     << ")))";
  return true;
}

void CodeGenTileLangHexagon::VisitExpr_(const CastNode *op,
                                        std::ostream &os) { // NOLINT(*)
  DataType dtype = op->dtype;
  if (dtype == DataType::Float(32) &&
      PrintScalarHalfExp(op->value.as<CallNode>(), true, os))
    return;
  DataType from = op->value.dtype();
  if (from.bits() == 4 && from.lanes() > 1 && dtype.bits() >= 8) {
    headers_.insert("hvx_lanes.h");
    os << "((";
    PrintType(dtype, os);
    os << ")tl_hvx_unpack4<" << from.lanes() << ">(" << PrintExpr(op->value)
       << "))";
    return;
  }
  // Comparisons have boolean dtype in TIR. Packed 4-bit vectors use byte
  // storage lanes and are handled by the existing packed data paths.
  if (dtype.is_scalar() || !op->value.dtype().is_bool() ||
      !(dtype.is_float() || dtype.is_int() || dtype.is_uint()) ||
      dtype.bits() == 4) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }

  std::string predicate = PrintExpr(op->value);
  DataType int_type = DataType::Int(32);

  // A true comparison lane is an all-bits-set mask. Use it to select typed
  // values so it never enters the numeric vector conversion as -1.
  DataType element_type = dtype.element_of();
  os << "tl_vec_select(" << predicate << ", "
     << CastFromTo(CastFromTo("1", int_type, element_type), element_type, dtype)
     << ", "
     << CastFromTo(CastFromTo("0", int_type, element_type), element_type, dtype)
     << ")";
}

void CodeGenTileLangHexagon::VisitExpr_(const CallNode *op,
                                        std::ostream &os) { // NOLINT(*)
  if (PrintScalarHalfExp(op, false, os))
    return;
  if (op->op.same_as(builtin::address_of())) {
    const auto *load = op->args[0].as<BufferLoadNode>();
    if (load && load->buffer->dtype.bits() == 4) {
      ICHECK_EQ(load->indices.size(), 1U);
      os << SubByteAddress(load->buffer.get(), load->indices[0]);
      return;
    }
  }
  if (const HexagonBuiltin *builtin = FindHexagonBuiltin(op)) {
    ICHECK(!builtin->on_dma_queue || dma_in_scope_)
        << builtin->function << " needs the tile program's DMA queue";
    headers_.insert(builtin->header);
    uses_hmx_ |= builtin->uses_hmx;
    if (dma_load_only_ && op->op.same_as(tl::hexagon_dma_submit())) {
      os << "tl_hexagon_dma_compact_submit";
    } else if (dma_load_only_ && op->op.same_as(tl::hexagon_dma_commit())) {
      os << "tl_hexagon_dma_compact_commit";
    } else if (dma_load_only_ && op->op.same_as(tl::hexagon_dma_wait())) {
      os << "tl_hexagon_dma_compact_wait";
    } else {
      os << builtin->function;
    }
    size_t first = static_cast<size_t>(builtin->template_args);
    for (size_t i = 0; i < first; ++i) {
      os << (i == 0 ? "<" : ", ");
      if (const auto *text = op->args[i].as<StringImmNode>()) {
        os << text->value;
      } else if (const auto *value = op->args[i].as<IntImmNode>()) {
        if (value->dtype.is_bool())
          os << (value->value ? "true" : "false");
        else
          os << value->value;
      } else {
        static const Op &type_annotation = Op::Get("tirx.type_annotation");
        const auto *type = op->args[i].as<CallNode>();
        ICHECK(type && type->op.same_as(type_annotation))
            << builtin->function << " takes a string, an integer or a type "
            << "annotation as template argument " << i << ", got "
            << op->args[i];
        PrintType(type->dtype, os);
      }
    }
    if (op->op.same_as(tl::hexagon_hmx_gemm_int_requant())) {
      // Static channels and row starts for the single-tile gather, supplied
      // only by the paired byte GEMM lowering.
      if (auto window = op->annotations.Get("hexagon.hmx_window")) {
        auto parts = Downcast<Array<Any>>(window.value());
        ICHECK_GE(parts.size(), 2U);
        for (const auto &part : parts) {
          const auto *v = part.as<IntImmNode>();
          ICHECK(v && v->value >= 0);
          os << ", " << v->value;
        }
      }
    }
    if (first)
      os << ">";
    os << "(";
    const char *separator = "";
    if (builtin->on_dma_queue) {
      os << "tl_dma_async";
      separator = ", ";
    }
    size_t printed = builtin->printed_args < 0
                         ? op->args.size()
                         : static_cast<size_t>(builtin->printed_args);
    for (size_t i = first; i < printed; ++i) {
      os << separator << PrintExpr(op->args[i]);
      separator = ", ";
    }
    if (worker_changes_int_bias_ && op->op.same_as(tl::hexagon_hmx_gemm_int()))
      os << ", true";
    os << ")";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

void CodeGenTileLangHexagon::VisitStmt_(const EvaluateNode *op) { // NOLINT(*)
  const auto *call = op->value.as<CallNode>();
  if (call && call->op.same_as(tl::sync_grid())) {
    // MaterializeGrid checked that the launch runs its programs coresident;
    // a launch of one program has nothing to wait for.
    if (worker_program_) {
      PrintIndent();
      stream << "if (int32_t tl_status = "
             << (in_cooperative_ ? "tl_cooperative_checkpoint("
                                 : "tl_grid_sync(")
             << GetVarID(worker_program_.value().get());
      if (in_cooperative_ && dma_in_scope_)
        stream << ", tl_dma_async";
      stream << ")) return tl_status;\n";
    }
    return;
  }
  if (call && call->op.same_as(tl::hexagon_dma_queue())) {
    // The queue lives as long as the tile program; its destructor drains it on
    // early returns too.
    const auto *descriptors = call->args[0].as<IntImmNode>();
    const auto *groups = call->args[1].as<IntImmNode>();
    ICHECK(descriptors && groups) << "hexagon_dma_queue needs constant sizes";
    PrintIndent();
    stream << (dma_load_only_ ? "tl_hexagon_dma_compact_load_context<"
                              : "tl_hexagon_dma_async_context<")
           << descriptors->value << ", " << groups->value
           << "> tl_dma_async;\n";
    if (in_cooperative_) {
      PrintIndent();
      stream << "tl_cooperative_dma_scope<decltype(tl_dma_async)> "
                "tl_cooperative_dma(tl_dma_async, "
             << GetVarID(worker_program_.value().get()) << ");\n";
    }
    PrintIndent();
    stream << "if (tl_dma_async.status != TL_OK) return TL_ERR_DMA;\n";
    dma_in_scope_ = true;
    headers_.insert("dma.h");
    return;
  }
  const HexagonBuiltin *builtin = call ? FindHexagonBuiltin(call) : nullptr;
  if (builtin && builtin->returns_status) {
    std::string value = PrintExpr(op->value);
    PrintIndent();
    stream << "if (int32_t tl_status = " << value << ") return tl_status;\n";
    return;
  }
  CodeGenC::VisitStmt_(op);
}

void CodeGenTileLangHexagon::VisitStmt_(const AttrStmtNode *op) {
  if (op->attr_key == tl::attr::kTileProgramScope) {
    // A tile program declares its DMA queue and binds its VTCM arena in this
    // scope, which is the C block of its loop body, lambda or function.
    bool outer_dma = dma_in_scope_;
    bool outer_load_only = dma_load_only_;
    bool outer_program = in_dma_program_;
    bool outer_arena = arena_bound_;
    dma_load_only_ = dma_load_only_function_ && !outer_program &&
                     LoadOnlyDMAScope().Check(op->body);
    in_dma_program_ = true;
    arena_bound_ = false;
    CodeGenC::VisitStmt_(op);
    dma_in_scope_ = outer_dma;
    dma_load_only_ = outer_load_only;
    in_dma_program_ = outer_program;
    arena_bound_ = outer_arena;
    return;
  }
  CodeGenC::VisitStmt_(op);
}

// A vector min or max is one HVX instruction, so vectors print as the
// common.h functions.
void CodeGenTileLangHexagon::VisitExpr_(const MinNode *op,
                                        std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1) {
    os << "tl_vec_min(" << PrintExpr(op->a) << ", " << PrintExpr(op->b) << ")";
    return;
  }
  PrintTernaryCondExpr(op, "<", os);
}

void CodeGenTileLangHexagon::VisitExpr_(const MaxNode *op,
                                        std::ostream &os) { // NOLINT(*)
  if (op->dtype.lanes() > 1) {
    os << "tl_vec_max(" << PrintExpr(op->a) << ", " << PrintExpr(op->b) << ")";
    return;
  }
  PrintTernaryCondExpr(op, ">", os);
}

void CodeGenTileLangHexagon::VisitExpr_(const DivNode *op,
                                        std::ostream &os) { // NOLINT(*)
  if (op->dtype.is_float() && op->dtype.lanes() > 1) {
    headers_.insert("hvx_math.h");
    const auto *broadcast = op->b.as<BroadcastNode>();
    const auto &denominator =
        broadcast && op->dtype.bits() == 32 ? broadcast->value : op->b;
    os << "tl_hvx_div(" << PrintExpr(op->a) << ", " << PrintExpr(denominator)
       << ")";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

// A vector condition selects lane by lane (common.h): `?:` on vec_type values
// would pick whole vectors.
void CodeGenTileLangHexagon::VisitExpr_(const SelectNode *op,
                                        std::ostream &os) { // NOLINT(*)
  if (op->condition.dtype().lanes() > 1) {
    os << "tl_vec_select(" << PrintExpr(op->condition) << ", "
       << PrintExpr(op->true_value) << ", " << PrintExpr(op->false_value)
       << ")";
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

// Buffers start on a register boundary: VTCM arena buffers, DDR tensors and
// the stack arrays AllocBuffer aligns. So the element offset alone decides.
bool CodeGenTileLangHexagon::VectorAligned(DataType t, const PrimExpr &base) {
  int64_t bits = t.bits();
  int64_t alignment = std::min<int64_t>(bits * t.lanes(), 1024);
  arith::ModularSet offset = analyzer_.modular_set(base);
  return offset->coeff * bits % alignment == 0 &&
         offset->base * bits % alignment == 0;
}

std::string CodeGenTileLangHexagon::SubByteAddress(const BufferNode *buffer,
                                                   const PrimExpr &index) {
  std::ostringstream os;
  os << "((";
  PrintType(buffer->dtype, os);
  os << "*)" << GetVarID(buffer->data.get()) << " + ((" << PrintExpr(index)
     << ") >> 1))";
  return os.str();
}

void CodeGenTileLangHexagon::VisitExpr_(const BufferLoadNode *op,
                                        std::ostream &os) { // NOLINT(*)
  if (op->buffer->dtype.bits() == 4 && op->dtype.is_scalar()) {
    ICHECK_EQ(op->indices.size(), 1U);
    os << "tl_load_nibble((const ";
    PrintType(op->buffer->dtype, os);
    os << "*)" << GetVarID(op->buffer->data.get()) << ", "
       << PrintExpr(op->indices[0]) << ")";
    headers_.insert("hvx_lanes.h");
    return;
  }
  arith::PVar<PrimExpr> base;
  if (op->dtype.lanes() != op->buffer->dtype.lanes() &&
      !op->predicate.defined() && op->indices.size() == 1 &&
      arith::ramp(base, 1, op->dtype.lanes()).Match(op->indices[0])) {
    HandleVolatileLoads(GetVecLoad(op->dtype, op->buffer.get(), base.Eval()),
                        op, os);
    return;
  }
  CodeGenC::VisitExpr_(op, os);
}

std::string CodeGenTileLangHexagon::GetVecLoad(DataType t,
                                               const BufferNode *buffer,
                                               PrimExpr base) {
  if (VectorAligned(t, base)) {
    if (const VectorRow *row = FindVectorRow(buffer))
      return CodeGenTileLangCBase::GetVecLoad(
          t, row->buffer.get(), analyzer_.Simplify(base - row->offset));
    return CodeGenTileLangCBase::GetVecLoad(t, buffer, base);
  }
  std::ostringstream os;
  headers_.insert("hvx_lanes.h");
  os << "tl_hvx_vec_loadu<";
  PrintType(t, os);
  os << ">(";
  if (buffer->dtype.bits() == 4)
    os << SubByteAddress(buffer, base);
  else
    os << "(&(" << GetBufferRef(buffer->dtype, buffer, base) << "))";
  os << ")";
  return os.str();
}

void CodeGenTileLangHexagon::PrintVecStore(const BufferNode *buffer, DataType t,
                                           PrimExpr base,
                                           const std::string &value) {
  if (VectorAligned(t, base)) {
    if (const VectorRow *row = FindVectorRow(buffer)) {
      CodeGenTileLangCBase::PrintVecStore(
          row->buffer.get(), t, analyzer_.Simplify(base - row->offset), value);
    } else {
      CodeGenTileLangCBase::PrintVecStore(buffer, t, base, value);
    }
    return;
  }
  PrintIndent();
  headers_.insert("hvx_lanes.h");
  stream << "tl_hvx_vec_storeu(";
  if (buffer->dtype.bits() == 4)
    stream << SubByteAddress(buffer, base);
  else
    stream << "(&(" << GetBufferRef(buffer->dtype, buffer, base) << "))";
  stream << ", " << value << ");\n";
}

void CodeGenTileLangHexagon::VisitStmt_(const BufferStoreNode *op) {
  ICHECK(op->buffer->dtype.bits() != 4 || op->value.dtype().lanes() > 1)
      << "Hexagon writes 4-bit buffer `" << op->buffer->name
      << "` by whole registers: copy it with T.copy, element by element it is "
         "not addressable";
  CodeGenTileLangCBase::VisitStmt_(op);
}

// CodeGenC prints a ramp as a list of lanes, which is no vec_type constructor.
void CodeGenTileLangHexagon::VisitExpr_(const RampNode *op,
                                        std::ostream &os) { // NOLINT(*)
  os << "tl_vec_ramp<";
  PrintType(op->dtype.element_of(), os);
  os << ", " << op->dtype.lanes() << ">(" << PrintExpr(op->base) << ", "
     << PrintExpr(op->stride) << ")";
}

void CodeGenTileLangHexagon::VisitExpr_(const ShuffleNode *op,
                                        std::ostream &os) {
  // Clang's shuffle is a pure lane selection. Keep inputs as native vectors;
  // the generic C printer constructs one wrapper argument per output lane.
  // Only full registers and register pairs have been qualified here. Partial
  // native vectors can scalarize differently and keep the existing printer.
  auto full_vector = [](DataType dtype) {
    int64_t bits = static_cast<int64_t>(dtype.bits()) * dtype.lanes();
    return dtype.is_float() && (dtype.bits() == 16 || dtype.bits() == 32) &&
           (bits == 1024 || bits == 2048);
  };
  if ((op->vectors.size() != 1 && op->vectors.size() != 2) ||
      !full_vector(op->dtype) || !full_vector(op->vectors[0].dtype()) ||
      (op->vectors.size() == 2 &&
       (!full_vector(op->vectors[1].dtype()) ||
        op->vectors[0].dtype() != op->vectors[1].dtype()))) {
    CodeGenC::VisitExpr_(op, os);
    return;
  }
  for (const PrimExpr &index : op->indices) {
    const auto *value = index.as<IntImmNode>();
    if (!value || value->value < 0 ||
        value->value >= static_cast<int64_t>(op->vectors.size()) *
                            op->vectors[0].dtype().lanes()) {
      CodeGenC::VisitExpr_(op, os);
      return;
    }
  }
  // Keep each input at its original expression position and evaluate it once.
  // The builtin requires two operands even for a unary shuffle. All its
  // indices select the first input, so a zero second operand is sufficient.
  PrintType(op->dtype, os);
  os << "(__builtin_shufflevector((" << PrintExpr(op->vectors[0]) << ").v, (";
  if (op->vectors.size() == 2) {
    os << PrintExpr(op->vectors[1]);
  } else {
    PrintType(op->vectors[0].dtype(), os);
    os << "{}";
  }
  os << ").v";
  for (const PrimExpr &index : op->indices)
    os << ", " << index.as<IntImmNode>()->value;
  os << "))";
}

template <typename T>
inline void
CodeGenTileLangHexagon::PrintTernaryCondExpr(const T *op, const char *compare,
                                             std::ostream &os) { // NOLINT(*)
  std::ostringstream temp_a;
  VisitExpr(op->a, temp_a);
  std::string a_id = SSAGetID(temp_a.str(), op->a.dtype());
  std::ostringstream temp_b;
  VisitExpr(op->b, temp_b);
  std::string b_id = SSAGetID(temp_b.str(), op->b.dtype());
  os << "((" << a_id << ") " << compare << " (" << b_id << ") "
     << "? (" << a_id << ") : (" << b_id << "))";
}

// Keep the invariant row separate from the column induction variable.
// Repeatedly composing their disjoint index bits can leave scalar OR/addasl
// address chains in an otherwise pipelined HVX map.
void CodeGenTileLangHexagon::BindVectorRows(const tirx::For &loop) {
  const auto *extent = loop->extent.as<IntImmNode>();
  if (loop->kind != ForKind::kSerial || !is_zero(loop->min) || !extent ||
      extent->value <= 0 ||
      (loop->step.defined() && !is_one(loop->step.value())))
    return;

  bool straight_line = true;
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> defined;
  PostOrderVisit(loop->body, [&](const ObjectRef &node) {
    if (node.as<StmtNode>() && !node.as<SeqStmtNode>() &&
        !node.as<BindNode>() && !node.as<BufferStoreNode>())
      straight_line = false;
    if (const auto *bind = node.as<BindNode>())
      defined.insert(bind->var);
    if (const auto *let = node.as<LetNode>())
      defined.insert(let->var);
    // A conditional expression can skip a load even in a straight-line
    // statement. Do not form its address earlier than the original access.
    if (node.as<SelectNode>() || node.as<AndNode>() || node.as<OrNode>())
      straight_line = false;
    if (const auto *call = node.as<CallNode>();
        call &&
        (call->op.same_as(builtin::if_then_else()) ||
         SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kReadState))
      straight_line = false;
  });
  if (!straight_line)
    return;

  struct Candidate {
    tirx::Buffer buffer;
    PrimExpr offset;
    bool valid = true;
  };
  // Keep first-use order so pointer declarations are deterministic.
  std::vector<Candidate> candidates;
  auto access = [&](const tirx::Buffer &buffer, DataType type,
                    const Array<PrimExpr> &indices, bool predicated) {
    auto it = std::find_if(
        candidates.begin(), candidates.end(),
        [&](const Candidate &c) { return c.buffer.same_as(buffer); });
    if (it == candidates.end()) {
      candidates.push_back({buffer, PrimExpr(), true});
      it = candidates.end() - 1;
    }
    if (!it->valid)
      return;
    arith::PVar<PrimExpr> base;
    if (predicated || buffer->shape.size() != 1 || !buffer->strides.empty() ||
        !is_zero(buffer->elem_offset) || buffer->dtype.lanes() != 1 ||
        buffer->dtype.bits() < 8 || type.lanes() <= 1 ||
        type.element_of() != buffer->dtype || IsVolatile(buffer->data.get()) ||
        vector_row_exclusions_.count(buffer->data) ||
        defined.count(buffer->data) || indices.size() != 1 ||
        !arith::ramp(base, 1, type.lanes()).Match(indices[0]) ||
        !base.Eval().dtype().is_int() || !VectorAligned(type, base.Eval())) {
      it->valid = false;
      return;
    }
    Array<PrimExpr> linear =
        arith::DetectLinearEquation(base.Eval(), {loop->loop_var});
    const auto *step =
        linear.size() == 2 ? linear[0].as<IntImmNode>() : nullptr;
    // Only consecutive vector chunks of a row, not strided outer-axis maps.
    if (!step || step->value != type.lanes()) {
      it->valid = false;
      return;
    }
    PrimExpr offset = analyzer_.Simplify(linear[1]);
    bool invariant = !offset.as<IntImmNode>() &&
                     SideEffect(offset) <= CallEffectKind::kPure &&
                     !UsesVar(offset, [&](const VarNode *var) {
                       return GetRef<Var>(var).same_as(loop->loop_var) ||
                              defined.count(GetRef<Var>(var));
                     });
    PostOrderVisit(offset, [&](const ObjectRef &node) {
      if (node.as<BufferLoadNode>())
        invariant = false;
    });
    if (!invariant || (it->offset.defined() &&
                       !analyzer_.CanProveEqual(it->offset, offset))) {
      it->valid = false;
      return;
    }
    it->offset = offset;
  };
  PostOrderVisit(loop->body, [&](const ObjectRef &node) {
    if (const auto *load = node.as<BufferLoadNode>())
      access(load->buffer, load->dtype, load->indices,
             load->predicate.defined());
    if (const auto *store = node.as<BufferStoreNode>())
      access(store->buffer, store->value.dtype(), store->indices,
             store->predicate.defined());
  });

  for (const Candidate &candidate : candidates) {
    if (!candidate.valid)
      continue;
    Var data(candidate.buffer->data->name_hint + "_row", DataType::Handle());
    std::string name = AllocVarID(data.get());
    RegisterHandleType(data.get(), candidate.buffer->dtype);
    PrintRowPointer(candidate.buffer, name, candidate.offset);
    tirx::Buffer row = candidate.buffer;
    row.CopyOnWrite()->data = data;
    vector_rows_.emplace(candidate.buffer, VectorRow{row, candidate.offset});
  }
}

const CodeGenTileLangHexagon::VectorRow *
CodeGenTileLangHexagon::FindVectorRow(const BufferNode *buffer) const {
  tirx::Buffer key = GetRef<tirx::Buffer>(buffer);
  if (auto row = vector_rows_.find(key); row != vector_rows_.end())
    return &row->second;
  if (auto base = loop_bases_.find(key); base != loop_bases_.end())
    return &base->second;
  return nullptr;
}

// `T* name = ((T*)origin) + offset;`, where the origin is the base an
// enclosing loop bound for the buffer, if any, else the buffer itself.
void CodeGenTileLangHexagon::PrintRowPointer(const tirx::Buffer &buffer,
                                             const std::string &name,
                                             const PrimExpr &offset) {
  const VarNode *origin = buffer->data.get();
  PrimExpr relative = offset;
  if (auto base = loop_bases_.find(buffer); base != loop_bases_.end()) {
    origin = base->second.buffer->data.get();
    relative = analyzer_.Simplify(offset - base->second.offset);
  }
  std::string printed = PrintExpr(relative);
  PrintIndent();
  PrintType(buffer->dtype, stream);
  stream << "* " << name << " = ((";
  PrintType(buffer->dtype, stream);
  stream << "*)" << GetVarID(origin) << ") + " << printed << ";\n";
}

// A loop nest forms each address from the part that is invariant in the nest
// and the row and column indices of its loops. LLVM rewrites these sums of
// disjoint bits as ORs. For a window, a buffer that the nest reaches at
// several rows (row, row + 1, ...), it then no longer sees that row r + 1 of
// one unrolled iteration is row r of the next, so it neither shares those
// loads nor strength-reduces their addresses: the LFM conv epilogue's 2-row
// unrolled 3-tap map spent 36 packets per 2 rows on 15 loads and OR/addasl
// chains, one packet over the software pipeliner's II limit (27).
// BindVectorRows covers a straight-line loop; this binds, before a loop that
// contains other loops, the invariant part of each window's aligned vector
// accesses, once. The constant row offsets stay in the index. A buffer the
// nest reaches at a single row is left alone: LLVM already strength-reduces
// it, and a base there only perturbs scheduling.
void CodeGenTileLangHexagon::BindLoopBases(const tirx::For &loop) {
  const auto *extent = loop->extent.as<IntImmNode>();
  if (loop->kind != ForKind::kSerial || !is_zero(loop->min) || !extent ||
      extent->value <= 0 ||
      (loop->step.defined() && !is_one(loop->step.value())))
    return;

  // Every access of the nest runs whenever the loop runs: the base is never
  // formed for an address that the program would not form.
  bool eligible = true, nested = false;
  ffi::Array<Var> vars{loop->loop_var};
  std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual> defined;
  PostOrderVisit(loop->body, [&](const ObjectRef &node) {
    if (const auto *inner = node.as<ForNode>()) {
      const auto *count = inner->extent.as<IntImmNode>();
      if (!is_zero(inner->min) || !count || count->value <= 0 ||
          (inner->step.defined() && !is_one(inner->step.value())))
        eligible = false;
      nested = true;
      vars.push_back(inner->loop_var);
      defined.insert(inner->loop_var);
    } else if (const auto *attr = node.as<AttrStmtNode>()) {
      // Only the scope of the nest's local (register) buffers.
      if (attr->attr_key != tl::attr::kLexicalAllocScope)
        eligible = false;
    } else if (node.as<StmtNode>() && !node.as<SeqStmtNode>() &&
               !node.as<BindNode>() && !node.as<BufferStoreNode>() &&
               !node.as<AllocBufferNode>() && !node.as<DeclBufferNode>()) {
      eligible = false;
    }
    if (const auto *bind = node.as<BindNode>()) {
      vars.push_back(bind->var);
      defined.insert(bind->var);
    }
    if (const auto *let = node.as<LetNode>()) {
      vars.push_back(let->var);
      defined.insert(let->var);
    }
    if (const auto *alloc = node.as<AllocBufferNode>())
      defined.insert(alloc->buffer->data);
    if (node.as<SelectNode>() || node.as<AndNode>() || node.as<OrNode>())
      eligible = false;
    if (const auto *call = node.as<CallNode>();
        call &&
        (call->op.same_as(builtin::if_then_else()) ||
         SideEffect(GetRef<PrimExpr>(call)) > CallEffectKind::kReadState))
      eligible = false;
  });
  if (!eligible || !nested)
    return;

  struct Candidate {
    tirx::Buffer buffer;
    PrimExpr offset;
    std::optional<int64_t> first;
    bool valid = true, several = false;
  };
  std::vector<Candidate> candidates;
  auto access = [&](const tirx::Buffer &buffer, DataType type,
                    const Array<PrimExpr> &indices, bool predicated) {
    auto it = std::find_if(
        candidates.begin(), candidates.end(),
        [&](const Candidate &c) { return c.buffer.same_as(buffer); });
    if (it == candidates.end()) {
      candidates.push_back({buffer, PrimExpr(), std::nullopt, true, false});
      it = candidates.end() - 1;
    }
    if (!it->valid)
      return;
    arith::PVar<PrimExpr> base;
    if (predicated || buffer->shape.size() != 1 || !buffer->strides.empty() ||
        !is_zero(buffer->elem_offset) || buffer->dtype.lanes() != 1 ||
        buffer->dtype.bits() < 8 || type.lanes() <= 1 ||
        type.element_of() != buffer->dtype || IsVolatile(buffer->data.get()) ||
        vector_row_exclusions_.count(buffer->data) ||
        defined.count(buffer->data) || vector_rows_.count(buffer) ||
        indices.size() != 1 ||
        !arith::ramp(base, 1, type.lanes()).Match(indices[0]) ||
        !base.Eval().dtype().is_int() || !VectorAligned(type, base.Eval())) {
      it->valid = false;
      return;
    }
    Array<PrimExpr> linear = arith::DetectLinearEquation(base.Eval(), vars);
    if (linear.size() != vars.size() + 1) {
      it->valid = false;
      return;
    }
    // The invariant part without its constant term.
    PrimExpr offset = analyzer_.Simplify(linear.back());
    int64_t constant = 0;
    if (const auto *add = offset.as<AddNode>();
        add && add->b.as<IntImmNode>()) {
      constant = add->b.as<IntImmNode>()->value;
      offset = add->a;
    } else if (const auto *imm = offset.as<IntImmNode>()) {
      constant = imm->value;
      offset = make_zero(offset.dtype());
    }
    bool invariant = SideEffect(offset) <= CallEffectKind::kPure &&
                     !UsesVar(offset, [&](const VarNode *var) {
                       return defined.count(GetRef<Var>(var)) ||
                              GetRef<Var>(var).same_as(loop->loop_var);
                     });
    PostOrderVisit(offset, [&](const ObjectRef &node) {
      if (node.as<BufferLoadNode>())
        invariant = false;
    });
    const IntImmNode *delta =
        it->offset.defined()
            ? analyzer_.Simplify(offset - it->offset).as<IntImmNode>()
            : nullptr;
    if (!invariant || (it->offset.defined() && !delta)) {
      it->valid = false;
      return;
    }
    if (!it->offset.defined()) {
      it->offset = offset;
      it->first = constant;
    } else if (delta->value + constant != *it->first) {
      it->several = true;
    }
  };
  PostOrderVisit(loop->body, [&](const ObjectRef &node) {
    if (const auto *load = node.as<BufferLoadNode>())
      access(load->buffer, load->dtype, load->indices,
             load->predicate.defined());
    if (const auto *store = node.as<BufferStoreNode>())
      access(store->buffer, store->value.dtype(), store->indices,
             store->predicate.defined());
  });

  for (const Candidate &candidate : candidates) {
    // Only rows of a window: a single row LLVM already strength-reduces.
    if (!candidate.valid || !candidate.several || is_zero(candidate.offset))
      continue;
    // Nothing new when an enclosing loop's base differs only by a constant.
    if (auto outer = loop_bases_.find(candidate.buffer);
        outer != loop_bases_.end() &&
        analyzer_.Simplify(candidate.offset - outer->second.offset)
            .as<IntImmNode>())
      continue;
    Var data(candidate.buffer->data->name_hint + "_base", DataType::Handle());
    std::string name = AllocVarID(data.get());
    RegisterHandleType(data.get(), candidate.buffer->dtype);
    PrintRowPointer(candidate.buffer, name, candidate.offset);
    tirx::Buffer row = candidate.buffer;
    row.CopyOnWrite()->data = data;
    loop_bases_[candidate.buffer] = VectorRow{row, candidate.offset};
    loop_base_handles_.push_back(data);
  }
}

void CodeGenTileLangHexagon::VisitStmt_(const ForNode *op) {
  if (IsWorkerLoop(op)) {
    PrintWorkerLoop(op);
    return;
  }
  if (OutlineLoop(op))
    return;
  auto outer_rows = std::move(vector_rows_);
  vector_rows_.clear();
  auto outer_bases = loop_bases_;
  size_t outer_handles = loop_base_handles_.size();
  // Declarations must precede the pragmas, which still apply to this loop.
  auto loop = GetRef<tirx::For>(op);
  BindVectorRows(loop);
  BindLoopBases(loop);
  // Printing min/max can declare operand temporaries. Materialize such
  // bounds before the hint so that clang sees a loop immediately after it.
  Var limit;
  if ((op->annotations.count(tl::attr::kHexagonUnrollCount) ||
       op->annotations.count(tl::attr::kHexagonDisableSoftwarePipelining)) &&
      (op->extent.as<MinNode>() || op->extent.as<MaxNode>())) {
    limit = Var("limit", op->extent.dtype());
    PrintStmt(tirx::Bind(limit, op->extent));
    loop.CopyOnWrite()->extent = limit;
  }
  if (auto count = op->annotations.Get(tl::attr::kHexagonUnrollCount)) {
    PrintIndent();
    stream << "#pragma clang loop unroll_count("
           << Downcast<Integer>(count.value())->value << ")\n";
  }
  if (op->annotations.count(tl::attr::kHexagonDisableSoftwarePipelining)) {
    PrintIndent();
    stream << "#pragma clang loop pipeline(disable)\n";
  }
  CodeGenC::VisitStmt_(loop.get());
  if (limit.defined())
    var_idmap_.erase(limit.get());
  // The inherited printer keys these registrations by raw node address.
  // Remove them before the temporary row-buffer handles leave this scope.
  for (const auto &[buffer, row] : vector_rows_) {
    var_idmap_.erase(row.buffer->data.get());
    handle_data_type_.erase(row.buffer->data.get());
  }
  vector_rows_ = std::move(outer_rows);
  for (size_t i = outer_handles; i < loop_base_handles_.size(); ++i) {
    var_idmap_.erase(loop_base_handles_[i].get());
    handle_data_type_.erase(loop_base_handles_[i].get());
  }
  loop_base_handles_.resize(outer_handles);
  loop_bases_ = std::move(outer_bases);
}

// A worker is one lambda: LLVM allocates registers and schedules over all of
// its phases at once. Loop-invariant splats and tables of one phase, hoisted
// to the lambda's entry, stay live through the others and are spilled and
// reloaded inside the hot loops. A compute nest printed as a noinline function
// of its own gets its own allocation and frame.
//
// The function takes what the nest uses from outside as parameters, by value,
// never through a closure (a uint8 store may alias a closure's fields). A
// pointer that is an object of its own in the worker (tl_exclusive, a stack
// array) is a __restrict__ parameter, which states the same. A pointer the
// worker forms by arithmetic from others is formed again in the function from
// them, so that it keeps their identity.
bool CodeGenTileLangHexagon::IsExclusive(const VarNode *var) const {
  return exclusive_vars_.count(var) ||
         exclusive_params_.count(GetRef<tirx::Var>(var));
}

bool CodeGenTileLangHexagon::OutlineLoop(const ForNode *op) {
  if (!outline_ || in_outlined_ ||
      !op->annotations.count(tl::attr::kHexagonOutline))
    return false;
  ICHECK(IsComputeNest(op))
      << "Loop `" << op->loop_var << "` is marked " << tl::attr::kHexagonOutline
      << " but is not a compute nest: it must not issue DMA, HMX, cache, "
         "synchronization or external calls, nor allocate VTCM";
  std::vector<const VarNode *> params, formed;
  std::unordered_set<const VarNode *> seen;
  bool ok = true;
  std::function<void(const Var &)> use = [&](const Var &var) {
    if (!seen.insert(var.get()).second)
      return;
    if (!var_idmap_.count(var.get()))
      return;
    if (var.dtype().is_handle() && !IsExclusive(var.get())) {
      auto def = pointer_values_.find(var.get());
      if (def != pointer_values_.end()) {
        if (!PointerArithmetic().Check(def->second)) {
          ok = false;
          return;
        }
        for (const Var &dep : tirx::UndefinedVars(def->second))
          use(dep);
        formed.push_back(var.get());
        return;
      }
    }
    params.push_back(var.get());
  };
  for (const Var &var : tirx::UndefinedVars(GetRef<Stmt>(op), {}))
    use(var);
  if (!ok) {
    // A pointer the function could not form again would lose its identity
    // as a parameter. Print the nest in place.
    LOG(WARNING) << "Loop `" << op->loop_var << "` is marked "
                 << tl::attr::kHexagonOutline
                 << " but uses a pointer loaded from memory; printed in place";
    return false;
  }

  std::string name =
      name_supply_->FreshName(function_symbol_ + "_" + op->loop_var->name_hint);
  auto print_type = [&](const VarNode *var, std::ostream &os) {
    auto it = handle_data_type_.find(var);
    if (var->dtype.is_handle() && it != handle_data_type_.end()) {
      PrintType(it->second, os);
      os << '*';
    } else {
      PrintType(GetType(GetRef<Var>(var)), os);
    }
  };
  // The call's arguments, printed in the worker. In the function, everything
  // it takes or forms gets a name of its own: the C printer caches operand
  // temporaries (SSAGetID) by their text, which must not match the worker's.
  std::vector<std::string> args;
  for (const VarNode *var : params) {
    std::string arg = GetVarID(var);
    if (var->dtype.is_handle()) {
      std::ostringstream cast;
      cast << "(";
      print_type(var, cast);
      cast << ")" << arg;
      arg = cast.str();
    }
    args.push_back(arg);
  }
  std::vector<std::pair<const VarNode *, std::string>> renamed;
  auto rename = [&](const VarNode *var) {
    auto it = var_idmap_.find(var);
    renamed.emplace_back(var, it->second);
    it->second = name_supply_->FreshName(it->second);
  };
  for (const VarNode *var : params)
    rename(var);
  std::ostringstream body;
  std::swap(body, stream);
  stream << "static __attribute__((noinline)) ";
  if (UsesFloatingArithmetic(GetRef<Stmt>(op)))
    stream << "TL_HEXAGON_IEEE_ARITHMETIC ";
  stream << "void " << name << "(";
  for (size_t i = 0; i < params.size(); ++i) {
    if (i)
      stream << ", ";
    print_type(params[i], stream);
    if (params[i]->dtype.is_handle() && IsExclusive(params[i]))
      stream << " __restrict__";
    stream << ' ' << GetVarID(params[i]);
  }
  stream << ") {\n";
  int scope = BeginScope();
  for (const VarNode *var : formed) {
    std::string value = PrintExpr(pointer_values_.at(var));
    rename(var);
    PrintIndent();
    print_type(var, stream);
    stream << ' ' << GetVarID(var) << " = (";
    print_type(var, stream);
    stream << ")" << value << ";\n";
  }
  auto outer_rows = std::move(vector_rows_);
  vector_rows_.clear();
  auto outer_bases = std::move(loop_bases_);
  loop_bases_.clear();
  in_outlined_ = true;
  VisitStmt_(op);
  in_outlined_ = false;
  vector_rows_ = std::move(outer_rows);
  loop_bases_ = std::move(outer_bases);
  EndScope(scope);
  stream << "}\n\n";
  std::swap(body, stream);
  // The body printed at the worker's depth: move it to the margin.
  std::istringstream lines(body.str());
  std::string line;
  size_t margin = std::string::npos;
  std::vector<std::string> text;
  while (std::getline(lines, line)) {
    text.push_back(line);
    size_t first = line.find_first_not_of(' ');
    if (text.size() > 1 && first != std::string::npos && line[0] == ' ')
      margin = std::min(margin, first);
  }
  if (margin == std::string::npos || margin < 2)
    margin = 2;
  for (const std::string &l : text)
    decl_stream << (l.compare(0, margin - 2, std::string(margin - 2, ' ')) == 0
                        ? l.substr(margin - 2)
                        : l)
                << "\n";

  for (const auto &[var, id] : renamed)
    var_idmap_[var] = id;
  PrintIndent();
  stream << name << "(";
  for (size_t i = 0; i < args.size(); ++i)
    stream << (i ? ", " : "") << args[i];
  stream << ");\n";
  return true;
}

} // namespace codegen
} // namespace tvm
