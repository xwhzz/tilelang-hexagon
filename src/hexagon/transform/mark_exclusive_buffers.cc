/*!
 * \file tl/hexagon/transform/mark_exclusive_buffers.cc
 * \brief Give the VTCM buffers that share no memory pointers of their own.
 *
 * The buffers of a tile program are byte offsets into one VTCM arena, so to
 * LLVM they are all the same object. The software pipeliner groups memory
 * accesses by underlying object and keeps a loop's iterations apart when a
 * store may reach a later iteration's load of the same object. A map that
 * reads one buffer and writes another then runs one iteration at a time: on
 * the v79 device, exp(x - 1) over a 64x1024 fp16 tile took 101.7 us, and
 * 41.2 us once each buffer was its own object.
 *
 * Runs after MergeSharedMemoryAllocations. A buffer whose bytes no other
 * buffer of its arena overlaps gets its pointer through
 * tl_exclusive (common.h), a call LLVM treats as a fresh allocation; a
 * buffer that reuses memory keeps the plain offset.
 */

#include "arith/ir_visitor_with_analyzer.h"
#include "hexagon/op/builtin.h"

#include <tvm/ffi/reflection/registry.h>
#include <tvm/tirx/builtin.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <algorithm>
#include <optional>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

template <typename T>
using VarMap = std::unordered_map<Var, T, ObjectPtrHash, ObjectPtrEqual>;
using VarSet = std::unordered_set<Var, ObjectPtrHash, ObjectPtrEqual>;

struct Slice {
  Var arena;
  int64_t offset;
  Var base; // Immediate source binding, or the root itself.
};

// Only memory uses contribute a range. Address formation and the declaration
// of a buffer around a pointer do not themselves touch its bytes.
class SliceCollector : public arith::IRVisitorWithAnalyzer {
public:
  // For widened nibble windows the compiler proves the physical reads are
  // register aligned and wholly inside the packed array. Keep the existing
  // conservative extent for opaque 4-bit kernel operands.
  explicit SliceCollector(const Stmt &body) {
    PostOrderVisit(body, [&](const ObjectRef &node) {
      const auto *call = node.as<CallNode>();
      if (!call || !call->op.same_as(hexagon_load_widened_nibbles()))
        return;
      const auto *address = call->args[0].as<CallNode>();
      if (address && address->op.same_as(builtin::address_of())) {
        if (const auto *load = address->args[0].as<BufferLoadNode>())
          packed_.insert(load->buffer->data);
      }
    });
  }

  VarSet Exclusive() const {
    // A direct use of a parent and a use through its derived pointer must
    // retain one object identity, even if the parent's typed view is small.
    VarSet shared;
    for (const auto &[var, slice] : slices_) {
      if (!reach_.count(var))
        continue;
      for (Var current = var; !current.same_as(slice.arena);) {
        Var base = slices_.at(current).base;
        current = base;
        if (reach_.count(base)) {
          shared.insert(var);
          shared.insert(base);
        }
      }
    }
    VarSet result;
    for (const auto &[var, slice] : slices_) {
      auto use = reach_.find(var);
      if (shared.count(var) || var.same_as(slice.arena) ||
          use == reach_.end() || use->second <= 0 ||
          use->second > INT64_MAX - slice.offset)
        continue;
      bool alone = true;
      for (const auto &[other, s] : slices_) {
        auto access = reach_.find(other);
        if (other.same_as(var) || !s.arena.same_as(slice.arena) ||
            access == reach_.end())
          continue;
        int64_t size = access->second;
        int64_t end = size < 0 || size > INT64_MAX - s.offset ? INT64_MAX
                                                              : s.offset + size;
        if (s.offset < slice.offset + use->second && slice.offset < end) {
          alone = false;
          break;
        }
      }
      if (alone)
        result.insert(var);
    }
    return result;
  }

private:
  using IRVisitorWithAnalyzer::VisitExpr_;
  using IRVisitorWithAnalyzer::VisitStmt_;

  std::optional<Slice> Resolve(const PrimExpr &expr, bool root_only = false) {
    if (const auto *var = expr.as<VarNode>()) {
      auto it = slices_.find(GetRef<Var>(var));
      if (it != slices_.end())
        return Slice{it->second.arena, it->second.offset, it->first};
      return std::nullopt;
    }
    const auto *call = expr.as<CallNode>();
    if (!call)
      return std::nullopt;
    std::optional<Slice> base;
    int64_t delta;
    if (call->op.same_as(builtin::handle_add_byte_offset())) {
      if (root_only)
        return Resolve(call->args[0], true);
      PrimExpr bytes = analyzer_.Simplify(call->args[1]);
      const auto *offset = bytes.as<IntImmNode>();
      if (!offset)
        return std::nullopt;
      delta = offset->value;
      base = Resolve(call->args[0]);
    } else if (call->op.same_as(builtin::address_of())) {
      const auto *load = call->args[0].as<BufferLoadNode>();
      if (load && root_only)
        return Resolve(load->buffer->data, true);
      if (!load || load->buffer->dtype.is_scalable_vector())
        return std::nullopt;
      auto physical = load->buffer.OffsetOf(load->indices);
      if (physical.size() != 1)
        return std::nullopt;
      PrimExpr index = analyzer_.Simplify(physical[0]);
      const auto *offset = index.as<IntImmNode>();
      if (!offset || offset->value < 0)
        return std::nullopt;
      DataType dtype = load->buffer->dtype;
      // Sub-byte pointer arithmetic is target-specific. Zero is independent
      // of the backing representation.
      if (offset->value && dtype.bits() < 8)
        return std::nullopt;
      delta = StorageBytes(load->buffer->data, dtype, offset->value);
      if (delta < 0)
        return std::nullopt;
      base = Resolve(load->buffer->data);
    } else {
      return std::nullopt;
    }
    if (!base || delta < -base->offset || delta > INT64_MAX - base->offset)
      return std::nullopt;
    return Slice{base->arena, base->offset + delta, base->base};
  }

  void VisitStmt_(const AllocBufferNode *op) final {
    Var data = op->buffer->data;
    slices_.emplace(data, Slice{data, 0, data});
    IRVisitorWithAnalyzer::VisitStmt_(op);
  }

  void VisitStmt_(const BindNode *op) final {
    if (op->var.dtype().is_handle()) {
      if (auto slice = Resolve(op->value)) {
        slices_.emplace(op->var, *slice);
        return;
      }
      // A new view can extend beyond the typed buffer providing its address.
      if (auto base = Resolve(op->value, true))
        Reach(base->arena, -1);
    }
    IRVisitorWithAnalyzer::VisitStmt_(op);
  }

  void VisitExpr_(const VarNode *op) final {
    // An opaque consumer can move the pointer in either direction.
    if (op->dtype.is_handle()) {
      auto it = slices_.find(GetRef<Var>(op));
      if (it != slices_.end())
        Reach(it->second.arena, -1);
    }
  }

  void VisitExpr_(const BufferLoadNode *op) final {
    View(op->buffer);
    IRVisitorWithAnalyzer::VisitExpr_(op);
  }
  void VisitStmt_(const BufferStoreNode *op) final {
    View(op->buffer);
    IRVisitorWithAnalyzer::VisitStmt_(op);
  }
  void VisitExpr_(const CallNode *op) final {
    if (op->op.same_as(builtin::handle_add_byte_offset())) {
      // Outside a resolved binding the byte displacement can leave the
      // declared view in either direction. Preserve the whole root identity.
      if (auto base = Resolve(op->args[0], true))
        Reach(base->arena, -1);
    }
    if (op->op.same_as(hexagon_dma_wait())) {
      // The remaining operands keep pending DMA buffers live until the wait.
      // Their actual reads and writes are described at submission.
      VisitExpr(op->args[0]);
      return;
    }
    if (op->op.same_as(builtin::tvm_access_ptr())) {
      // (type_annotation, data, offset, extent, rw_mask), in elements.
      const auto *data = op->args[1].as<VarNode>();
      if (data) {
        auto first = analyzer_.const_int_bound(op->args[2])->min_value;
        int64_t end =
            analyzer_.const_int_bound(op->args[2] + op->args[3])->max_value;
        Var var = GetRef<Var>(data);
        if (first < 0) {
          auto it = slices_.find(var);
          if (it != slices_.end())
            Reach(it->second.arena, -1);
        }
        Reach(var, first < 0 || end == arith::ConstIntBound::kPosInf
                       ? -1
                       : StorageBytes(var, op->args[0].dtype(), end));
        for (size_t i = 2; i < op->args.size(); ++i)
          VisitExpr(op->args[i]);
        return;
      }
    }
    IRVisitorWithAnalyzer::VisitExpr_(op);
  }

  int64_t StorageBytes(const Var &data, DataType dtype,
                       int64_t elements) const {
    if (elements < 0 || dtype.is_scalable_vector())
      return -1;
    if (dtype.is_scalar() && dtype.bits() == 4 && packed_.count(data))
      return elements / 2 + elements % 2;
    int64_t width = static_cast<int64_t>(dtype.bytes()) * dtype.lanes();
    return width > 0 && elements <= INT64_MAX / width ? elements * width : -1;
  }

  void View(const Buffer &buffer) {
    int64_t elements = 1;
    for (const PrimExpr &dim : buffer->shape) {
      const auto *n = dim.as<IntImmNode>();
      if (!n || n->value <= 0 || elements > INT64_MAX / n->value) {
        Reach(buffer->data, -1);
        return;
      }
      elements *= n->value;
    }
    int64_t bytes = StorageBytes(buffer->data, buffer->dtype, elements);
    if (!buffer->strides.empty() || !is_zero(buffer->elem_offset)) {
      // An unbounded stride or element offset may reach below the base.
      if (auto slice = Resolve(buffer->data))
        Reach(slice->arena, -1);
      bytes = -1;
    }
    Reach(buffer->data, bytes);
  }
  // Records that a slice's accesses reach `bytes`; -1 (unknown) sticks.
  void Reach(const Var &var, int64_t bytes) {
    auto [it, fresh] = reach_.emplace(var, bytes);
    if (!fresh && it->second >= 0)
      it->second = bytes < 0 ? -1 : std::max(it->second, bytes);
  }

  VarSet packed_;
  VarMap<int64_t> reach_;
  VarMap<Slice> slices_;
};

class ExclusiveMarker : public StmtExprMutator {
public:
  explicit ExclusiveMarker(VarSet exclusive)
      : exclusive_(std::move(exclusive)) {}

private:
  Stmt VisitStmt_(const BindNode *op) final {
    Bind bind = Downcast<Bind>(StmtExprMutator::VisitStmt_(op));
    if (exclusive_.count(op->var)) {
      bind.CopyOnWrite()->value =
          Call(DataType::Handle(), hexagon_exclusive_pointer(), {bind->value});
    }
    return bind;
  }

  VarSet exclusive_;
};

} // namespace

namespace transform {

tvm::transform::Pass MarkExclusiveBuffers() {
  auto pass_func = [](PrimFunc func, const IRModule &,
                      const tvm::transform::PassContext &) -> PrimFunc {
    SliceCollector collector(func->body);
    collector(func->body);
    func.CopyOnWrite()->body =
        ExclusiveMarker(collector.Exclusive())(func->body);
    return func;
  };
  return tirx::transform::CreatePrimFuncPass(
      pass_func, 0, "tl.hexagon.MarkExclusiveBuffers", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  namespace refl = tvm::ffi::reflection;
  refl::GlobalDef().def("tl.hexagon.transform.MarkExclusiveBuffers",
                        MarkExclusiveBuffers);
}

} // namespace transform
} // namespace tl
} // namespace tvm
