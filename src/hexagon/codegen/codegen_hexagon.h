/*
 * \file codegen_hexagon.h
 * \brief Generate C/C++ device source for the Qualcomm Hexagon NPU (cDSP).
 *
 * Emits a plain `extern "C"` kernel function per device PrimFunc, to be
 * compiled by hexagon-clang++ (HVX/HMX) and invoked from a FastRPC skel.
 * Hardware intimacy (HMX/HVX/VTCM) is deliberately kept out of the codegen and
 * lives in tl_templates/hexagon headers; this class is a thin source emitter
 * built on CodeGenTileLangCBase, like the CPU and Metal backends.
 */
#ifndef TVM_TL_CODEGEN_HEXAGON_H_
#define TVM_TL_CODEGEN_HEXAGON_H_

#include "backend/common/codegen/codegen_c_base.h"
#include "tvm/target/codegen.h"
#include <set>
#include <string>
#include <tvm/arith/analyzer.h>
#include <tvm/tirx/expr.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tvm {
namespace codegen {

class CodeGenTileLangHexagon : public CodeGenTileLangCBase {
public:
  // Imported C and unrecognized text can affect every function in a module.
  void CheckManagedCalls(const IRModule &module);
  CodeGenTileLangHexagon();

  /*! \brief Emit the preamble (template include) and initialize CodeGenC. */
  void Init(bool output_ssa);

  /*! \brief Emit one device kernel function from a PrimFunc. */
  void AddFunction(const PrimFunc &f);

  using CodeGenC::PrintType;
  void PrintType(DataType t, std::ostream &os) final; // NOLINT(*)
  void PrintFuncPrefix(std::ostream &os) final;       // NOLINT(*)

  void VisitStmt_(const AllocBufferNode *op) final;                // NOLINT(*)
  void VisitStmt_(const BindNode *op) final;                       // NOLINT(*)
  void VisitExpr_(const FloatImmNode *op, std::ostream &os) final; // NOLINT(*)
  // Vectorized copy/fill emit broadcasts; mirror the CPU C backend's emission.
  void VisitExpr_(const BroadcastNode *op, std::ostream &os) final; // NOLINT(*)
  void VisitExpr_(const CastNode *op, std::ostream &os) final;      // NOLINT(*)
  // Declare the DMA queue, and return the status of failing runtime calls.
  void VisitStmt_(const EvaluateNode *op) final;    // NOLINT(*)
  void VisitStmt_(const BufferStoreNode *op) final; // NOLINT(*)
  // Scope the DMA queue to its tile program.
  void VisitStmt_(const AttrStmtNode *op) final; // NOLINT(*)
  // Use the ternary operator for min/max so we don't depend on a host stdlib.
  void VisitExpr_(const MinNode *op, std::ostream &os) final; // NOLINT(*)
  void VisitExpr_(const MaxNode *op, std::ostream &os) final; // NOLINT(*)
  // HVX has no divide: print float vector division as tl_hvx_div (hvx_math.h).
  void VisitExpr_(const DivNode *op, std::ostream &os) final; // NOLINT(*)
  // A lane-wise select prints as tl_vec_select, a ramp as tl_vec_ramp.
  void VisitExpr_(const SelectNode *op, std::ostream &os) final; // NOLINT(*)
  void VisitExpr_(const RampNode *op, std::ostream &os) final;   // NOLINT(*)
  // A constant lane permutation operates on native vectors without arithmetic.
  void VisitExpr_(const ShuffleNode *op, std::ostream &os) final; // NOLINT(*)
  // Print Hexagon builtins as calls to their runtime template functions.
  void VisitExpr_(const CallNode *op, std::ostream &os) final; // NOLINT(*)
  // Print a worker loop as a tl_parallel_for call.
  void VisitStmt_(const ForNode *op) final; // NOLINT(*)
  // A contiguous vector load is one vector access wherever it starts (C's
  // printer gathers the lanes of one it cannot prove aligned). A vector
  // access that may not start on its alignment prints as tl_hvx_vec_loadu /
  // tl_hvx_vec_storeu (hvx_lanes.h), vmemu.
  void VisitExpr_(const BufferLoadNode *op,
                  std::ostream &os) final; // NOLINT(*)
  std::string GetVecLoad(DataType t, const BufferNode *buffer,
                         PrimExpr base) final;
  void PrintVecStore(const BufferNode *buffer, DataType t, PrimExpr base,
                     const std::string &value) final;

  ffi::Array<ffi::String> GetFunctionNames() { return function_names_; }

protected:
  void EmitPreamble_(std::ostream &os) const final;

private:
  /*!
   * \brief Reserve the C++ keywords, the type names the Hexagon templates
   * define and the helpers the kernel calls, so that no TIR variable is
   * printed under one of them and shadows it.
   */
  void ReserveHexagonNames(const PrimFunc &f);

  bool PrintScalarHalfExp(const CallNode *op, bool widen, std::ostream &os);
  /*! \brief names of the kernel functions emitted in this module */
  ffi::Array<ffi::String> function_names_;

  /*! \brief whether the current tile program's VTCM arena is bound */
  bool arena_bound_ = false;
  /*!
   * \brief The VTCM the programs of the function share (global.vtcm): each
   * buffer's offset from the VTCM base, and the bytes they take, whole HMX
   * tiles. The programs' arenas follow it.
   */
  std::unordered_map<const tirx::VarNode *, int64_t> grid_offsets_;
  int64_t grid_bytes_ = 0;
  /*! \brief whether a tile program's DMA queue (tl_dma_async) is in scope */
  bool dma_in_scope_ = false;
  // A closed D1/G1 managed load queue; raw/default queues stay generic.
  bool dma_load_only_function_ = false;
  bool dma_load_only_ = false;
  bool in_dma_program_ = false;
  bool dma_load_only_module_ = false;
  bool has_only_managed_calls_ = true;
  /*!
   * \brief the template headers whose code the module calls, which its
   * preamble includes, and whether it uses HMX and VTCM, which the session
   * that runs it acquires (TL_HEXAGON_USES_HMX, TL_HEXAGON_USES_VTCM)
   */
  std::set<std::string> headers_;
  bool uses_hmx_ = false;
  bool uses_vtcm_ = false;
  bool uses_cooperative_ = false;
  bool in_cooperative_ = false;
  /*! \brief whether the emitter is inside a worker loop body */
  bool in_worker_ = false;
  // An fp16 GEMM or external code can replace the integer conversion banks
  // between tiles while workers take turns at HMX.
  bool worker_changes_int_bias_ = false;
  /*! \brief the program index of the worker loop being emitted */
  ffi::Optional<tirx::Var> worker_program_;
  // Print a T.Kernel(num_workers=) grid loop as a tl_parallel_for call whose
  // lambda runs one tile program.
  void PrintWorkerLoop(const ForNode *op);
  // Binds what a worker loop's body uses from outside its lambda to locals of
  // the lambda, at its entry, and returns their outer names, to restore. Read
  // through the lambda's captures, a pointer or a scalar would load again
  // after every store LLVM cannot tell apart from the closure, and a loop's
  // iterations would stay apart. The arguments' pointers (exclusive_params_)
  // and the global.vtcm buffers' become objects of their own (tl_exclusive),
  // escaped (tl_escape) so that the program's calls (its syncs, DMA and HMX)
  // still order its accesses: LLVM then tells every two buffers apart however
  // their pointers are used, where a pointer read through the closure stays
  // apart only from a buffer that no call or alignment test has captured.
  std::vector<std::pair<const tirx::VarNode *, std::string>>
  BindOuterVars(const ForNode *op);
  /*! \brief the kernel's pointer arguments, when they do not alias */
  std::unordered_set<tirx::Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      exclusive_params_;
  // Whether a vector of `t` at element `base` provably starts on a multiple of
  // its natural alignment, the smaller of its size and a register.
  bool VectorAligned(DataType t, const PrimExpr &base);
  // The byte that holds 4-bit element `index` of `buffer`, two to a byte.
  std::string SubByteAddress(const BufferNode *buffer, const PrimExpr &index);
  // A plain pointer to an invariant row of a vector loop. This preserves
  // the original buffer's alias identity; it is not another tl_exclusive.
  struct VectorRow {
    tirx::Buffer buffer;
    PrimExpr offset;
  };
  std::unordered_map<tirx::Buffer, VectorRow, ffi::ObjectPtrHash,
                     ffi::ObjectPtrEqual>
      vector_rows_;
  // Exclude annotated volatile buffers without changing their emission.
  std::unordered_set<tirx::Var, ffi::ObjectPtrHash, ffi::ObjectPtrEqual>
      vector_row_exclusions_;
  void BindVectorRows(const tirx::For &loop);
  // Pointers to the part of a loop nest's vector addresses that is invariant
  // in the nest (BindLoopBases). Unlike vector_rows_, they stay in scope in
  // the nested loops, whose rows and bases are formed from them.
  std::unordered_map<tirx::Buffer, VectorRow, ffi::ObjectPtrHash,
                     ffi::ObjectPtrEqual>
      loop_bases_;
  std::vector<tirx::Var> loop_base_handles_;
  void BindLoopBases(const tirx::For &loop);
  // The row of this loop, else the innermost enclosing loop's base, or null.
  const VectorRow *FindVectorRow(const BufferNode *buffer) const;
  void PrintRowPointer(const tirx::Buffer &buffer, const std::string &name,
                       const PrimExpr &offset);
  /*! \brief modular arithmetic of vector access offsets */
  arith::Analyzer analyzer_;

  // Compute loop nests of a worker print as functions of their own
  // (OutlineLoop): a worker is one lambda, whose register allocation and
  // scheduling otherwise span every phase of the program.
  bool outline_ = true;
  bool in_outlined_ = false;
  std::string function_symbol_;
  // Pointers that are objects of their own in the worker: tl_exclusive
  // bindings and stack arrays.
  std::unordered_set<const tirx::VarNode *> exclusive_vars_;
  // Pointer bindings of the function, by variable.
  std::unordered_map<const tirx::VarNode *, PrimExpr> pointer_values_;
  // Print `op` as a call to a new noinline function, if it is a compute nest
  // that can be. Returns whether it did.
  bool OutlineLoop(const ForNode *op);
  bool IsExclusive(const tirx::VarNode *var) const;

  template <typename T>
  inline void PrintTernaryCondExpr(const T *op, const char *compare,
                                   std::ostream &os); // NOLINT(*)
};

} // namespace codegen
} // namespace tvm

#endif // TVM_TL_CODEGEN_HEXAGON_H_
