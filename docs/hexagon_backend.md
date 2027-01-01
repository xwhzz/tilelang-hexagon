# Adapting tilelang to a Qualcomm Hexagon NPU backend

This document explains how the `hexagon` backend was added to tilelang, and — more
importantly — *the principles* behind it, so you can read the code (and extend it)
without re-deriving the design.

Target hardware: Qualcomm Hexagon v79 (Snapdragon 8 Gen 4, e.g. OnePlus 13) under
Android, reached from an x86 host over `adb` + FastRPC, and v73 (SA8650) under a Linux
BSP, reached over SSH + FastRPC. The backend is device-validated end to end on both.

---

## 1. The problem: a GPGPU framework meets a VLIW NPU

tilelang is a tile-level DSL designed for **SIMT GPUs**. Its whole mental model —
`T.Kernel` grids of blocks, `threadIdx`-cooperative tiles, shared memory, warp-level
TensorCore `T.gemm` — assumes CUDA-shaped hardware. Hexagon is a different machine:

| | GPGPU (what tilelang targets) | Hexagon NPU (what we map onto) |
|---|---|---|
| Parallelism | 1000s of SIMT threads | VLIW + **HVX** (1024-bit vector) + **HMX** (matrix), ~**6 HW threads** |
| Thread model | implicit `blockIdx`/`threadIdx` | explicit C loops; multithread via a worker pool |
| On-chip memory | per-block shared memory | **VTCM** ~8 MB per core (HAP-acquired arena) |
| Matrix engine | warp-cooperative TensorCores | **standalone HMX coprocessor** — one unit, lock-protected, mandatory *Crouton* tile layout, fp32 accumulator that **can't be preloaded** and outputs **fp16 only** |
| Launch | in-process async | **out-of-process FastRPC** to a separate OS/chip, reached over `adb` or SSH from x86 |

The genuinely new engineering is the **out-of-process device** (3-tier: x86 Python ⇄
adb or SSH ⇄ ARM agent on Android or Linux ⇄ Hexagon DSP) and the **standalone HMX** with its Crouton
layout and un-preloadable accumulator. Everything else is "C codegen + a runtime."

---

## 2. Guiding principles

These are the decisions that keep the adaptation small and the code navigable.

1. **Don't touch the DSL.** A Hexagon matmul is written with the *same* `T.Kernel` /
   `T.copy` / `T.gemm` a CUDA user writes. The user declares intent; the backend
   decides hardware. (Hexagon launch options include `T.Kernel(num_workers=N)`,
   which runs the grid's tile programs on the worker pool, and `cooperative=True`
   for resource checkpoints at whole-grid synchronizations.)

2. **The codegen is a thin C emitter; instruction details live in C templates.**
   `CodeGenTileLangHexagon` emits plain C and prints each Hexagon builtin as a call of its
   template function: the builtin's row in the codegen's table names the function and the
   header that defines it, which the kernel then includes. `GemmHMX` owns layout
   inference and lowers a `T.gemm` to one call of the HMX tile loop (`hmx_gemm.h`), which
   owns the clear/MAC/convert/store protocol; codegen does not construct it.

3. **Hexagon is a sibling of the CPU C backend, not a GPU codegen.** It emits C +
   HVX/HMX intrinsics, so `CodeGenTileLangHexagon` extends TVM's `CodeGenC` and reuses
   the CPU tile-op lowering, *not* the CUDA codegen. Start every new op from the CPU
   path.

4. **A lean, direct FastRPC runtime.** TVM ships a complete Hexagon runtime, but it's
   compiled out, coupled to TVM's module/minRPC model, and LLVM-only (no HMX). We use
   our own thin direct-FastRPC transport behind a swappable interface and harvest
   TVM's runtime only as reference. No codegen change is needed to swap transports.

5. **Prove on-device early and often.** Every phase ends with a kernel running
   *correctly on the phone* (err vs torch), not just compiling. Design before coding,
   reflect during, run `/code-review max` after each milestone. (This caught the
   silent param-order bug, the VTCM collision, and the worker-0 HMX-enable race.)

---

## 3. The 5-layer architecture

```
 Layer 1  Frontend / TIR ...................... unchanged (shared with all targets)
 Layer 2  hexagon TIR pipeline ............... CPU-style pass order + Hexagon tile-op lowering
 Layer 3  CodeGenTileLangHexagon ............. TIR -> C + HVX/HMX intrinsics
 Layer 4  tl_templates/hexagon/*.h ........... ALL hardware knowledge (the recipe)
 Layer 5  tilelang/hexagon/*.py .............. build + deploy + FastRPC + marshal
```

- **Layer 2** — `tilelang/hexagon/pipeline.py` owns the full Hexagon pass order (the
  CPU-style sequence plus VTCM arena planning). `tilelang/hexagon/op/gemm/` registers
  the Hexagon `T.gemm` impls: HMX, HVX, their block-scaled variants, and a scalar
  fallback. Op lowering for `T.copy`/`T.gemm`/`T.fill` lives in `src/hexagon/op/*.cc`,
  each gated on `TargetIsHexagon` and reusing the CPU op where possible. The launch
  grid becomes loops in TIR, as on CPU: `src/hexagon/transform/` marks the grid
  loops (`LowerKernelLaunch`) and, after the loop transformations, sinks each tile
  program's buffers back into its body and turns a `num_workers` grid into one
  parallel loop (`MaterializeGrid`).
- **Layer 3** — `src/hexagon/codegen/codegen_hexagon.{cc,h}`. The key overrides:
  print a worker loop as a `tl_parallel_for` call whose lambda runs one tile program
  (`VisitStmt_(ForNode)`); place `alloc_shared` in the tile program's VTCM arena
  (`VisitStmt_(AllocBufferNode)`).
- **Layer 4** — the recipe headers (Section 6/7). `common.h` (types), `vtcm.h` (the
  arena), `hmx.h` (the HMX atoms + session), `crouton.h` (copies to and from
  Crouton matrices), `hvx_gemm.h` and `hmx_gemm.h` (the GEMMs that are functions of
  their own), `worker.h` (the HW-thread pool).
- **Layer 5** — `tilelang/hexagon/runtime/`: `session.py` builds kernels into one
  skel and runs them through an Android or Linux agent. The agent holds the
  FastRPC handles and device buffers. The host reaches it over a forwarded
  socket. A Session can span up to four DSP processes per domain, each with
  its own 4 GiB address space.
  [Sessions](#sessions) can keep buffers resident or map them for selected
  stages. `Session.pipeline` uses one pipeline FastRPC per participating
  process. Strict stages take turns, gangs run together on two cDSPs,
  and a ring of handoff slots lets successive steps overlap.
  On v79 a FastRPC call costs about 300 µs. When VTCM changes hands,
  the resource manager zeroes 8 MiB in about 72 µs. `build.py`/`env.py`
  drive the Hexagon SDK build, and `fastrpc.py` holds the pieces of a project the
  skels share. `adapter.py` is `tilelang.compile`'s: on both Android and Linux, a
  compiled kernel uses a resident session of one kernel. Android uses ADB; Linux
  BSPs (`linux_runtime.py`) use SSH when `TILELANG_HEXAGON_SSH_HOST` is set, or ADB
  otherwise. `OneShotKernel` provides a Linux compatibility path for one-shot
  execution. Callers must serialize all operations on a `Session`, including
  buffer operations. On SA8650 Linux, a Session can use both cDSPs (Section 8,
  Sessions). Each SSH file upload, download and deployment directory
  creation has a 600-second timeout. Increase `TILELANG_HEXAGON_SSH_TRANSFER_TIMEOUT`
  for large models or slow links, or pass `transfer_timeout` to `LinuxConnection`.
  The value must be finite and positive; it is captured when the connection is
  created. Changing it creates a new live adapter without rebuilding DSP binaries.

---

## 4. The seams — where you plug into tilelang

The backend registers itself through upstream's backend plugin interface
(`tilelang/backend/README.md`):

- `tilelang/hexagon/backend.py` — the `BackendModule` manifest: pipeline, device
  codegen (`target.build.tilelang_hexagon`) and the `hexagon` execution backend;
  imported from `tilelang/__init__.py`
- `tilelang/hexagon/target.py` — target normalization: the DSP architecture in
  `mcpu`, and the capabilities passes read (`max_vector_bits`, `vtcm-capacity`).
  `src/hexagon/target.cc` adds `max_vector_bits` (1024) to the TVM
  `hexagon` kind, so the vectorizer needs no Hexagon special case
- `tilelang/hexagon/pipeline.py` — the pass order
- `tilelang/hexagon/op/` — tile-op implementations; `op/gemm/` registers the
  gemm dispatch (`register_gemm_impl(...)`)
- `tilelang/hexagon/intrinsics/` — Crouton layouts, and the panel layouts of integer
  GEMM operands
- `tilelang/hexagon/language/` — the Hexagon dialect: `T.Kernel(num_workers=...,
  cooperative=...)`, `T.dma_copy`/`T.dma_wait`, `T.annotate_dma_only`,
  `T.annotate_write_through` and the Hexagon `T.reduce_*`. Kernels import it as
  `from tilelang.hexagon import language as T`
- `tilelang/cache/__init__.py` + `jit/kernel.py` — `_dispatch_map["hexagon"]` →
  `HexagonKernelCache` (in-memory only — a Hexagon "artifact" is a live device
  deployment, not a serializable `.so`) and the `HexagonKernelAdapter`
- `src/hexagon/CMakeLists.txt` — native sources; `src/hexagon/target_utils.*`
  (`TargetIsHexagon`) and `src/hexagon/op/builtin.*` (the HMX intrinsics)
- `src/hexagon/codegen/rt_mod_hexagon.cc` — registers `target.build.tilelang_hexagon`
- `src/hexagon/op/*.cc` — per-op lowering impls

A few shared passes still carry Hexagon hooks (vectorizer width, VTCM alignment,
attribute propagation, the host/device split); grep `kDLHexagon` / `"hexagon"` to
see them all.

---

## 5. The lowering flow (DSL → on-device)

```
@T.prim_func ─► TIR
   │  BackendContext.lower() → HexagonPassPipelineBody  (LowerOpaqueBlock, LowerTileOp→HMX/HVX, ...)
   │  SplitHostDevice + KeepKernelParams  (device PrimFunc takes the host's params in order — see §7)
   ▼
CodeGenTileLangHexagon  ─►  C + HVX/HMX intrinsics   (the generated kernel)
   +  src/tl_templates/hexagon/*.h                   (the hardware recipe)
   ▼
fastrpc.write_project   ─►  FastRPC skel (.idl/.c/.cc) + host + CMake
   ▼
hexagon-clang++ (-mhmx -mhvx)  ─►  skel .so   ──adb/ssh push──►  cDSP user PD
   ▲                                                              │
   └───────── adapter marshals torch tensors over FastRPC ───────┘
```

The late `InterleaveMaps` pass supplies loop scheduling hints. Heavy HVX math
maps unroll by two to expose independent instruction chains. A hinted loop
can use a trip count such as `T.min(tile, rows - start)` for a short final
tile. The code generator evaluates a top-level min or max before the hints
so each pragma still applies to the loop. On v73 and v79, complete
contiguous FP16 maps that multiply one VTCM input by a constant or itself use
`#pragma clang loop pipeline(disable)`. This rule requires disjoint input/output
storage and changes no arithmetic or casts. It retains v73's IEEE arithmetic
and v79's existing typed operations; it does not change the v75 arithmetic
policy. Other targets, partial or in-place
maps, and compound expressions retain their existing schedule.

You can run it three ways: `tilelang.lower(fn, target="hexagon")` (inspect the C),
`tilelang.compile(...)` / `@tilelang.jit(target="hexagon")` (build+deploy+run),
or the direct `HexagonKernelAdapter`. [`examples/hexagon/`](../examples/hexagon/)
has runnable operator examples (GEMM, flash attention, FFN, RMSNorm and a
w4a16 GEMV). The [LLM examples](../examples/hexagon/llm/README.md) run
LFM2, LFM3 and Qwen3 end to end. Their [`engine/kernels/`](../examples/hexagon/llm/engine/kernels/)
package has common building blocks and separate LFM and Qwen3 kernels.

---

## 6. How DSL constructs map to Hexagon

| DSL | Generated C | Recipe (Layer 4) |
|---|---|---|
| `T.Kernel(grid)` | nested `for` loops (grid serialized on one HW thread) | — |
| `T.Kernel(..., num_workers=N)` | one `tl_parallel_for` over the linearized grid: at most N workers, limited by the device's reported HW threads and 128-byte HVX contexts, each with a private VTCM arena | `worker.h` |
| `T.alloc_shared` | a byte offset into the tile program's VTCM arena (`tl_vtcm_arena()+off`, or the worker's `tl_arena+off`) | `vtcm.h` |
| `T.alloc_global(..., scope="global.vtcm")` | one buffer all the programs share, bound before the worker loop at a byte offset from the VTCM base; the arenas follow | `vtcm.h`, `worker.h` |
| `T.copy(matrix, crouton_shared)` | one `tl_crouton_copy`: pack a region of a strided fp16/fp32 matrix (DDR or VTCM) into Crouton tiles | `copy.cc`, `crouton.h` |
| `T.copy(crouton_shared, matrix)` | one `tl_crouton_copy`: unpack a Crouton region into a strided matrix | `copy.cc`, `crouton.h` |
| `T.gemm(A,B,C)` on HMX | one `tl_hexagon_hmx_gemm` call over the Crouton operands | `gemm_hmx.py`, `hmx_gemm.h` |

Unsigned right shifts zero-fill each lane. For a constant shift by one on
whole vectors of bytes, halfwords or words, `vec_type` uses the HVX logical
shift directly. Hexagon Clang 19 can otherwise combine a wrapping addition
and shift into a signed average, changing values with the high bit set.

Reading generated C for a tiled matmul now shows the grid loops, one
`tl_crouton_copy` per matrix at the DDR/Crouton boundary, Crouton VTCM offsets,
and one `tl_hexagon_hmx_gemm` call per `T.gemm`.

`num_workers` is a requested upper bound in `[1, 2147483647]`; `None` keeps
serial execution. Worker-grid extents and their product must fit a signed 32-bit
program count. Constant grids are checked during lowering; callers must keep
dynamic extents within that range. The runtime caches the smaller of the
reported HW-thread count, the reported 128-byte HVX-context count, and
the SDK's `QURT_MAX_HTHREAD_LIMIT` storage capacity (currently 8). These are
configuration limits, independent of the ISA version or the number of contexts
currently free. If either query fails or
reports no usable capacity, execution uses only the calling thread. The grid
size and available per-worker arenas can reduce the worker count further.
Ordinary grids distribute their programs over those workers; a grid containing
`T.sync_grid()` must fit entirely and returns `TL_ERR_GRID` before any program
starts if its workers cannot all run together.

`T.Kernel(..., cooperative=True)` opts into resource yields at existing
`T.sync_grid()` checkpoints, including a one-program grid. The compiler verifies
a positive constant grid and uniform checkpoint control flow. `cooperative.h`
coordinates DMA quiescence, VTCM snapshots and same-thread HMX unlock/relock;
`resource.h` owns callback admission, the cached context and checked cleanup.
The callback only publishes a request. The group handles a pending request at a
checkpoint, preserving the arena before release and restoring it before
computation resumes. Without a pending request, the checkpoint remains a group
barrier and does not release resources or drain DMA. See the
[DSL guide](hexagon_dsl_kernels.md) for checkpoint placement and limitations.

---

## 7. The hard-won lessons (gotchas worth knowing before you touch the recipe)

- **Crouton layout.** HMX reads operands from VTCM in a mandatory 32×32-tile layout:
  `cpos(i,j) = (i&~1)*32 + j*2 + (i&1)` — a **row-pair interleave**. That interleave
  is exactly one HVX `Q6_W_vshuff_VVR` of two source rows per 64-column span (and
  `vdeal` to unpack). `GemmHMX.infer_layout` assigns a `CroutonLayout` to every
  operand. A `T.copy` between any region of a Crouton buffer and a strided fp16 or
  fp32 matrix lowers to one `tl_crouton_copy`, which converts on the way. Row pairs
  of a row-contiguous matrix move as whole registers (masked at the region's
  edges). Packing a column-contiguous fp16 or fp32 matrix uses a 32x32 word
  transpose for 64 rows at a time or just the live row pairs of one tile.
  Unpaired rows and other strides go element by element. DMA remains a
  separate row-major staging operation: the DMA descriptor can move
  contiguous/row-strided rectangles but cannot express the Crouton permutation.

- **Q4 scale specialization.** HMX `T.gemm_blockscaled` accepts
  `annotations={"hexagon.normal_scales": True}` when the caller has established
  that every B scale used by the call is a finite, normal fp16 value. This is a
  compile-time promise, not a runtime check: v79 uses its original qf16 fast
  path. Without the annotation, the dequantizer rounds integer × finite half
  products to half exactly, including zero and subnormal scales. Neither path
  scans scales during a GEMM. The LFM quantizer records the classification of
  the stored fp16 scales as optional `normal_scales` metadata, retained in a
  header-only copy. Older full bundles are classified once before compiling
  prefill; older header-only bundles without metadata use the general path.
  Existing bundles remain readable. IEEE half arithmetic is enabled locally
  only on device-validated v73; other older architectures use integer
  dequantization. The v79 general path isolates each block in a noinline leaf
  so the supported toolchain can schedule its qfloat intrinsics without
  spilling qfloat intermediates. The normal path remains inlined. Exhaustive
  simulator tests exercise the complete helper with the production qfloat
  compiler workaround enabled; v75 has simulator coverage, not device
  qualification.

- **Scalar loops.** When a serial loop ends by storing an independent
  FP32 sigmoid or exponential to a private contiguous array,
  `BatchScalarActivations` can save the inputs there and evaluate 32
  lanes at once. It leaves a scalar tail and preserves loop-carried
  dependencies. A scalar sine or cosine of invariant loads can move
  before a nonempty loop if the loop writes no overlapping buffer.
  `SpecializeScalarBounds` checks up to two invariant bounds once
  before a small pair of nested loops. If either fails, the original
  loop still guards every read and write.

- **Packing image patches.** On v73, v75 and v79, `PatchGather` uses HVX
  shuffles to pack a CHW image into a matrix with one row per `P × P`
  patch. Use a single `T.Parallel` map in output order, with patch rows
  and columns first, then channels and pixels within each patch.

  ```python
  rows, cols = height // P, width // P
  for gy, gx, c, y, x in T.Parallel(rows, cols, C, P, P):
      patches[gy * cols + gx, c * P * P + y * P + x] = image[c, gy * P + y, gx * P + x]
  ```

  Reordering the axes or making an outer axis serial prevents the match.
  Use distinct dense `T.alloc_shared` buffers of the same type. Both image
  dimensions must be multiples of `P` and each image row must span at least
  128 bytes. Supported sides are 8 and 16 for FP32, 8, 16 and 32 for FP16,
  and 16 and 32 for signed or unsigned bytes. If the last group falls
  short of 128 bytes, it ends at the right edge and rewrites overlapping
  patches with identical values. Partial maps, offsets and fused arithmetic
  keep their usual lowering. FP32 rows of 32 elements already vectorize.

- **Interleaved fields.** For FP16 and FP32, a fixed zero-based serial or
  unrolled loop can read fields with a stride of 2, 3 or 4 and write
  contiguous arrays, or write all fields of an interleaved destination
  in order. For example, `y[2*i] = x[2*i+1]` and `y[2*i+1] = x[2*i]`
  exchange each pair. On 128-byte HVX, `InterleavedGroups` lowers these
  loops to register loads, lane permutations and stores. Only the live
  prefix of the last register is written. A loop needs at least eight
  iterations. Sources and destinations must be independent. Aliasing,
  indirect addressing, conditional stores and incomplete destination
  groups keep their previous lowering.
  A loop that packs two, three or four contiguous int32 or uint32
  sources directly into an interleaved destination can use the same
  register permutations. The shuffle preserves every bit. Arithmetic
  on the words and strided word sources keep their original loops.

- **Widening products.** In a 128-lane map, cast byte loads and a
  broadcast byte coefficient to the result type before multiplying.
  For example, write `T.Cast("int32", x[i]) * T.Cast("int32", w[0])`
  for a term in a sum. After vectorization, `WideningProducts` keeps
  up to eight such terms and an optional initial value in even and odd
  lanes until the final shuffle. Signed and unsigned bytes can mix.
  Halfword sums wrap at 16 bits. Word sums accumulate directly in 32
  bits. Wider coefficients need a provable byte range. Without a seed,
  a uint16 sum starting with an unsigned byte product can use a plain
  widening multiply. For exactly four unsigned byte products without a
  seed, Hexagon pairs the coefficients and uses `vmpa` and `vmpaacc`.
  Each pair contributes to the same wrapping uint16 sum.
  For uint16 lanes, `(x >> 1) + (x & 1)` rounds a
  half up without wrapping at 65535. It uses a rounded average with zero.
  If two FP16 windows each repeat a value for the same 8, 16, 32 or 64
  consecutive lanes of a 64- or 128-lane map, the product can be
  computed on the short windows and then expanded with one lookup.
  Each window whose starting offset is a multiple of its length needs
  just one register load and a rotation. Other windows keep a check
  for crossing a register boundary. Two aligned windows starting in
  the same lane with a common scalar multiplier can share the scale
  across a register before rotating and repeating the products.
  For 64 or 128 lanes of `T.Cast("float32", a[i]) * T.Cast("float32", b[i])`
  with half inputs, v73/v75 can accumulate directly into a float sum.
  A finite half product is exactly representable in float. On v79 the
  product must first become IEEE float, before reordering the lanes or
  spilling them. A shuffle of QFloat values can lose the extended
  state, even for zero products.
  A private FP32 sum updated in complete 64-lane groups can stay in the
  widening multiply's even and odd registers across iterations. Constant
  fills and copies between private arrays preserve the order. The first
  load of a nonuniform seed splits its lanes and readers outside the
  group interleave them again. Scalar writes, masked updates, unaligned
  groups and pointers passed to other operations keep the usual order.
- **Mixed precision in a 32-lane map.** An FP16 temporary between FP32
  operations fills only half an HVX register. On v79, Hexagon Clang 19 can
  fold a widening cast into a following multiply and select the unused
  half of the shuffled product. A map such as
  `T.exp(T.Cast("float32", T.Cast("float16", x)) * T.float32(0.125))`
  can then produce a constant across distinct lanes. The `vec_type`
  conversion in `common.h` places the 32 live halfwords in even lanes
  and widens them before the multiply. Full-register casts keep their
  existing lowering. When a map applies vector math to the FP16
  temporary directly, the math wrapper pads it to a full register and
  returns only its 32 live lanes on both targets.
- **Crouton conversions and arithmetic.** On v73/v75, unscaled half-to-float
  copies, reduction inputs, and unscaled float epilogues use exact widening.
  Scoped native IEEE conversion helpers also pack float-to-half activations
  with round-to-nearest-even, preserving signed zero and infinity. NaNs remain
  NaNs; their payloads and floating-point exception flags are not part of the
  conversion contract. Scaling and
  accumulation remain qfloat arithmetic: this includes the scaled float
  epilogue and the half row/tile add and multiply paths. These are approximate
  arithmetic operations, not an exact IEEE GEMM contract. HMX already rounds
  its output to half; blockscaled GEMM tests check the combined result against
  fp64 with `rtol=4e-3`, `atol=4e-3 * max(abs(reference))`. The separate Q4
  dequantization contract above is exact and does not inherit that tolerance.

- **Each tile program owns a managed DMA queue.** An explicit `T.dma_copy`
  lowers to one or more `hexagon_dma_submit` calls followed by one
  `hexagon_dma_commit`, forming a single group. `T.dma_wait(n)` completes the
  oldest groups until at most n remain pending; `T.dma_wait(0)` completes all
  groups. The queue and its descriptors live on the executing thread's stack,
  including in worker-pool kernels.

  `PlanDMAQueue` bounds the descriptors and groups kept in flight and declares
  the queue at tile-program entry. It rejects schedules it cannot bound or that
  require more than 256 descriptors or 256 groups. Bounded loops need not wait
  in every iteration. The queue is drained when the tile program exits.

- **DMA scheduling can be manual or compiler-generated.** Explicit `T.dma_copy`
  uses a manual schedule. Eligible `T.copy` operations in `T.Pipelined` use
  compiler-generated DMA scheduling, as shown by
  [`example_gemm.py`](../examples/hexagon/example_gemm.py). Panel-layout `T.copy`
  also uses DMA outside a pipeline, followed by an immediate wait. Ordinary
  row-major copies outside a pipeline use synchronous copy lowering; Crouton
  packing and unpacking use `tl_crouton_copy`.

  A PrimFunc cannot combine explicit `T.dma_copy` with a software-pipeline-annotated
  loop, even when they occur in separate loops. Explicit DMA submissions must
  stay outside parallel and vectorized loops; those loops may still perform
  computation.

- **DMA regions are checked during lowering.** Regions must have matching scalar
  dtypes, positive static extents and strides, unit innermost stride, and provable
  bounds. Unsupported copies fail lowering.

  For v73, v75 and v79, codegen specializes a managed queue with valid constant capacities
  (1–256 descriptors and groups)
  when every submission is a proven load (direction 0 or 3). Cached sources
  still receive their original writeback; only the unreachable store-completion
  path is omitted from wait and destructor drain. Stores, dynamic directions,
  nested queues, opaque calls and imported C retain generic completion. Raw and
  handwritten contexts also keep the generic default. A normal Session applies
  the imported-C fallback to its complete kernel list; explicitly supplied raw
  generated sources remain the caller's responsibility. This does not change the
  queue capacities, polling, error handling or ownership requirements.

- **The HMX accumulator can't be preloaded and outputs fp16 only.** So **K is not the
  pipeline axis** — you reduce the whole inner-K for an output tile in one `mxclracc`
  sequence; outer-loop / `clear_accum=False` accumulation lives in HVX/VTCM (decompose
  into an overwrite-gemm-to-temp + HVX add — this is how flash attention works).

- **HMX operands have role-specific alignment.** Activation and output need 2048-byte
  VTCM alignment, weight needs 128 bytes, and the scale/bias config block needs 256
  bytes. The shared-memory planner propagates each requirement from the corresponding
  HMX intrinsic operand. Every 32x32 FP16 output tile is itself 2048 bytes, so `T.gemm`
  can advance between native C tiles and store directly without an HVX staging copy.

- **Param-order ABI bug (subtle, was silent).** `SplitHostDevice::SortDeviceParams`
  orders device-kernel params *alphabetically*; correct for GPU (the host wrapper
  reorders args) but the Hexagon FastRPC skel calls the kernel **directly by position**
  in declaration order. Fix: the Hexagon pass `KeepKernelParams`, right after
  `SplitHostDevice`, gives the kernel every host parameter in the host's order. *Lesson: validate
  with non-alphabetical param names + non-square shapes, or symmetry hides the bug.*

- **VTCM is one arena per tile program.** `MergeSharedMemoryAllocations` lays out a
  tile program's shared buffers in one allocation and reuses the space of buffers
  whose lifetimes do not overlap. A DMA source or destination remains live through
  the wait that completes its transfer. Its storage can be reused only after both
  that wait and its final use. The codegen binds the arena to the VTCM base and
  publishes `tl_vtcm_shared_high_water` for embedding/export capacity checks. Under the worker
  pool, `tl_parallel_for` gives every worker its own slice and runs no more workers
  than slices fit in the grant. For a known target `vtcm-capacity`,
  `VerifyVTCMArena` budgets the aligned `global.vtcm` buffers plus one aligned
  worker slice for an ordinary grid, which may run in batches. A grid using
  `T.sync_grid()` instead needs one slice for each of its actual programs,
  all at once. An unknown target capacity leaves the size check to the runtime;
  a known compile-time budget does not replace the check of the actual grant.
  HMX atoms and Crouton copies use explicit shared buffers; there is no hidden
  top-down GEMM scratch allocation.

- **The programs of a launch can share VTCM** (`T.alloc_global(shape, dtype,
  scope="global.vtcm")`). The scope is TVM's Hexagon one: device-global memory
  placed in VTCM. Such a buffer is one allocation for all the programs; HMX
  reads it like a shared buffer, and copies and DMA reach it. Programs that run
  together (`T.sync_grid()`) exchange data through it without going through DDR,
  for example the activations of a GEMM split across workers by output columns,
  which every worker multiplies.
  - **Placement.** `MaterializeGrid` keeps the allocation outside the programs.
    The codegen lays the kernel's `global.vtcm` buffers out from the VTCM base,
    whole HMX tiles each, and binds them before the worker loop. Its lambda binds
    them again at its entry, each a pointer of its own (`tl_exclusive`), as it does
    the kernel's arguments.
  - **Arenas.** The programs' arenas start after these buffers.
  - **Capacity.** `VerifyVTCMArena` counts the buffers with the arenas.

- **VTCM and HMX are taken per run.** They form one cached `HAP_compute_res`
  context per DSP process, which the skel's `_open` creates (`vtcm.h`). Each run
  takes it and gives it back when it ends (`tl_hexagon_run_kernel`), so the
  processes of a session take turns. The region keeps its address throughout. An
  uncontended release and acquire costs about 5 µs on the upstream-tested v79.
  Resident DDR, workers, and DSP power votes stay alive across calls; grants are
  released only after the kernel has joined its workers and drained DMA. This
  does not preempt a long kernel or promise a release-callback deadline. A Session with
  a `cooperative=True` kernel opens the context with a release callback instead, and
  its cooperative kernels give it back at their next checkpoint when asked (§6).
  The initial take waits up to 1 s. The BSP's legacy resource-attribute initializer
  option (`TILELANG_HEXAGON_LEGACY_COMPUTE_RES`) remains independent.
  Multi-process sessions run on Android's default cDSP domain, whose further
  sessions the agent reserves (`FASTRPC_RESERVE_NEW_SESSION`), and on the SA8650
  Linux BSP, whose `libcdsprpc` has no reservation request. For process p on
  Linux, k counts earlier processes on the same domain. The first process
  uses that domain's default URI. For k > 0 the agent adds `&_session=k` to
  the URI and maps buffers into the extended domain `domain | k << 16`.
  Android multi-process Sessions on other domains fail before building.

- **The worker pool follows the reported HW/HVX capacity.** Its workers run
  pack/unpack/softmax/copies in parallel within the cached limit described above;
  the one HMX MAC is serialized by a
  `memw_locked` spinlock around the accumulator sequence. Workers normally take
  turns per output tile to overlap vector epilogues. A direct FP16 `T.gemm`
  overwriting Crouton tiles can hold the lock once per call, since there is
  no vector epilogue. This applies to static whole tiles with at least 512
  output columns, 32 to 64 output tiles and at most 2²⁴ multiply-adds.
  Run-time row counts retain the per-tile lock. Each HMX-using pool thread
  enables HMX via `HAP_compute_res_hmx_lock2(SHARED)` around its tile programs.
  This is **keyed on thread id** so the execution thread, already enabled by the
  active resource scope, does not double-enable. The pool is
  **persistent** (spawned once, blocks on semaphores) so per-call spawn doesn't
  dominate tiny ops. *Never `qurt_hvx_lock`* — just never spawn more workers than HVX
  contexts, and QuRT assigns them implicitly (the htp-ops-lib pattern).

- **The grid is a loop, so allocations escape it.** `StorageRewrite` hoists buffers
  out of the grid loops to function scope. `MaterializeGrid` sinks every buffer that
  only the tile program uses back into it; without that, the workers of a
  `num_workers` kernel would share one copy.

- **Three of hexagon-clang 19's passes are off** in every skel's build (`fastrpc.py`):
  - its rewrite of qfloat spills and refills after register allocation
    (`--disable-handle-qfp`), which corrupted spilled qf32 registers (an HVX GEMM's
    accumulators turned NaN);
  - HexagonGenInsert (`-hexagon-insert=false`), which forms scalar bit-field inserts
    and ran for over 30 minutes on one LFM3 decode megakernel that compiles in a
    minute without it (#221);
  - HexagonOptShuffleVector (`-hexagon-opt-shuffvec=false`), which moves shuffles
    through vector arithmetic and aborted on rounded products of uint8 vectors.

  To see which pass a slow compile is in, send the compiler `SIGABRT`: its crash
  handler prints the pass and function it was running.

---

## 8. Extending the backend (a recipe for the next developer)

- **Add a tile-op** (e.g. a reduction): add `src/hexagon/op/<op>.cc` with a C++ impl
  matching `TargetIsHexagon` (reuse the CPU lowering if it auto-vectorizes onto HVX);
  add it to the CMake GLOB (touch `CMakeLists.txt` to force re-glob).
- **Add a hardware recipe** (e.g. a new HMX kernel): put the C in
  `tl_templates/hexagon/*.h`, declare a builtin for it (`src/hexagon/op/builtin.h`),
  and give its codegen row the function and the header: a kernel that calls it
  includes the header, and declares HMX use (`TL_HEXAGON_USES_HMX`) when the row
  says so, which the skel's session then acquires.
- **Make it idiomatic** (a tile-op instead of `call_extern`): register a
  `GemmBase`-style impl + `register_gemm_impl` (see `gemm_hmx.py`), so `T.gemm` lowers
  to it directly.
- **Surface a device-side failure** (VTCM/HMX unavailable, an unmet precondition):
  the generated kernel entry returns an `int32` status — `TL_OK` / `TL_ERR_VTCM` /
  `TL_ERR_HMX` / `TL_ERR_DMA` / `TL_ERR_GRID` / `TL_ERR_RESOURCE`
  (`tl_templates/hexagon/common.h`). In a `num_workers` kernel each tile
  program returns its code, and `tl_parallel_for` returns the lowest failing worker's. The
  FastRPC skel maps a nonzero kernel status to `KERNEL_STATUS_BASE + status`
  (`0x1000 + TL_ERR_*`). The host raises an error; the failed kernel may already have
  modified resident output or state. The codegen emits the `return`s; a new recipe
  that can fail should return a nonzero code rather than fault or skip silently.
- **Validate** with `tilelang.compile` + a small torch reference (the `test_*.py`
  pattern). A compiled kernel is a session of one (below). Measure host wall time
  separately from ARM FastRPC time: the ADB or SSH round trip depends on the
  transport and device. Agent replies combine their header and payload to avoid
  a delayed ACK between small writes.
- **JIT tensor arguments.** Pass PyTorch tensors and NumPy arrays with the kernel
  parameter's dtype. NumPy values use little-endian storage. For a signed `int8`
  panel, pass `pack_panel(weights, 8).view(torch.int8)`. Packed `int4` and
  `uint4` inputs take two values per byte. Pass raw bytes to supply a physical
  buffer directly.
  Both eager JIT and `tilelang.compile` copy a supplied
  writable PyTorch tensor back into its original view after the kernel succeeds.
  Supply `None` or omit the designated `out_idx` arguments to receive newly
  allocated outputs. Supplying every output returns `None`. Kernels can read the
  initial values of supplied outputs. Writable views must have distinct elements
  and separate address ranges from other inline arguments.
### Sessions

`tilelang.hexagon.runtime.session.Session` builds several kernels into one
skel and runs them through one agent. Each DSP process loads the skel and
has its own FastRPC handle and persistent worker pool. Each kernel lowers
with its own pass configs (`T.annotate_pass_configs`), so prefill can use
fast math while decode keeps its arithmetic. The disk cache under
`$TILELANG_CACHE_DIR/hexagon_lowered` keys the generated sources by kernel
script, target, pass configs and compiler (version, libraries and Python
sources). For example, the LFM2 decode took 36 s to lower and 2 s to
retrieve from the cache.

- **Connection ownership.** One control socket owns the resident agent.
  On EOF or a truncated request the agent cleans up its buffers and FastRPC
  handles and exits. This includes legacy Linux ADB where shell stdin may
  remain open. An executing synchronous FastRPC call must return before
  the agent can observe EOF. Before the first control connection the
  agent waits at most `ready_timeout` seconds (30 by default). Each Session
  uses a private device directory, including concurrent Android sessions.
  An interrupted or failed wire exchange closes the Session and invalidates
  its buffers. A complete kernel-error reply remains recoverable.
  No partial exchange is retried on the same stream.
- **Resources.** Each invocation takes the process's cached VTCM/HMX
  context and gives it back on the execution thread after the workers
  finish, including on kernel errors. DSP power votes, execution threads,
  the worker pool and resident DDR retain their Session lifetime. The
  context keeps its VTCM address across runs but may lose the contents.
  Within a run, a cooperative kernel can yield the context at a checkpoint
  on a pending release request, then reacquire it and restore its VTCM.
- **Resident buffers.** By default a resident `DeviceBuffer` is CPU-uncached rpcmem,
  mapped once in each named process (`fastrpc_mmap` with `FASTRPC_MAP_FD`).
  Kernels reach it by fd (`HAP_mmap_get`, resolved once). The host can write
  a buffer or have the agent load a byte range from a device file (512 MB
  in 0.12 s on the phone). Large buffers can fragment the address space.
  On v79 seven 512 MiB buffers map. LFM3-1.7B maps 3.5 GB of weights by
  allocating the largest tensors first. Before a host write, each mapping
  process flushes and invalidates the affected lines. Before a host read,
  each writes its cached data back.
- **Arguments.** An ordinary kernel call accepts a resident `DeviceBuffer`,
  an inline tensor, or a by-value int32, uint32 or float32 scalar. A uint32
  accepts Python integers from 0 through 2³² − 1. The host converts a Python
  coefficient to fp32 and sends its bits, including signed zero, in one
  wire word. Pipeline stages accept constant coefficients too.
  `Session.STEP` requires an integer parameter.
- **Imported C.** By default the Session compiles all kernels in one C++
  translation unit. Include guards can share static state across kernels.
  Use `Session(kernels, isolate_imports=True)` to compile each kernel
  with C imports in its own translation unit. Static variables become local
  to that unit. Public symbols follow C++ linkage, and the kernels share
  the Session's DSP resources. `Session.of_lowered` accepts the same option
  with sources from `lower_kernels`.
- **FastRPC latency.** Pass `rpc_pm_qos=True` to `Session` or
  `Session.of_lowered` to request a 100 µs CPU wake-up latency target
  on each handle. The agent releases these requests at shutdown. This
  can reduce delays returning from a DSP call by limiting CPU sleep
  states. It can increase power consumption. It does not poll the CPU
  or guarantee a return time. The default leaves the driver policy
  untouched. An unavailable or rejected request fails Session startup.

#### Domains and process indices

Both `Session` and `Session.of_lowered` accept `processes` (default 1).
Use `domain=d` for all processes, or `domains=[...]` with exactly one entry
per process. The default is `TILELANG_HEXAGON_DOMAIN` (3). Each domain
supports up to four processes. Android requires domain 3 for multiple
processes. Mixed-domain Sessions use domains 3 and 4 on SA8650 Linux.

```python
from tilelang.hexagon.runtime.session import Session

s = Session(kernels, processes=3, domains=[3, 4, 3])
shared = s.buffer(nbytes, processes=[0, 1])
private = s.buffer(nbytes, processes=[2])
```

Here process indices 0 and 2 select different user protection domains
(PDs) on cDSP0. Process 1 runs on cDSP1. Kernel calls, pipeline stages and
buffer mappings use these **process indices**. Each PD has its own 4 GiB
address space. The cDSPs have independent VTCM and caches. The agent maps
the same file descriptor (fd) for `shared` into both named PDs. Omit the
buffer's `processes` argument to map it into all PDs.

`s.domains` records the placement in process order. `s.domain` and
`s.worker_capacity` refer to process 0. `s.worker_capacity_for(p)` caches
the capacity for process *p* and `s.worker_capacities` queries every PD.
Serialize all calls on one Session, including buffer operations. For
independent callers on different cDSPs, open one Session per domain.

#### Pipeline steps and turns

`s.pipeline(stages, steps)` sends one schedule to the agent. A step executes
all stages in list order by default. Each ordinary stage is a
`(kernel, process, args)` triple and invokes the kernel once per step.
A process may appear in several stages. The agent makes **one pipeline
FastRPC per participating process** for all its stages and steps. Each
invocation still acquires and releases the process's VTCM/HMX resources.

```python
produce, consume = s.kernels[:2]
s.pipeline([(produce, 0, [shared, s.STEP]), (consume, 1, [shared, s.STEP])], steps=64)
```

For kernels taking a shared buffer and an integer index, this runs 128
kernel invocations in 64 steps and two pipeline FastRPCs. Pass every
argument explicitly as a device buffer or scalar. `s.STEP` starts at
zero on each call. `s.STEP + k` continues indexing at *k*. The encoded
local schedule is limited to 1 MiB per process. Use DMA for data passed
between PDs. Mark payloads accessed only by DMA with `T.annotate_dma_only`
and finish the writes before handoff. Ordering the kernels alone does
not make ordinary cached accesses coherent.

On AArch64 Linux v73, a dedicated resident allocation can also skip the
DSP cache RPCs on host reads and writes. Give the same declaration when
exporting it as a named view in an offline Session.

```python
pixels = s.buffer(64 * 1024, dma_only=True)
# For an OfflineSession that exposes this allocation to a native client
s.view("pixels", pixels, dma_only=True)
```

Every DSP parameter that receives this allocation needs a compiler-checked
`T.annotate_dma_only` declaration. Finish the DMA before handing the data
to another process or the host. A buffer or a slice passed to a kernel
must start and end on 128-byte boundaries. A named view owns the entire
allocation exclusively. A second view, a different flag on the view,
streaming, a control buffer, a pipeline word and `Publish` are all rejected.

The agent uses cached ARM memory for this allocation. It cleans and
invalidates ARM data lines to the point of coherency and completes the
maintenance with a barrier after writes and before reads. Partial writes
first acquire the previous contents of the affected lines. A native fill
or write releases its borrowed bytes before the next request executes.
The live Session and the embedded client both serialize host and DSP
access. On v79 keep the default synchronization. An explicit request for
`dma_only=True` there fails at allocation.

For strict turns, the global turn number is
`step * stage_count + stage_index`. A single resident stage skips the
turn page and uses no slot for it in the DSP's 256-entry address table.
Strict pipelines with multiple participating processes use one shared
4 KiB page and one slot per PD. The Linux v73 IOVA recycler also uses
this page, even with just one PD. Gang and ring scheduling uses a
separate control buffer.

A waiter polls with `pause(#255)` for 512 misses, then requests
`QURT_TIMER_MIN_DURATION` (100 µs on the tested SDK) between polls.
Shorter sleep requests can return immediately and starve the active
grid when several PDs share a cDSP. In a mixed-domain Session with
multiple participants, or during Linux v73 IOVA recycling, a strict peer
wait has a 30-second DSP deadline. Same-domain resident turns have no
per-turn deadline. If an RPC fails before DSP entry, its caller signals
peers on a separate abort line that a finishing stage cannot overwrite.

The agent watches the entire call for all multi-participant pipelines,
dynamic calls and calls using the recycler. Within the default 600-second Session
timeout it reserves five seconds for cleanup after abort and one second
for the reply. If a FastRPC caller still has not returned by the end of
cleanup, the agent exits with status 124. A timeout cannot preempt a
kernel or driver. Treat a timeout or lost connection as unknown DSP
state and confirm recovery before further work.

`s.last_run_seconds()` reports the agent's elapsed time for the last
execution. For a pipeline this includes launching and joining the callers,
their concurrent FastRPCs, any IOVA service and the final drain of events.
It excludes the host round
trip and setup such as initializing the turn page. The
[Qwen3 runner](../examples/hexagon/llm/docs/placements.md#kernel-invocations-pipeline-steps-and-agent-calls)
in [`engine/runtime/stages.py`](../examples/hexagon/llm/engine/runtime/stages.py)
sums those times when it splits a long run across calls. For scale, an
ordinary phone call with resident arguments took about 2.4 ms from the
host, including 0.25–0.4 ms in FastRPC.

##### Stopping a pipeline from a kernel

Pass `dynamic=True` to let a kernel finish the current pipeline step and
stop. For example, a kernel receiving `s.STEP` as `step` can request a stop
on its fourth invocation.

```python
# Inside the kernel, with worker index w
if w == 0 and step == 3:
    T.evaluate(T.call_extern("int32", "tl_sched_stop"))
```

```python
result = s.pipeline([(decide, 0, [s.STEP]), (save, 1, [out, s.STEP])], 64, dynamic=True)
assert result.steps == 4 and result.stopped
```

`save` still runs for step 3. The first dynamic call allocates one shared
64 KiB resident buffer, using one of the Session's 256 handles until close.
Each dynamic call resets the requests. The helper returns zero, including
for repeated calls from several workers. The earliest requested end step
wins across processes. In a direct call or an ordinary pipeline the helper
returns a nonzero value and has no effect.

Every pipeline returns `PipelineResult(steps, stopped, cancelled=False)`.
The count includes
the requesting step and starts from zero on each call, independently of
any `s.STEP + k` argument offset. A request on the last step sets
`stopped=True` even though the count reaches the requested length.
Without a request the result is `(steps, False, False)`, including `(0, False, False)`
for zero steps. Kernel, mapping and IOVA failures still raise errors.

Strict turns and strict gang schedules start no later step. All members
of an admitted gang must still participate in its barriers. With overlapped
steps, a producer can be ahead of the requesting stage. Later ring stages
already admitted when the request becomes visible can finish. Their
outputs are unspecified. Consume only the first `result.steps` steps.

With prefetch enabled, a dynamic strict schedule can map the next
step's streamed buffers while the current step's last local kernel runs.
If a stop skips that step, the scheduler retires the unused mappings
and drains any pending IOVA releases before returning. Dynamic rings
always map buffers inline at stage admission.

##### Conditional stages and scalar arguments from device memory

Use `s.Word(buffer, offset)` to read a resident int32 at a stage boundary.
The byte offset is relative to the buffer view, must be a multiple of four,
and must leave four bytes in the view. Map the buffer in each process that
reads it, including both members of a guarded gang. Use a separate buffer
from `control=`. A streamed buffer has no guaranteed mapping at this point.

For example, let `produce` write `step % 2` at byte 0 and a position at
byte 8 on every step. The two stages on process 1 alternate. Both receive
the position through an ordinary `T.int32` parameter.

```python
state = s.buffer(128, processes=[0, 1])
flag = s.Word(state, 0)
position = s.Word(state, 8)
result = s.pipeline(
    [
        (produce, 0, [state, s.STEP]),
        s.Stage((odd, 1, [out_a, position]), when=flag),
        s.Stage((even, 1, [out_b, position]), unless=flag),
    ],
    steps=32,
)
```

`when=` runs the stage on a nonzero value, and `unless=` runs it on
zero. Choose at most one. The default `ring_depth=0` means the stage
has no outgoing ring. A guard or word argument enables dynamic
scheduling. The scheduler checks dependencies, stop and cancellation,
then invalidates and reads each word before gang admission, mapping or
dispatch. Word arguments supply the 32-bit pattern to an int32 or uint32
scalar parameter without changing the kernel signature.

A skipped stage still advances the turn or publishes its completion
counter. Gang members each evaluate the same guard and both skip the
rendezvous and join when it is false. A skipped stage starts no mappings
and dispatches no kernel. An earlier prefetch can already have mapped its
streamed buffers. Retirement keeps mappings needed by the next local
stage and releases the rest, respecting writable handoffs.

**Order the writes before the reads.** Kernel writers must use DMA into
a buffer marked with `T.annotate_dma_only` and finish the DMA before
publishing completion. Keep the word stable until all readers have consumed
it. The Session cannot infer which stages write which words.

- In strict order, the writer may be an earlier stage of this step or
  any stage of an earlier step.
- With edge dependencies, the writer must be on the reader's predecessor
  chain.
- With a ring, use only a predecessor in the same step. A later producer
  can otherwise overwrite a shared word while a consumer is still reading
  it. Protect reuse with a dependency or use a depth of one.

To inspect the reads, pass `debug_words=True, on_event=events.append`
with an empty list `events`. For each stage, each participating process
emits the raw guard value first, then the indirect scalar values in
argument order, even on a skip. The reserved event tags are
`s.GUARD_TAG` (−2147483648) and `s.WORD_TAG` (−2147483647). Compare
records by step, stage and process to check that gang members agree.

##### Events and cancellation

Use one worker per process to emit events. Each call to `tl_sched_emit`
appends a record, even if the tag and value repeat. Both fields are signed
32-bit integers. A long kernel may also poll for cancellation. All members
must still reach any required barriers and finish outstanding DMA.

```python
if w == 0:
    T.evaluate(T.call_extern("int32", "tl_sched_emit", tag, value))
if T.call_extern("int32", "tl_sched_cancelled") != 0:
    # Skip optional work here.
    ...
```

Passing `on_event` enables dynamic scheduling. The callback runs synchronously
on the calling thread. Each `PipelineEvent(process, step, stage, tag, value)`
uses zero-based indices and the global stage number. A process's events stay
in order. Events from different processes can interleave.

```python
def receive(event):
    print(event.process, event.step, event.stage, event.tag, event.value)
    return event.tag == 7 and event.value == eos


result = s.pipeline(stages, 64, on_event=receive)
```

A truthy return sends one cancellation request. Callbacks continue until
the last event. If a callback raises, the host requests cancellation,
drains the remaining frames without invoking it again, then re-raises the
exception. The Session remains usable after a complete reply. Avoid using
the same Session inside a callback. With `dynamic=True` and no callback,
the host drains and discards events.

At admission, after dependencies are satisfied, a process checks the
participating processes' stop lines and the cancel line. The first process
to observe cancellation requests a stop after its current step. A wait
checks only the stop lines, so the step can finish. The earliest bound wins,
with the same allowance for already admitted ring stages as a kernel stop.
`cancelled` means the agent observed cancellation. A request after the last
step starts can set this flag alone. A request arriving after the final
drain is ignored.

For strict schedules, budget for transport latency plus up to one step
to act on cancellation. With events streaming every 5 ms, adb forwarding
on the tested phone added about 10–20 ms. On the board's TCP path,
cancellation took at most one extra step in the same probes.

Each process owns a 4 KiB ring of 256 records on the scheduling page.
`tl_sched_emit` returns zero after publishing a record. It waits for space
when the ring fills. After five seconds a blocked emit fails and aborts
the call, even if the kernel ignores its return value. Outside a dynamic
dispatch, emit returns nonzero and the cancellation query returns zero.
One agent thread forwards events, checks for cancellation and services
any IOVA requests. Socket backpressure can fill the rings. Event traffic
does not extend the call deadline.

While a dynamic call is running, the service thread polls every 20 µs and
spins in between. Sleeping causes periodic wakeups that slow memory-bound
DSP kernels on v79, and calling `sched_yield()` in a loop slows them on
SA8650. The thread can use a full CPU core. The agent tries to pin this
thread to a lowest-capacity allowed CPU, using maximum frequency when
capacity is unavailable. Set either option on the host before opening
the Session.

- `TL_HEXAGON_SERVICE_POLL=sleep` restores the unpinned 20 µs idle sleep.
- `TL_HEXAGON_SERVICE_POLL=unpinned` keeps spinning and disables pinning.

Dynamic replies use little-endian frames. An event frame has a `<BBH`
header (type 1, process, count) and 1–256 `<IIii` records (step, stage,
tag, value). After all callers return, the agent drains remaining events
and joins the service thread before sending the `<BBIB` final frame
(type 0, status, steps, flags). Flag bit 0 means stopped and bit 1 means
cancelled. The host sends cancellation as one byte (op 19) with no reply.
Ordinary pipelines keep their one-byte status reply.

#### Streamed buffers

`s.buffer(nbytes, streamed=True)` allocates zeroed, CPU-uncached rpcmem
for the lifetime of the allocation. Pass it to `s.pipeline`. Direct kernel
calls and `run_sequence` require resident device buffers. Host reads,
writes and file loads work between calls. A streamed buffer is read-only
on the DSP by default. Use `streamed=True, writable=True`
for **every** DSP write, including in-place updates that the kernel
signature does not describe. Both resident and streamed allocations
share the agent's 256 buffer handles. Each must be smaller than 2 GiB.
Views share a handle. Kernel arguments must start at a 128-byte boundary
and cover the parameter's static extent.

The default `streamed_budget` is 512 MiB per process, separate from
resident buffers and runtime overhead. For each process, the host checks
the union of the current and next **local** stage's streamed allocations.
A repeated allocation counts once at full size even if the stages use
different views. Include the last-to-first pair when there is another
step. For example, three stages using distinct 100, 200 and 300 MiB
buffers on one process need a 500 MiB budget. To stream part of a larger
tensor at a time, put each part in its own allocation.

Outside Linux v73, the agent registers the fd once per named process
with `FASTRPC_MAP_FD_DELAYED`. The skel maps whole fds from offset zero
with `HAP_mmap2` on v79 or `HAP_mmap` on v73. By default a QuRT helper
maps missing buffers for the next local stage while the current kernel
runs. Set `prefetch=False` on the Session or a pipeline call to map
inline. Both modes check the same adjacent pairs.

After workers and DMA finish, the skel retires mappings that the next
local stage will not need. A process handing off to a peer retires
writable mappings used by the current stage even if it needs them again
on its next turn. Gang and ring schedules do this at each stage.
A successful call retires all remaining streamed DSP mappings before
returning. A mapping failure aborts the pipeline and closes the Session.

##### Release and quarantine

Streamed `free()` and normal Session shutdown with live streamed buffers
wait for an acknowledgement. For persistent registrations, the agent
confirms DSP release in each PD before unregistering that PD's mapping.
If release, unregistration or allocation rollback cannot be confirmed,
the agent quarantines the entire allocation. It stops accepting calls,
closes the PDs and leaves that storage for process exit. It cannot free
the memory or reuse the buffer slot while a mapping may still be live.
The client invalidates the Session and its buffer views. A confirmed
rollback leaves the Session usable.

##### Cache maintenance at retirement

Each PD invalidates the zero-filled allocation on first use. Host writes
and file loads mark the span of changed bytes for invalidation on the
next map. This applies to writable buffers too, since clean lines can
outlive a mapping. Unchanged read-only weights need no repeated flush.

The default for a writable mapping is to flush and invalidate the
whole allocation before unmapping. For a buffer private to one process,
one worker can declare the allocation's cached accesses once per
invocation through `T.call_extern`.

```python
if w == 0:
    T.evaluate(T.call_extern("void", "tl_stream_cache_range", cache.data, offset, size, stride))
```

Use the **allocation base**. All sizes and offsets are bytes. In every
`stride` bytes, the interval `[offset, offset + size)` must cover every
cached read and write by every worker and view. The stride must divide
the allocation size and the interval must be nonempty and fit in the
stride. DMA reads can extend beyond it. Omit the declaration for DMA
writes outside it. The caller is responsible for coverage.

The skel honors ranges only for a successful pipeline dispatch with
one participating process and one use of that mapping. Retained mappings,
failed dispatches and missing, duplicate or invalid declarations use
whole-buffer maintenance. For example, Qwen3 v79 decode declares the
new token's tile in each K head and V panel. Prefill uses the default.

##### SA8650 IOVA recycling

On Linux v73 the driver retains the I/O virtual address (IOVA) after
`HAP_munmap`. An agent service thread registers each streamed fd on
demand with `FASTRPC_MAP_FD_DELAYED`. After the DSP confirms successful
unmap, the agent releases the registration with `fastrpc_munmap`.
A kernel can run during release, but the next map waits for outstanding
release and registration acknowledgements. Each acknowledgement has a
five-second DSP deadline. The agent drains the service before replying.

Both Session constructors accept `iova_budget` in bytes (default 3 GiB
**per domain**). The host rounds each streamed allocation up to 4 KiB,
finds the largest adjacent union per PD and sums these peaks by domain.
An fd shared across PDs counts in each. A grant remains charged until
`fastrpc_munmap` succeeds. A grant still held after the service thread
joins causes quarantine. The agent does not retry an unconfirmed release.

The [LLM planner](../examples/hexagon/llm/docs/placements.md#mapping-budgets)
uses the limits in [`engine/runtime/placement.py`](../examples/hexagon/llm/engine/runtime/placement.py).
It checks a separate 3584 MiB total per FastRPC session on v73, including
resident mappings, alongside the 3960 MiB process VA limit.

For a single PD with 44 stages streaming one 104 MiB allocation per
stage, both `streamed_budget` and `iova_budget` can be `208 << 20`.
Allow headroom for resident mappings, other Sessions and
fragmentation in the same context bank. These checks cannot guarantee
a driver mapping will succeed. On this BSP releasing 512 MiB took about
41 ms, so the cost of recycling can dominate a streamed pipeline.

#### Batches of static pipelines

Use `s.pipeline_batch(items, call_limit_ms=40)` to submit several short
resident pipelines in one request. The agent validates all items first,
then by default joins every participant before starting the next item.
On a Session with `domains=[3, 4]` and kernels taking resident buffers,
two branches can have different lengths.

```python
first, second, other, combine = s.kernels[:4]
left = [(first, 0, [x, tmp]), (second, 0, [tmp, a])]
right = [(other, 1, [y, b])]
result = s.pipeline_batch(
    [
        s.Independent(left, right),
        s.Publish(b),
        [(combine, 0, [a, b, out])],
    ],
    call_limit_ms=40,
)
print(result.item_ns, result.board_wall_ns)
```

Each ordinary item is a list of stages for one pipeline step. It keeps
strict turns and supports gang stages. For gangs the batch uses a single
control buffer sized for the largest gang schedule. Supply a dedicated
`control=` buffer to reuse it across batches. The agent resets it before
each such item. A single-process Session can submit ordinary items too.

`Independent` takes two nonempty lists of triples. Each list runs on one
process, and the processes must be on different cDSPs. Each gets one
FastRPC on its persistent caller. There are **no turns between the lists**.
Never put a cross-list dependency or a gang barrier in these kernels.
Concurrent writes must own disjoint cache lines. A join alone does not
publish cached data. `Publish` writes back the resident view across all
mappings, then invalidates those lines on all processes before proceeding.
This includes any cache lines partly covered by the view. Follow the usual
DMA-only rules for uncached handoffs.

On v73, consecutive kernels that need VTCM or HMX can share one grant
within an independent list. This applies to groups and to ungrouped
pairs with a call limit of at most 40 ms. Each kernel still joins its
workers and drains DMA. The execution thread releases the grant before
a kernel identified as resource-free, on failure, and at the end of
the list, before publishing completion or waiting for the other DSP.
After a failed VTCM release or HMX unlock, subsequent lists on this path
return the resource error before binding even a resource-free kernel.
Close the failed session. Sessions using cooperative resource checkpoints
keep their per-kernel handling.
Use shorter lists when other clients need frequent access to the same
resources. Ordinary pipeline turns retain their per-kernel grants.

For longer independent branches, split each side into bounded RPCs.
With `join=False`, each caller can start its next list as soon as its own
RPC returns. The next item must be another `Independent` with the same
ordered processes. Keep the two branches independent until an item with
`join=True` (the default). For example, submit
`[s.Independent(a0, b0, join=False), s.Independent(a1, b1)]`. This allows
`a1` to overlap `b0` or `b1` to overlap `a0`. A faster branch may have
started later calls by the time a failure on the other branch is known.

On Linux v73, consecutive joined pairs can share one RPC per lane.

```python
group = s.ListGroup(count=2, work_ms=12, timeout_ms=8)
result = s.pipeline_batch(
    [
        s.Independent(a0, b0, group=group),
        s.Independent(a1, b1),
    ],
    call_limit_ms=20,
)
```

Mark only the first pair. Use 2 to 15 joined pairs on the same ordered
processes. The Session reserves a private 4 KiB page for arrivals and
timings, reused across serialized calls. The ARM synchronizes the page
before dispatch, on abort and before reading the results. Both lanes
finish each list and drain its DMA before either starts the next. A short spin is followed by
sleeping polls. Either a kernel failure or a missing peer stops the group.
The error identifies the zero-based **batch item**, including inside a
group. A timeout retires the Session. A kernel already running on the
other lane may finish.

Bind each packet to a view covering its entire access, including any
address arithmetic inside the kernel. The encoder checks the bound views
for overlap between lanes. Concurrent shared inputs must be proven read-only by
lowering. Any exchange needs `T.annotate_dma_only` on both sides and
a list boundary. Keep simultaneous sends and receives in disjoint views.
For example, send in list 0, receive in list 1 and reuse those lines from
list 2. The runtime cannot infer which generation of a packet a reader
intends to consume. Keep cached handoffs outside groups with `Publish`.

Budget `work_ms` for the whole critical path excluding waits, based on
measured upper bounds. Allow 1 to 24 ms of work and 1 to 12 ms of
cumulative peer waiting per lane in `timeout_ms`. Both are integers.
Their sum must fit `call_limit_ms`. This checks declared work at export.
The DSP enforces the peer wait budget. The ARM checks elapsed time
against `call_limit_ms` capped at 40 ms for a group. Leave room there for
dispatch, scheduling and drain. A running kernel cannot be interrupted.

A batch has at most 256 items and 4 MiB of encoded payload. Each local
schedule retains the pipeline's 1 MiB limit. Use resident buffers and
direct scalars. `s.STEP` has the value zero before its optional offset.
Use `pipeline` for streamed mappings, rings, guards and dynamic events.

`PipelineBatchResult.item_ns` contains one interval per item. By default the
agent uses ARM monotonic time including setup and join. Within a list
group the common DSP timer measures each prefix from the earlier start
through the later completion. Intervals are differences of consecutive
prefixes. The final interval includes the remaining ARM wall time for
the group, including dispatch and drain. `board_wall_ns` spans the start of the
first item to the end of the last, including cache work and dispatch gaps.
Both exclude transport, request validation and the reply. At a skipped
join the boundary is the later completion time for that prefix of the
two lists. The last interval includes the actual join. Each caller also
has its own deadline for each RPC.

Choose a positive integer `call_limit_ms` for each complete item. The
agent watches each pipeline launch and checks elapsed time after each
item, including cache operations. This does not preempt a running kernel
or driver. Split work to fit the device budget in advance. On failure the
agent skips later items after the join. It drains the peer even if the
other list failed. A kernel error with a complete reply leaves the Session usable,
but both sides may already have written data. There is no rollback or
automatic replay. On a deadline, RPC failure, cache failure or lost reply,
the Session is retired. The same cleanup rule as for ordinary pipelines
applies to a stuck caller.

#### Resident sequences

`Session.run_sequence` accepts an explicit, finite list
of `Run(kernel, args)` and `Copy(src, dst, nbytes, src_offset=0, dst_offset=0)`
descriptors, imported from `tilelang.hexagon.runtime.session`. It sends the list
in one round trip. The ARM agent invokes FastRPC separately for each Run and
takes/gives the cached VTCM/HMX context for each invocation. The sequence API
does not preempt a long Run or provide a 5 ms scheduling guarantee.
Socket operations, including waiting for the entire sequence's reply,
default to a 600-second timeout. Use `run_sequence(..., timeout=seconds)`
for a longer sequence. The timeout must be finite and positive. A timeout
closes the Session without replaying the list, and the ordinary socket
timeout is restored after a completed sequence.

Each Run targets process 0 and supplies every parameter, using resident buffers
and int32, uint32 or float32 scalars. A Run buffer remains 128-byte aligned and must
contain the kernel's full static extent. Copy uses arbitrary byte offsets
relative to its views, checks cache synchronization in every mapping process, and supports overlap
via `memmove`. No loop, branch, automatic retry, or model logic is implicit.
Both Python and the agent validate the entire list before execution (at most
4096 operations and a 1 MiB encoded payload). Invalid Python descriptors raise
`ValueError` without sending the sequence. `SequenceError` reports the failed
operation index, unsigned `raw_status`, failure stage, and partial result.
`failed_index` is `None` when validation fails for the entire frame, such as a
sequence-level allocation failure. A Run's `raw_status` preserves the FastRPC
return value, including the dispatcher's `0x1000 + TL_ERR_*` encoding of kernel
errors. Even the failed operation may have partial side effects. No effects are
rolled back. Validation failure executes nothing. Transport or
malformed-response errors close the Session because execution may be unknown.

`SequenceResult.runs` gives each attempted Run's operation/kernel indices and
ARM FastRPC nanoseconds. `arm_call_ns_sum` sums these. `board_wall_ns` times
execution of the entire sequence, including Copy and cache maintenance but
excluding validation, allocation, and the host round trip. A failed Run has a
timing entry but is excluded from `completed_operations`. Caller-measured host
wall time also includes encoding, transport, validation, response decoding, and
Python overhead.

Freeing any buffer view invalidates every view of that allocation, even
if the agent later reuses its numeric ID. Closing the Session invalidates
all buffers.

#### Offline Sessions and packages

`tilelang.hexagon.runtime.package.OfflineSession` takes a Session's
arguments and builds the same skel, but contacts no device. It records the
work instead, and `write_package` stores it in a directory from which the
C client below repeats it on the device, without Python.

```python
from tilelang.hexagon.runtime.package import FileSpec, OfflineSession, Param, load_package

path = "/data/local/tmp/model.bin"
with OfflineSession(kernels, files={"weights": FileSpec(path, size)}) as s:
    weights, state = s.buffer(size), s.buffer(4096)
    weights.load(path)
    stages = [(s.kernels[0], 0, [weights, state, s.STEP + Param("first")])]
    s.program("decode", lambda: s.pipeline(stages, Param("steps"), dynamic=True), max_steps=128)
    s.view("state", state)
    s.write_package("model.package", user={"vocab": 64400})

wire = load_package("model.package").programs["decode"].encode(first=0, steps=16)
```

- **Setup.** Allocations, frees, host writes, file loads, kernel calls,
  sequences and fixed pipeline batches are recorded in order, and each must
  succeed when replayed.
  Buffer ids and generations follow the agent's rule, the smallest free id.
  Host writes are stored in `setup.bin`, equal ones once, and become loads
  from it. A load assumes the size declared in `files`, and the package names
  the file so that a client can choose another path. Inline tensors,
  `DeviceBuffer.read` and pipelines outside a program raise.
- **Programs.** `program(name, call)` keeps the one kernel call, pipeline,
  sequence or batch that `call()` makes as request bytes and a list of patches. A
  `Param` stands for a scalar argument, the `k` of `Session.STEP + k` or a
  pipeline's `steps`, and has one type. With variable steps the streamed and
  IOVA budgets are checked as for many steps, or for `max_steps`, which then
  limits the parameter. The schedule page, and a control page when the call
  gives none, stay allocated and join the setup. The whole setup runs before
  any program. Export compares the patched template with the ordinary
  encoder's bytes for extreme and random values and fails on a difference.
- **Batches.** `pipeline_batch` accepts the same static stages, gangs,
  independent lists and publications as a live session, with fixed arguments
  (no `Param`). The agent checks every item before the first launch. Each
  item keeps the exported time limit. A timeout or unsafe RPC failure
  retires the session. The C result gives total and per-item nanoseconds.
- **Worker capacity.** Queries answer `worker_capacity=`, by default 6 on v79
  and 4 on v73. The package records it as each process's requirement.
- **Power.** A session exported with `rpc_pm_qos=True` requests the same
  latency vote on every process at open and releases it at close. A refused
  vote fails the open.
- **Existing code.** Inside `with package.offline(worker_capacity=..., files=...)`,
  `Session(...)` and `Session.of_lowered(...)` open an `OfflineSession`, and
  `device_worker_capacity` answers without a device.
- **Files.** `manifest.json` describes the target, files, setup, programs,
  views and the caller's `user` data. It holds only objects, arrays, strings
  without control characters, 64-bit integers and booleans. `requests.bin`
  holds the request bytes, and the skel keeps its own name. `extra=` adds
  files for the caller's own program, as bytes by name. The directory is
  written aside and renamed into place.

#### Running a package on the device

`write_package(..., executable=True)` also builds `tl_package` for the
package's device, with the toolchain of the Session's agent, and stores it in
the package. Copy the directory and the declared files to the device, then

```bash
./tl_package . --write state=in.bin --run decode first=0 steps=16 --events --read state=out.bin
```

opens the DSP, replays the setup and does the operations in order. `--file
name=path` gives another path for a declared file, `--repeat N`, `--time`,
`--cancel STEP` and `--ping N` measure. `tl_package` without arguments lists
them all. It exits with 0 only when every operation succeeded.

Applications use the same client through `session_client.h`, from C or C++:

```c
#include "session_client.h"

char error[1024];
tl_session* s = tl_session_open("model.package", NULL, error, sizeof(error));
tl_param params[] = {tl_param_integer("first", 0), tl_param_integer("steps", 16)};
tl_program_result result;
if (tl_program_run(s, "decode", params, 2, on_event, user, &result))
  fprintf(stderr, "%s\n", tl_session_error(s));
tl_view_read(s, "state", 0, data, sizeof(data));
tl_session_close(s, error, sizeof(error));
```

`Executable(name, sources, include_dirs)` from `tilelang.hexagon.runtime.client`,
passed as `executable=`, builds an application's sources, with its own `main`,
in place of the tool. The C++ runtime is linked statically. The program holds
the package's agent, so it runs that package, or one exported again from the
same kernels.

- **Open.** Everything in the manifest is checked before the DSP opens: the
  sizes of all files, every request against its record, and every buffer
  range. Each step of the setup must then give the recorded result, otherwise
  the error names the step and both values. The agent runs on a thread of the
  process. `tl_session_open` sets the DSP library path variables with
  `setenv`, so call it before other threads read the environment.
- **Input packing.** `tl_view_fill` lets a callback write directly into a
  complete resident view on the calling thread. The pointer is valid only
  until the callback returns. Finish any helper threads' writes by then.
- **Errors.** `TL_SESSION_FAILED` and `TL_SESSION_INVALID` leave the session
  usable. `TL_SESSION_BROKEN` means that the DSP state is unknown, as when a
  live Session closes itself. Later calls then return it at once, and only
  `tl_session_close` is left. The client never exits the process.
- **Cancel.** A nonzero return of the event callback, or `tl_session_cancel`
  from any thread or a signal handler, asks the running dynamic pipeline to
  stop after its current step. A request made while none runs, or after its
  last reply, does nothing, and none reaches a later call. Static pipelines,
  sequences and kernel calls run to their end.
- **Close.** One session is open per process at a time. Another can be opened
  after a clean close, not after one that could not release DSP memory. When
  the driver does not return within ten seconds, the close gives up and leaves
  the agent's thread to the process exit.

### Gang stages and overlapped steps on SA8650

A stage can contain a gang of two member triples on distinct cDSPs.
Both members wait for admission, run concurrently and join before
the next stage consumes their results. One Session still has one caller.
For example, with processes 0 and 1 on domains 3 and 4, the following is
one stage with two members.

```python
control = s.buffer(s.control_bytes(1))
members = [(left, 0, [control, a, b]), (right, 1, [control, b, a])]
s.pipeline([members], steps=64, control=control)
```

Here `a` and `b` are payload buffers shared by both PDs. Use a dedicated
resident control buffer at offset zero, mapped by every participant. Pass
it as `control=` and to each kernel that uses the barrier.
`s.control_bytes(number_of_stages)` returns at least 4096 bytes. The
agent resets the counters each call. Without an in-kernel barrier, omit
`control=` to allocate and free a temporary page automatically.
Gang and ring schedules support up to 1024 stages.

A step can run several gangs in turn, on the same two PDs or on others.
For example, `s.pipeline([[m0, m1], [m2, m3]], ...)` with processes 0 to 3
on domains 3, 4, 3, 4 runs `m2` and `m3` after both `m0` and `m1` finish. Size the
control page for every stage and map it on all participants. The LLM examples
use at most two such pairs. Four processes on each cDSP hung both in a probe.

The Session includes `tl_templates/hexagon/gang.h`. A cooperative kernel
declares the page as e.g. `control: T.Tensor((1024,), "int32")`. Use
`T.annotate_dma_only` on the **payload** and complete the DMA writes. Call
the helper once per cDSP between two local grid checkpoints.

```python
T.dma_wait()
T.sync_grid()
if w == 0:
    T.evaluate(T.call_extern("int32", "tl_gang_barrier", control.access_ptr("rw")))
T.sync_grid()
if T.call_extern("int32", "tl_gang_ok") != 0:
    T.dma_copy(peer[w, :], tile)
    T.dma_wait()
```

Both kernels execute the same number of barriers in the same order. Barrier
failure is sticky until dispatch returns. Keep the grid checkpoints uniform
on error. Synchronize again before reusing a payload within the same kernel.
The barrier orders completed DMA transfers. Ordinary cached loads of payload
data have no cross-cDSP coherence guarantee.

By default the last stage of a step finishes before the next step starts.
To overlap steps across both cDSPs, specify a positive outgoing
`ring_depth` on **every** nonfinal stage. The final stage has no outgoing
ring. Kernels receive the full handoff buffer and index slot
`step % ring_depth` with `s.STEP`.
Allocate the slots explicitly and keep all other inter-step state independent.

```python
ring = s.buffer(2 * vector_bytes)
a = (produce, 0, [ring, s.STEP])
b = (consume, 1, [ring, output, s.STEP])
s.pipeline([s.Stage(a, ring_depth=2), b], steps=64)
```

The consumer waits for every producer of this step. Slot reuse waits for
every consumer of the previous occupant. Stages on one cDSP remain ordered
across steps, even across PDs. A stage can wrap a gang with `s.Stage(members,
ring_depth=2)`. The runtime enforces these dependencies. The caller must
match kernel indexing and buffer sizes to the declared depth.

Gang and ring waits use epoch counters on separate cache lines. The
barrier, ring dependencies and IOVA acknowledgements each have a
five-second DSP deadline. After 512 polls with `pause(#64)`, waiters
request `QURT_TIMER_MIN_DURATION` (100 µs on the tested SDK) between
polls. Expiry signals abort to the other participants. The
[whole-call watchdog](#pipeline-steps-and-turns) also applies.

---

## 9. Status

The following features have device coverage on v79 and on v73 (SA8650
Linux). See the [device test notes](../examples/hexagon/README.md#device-tests)
for the separate stress, timing and board probe opt-ins. The LLM example tests
live in [`testing/python/hexagon/`](../testing/python/hexagon/) under
`test_tilelang_hexagon_llm_*.py`.

- `T.gemm` on HMX: fp16 into fp16 or fp32, any shape from M = 2 (zero-padded tiles off
  multiples of 32), transposes, and K loops
  accumulated across calls; on HVX: floating point, fp16 GEMVs of HMX weight-layout
  weights, integer GEMMs of panel-layout weights, and `T.gemm_blockscaled`; and
  `T.gemm_blockscaled` of fp16 activations on HMX, its 4-bit weights dequantized on HVX.
- Flash attention and gated FFNs composed on Crouton tiles; HVX maps and reductions with
  the HVX math library.
- `T.Pipelined` loops whose copies stream by DMA, and explicit `T.dma_copy`/`T.dma_wait`
  of row-major regions, whole panels and whole Crouton tiles.
- Worker pools (`T.Kernel(num_workers=N)`), and `T.sync_grid()` between programs that run
  together.
- Sessions with resident and streamed buffers, strict pipelines, and on the
  dual-cDSP board, gang stages and overlapped steps. See the
  [Qwen3-8B commands and measurements](../examples/hexagon/llm/docs/qwen3.md).

Unrecoverable device conditions (a VTCM grant too small, a DMA error, too few workers for
a grid) reach the host as an error naming the kernel's status, not as silent wrong
output. [LFM2-1.2B](../examples/hexagon/llm/docs/lfm2.md) decodes at
80-81 t/s on v79 in one kernel call per generation, 96-98% of the DMA roofline, and prefills a
1024-token prompt in 176 ms (5813 t/s) on HMX with the 4-bit prefill kernel
([optimization record](../examples/hexagon/llm/docs/optimization.md)).
The [default W8A8 prefill](../examples/hexagon/llm/docs/lfm2.md#token-batch-w8a8-prefill)
has separate measurements. LFM2 chats from text
to text (`generate.py`), sampling on the device, and its WikiText-2 perplexity on the
device (16.684) is that of the host reference with the device's arithmetic (16.683).
[LFM3-1.7B](../examples/hexagon/llm/docs/lfm3.md), unquantized in fp16, decodes at 16.6 t/s, the DMA's rate for its 3.46 GB a
token. (These figures predate the cooperative resource checkpoints that the LFM kernels
now enable by default; see the LFM example.) It runs to its checkpoint's 262144 positions over two DSP processes, which a
model past one process's 4 GB of addresses splits its layers over. The
[LFM3 guide](../examples/hexagon/llm/docs/lfm3.md#long-contexts) gives the
long-context prefill and decode measurements.

**Not yet:** autotuning (`num_workers` and tile sizes as knobs).

---

### One-paragraph summary

We adapted a GPGPU tile DSL to a VLIW NPU by **keeping the DSL hardware-agnostic**,
making the **codegen a thin C emitter**, and pushing **all HMX/HVX/VTCM/Crouton
knowledge into C template headers** behind one call per tile-op. Hexagon is treated as
a **C-codegen sibling of the CPU backend** (not a GPU codegen), driven by a **lean
direct-FastRPC runtime**. The result: the same `T.gemm` the user would write for CUDA
runs idiomatically on the HMX matrix engine, composes into flash attention, and
parallelizes across the device's usable worker capacity with the HMX serialized.
The operator and model measurements above were validated on real hardware.

### HMX K-tile packets

The HMX GEMM driver (`hmx_gemm.h`) reduces K for one output tile in packets of at
most 32 contiguous native tiles: `tl_hmx_mac_tiles` emits one `:deep` packet and
requires `1 <= n <= 32`, and the driver issues the final partial packet.
