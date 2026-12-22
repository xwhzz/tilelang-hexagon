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
  skel and runs them through an Android or Linux agent that holds their FastRPC session
  and device-resident buffers, over a socket forwarded by ADB or SSH. A session can span up
  to four DSP processes per domain (`Session(..., processes=P)`), each with its
  own 4 GB of addresses. A buffer maps into the processes it names. A kernel runs on
  the one it is called on. Each process caches its own lines of a buffer, so data
  that crosses processes moves by DMA (`T.annotate_dma_only`). `Session.pipeline`
  runs ordered stages with one FastRPC call per participating process. The
  processes pass a turn word on the DSP. Within one cDSP a handoff during
  polling costs about 0.2 µs. After 512 misses the waiter requests the QuRT
  minimum sleep (100 µs) between polls to leave hardware threads available
  to the running stage. A FastRPC call costs about 300 µs. When VTCM changes
  hands, the resource manager zeroes it in about 72 µs for the 8 MiB on a v79, and this
  firmware does not let a client turn the zeroing off. `build.py`/`env.py`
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
maps unroll by two to expose independent instruction chains. On v73 and v79, complete
contiguous FP16 maps that multiply one VTCM input by a constant or itself use
`#pragma clang loop pipeline(disable)`. This rule requires disjoint input/output
storage and changes no arithmetic or casts. It retains v73's IEEE arithmetic
and v79's existing typed operations; it does not change the v75 arithmetic
policy. Other targets, partial or in-place
maps, and compound expressions retain their existing schedule.

You can run it three ways: `tilelang.lower(fn, target="hexagon")` (inspect the C),
`tilelang.compile(...)` / `@tilelang.jit(target="hexagon")` (build+deploy+run),
or the direct `HexagonKernelAdapter`. Runnable operator examples (GEMM, flash
attention, FFN, RMSNorm, a w4a16 GEMV) and the LFM2-1.2B and LFM3-1.7B models end to end live in
[`examples/hexagon/`](../examples/hexagon/).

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
  edges); packing a column-contiguous fp16 matrix (a transposed operand in
  row-major storage) goes through a 32x32 word transpose in registers; other
  strides go element by element. DMA remains a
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
  `memw_locked` spinlock around the accumulator sequence. Each HMX-using pool thread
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

- **Two of hexagon-clang 19's passes are off** in every skel's build (`fastrpc.py`):
  - its rewrite of qfloat spills and refills after register allocation
    (`--disable-handle-qfp`), which corrupted spilled qf32 registers (an HVX GEMM's
    accumulators turned NaN);
  - HexagonGenInsert (`-hexagon-insert=false`), which forms scalar bit-field inserts
    and ran for over 30 minutes on one LFM3 decode megakernel that compiles in a
    minute without it (#221).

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
- **Sessions** (`tilelang.hexagon.runtime.session.Session`) serve models.
  - **Kernels.** Several kernels build into one skel and share one agent and one
    FastRPC session: one persistent worker pool per DSP process. Each lowers under its
    own pass configs (`T.annotate_pass_configs`), as `tilelang.compile` lowers it, so a
    prefill can have fast math while the decode beside it keeps its arithmetic. Lowered
    sources are cached on disk (`$TILELANG_CACHE_DIR/hexagon_lowered`), keyed by the
    kernel's script, the target, its pass configs and the compiler (tilelang's version,
    native libraries and Python sources): the LFM2 decode lowers in 36 s, and in 2 s
    from the cache.
  - **Connection ownership.** One control socket owns the resident agent. Socket
    EOF or a truncated request releases its buffers and FastRPC handles and
    exits, including over legacy Linux ADB where shell stdin may remain open.
    An executing synchronous FastRPC call must return before EOF is observed;
    this does not preempt a stuck kernel. Before the first control connection,
    the agent waits at most `ready_timeout` seconds (30 by default). Each Session
    uses a private device directory, including concurrent Android sessions.
    An interrupted or failed wire exchange closes the Session and invalidates
    its buffers; a complete kernel-error reply remains recoverable. No partial
    exchange is retried on the same stream.
  - **Resources.** Each run takes and gives the process's cached VTCM/HMX context,
    on the execution thread after workers finish, including kernel errors. DSP
    power votes, execution threads, the worker pool, and resident DDR retain their
    Session lifetime. The context's VTCM address stays fixed; its contents are not
    preserved between runs. Cached take/give is the only resource lifecycle;
    there is no separate resource-lifetime setting. A cooperative kernel also gives
    the context back and takes it again within a run, at a checkpoint where a
    release request is pending, and restores its VTCM.
  - **Resident buffers.** A `DeviceBuffer` is rpcmem, uncached on the CPU and mapped
    into the DSP once (`fastrpc_mmap` with `FASTRPC_MAP_FD`). Kernels reach it by fd
    (`HAP_mmap_get`, resolved once), so a 512 MB resident argument adds no per-call
    cost. The host writes a buffer, or has the agent read a byte range of a file on
    the device into it (512 MB in 0.12 s). A buffer is under 2 GiB (`rpcmem_alloc`
    takes an `int`), and the DSP's 4 GB of addresses fragment under large ones: seven
    of 512 MiB map, while LFM3-1.7B's 3.5 GB of weights map as a buffer per tensor,
    the largest first. Before a host write, the DSP writes its cached lines of the
    bytes back and drops them, so a dirty line a kernel left cannot overwrite the
    host's bytes later; before a host read, it writes them back.
  - **Streamed buffers.** `s.buffer(nbytes, streamed=True)` allocates the same
    zeroed, uncached rpcmem. Android registers each fd once per named process
    with `FASTRPC_MAP_FD_DELAYED`. Linux v73 registers it on demand.
    Use it in `s.pipeline` stages. Ordinary kernel calls
    and sequence Runs require resident buffers. Host reads, writes and file loads
    work between calls. Streamed weights are read-only on the DSP by default.
    Set `writable=True` for streamed outputs and in-place updates, including
    writes that the kernel signature does not describe. The skel flushes and
    invalidates writable data before unmapping. No streamed VA survives a call.
    DSP cache lines can outlive a mapping. Each process invalidates the initial
    zero-filled allocation on first use. It also tracks
    host writes and file loads, invalidating the range spanning those changes
    on the next map. Unchanged weights incur no repeated cache maintenance.
    For a writable allocation private to one process, a kernel may call
    `tl_stream_cache_range(base, offset, bytes, stride)` through `T.call_extern`
    once from one worker. This promises that **all** cached reads and writes
    by all workers and views of that allocation lie in the indicated byte
    range of each stride. Use the allocation base and a stride dividing the
    allocation size. DMA reads may extend outside these ranges. Use full
    maintenance (omit the declaration) for DMA writes outside them.
    The skel uses the ranges only on successful single-process dispatch
    when retiring a mapping used by just that stage. Missing, duplicate
    or invalid declarations fall back to whole-buffer maintenance.
  - **Stage order and budget.** `s.pipeline([(kernel, process, args), ...], steps)`
    permits repeated process indices. Each process runs its stages in list order
    within each step. For ordinary stages the global turn is `step * stage_count + stage_index`.
    A lone resident stage uses no turn slot in the DSP's 256-entry
    address table. Multiple strict participants reserve one entry per PD
    for the shared 4 KiB page. Linux v73 recycling uses that page even
    with one participant. The Session option
    `streamed_budget` defaults to 512 MiB per process, separate from resident
    buffers and runtime overhead. Before sending the pipeline, the host checks
    the union of each local stage's streamed allocations and the next local
    stage's, including the wrap between steps. Views of one allocation count
    once at its full size. Allocate separate buffers for independent windows.
    Each process's encoded stage list can occupy at most 1 MiB.
  - **Mapping lifetime.** The skel maps whole fds at offset zero with
    `HAP_mmap2` on v79 or `HAP_mmap` on v73. One QuRT helper per active process
    maps missing data for the next local stage while the current kernel runs.
    Set `prefetch=False` on the Session or an individual pipeline to map inline.
    Both modes use the same budget. After workers and DMA complete, the process
    retires unneeded mappings. A failed map ends the pipeline and closes the
    Session. Streamed `free()` and normal shutdown with live streams wait
    for an acknowledgement. If DSP release, host unregistration or rollback
    cannot be confirmed, the agent stops accepting calls, closes the PDs
    and leaves the affected allocation for process exit. It never frees or
    reuses that storage while the PD may still own a mapping.
  - **SA8650 IOVA recycling.** On Linux v73, the BSP retains an I/O virtual
    address (IOVA) after `HAP_munmap`. Each process requests a delayed
    registration from the agent just before mapping a streamed fd. The
    agent releases it with `fastrpc_munmap` only after the DSP confirms
    successful unmap. Unused allocations need no driver registration.
    The process can run its next kernel during release. Its next map
    waits for the release and registration acknowledgements. In prefetch
    mode the helper does this work for the next stage. Each acknowledgement
    has a five-second DSP deadline. The agent drains the last requests
    before replying, including their cost in `last_run_seconds()`.
  - **SA8650 IOVA budget.** Both Session constructors accept `iova_budget`
    in bytes (default 3 GiB per domain) for streamed buffers on Linux v73.
    The host rounds each whole allocation up to 4 KiB, takes the largest
    adjacent union per process, and sums those peaks by domain. A pending
    release still counts until the agent confirms it. Views share a charge
    within a process. Separate PDs each count the allocation. For example,
    a 44-stage run with 104 MiB weights in one process can use
    `streamed_budget=208 << 20, iova_budget=208 << 20` when each stage
    streams one weight. Leave additional space for resident buffers,
    other Sessions and runtime mappings. Fragmentation or other users of
    the context bank can still cause a mapping failure. The
    [LLM stage planner](../examples/hexagon/llm/README.md#qwen3) checks a
    separate total for each FastRPC session, including resident mappings.
  - **Arguments.** Each parameter takes, per call, a `DeviceBuffer`, a tensor (copied
    inline), or a by-value int32, uint32 or float32 scalar. A uint32 argument accepts Python
    integers from 0 through 2³² − 1. The host converts a Python coefficient
    to FP32 and sends the resulting bits, including signed zero, in one wire word. Pipeline
    stages accept constant coefficients. `Session.STEP` requires an integer parameter.
  - **Imported C.** By default the Session compiles all kernels in one C++
    translation unit. Include guards can share static state across kernels.
    Use `Session(kernels, isolate_imports=True)` when imported private helpers
    or macros belong to each kernel individually. The Session compiles each
    generated kernel with C imports in its own translation unit. Static
    variables become local to that unit. Public symbols follow C++ linkage,
    and the kernels share the Session's DSP resources. `Session.of_lowered`
    accepts the same option with sources from `lower_kernels`.
  - **Resident sequences.** `Session.run_sequence` accepts an explicit, finite list
    of `Run(kernel, args)` and `Copy(src, dst, nbytes, src_offset=0, dst_offset=0)`
    descriptors, imported from `tilelang.hexagon.runtime.session`. It sends the list
    in one round trip; the ARM agent invokes FastRPC separately for each Run and
    takes/gives the cached VTCM/HMX context for each invocation. The sequence API
    does not preempt a long Run or provide a 5 ms scheduling guarantee.
    Socket operations, including waiting for the entire sequence's reply,
    default to a 600-second timeout. Use `run_sequence(..., timeout=seconds)`
    for a longer sequence; the timeout must be finite and positive. A timeout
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
    ARM FastRPC nanoseconds; `arm_call_ns_sum` sums these. `board_wall_ns` times
    execution of the entire sequence, including Copy and cache maintenance but
    excluding validation, allocation, and the host round trip. A failed Run has a
    timing entry but is excluded from `completed_operations`. Caller-measured host
    wall time also includes encoding, transport, validation, response decoding, and
    Python overhead; it is a separate measurement, not the reported board time.
    All Session operations must be serialized by the caller. Freeing any buffer
    view invalidates every view of that allocation, even if the agent later reuses
    its numeric ID. Closing the Session invalidates all buffers.
  - **Cost.** A call costs ~2.4 ms with resident arguments, of which the FastRPC call
    is 0.25–0.4 ms. `Session.last_run_seconds()` reports the agent's timing of the
    last call.
  - **Domains.** By default every process runs on `TILELANG_HEXAGON_DOMAIN`
    (default 3). Set `domain=d` for the whole Session or supply one entry per
    process with `domains`. For example, on SA8650 Linux,
    `Session(kernels, processes=3, domains=[3, 4, 3])` opens two PDs on cDSP0
    and one on cDSP1 in a single agent. Both constructors accept this placement.
    `s.domains` is the tuple in process order. `s.domain` and `s.worker_capacity`
    refer to process 0. `s.worker_capacity_for(p)` caches the answer for p, and
    `s.worker_capacities` queries all processes, even those on the same domain.
    `s.buffer(nbytes, processes=[0, 1])` shares one fd across both cDSPs in
    this example. Use process indices in buffer lists, kernel calls and
    pipeline stages. The agent synchronizes host accesses in each affected PD.
  - **Cross-domain pipelines.** The two cDSPs have independent VTCM, addresses
    and caches. Use `T.annotate_dma_only` for buffers exchanged by kernels.
    By default stages execute one at a time in global order across domains.
    A participant waiting 30 seconds for a cross-domain turn signals abort.
    The Session closes on the resulting fatal reply. Same-domain resident
    turns have no per-turn limit. For all multi-participant pipelines, a
    caller that fails before DSP entry signals peers on a separate abort
    line. The agent also bounds the entire call by the Session timeout.
    A stuck kernel or FastRPC operation may still prevent a reply.
    To run independent kernels
    concurrently from two threads, use two Sessions, one per domain.

### Gang stages and overlapped steps on SA8650

A list of member triples in one stage is a gang. Two members must use
different cDSPs. Both wait for admission, run concurrently and join before
the next stage consumes their results. One Session still has one caller.
For example, with processes 0 and 1 on domains 3 and 4, the following is
one stage with two members.

```python
control = s.buffer(s.control_bytes(1))
members = [(left, 0, [control, a, b]), (right, 1, [control, b, a])]
s.pipeline([members], steps=64, control=control)
```

Use a dedicated resident buffer starting at offset zero, mapped by every
participant. Pass the same buffer both as `control=` and to each kernel
that uses the barrier. `s.control_bytes(number_of_stages)` returns at least
4096 bytes. The agent resets the counters each call. Without an in-kernel
barrier, omit `control=` to allocate and free a temporary page automatically.
Gang and ring schedules support up to 1024 stages.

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

For a pipelined handoff, specify the outgoing `ring_depth` on **every**
nonfinal stage. The final stage has no outgoing ring. Kernels receive the
full handoff buffer and index slot `step % ring_depth` with `s.STEP`.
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

Each cross-device wait in these schedules has a five-second DSP deadline.
Gang barriers, ring dependencies and IOVA acknowledgements poll briefly,
then request at least `QURT_TIMER_MIN_DURATION` per sleep (100 µs on the
tested SDK).
Each member publishes its own epoch on a separate cache line. Failure
signals abort to the other participants. The agent reserves five seconds
for cleanup and one for the reply within the Session timeout. If a FastRPC
caller still has not returned after abort, the agent exits with status 124.
This cannot preempt a driver or kernel. Treat a timeout or lost connection
as unknown DSP state and confirm recovery before further work.

---

## 9. Status

**Device-validated on v79** (the Hexagon test suite with device tests enabled, about 730
tests, and the examples), and on **v73** (SA8650, Linux):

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
- Sessions that keep weights and state resident across calls and kernels.

Unrecoverable device conditions (a VTCM grant too small, a DMA error, too few workers for
a grid) reach the host as an error naming the kernel's status, not as silent wrong
output. LFM2-1.2B ([`examples/hexagon/llm`](../examples/hexagon/llm/)) decodes at
80-81 t/s on v79 in one kernel call per generation, 96-98% of the DMA roofline, and prefills a
1024-token prompt in 176 ms (5813 t/s) on HMX, in one kernel call too (how they got there:
[`OPTIMIZATION.md`](../examples/hexagon/llm/OPTIMIZATION.md)). It chats from text
to text (`generate.py`), sampling on the device, and its WikiText-2 perplexity on the
device (16.684) is that of the host reference with the device's arithmetic (16.683).
LFM3-1.7B, unquantized in fp16, decodes at 16.6 t/s, the DMA's rate for its 3.46 GB a
token. (These figures predate the cooperative resource checkpoints that the LFM kernels
now enable by default; see the LFM example.) It runs to its checkpoint's 262144 positions over two DSP processes, which a
model past one process's 4 GB of addresses splits its layers over. The
[LFM example](../examples/hexagon/llm/README.md#lfm3s-long-contexts) gives the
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
