"""Lowering pipeline for the Hexagon backend.

A Hexagon device kernel is sequential C with HVX/HMX intrinsics, run by one
DSP hardware thread or by the worker pool. As on CPU there are no SIMT
threads, and the launch grid becomes a loop nest in TIR: ``LowerKernelLaunch``
marks the grid loops, and after the loop transformations ``MaterializeGrid``
turns them into the program loop nest, or into one parallel loop for
``T.Kernel(num_workers=...)``. The sequence below is the CPU pass order, plus
Hexagon's VTCM arena: ``MergeSharedMemoryAllocations`` lays out the shared
buffers of each tile program, and ``VerifyVTCMArena`` checks that the arenas fit.
Target copy/GEMM hooks lower Crouton operations and explicit async-copy
submissions.
"""

from __future__ import annotations

from tvm import IRModule, s_tir, tirx
from tvm.target import Target

import tilelang
from tilelang.hexagon.transform.crouton_window import fuse_crouton_window
from tilelang.hexagon.transform.crouton_bias import fuse_crouton_bias
from tilelang.hexagon.transform.crouton_sum import fuse_crouton_sums
from tilelang.hexagon.transform.hmx_requant import fuse_hmx_requant
from tilelang.hexagon.transform.panel_reduce import forward_panel_reductions, fuse_panel_sums, fuse_panel_sums_into_maps
from tilelang.hexagon.transform.crouton_pack import forward_padded_packs
from tilelang.backend.pass_pipeline.pipeline_utils import (
    LayoutVisual,
    allow_vectorize,
    should_disable_shared_memory_reuse,
    should_enable_aggressive_merge,
    should_enable_race_check,
    should_force_let_inline,
)


def _check_tile_ops(mod: IRModule) -> None:
    """Validate Hexagon tile operations that depend on their enclosing TIR."""
    for func in mod.functions.values():
        if not isinstance(func, tirx.PrimFunc):
            continue
        calls = []
        loops = []
        view_sensitive_ops = []
        matched_data = set()

        def collect(node, calls=calls, loops=loops, view_sensitive_ops=view_sensitive_ops, matched_data=matched_data):
            if isinstance(node, tirx.Call):
                name = getattr(node.op, "name", "")
                if name == "tl.tileop.dma_copy":
                    calls.append(node)
                elif name in ("tl.tileop.transpose", "tl.tileop.cumsum"):
                    view_sensitive_ops.append(node)
            elif isinstance(node, tirx.For):
                loops.append(node)
            elif isinstance(node, tirx.SBlock):
                matched_data.update(match.buffer.data for match in node.match_buffers)

        tirx.stmt_functor.post_order_visit(func.body, collect)
        if matched_data:
            for call in view_sensitive_ops:
                if any(region.args[0].buffer.data in matched_data for region in call.args[:2]):
                    op = call.op.name.rsplit(".", 1)[-1]
                    raise ValueError(f"Hexagon T.{op} on a match_buffer view requires passing its source buffer region directly")
        if calls:
            for loop in loops:
                if any(str(key) == "num_stages" or str(key).startswith(("software_pipeline", "tl_pipeline")) for key in loop.annotations):
                    raise ValueError("Hexagon T.dma_copy requires a manual schedule; T.Pipelined is unsupported")
                if loop.kind in (tirx.ForKind.PARALLEL, tirx.ForKind.VECTORIZED):
                    # Ordinary T.Parallel compute loops are allowed; only reject
                    # async submission under a parallel/vectorized loop.
                    nested = []
                    tirx.stmt_functor.post_order_visit(
                        loop.body,
                        lambda node, nested=nested: (
                            nested.append(node)
                            if isinstance(node, tirx.Call) and getattr(node.op, "name", "") == "tl.tileop.dma_copy"
                            else None
                        ),
                    )
                    if nested:
                        raise ValueError("Hexagon T.dma_copy must be submitted from serial loops")


def HexagonPassPipelineBody(mod: IRModule, target: Target) -> IRModule:
    _check_tile_ops(mod)
    # SplitHostDevice leaves user attributes on the host. Only enable
    # this schedule for modules whose kernels all requested it.
    batch_panels = all(
        isinstance(fn, tirx.PrimFunc) and fn.attrs is not None and fn.attrs.get("hexagon.batch_panel_loads", 0)
        for fn in mod.functions.values()
    )
    mod = tirx.transform.BindTarget(target)(mod)
    mod = tilelang.hexagon.transform.LowerKernelLaunch()(mod)
    mod = tilelang.transform.MaterializeKernelLaunch(lower_thread_binding=False, unsupported_annotations=["cluster_dims"])(mod)
    mod = tilelang.hexagon.transform.LowerMath()(mod)
    pass_ctx = tilelang.transform.get_pass_context()

    if should_force_let_inline():
        mod = tilelang.transform.LetInline()(mod)
    mod = tilelang.transform.AddWrapperForSingleBufStore()(mod)
    mod = tilelang.transform.LegalizeNegativeIndex()(mod)
    if should_enable_race_check():
        mod = tilelang.transform.VerifyParallelLoop()(mod)
    mod = tilelang.transform.InjectAssumes()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.CanonicalizeLegacyReducer()(mod)
    mod = tilelang.transform.VerifyReducerEpoch()(mod)

    mod = tilelang.transform.IfStmtBinding()(mod)
    mod = tilelang.hexagon.transform.InsertWriteThroughWritebacks()(mod)
    mod = tilelang.hexagon.transform.PadHMXOperands()(mod)
    mod = tilelang.hexagon.transform.StageHMXOperandCopies()(mod)
    mod = tilelang.transform.PipelinePlanning()(mod)
    mod = tilelang.transform.InjectSoftwarePipeline()(mod)
    mod = tilelang.transform.Simplify()(mod)

    mod = tilelang.transform.LayoutInference()(mod)
    mod = forward_panel_reductions(mod)
    mod = tilelang.transform.ReducerPlanAndMaterialize()(mod)
    LayoutVisual(mod)
    mod = fuse_hmx_requant(mod)
    mod = tilelang.transform.LowerTileOp()(mod)
    mod = fuse_panel_sums(mod)
    mod = tilelang.hexagon.transform.MarkDMACacheDirections()(mod)
    mod = tilelang.transform.VerifyReducerConsumed()(mod)

    mod = tilelang.hexagon.transform.LateLanePermutation()(mod)
    mod = tilelang.transform.DecoupleTypeCast()(mod)
    mod = tilelang.transform.LegalizeVectorizedLoop()(mod)
    mod = tilelang.transform.LegalizeSafeMemoryAccess()(mod)
    mod = tilelang.transform.LowerAccessPtr()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.HoistNonRestrictParams()(mod)

    mod = tilelang.transform.PlanAndUpdateBufferAllocationLocation()(mod)
    mod = tilelang.transform.HoistGlobalBufferAllocations()(mod)
    mod = tilelang.transform.LowerOpaqueBlock()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tirx.transform.NarrowDataType(32)(mod)
    mod = tilelang.hexagon.transform.PatchGather()(mod)
    mod = tilelang.transform.FlattenBuffer()(mod)
    mod = tilelang.transform.ConfigIndexBitwidth()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = fuse_crouton_window(mod)
    mod = fuse_crouton_bias(mod)
    mod = tilelang.transform.VectorizeLoop(enable_vectorize=allow_vectorize(pass_ctx=pass_ctx))(mod)
    mod = tilelang.hexagon.transform.InterleavedGroups()(mod)
    mod = tilelang.hexagon.transform.LowerWindowLoads()(mod)
    mod = tilelang.hexagon.transform.WideningProducts()(mod)
    mod = tilelang.hexagon.transform.BroadcastFromRegisters()(mod)
    mod = tilelang.transform.StorageRewrite()(mod)
    mod = tilelang.transform.LoopUnswitching()(mod)
    mod = tilelang.transform.UnrollLoop()(mod)
    mod = s_tir.transform.RenormalizeSplitPattern()(mod)
    mod = tirx.transform.Simplify()(mod)
    mod = tirx.transform.RemoveNoOp()(mod)
    mod = forward_padded_packs(mod)
    mod = s_tir.transform.HoistIfThenElse()(mod)
    # After HoistIfThenElse, which would lift these conditions out of the grid loop.
    mod = tilelang.hexagon.transform.UnswitchInvariantSelects()(mod)
    mod = tilelang.hexagon.transform.SelectGuardedLoads()(mod)
    mod = tilelang.hexagon.transform.SpecializeScalarBounds()(mod)
    mod = tilelang.hexagon.transform.MaterializeGrid()(mod)
    mod = tilelang.hexagon.transform.PlanDMAQueue()(mod)

    mod = tirx.transform.VerifyMemory()(mod)
    mod = tirx.transform.AnnotateEntryFunc()(mod)
    mod = s_tir.transform.InferFragment()(mod)

    mod = tilelang.transform.AnnotateDeviceRegions()(mod)
    mod = tilelang.transform.SplitHostDevice()(mod)
    mod = tilelang.hexagon.transform.KeepKernelParams()(mod)
    mod = tilelang.transform.AnnotateReadOnlyParams()(mod)
    mod = tilelang.hexagon.transform.MarkUnwrittenDMASources()(mod)

    # Small shared buffers the scalar core reads stay out of VTCM, where each
    # scalar load stalls.
    mod = tilelang.hexagon.transform.KeepScalarBuffersOnStack()(mod)
    # The shared buffers of a tile program become one VTCM arena. Every buffer
    # starts on a whole HVX vector (128 bytes), HMX operands on the alignment
    # their instruction declares, and a DMA buffer stays live until the wait
    # that completes it (PlanDMAQueue lists it on that wait).
    enable_aggressive_merge = should_enable_aggressive_merge(pass_ctx=pass_ctx, target=target)
    disable_reuse = should_disable_shared_memory_reuse(pass_ctx=pass_ctx)
    mod = tilelang.transform.MergeSharedMemoryAllocations(
        enable_aggressive_merge=enable_aggressive_merge, align_bytes=128, disable_reuse=disable_reuse
    )(mod)
    mod = tilelang.hexagon.transform.VerifyVTCMArena()(mod)
    mod = tilelang.hexagon.transform.MarkExclusiveBuffers()(mod)
    mod = tilelang.hexagon.transform.NarrowLaneCompares()(mod)
    mod = tilelang.hexagon.transform.MergeBroadcastStrips()(mod)
    mod = fuse_crouton_sums(mod)
    mod = tilelang.hexagon.transform.HoistBroadcastScalars()(mod)
    mod = tilelang.hexagon.transform.BatchScalarActivations()(mod)
    mod = tilelang.hexagon.transform.InterleaveMaps()(mod)
    mod = tilelang.hexagon.transform.BatchMapLoads(batch_panels=batch_panels)(mod)
    # After the map's own scheduling passes, which expect one store a body.
    mod = fuse_panel_sums_into_maps(mod)

    mod = tilelang.transform.MergeIfStmt()(mod)
    mod = tilelang.transform.MakePackedAPI()(mod)
    mod = tilelang.transform.Simplify()(mod)
    mod = tilelang.transform.LowerDeviceKernelLaunch()(mod)
    return mod
