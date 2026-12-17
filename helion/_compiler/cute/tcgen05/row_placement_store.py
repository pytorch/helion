"""The store epilogue of a grouped tcgen05 worklist whose rows are placed.

A worklist normally stages each epilogue subtile in shared memory and issues
one TMA store per subtile into ``out[offsets[g] + m]``.  With placed rows
(``grouped_row_placement``) a row's destination is a row of one of two
tensors, read from a table, so the epilogue stores the rows itself:

* per output tile, ahead of the accumulator wait, each epilogue lane reads
  the route and the owner of the rows whose chunks it will store, at the
  same group-relative rows used by the source, and keeps the
  addresses of their destination rows
  (``_tcgen05_row_placement_runtime.staged_row_addresses``; 0 for a row
  without a destination);
* per subtile, the lanes copy TMEM to registers, convert, stage their
  registers in shared memory and, behind a barrier, store the staged subtile
  in 16-byte chunks: consecutive lanes store consecutive chunks of one row,
  so each store instruction of a warp writes whole cache lines.

There is no output ring, no output TensorMap and no TMA store.  A lane's
staged run is addressed from one destination row, which is only right while
a lane's registers all belong to one row; the traced kernel asserts it
(``lanes_own_rows``), and the N,M orientation, whose lanes hold columns, is
refused here.

Each lane could store its own registers without the staging, but then a
store instruction of a warp writes 16 bytes of 32 different rows, and a
destination behind a link takes four transactions a cache line: measured on
two GB300 over NVLink, a 24576 x 3072 x 3072 projection with half its rows at
the peer took 618 us that way against 262 us for the plain store.
"""

from __future__ import annotations

import ast
import textwrap
from typing import TYPE_CHECKING

from .... import exc
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ..cutedsl_compat import emit_pipeline_advance
from ..device_state import Tcgen05Orientation
from ..strategies import tcgen05_is_two_cta_m128

if TYPE_CHECKING:
    from ...inductor_lowering import CodegenState
    from ..device_state import CuteTcgen05StoreValue

PLACEMENT_RUNTIME = "_helion_tc_place"
_PREAMBLE = (
    "import helion._compiler.cute._tcgen05_row_placement_runtime as "
    f"{PLACEMENT_RUNTIME}"
)
# 16-bit values of one 16-byte store.
PACKET_BYTES = 16


def _placed_value(state: CodegenState) -> CuteTcgen05StoreValue | None:
    node = state.fx_node
    if node is None:
        return None
    for value in state.device_function.cute_state.tcgen05.store_values.values():
        placement = value.row_placement
        if placement is not None and node in placement.stores:
            return value
    return None


def codegen_row_placement_store(state: CodegenState) -> ast.AST | None:
    """Lower a store of a placed worklist; ``None`` for any other store.

    The first store of the pair renders the epilogue for both destinations.
    The second renders nothing: by then every node of the idiom has had its
    scalar lowering, which nothing reads any more.
    """
    value = _placed_value(state)
    if value is None:
        return None
    placement = value.row_placement
    assert placement is not None and state.fx_node is not None
    df = state.device_function
    if state.fx_node is placement.secondary:
        state.codegen.allow_dead_assignments_owned_by_nodes(placement.nodes)
        return ast.Constant(value=None)
    df.cute_state.claim_tcgen05_store_site(value, state.fx_node)
    matmul_plan = df.cute_state.tcgen05.matmul_plan
    grouped = matmul_plan.grouped if matmul_plan is not None else None
    if (
        matmul_plan is None
        or grouped is None
        or not grouped.device_split_sizes
        or grouped.bounded_output_shift
        or value.orientation is not Tcgen05Orientation.MN
        or not value.use_role_local_epi
        or not value.use_tma_store_epilogue
        or value.epi_warp_count != 4
        or value.epi_warp_groups != 1
        or matmul_plan.m_subtile_count != 1
        or value.split_k_last
    ):
        raise exc.BackendUnsupported(
            "cute",
            "placed worklist rows need the M,N-oriented device worklist with "
            "four epilogue warps and no output descriptor shift",
        )
    env = CompileEnvironment.current()
    first, second = placement.destinations
    dtype = env.backend.dtype_str(first.dtype)
    element_bytes = first.element_size()
    columns = int(first.shape[1])
    bm, bn = value.bm, value.bn
    lifecycle = value.lifecycle_context
    names = {
        tensor: df.tensor_arg(tensor).name
        for tensor in (placement.routes, placement.owners, first, second)
    }
    statements = df.codegen.module_statements
    if not any(ast.unparse(stmt) == _PREAMBLE for stmt in statements):
        statements.append(statement_from_string(_PREAMBLE))

    def var(name: str) -> str:
        return df.new_var(f"tcgen05_{name}")

    kernel_desc = var("kernel_desc")
    tacc = var("tAcc")
    align = var("place_align")
    barrier = var("place_barrier")
    stage_ptr = var("place_stage_ptr")
    stage_atom = var("place_stage_atom")
    atom = var("place_atom")
    shape_tile = var("place_shape")
    tcgc = var("tCgC")
    tcgc_planned = var("tCgC_planned")
    tiled_copy = var("tiled_copy_t2r")
    ttr_tacc_base = var("tTR_tAcc_base")
    ttr_racc = var("tTR_rAcc")
    ttr_rd = var("tTR_rD")
    coordinates = var("place_coordinates")
    stage = var("place_stage")
    addresses = var("place_addresses")
    ttr_tacc_stage = var("tTR_tAcc_stage")
    ttr_tacc = var("tTR_tAcc")
    ttr_tacc_mn = var("tTR_tAcc_mn")
    subtile_count = var("subtile_count")
    acc_vec = var("acc_vec")
    rest = value.epilogue_rest_mode
    transform = "cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout"
    two_cta = lifecycle.is_two_cta
    # The per-CTA tile the TMEM load is built for, as the TMA-store body
    # names it (``strategies.tcgen05_resolve_epilogue_tile``).
    cta_m = bm // 2 if tcgen05_is_two_cta_m128(is_two_cta=two_cta, bm=bm) else bm
    packet = PACKET_BYTES // element_bytes
    lanes = value.epi_warp_count * 32
    # Every chunk starts on a 16-byte boundary of its row: a worklist's
    # width and column tile are multiples of 32 elements and a lane's run
    # starts on a whole packet (asserted with the row ownership). The
    # destinations' bases carry their own alignment.
    assert columns % packet == 0 and bn % packet == 0
    copy_op = "cute.nvgpu.CopyUniversalOp()"
    # Hoisted ahead of the role loops with the other role-invariant setup.
    hoisted = [
        (
            f"{kernel_desc} = type('Tcgen05KernelDesc', (), {{"
            f"'cta_tile_shape_mnk': ({cta_m}, {bn}, {value.bk}), "
            f"'c_layout': {value.d_store_layout}, "
            f"'c_dtype': {dtype}, "
            "'acc_dtype': cutlass.Float32, "
            f"'use_2cta_instrs': {two_cta!s}"
            "})()"
        ),
        f"{tacc} = {transform}({value.epi_acc_frag_base})",
        (
            f"{align} = min({names[first]}.iterator.alignment, "
            f"{names[second]}.iterator.alignment, {PACKET_BYTES})"
        ),
        # The epilogue lanes meet twice a subtile: before they overwrite the
        # staged subtile and once it is staged.
        (
            f"{barrier} = cutlass.pipeline.NamedBarrier("
            f"barrier_id=cutlass.Int32({value.epilog_sync_barrier_id}), "
            f"num_threads=cutlass.Int32({lanes}))"
        ),
        # One subtile of the CTA: every lane's registers.
        (
            f"{stage_ptr} = cute.arch.alloc_smem({dtype}, "
            f"{PLACEMENT_RUNTIME}.subtile_elements({value.epi_tile}), alignment=128)"
        ),
        (
            f"{stage_atom} = cute.make_copy_atom({copy_op}, {dtype}, "
            f"num_bits_per_copy={PACKET_BYTES * 8})"
        ),
        (
            f"{atom} = cute.make_copy_atom({copy_op}, {dtype}, "
            f"num_bits_per_copy={align} * 8)"
        ),
    ]
    tile_columns = f"{grouped.cta_tile_idx_n} * cutlass.Int32({bn})"
    # Rows of the worklist are in source order, including a zero-filled prefix.
    tile_rows = f"{grouped.cta_tile_idx_m} * cutlass.Int32({bm})"
    live_rows = grouped.problem_m
    body = [
        # A tile of the right shape: the TMEM copy is partitioned by shape.
        (
            f"{shape_tile} = cute.local_tile({names[first]}, ({bm}, {bn}), "
            "(cutlass.Int32(0), cutlass.Int32(0)))"
        ),
        f"{tcgc} = {transform}({value.thr_mma}.partition_C({shape_tile}))",
        (
            f"{tcgc_planned} = cute.make_tensor({tcgc}.iterator, cute.append("
            f"cute.append(cute.append({tcgc}.layout, {rest}), {rest}), {rest}))"
        ),
        (
            f"{tiled_copy}, {ttr_tacc_base}, {ttr_racc} = "
            "cutlass.utils.gemm.sm100.epilogue_tmem_copy_and_partition("
            f"{kernel_desc}, {value.epi_tidx}, {tacc}, {tcgc_planned}, "
            f"{value.epi_tile}, {two_cta!s})"
        ),
        f"{ttr_rd} = cute.make_rmem_tensor({ttr_racc}.shape, {dtype})",
        (
            f"assert {PLACEMENT_RUNTIME}.lanes_own_rows({value.tiled_mma}, "
            f"{tiled_copy}, ({bm}, {bn}), {value.epi_tile}, "
            f"{2 if two_cta else 1}, {packet})"
        ),
        # The (row, column) of every cell of the CTA's part of the tile,
        # divided into the epilogue subtiles.
        (
            f"{coordinates} = cute.flat_divide({transform}("
            f"{value.thr_mma}.partition_C(cute.make_identity_tensor(({bm}, {bn})))), "
            f"{value.epi_tile})"
        ),
        (
            f"{stage} = cute.make_tensor({stage_ptr}, "
            f"cute.make_layout({lanes} * cute.size({ttr_racc})))"
        ),
        # One destination row a pass: a lane stores a chunk of another
        # lane's run in each (``store_staged_rows``).
        (
            f"{addresses} = cute.make_rmem_tensor(cute.make_layout("
            f"cute.size({ttr_racc}) // {packet}), cutlass.Int64)"
        ),
        (
            f"{PLACEMENT_RUNTIME}.staged_row_addresses({addresses}, {tiled_copy}, "
            f"{coordinates}, {value.epi_tidx}, {lanes}, {tile_rows}, "
            f"{names[placement.routes]}, {names[placement.owners]}, "
            f"{names[first]}, {names[second]}, {grouped.group_idx}, "
            f"{live_rows}, {placement.slots}, {placement.tag_stride}, "
            f"{columns * element_bytes})"
        ),
        (
            f"{ttr_tacc_stage} = {ttr_tacc_base}[(None, None, None, None, None, "
            f"{lifecycle.acc_consumer_state}.index)]"
        ),
        f"{ttr_tacc} = cute.group_modes({ttr_tacc_stage}, 3, cute.rank({ttr_tacc_stage}))",
        f"{subtile_count} = cutlass.const_expr(cute.size({ttr_tacc}.shape, mode=[3]))",
        (
            f"for _tcgen05_subtile in cutlass.range({subtile_count}, unroll_full=True):\n"
            "    if _tcgen05_subtile == 0:\n"
            f"        {lifecycle.acc_pipeline}.consumer_wait({lifecycle.acc_consumer_state})\n"
            f"    {ttr_tacc_mn} = {ttr_tacc}[(None, None, None, cutlass.Int32(_tcgen05_subtile))]\n"
            f"    cute.copy({tiled_copy}, {ttr_tacc_mn}, {ttr_racc})\n"
            f"    {acc_vec} = {ttr_racc}.load().to({dtype})\n"
            f"    if _tcgen05_subtile == {subtile_count} - 1:\n"
            # The TMEM loads are asynchronous: fence them before the release
            # lets the MMA warp reuse the stage.
            "        cute.arch.fence_view_async_tmem_load()\n"
            "        with cute.arch.elect_one():\n"
            f"            {lifecycle.acc_pipeline}.consumer_release({lifecycle.acc_consumer_state})\n"
            f"    {ttr_rd}.store({acc_vec})\n"
            # Every lane has stored its chunks of the subtile staged before.
            f"    {barrier}.arrive_and_wait()\n"
            f"    {PLACEMENT_RUNTIME}.stage_lane({stage}, {ttr_rd}, {value.epi_tidx}, "
            f"{packet}, {stage_atom})\n"
            # The subtile is staged.
            f"    {barrier}.arrive_and_wait()\n"
            f"    {PLACEMENT_RUNTIME}.store_staged_rows({stage}, {addresses}, "
            f"{tiled_copy}, {coordinates}, {value.epi_tidx}, {lanes}, "
            f"cutlass.Int32(_tcgen05_subtile), {tile_columns}, {columns}, {dtype}, "
            f"{align}, {packet}, {atom})\n"
            f"if {lifecycle.epi_active}:\n"
            + emit_pipeline_advance(lifecycle.acc_consumer_state, indent="    ")
        ),
    ]
    hoisted_stmts = [statement_from_string(line) for line in hoisted]
    sync_before = statement_from_string("cute.arch.sync_threads()")
    sync_after = statement_from_string("cute.arch.sync_threads()")
    main = statement_from_string(
        "if True:\n" + textwrap.indent("\n".join(body), "    ")
    )
    df.cute_state.register_tcgen05_per_tile_stmts([sync_before, main, sync_after])
    df.cute_state.register_tcgen05_epi_role_stmts([main])
    post_loop = [
        statement_from_string(line)
        for line in lifecycle.render_store_post_loop_lines(tma_store_pipeline_tail="")
    ]
    df.cute_state.register_tcgen05_post_loop_stmts(post_loop)
    for stmt in (*hoisted_stmts, sync_before, main, sync_after, *post_loop):
        state.add_statement(stmt)
    return ast.Constant(value=None)
