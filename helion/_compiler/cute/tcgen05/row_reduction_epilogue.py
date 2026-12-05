"""Emit the row-reduction sinks of a tcgen05 epilogue (``row_reduction``).

The sinks of one accumulator share one walk over its TMEM subtiles in the
epilogue warps. Each thread folds every subtile's values into a register
fragment per sink (one partial per register, so the adds of a subtile are
independent) and, after the last subtile, reduces the fragment to its row
and stores one value per (row, N tile)::

    tcgen05_red = cute.make_rmem_tensor(tcgen05_red_tTR_rAcc.shape, cutlass.Float32)
    tcgen05_red.fill(0.0)
    for _tcgen05_subtile in cutlass.range(tcgen05_red_subtile_count, unroll_full=True):
        if _tcgen05_subtile == 0:
            tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)
        cute.copy(
            tcgen05_red_t2r,
            tcgen05_red_tTR_tAcc[None, None, None, _tcgen05_subtile],
            tcgen05_red_tTR_rAcc,
        )
        tcgen05_red_loaded = tcgen05_red_tTR_rAcc.load()
        tcgen05_red.store(tcgen05_red.load() + tcgen05_red_loaded)
    tcgen05_red_row_value = tcgen05_red.load().reduce(cute.ReductionOp.ADD, 0.0, 0)
    tcgen05_red_row = tcgen05_red_tTR_cC[0][0]
    if tcgen05_red_row < cutlass.Int32(1024):
        (part.iterator + ...).store(cutlass.Float32(tcgen05_red_row_value))

How the TMEM load spreads a CTA's rows over the 128 epilogue threads
decides the combine after the fold (``_ownership``):

* ``"thread"``: a 128-row CTA tile, one row per thread (the 32x32b load);
* ``"warp_pair"``: the 64-row CTA tile of the bm=128 CTA pair, whose (2, 2)
  epilogue warp grid gives warps ``w`` and ``w + 2`` the two column halves
  of the same 32 rows; ``w + 2`` hands its value to ``w`` in shared memory;
* ``"lanes"``: the 64-row tile of one CTA (the 16-row TMEM loads), where
  each thread holds two rows and aligned groups of lanes share a row; the
  lanes fold by butterfly shuffles between lanes of the same row.

The walk claims the sinks' epilogue sites in order: the first site of the
accumulator waits for it, the last one releases it
(``claim_tcgen05_store_site``).
"""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING

from .... import exc
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ..device_state import Tcgen05Orientation
from ..emitters.memory_access import _cute_scalar_pointer_expr
from ..emitters.memory_access import _cute_tile_begin_expr
from ..math_templates import float_literal
from ..strategies import tcgen05_resolve_epilogue_tile
from ..tcgen05_constants import TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES

if TYPE_CHECKING:
    import ast
    from collections.abc import Sequence

    from ...inductor_lowering import CodegenState
    from ..device_state import CuteTcgen05StoreValue
    from .row_reduction import Tcgen05RowReductionSink

_ROW_MAJOR = "cutlass.utils.layout.LayoutEnum.ROW_MAJOR"


def _ownership(value: CuteTcgen05StoreValue) -> str | None:
    """How the TMEM load spreads the CTA's rows (module docstring)."""
    two_cta = value.lifecycle_context.is_two_cta
    rows = value.bm // 2 if two_cta else value.bm
    if rows == 128:
        return "thread"
    if rows == 64:
        return "warp_pair" if two_cta else "lanes"
    return None


def _refusal(
    state: CodegenState,
    value: CuteTcgen05StoreValue,
    sinks: Sequence[Tcgen05RowReductionSink],
) -> str | None:
    """What the sinks need that this epilogue lacks, or ``None``."""
    plan = state.device_function.cute_state.tcgen05.matmul_plan
    if value.epi_warp_count != 4 or value.epi_warp_groups != 1:
        return "one group of 4 epilogue warps"
    if _ownership(value) is None:
        return "a 64- or 128-row tile per CTA"
    if (
        value.orientation is not Tcgen05Orientation.MN
        or value.row_union is not None
        or value.segment_store_m_offset
        or value.split_k_last
        or value.split_k_cluster_idx
        or plan is None
        or plan.grouped is not None
        or plan.m_subtile_count != 1
    ):
        return "a dense M,N tile without K splits"
    if plan.has_store_warp:
        return "no store warp"
    if any(sink.chain.auxiliary_tensor_loads for sink in sinks):
        return "a chain without auxiliary loads"
    return None


def _combine(reduction_type: str, partial: str, value: str) -> str:
    """Elementwise combine of two register fragments (``TensorSSA``);
    ``value`` must be a name, which the ``max`` form reads four times."""
    if reduction_type == "sum":
        return f"{partial} + {value}"
    # NaN propagates as in torch.amax: a NaN value wins, and a NaN partial
    # stays (``value > NaN`` is false).
    return f"cute.where({value} != {value}, {value}, cute.where({value} > {partial}, {value}, {partial}))"


def _combine_scalar(reduction_type: str, partial: str, value: str) -> str:
    if reduction_type == "sum":
        return f"{partial} + {value}"
    return f"cute.arch.fmax({partial}, {value}, nan=True)"


def _reduce(reduction_type: str, fragment: str, identity: float) -> str:
    op = "ADD" if reduction_type == "sum" else "MAX"
    return f"{fragment}.reduce(cute.ReductionOp.{op}, {float_literal(identity)}, 0)"


def codegen_tcgen05_row_reductions(
    state: CodegenState,
    sinks: Sequence[Tcgen05RowReductionSink],
    value: CuteTcgen05StoreValue,
) -> list[ast.AST]:
    """The statements of the walk that stores ``sinks``."""
    if (refusal := _refusal(state, value, sinks)) is not None:
        raise exc.BackendUnsupported(
            "cute", f"a tcgen05 row-reduction epilogue needs {refusal}"
        )
    df = state.device_function
    env = CompileEnvironment.current()
    m_block_id, n_block_id = (env.resolve_block_id(s) for s in sinks[0].tile_shape)
    assert m_block_id is not None and n_block_id is not None
    m_size = env.block_sizes[m_block_id].size
    n_size = env.block_sizes[n_block_id].size
    if type(m_size) is not int or type(n_size) is not int:
        raise exc.BackendUnsupported(
            "cute", "a tcgen05 row-reduction epilogue needs static M and N"
        )
    claims = [df.cute_state.claim_tcgen05_store_site(value, s.store) for s in sinks]
    waits, releases = not claims[0][0], claims[-1][1]
    lifecycle = value.lifecycle_context
    acc_pipeline, acc_state = lifecycle.acc_pipeline, lifecycle.acc_consumer_state
    two_cta = lifecycle.is_two_cta
    bm, bn, bk = value.bm, value.bn, value.bk
    _, epi_tile_expr = tcgen05_resolve_epilogue_tile(
        bm=bm,
        bn=bn,
        is_two_cta=two_cta,
        elem_dtype="cutlass.Float32",
        c_layout=_ROW_MAJOR,
    )
    m_index = _cute_tile_begin_expr(state, env.block_sizes[m_block_id].var)
    n_index = _cute_tile_begin_expr(state, env.block_sizes[n_block_id].var)
    n = {
        key: df.new_var(f"tcgen05_red_{key}")
        for key in (
            "tAcc",
            "epi_tile",
            "atom",
            "tAcc_epi",
            "t2r",
            "thr_t2r",
            "tTR_tAcc",
            "cC",
            "tCcC",
            "tTR_cC",
            "tTR_rAcc",
            "subtile_count",
            "loaded",
            "cols",
            "col_ok",
            "row",
        )
    }
    partials = [df.new_var("tcgen05_red") for _ in sinks]
    body = [
        f"{n['tAcc']} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({value.epi_acc_frag_base})",
        f"{n['epi_tile']} = {epi_tile_expr}",
        f"{n['atom']} = cutlass.utils.blackwell_helpers.get_tmem_load_op(({bm // 2 if two_cta else bm}, {bn}, {bk}), {_ROW_MAJOR}, cutlass.Float32, cutlass.Float32, {n['epi_tile']}, {two_cta!s})",
        f"{n['tAcc_epi']} = cute.flat_divide({n['tAcc']}, {n['epi_tile']})",
        f"{n['t2r']} = cute.nvgpu.tcgen05.make_tmem_copy({n['atom']}, {n['tAcc_epi']}[(None, None, 0, 0, 0)])",
        f"{n['thr_t2r']} = {n['t2r']}.get_slice({value.epi_tidx})",
        f"{n['tTR_tAcc']} = {n['thr_t2r']}.partition_S({n['tAcc_epi']})[(None, None, None, None, None, {acc_state}.index)]",
        f"{n['tTR_tAcc']} = cute.group_modes({n['tTR_tAcc']}, 3, cute.rank({n['tTR_tAcc']}))",
        f"{n['cC']} = cute.local_tile(cute.make_identity_tensor(({m_size}, {n_size})), ({bm}, {bn}), (({m_index}) // cutlass.Int32({bm}), ({n_index}) // cutlass.Int32({bn})))",
        f"{n['tCcC']} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({value.thr_mma}.partition_C({n['cC']}))",
        f"{n['tTR_cC']} = {n['thr_t2r']}.partition_D(cute.flat_divide({n['tCcC']}, {n['epi_tile']}))",
        f"{n['tTR_cC']} = cute.group_modes({n['tTR_cC']}, 3, cute.rank({n['tTR_cC']}))",
        f"{n['tTR_rAcc']} = cute.make_rmem_tensor({n['tTR_cC']}[(None, None, None, 0)].shape, cutlass.Float32)",
        f"{n['subtile_count']} = cutlass.const_expr(cute.size({n['tTR_tAcc']}.shape, mode=[3]))",
    ]
    for sink, partial in zip(sinks, partials, strict=True):
        body += [
            f"{partial} = cute.make_rmem_tensor({n['tTR_rAcc']}.shape, cutlass.Float32)",
            f"{partial}.fill({float_literal(sink.identity)})",
        ]
    loop = [
        f"cute.copy({n['t2r']}, {n['tTR_tAcc']}[(None, None, None, cutlass.Int32(_tcgen05_subtile))], {n['tTR_rAcc']})",
        f"{n['loaded']} = {n['tTR_rAcc']}.load()",
    ]
    if waits:
        loop.insert(
            0,
            f"if _tcgen05_subtile == 0:\n    {acc_pipeline}.consumer_wait({acc_state})",
        )
    if n_size % bn:
        # Columns past N hold the zeros TMA loaded there; each sink reads its
        # reduction's identity instead (``_mask_to``).
        loop += [
            f"{n['cols']} = {n['tTR_cC']}[(None, None, None, cutlass.Int32(_tcgen05_subtile))]",
            f"{n['col_ok']} = cute.make_rmem_tensor({n['cols']}.shape, cutlass.Boolean)",
            (
                f"for _tcgen05_red_i in cutlass.range_constexpr(cute.size({n['col_ok']})):\n"
                f"    {n['col_ok']}[_tcgen05_red_i] = {n['cols']}[_tcgen05_red_i][1] < cutlass.Int32({n_size})"
            ),
        ]
    for sink, partial in zip(sinks, partials, strict=True):
        if sink.chain.steps:
            prelude, values = sink.chain.render_prelude_and_expr(
                n["loaded"], df.new_var, ""
            )
            loop += prelude.splitlines()
        else:
            values = n["loaded"]
        if n_size % bn:
            masked = df.new_var("tcgen05_red_masked")
            loop.append(
                f"{masked} = cute.where({n['col_ok']}.load(), {values}, {float_literal(sink.identity)})"
            )
            values = masked
        loop.append(
            f"{partial}.store({_combine(sink.reduction_type, f'{partial}.load()', values)})"
        )
    if releases:
        loop.append(
            f"if _tcgen05_subtile == {n['subtile_count']} - 1:\n"
            "    cute.arch.fence_view_async_tmem_load()\n"
            "    with cute.arch.elect_one():\n"
            f"        {acc_pipeline}.consumer_release({acc_state})"
        )
    body.append(
        f"for _tcgen05_subtile in cutlass.range({n['subtile_count']}, unroll_full=True):\n"
        + textwrap.indent("\n".join(loop), "    ")
    )
    column = f"({n_index}) // cutlass.Int32({bn})"
    exchange, prelude = _exchange_prelude(state, value, sinks)
    stores = _row_stores(
        state, value, sinks, partials, n["tTR_cC"], n["row"], m_size, column, exchange
    )
    body += stores
    if releases:
        body.append(f"if {lifecycle.epi_active}:\n    {acc_state}.advance()")
        if lifecycle.free_tmem_in_epilogue:
            body.append(
                f"if {lifecycle.epi_active}:\n"
                + textwrap.indent(
                    "\n".join(lifecycle.render_epilogue_tmem_free_lines()), "    "
                )
            )
    if value.use_role_local_epi:
        main = statement_from_string(
            "if True:\n" + textwrap.indent("\n".join(body), "    ")
        )
        sync_before = statement_from_string("cute.arch.sync_threads()")
        sync_after = statement_from_string("cute.arch.sync_threads()")
        df.cute_state.register_tcgen05_per_tile_stmts([sync_before, main, sync_after])
        df.cute_state.register_tcgen05_epi_role_stmts([main])
        stmts = [sync_before, main, sync_after]
    else:
        # Every warp runs the tile body; the epilogue warps reduce.
        stmts = [
            statement_from_string(
                "if True:\n    cute.arch.sync_threads()\n"
                f"    if {lifecycle.epi_active}:\n"
                + textwrap.indent("\n".join(body), "        ")
                + "\n    cute.arch.sync_threads()"
            )
        ]
    post_loop = (
        []
        if claims[0][0]
        else [
            statement_from_string(line)
            for line in lifecycle.render_store_post_loop_lines()
        ]
    )
    df.cute_state.register_tcgen05_post_loop_stmts(post_loop)
    return [*prelude, *stmts, *post_loop]


def _exchange_prelude(
    state: CodegenState,
    value: CuteTcgen05StoreValue,
    sinks: Sequence[Tcgen05RowReductionSink],
) -> tuple[str | None, list[ast.AST]]:
    """The shared-memory hand-off of ``"warp_pair"`` ownership: its name and
    its allocation, a static reservation the caller places in the epilogue
    role's prelude (``TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES`` per sink, which
    the pipeline SMEM facts charge)."""
    if _ownership(value) != "warp_pair":
        return None, []
    df = state.device_function
    exchange = df.new_var("tcgen05_red_exchange")
    count = TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES // 4 * len(sinks)
    stmt = statement_from_string(
        f"{exchange} = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, "
        f"{count}), cute.make_layout({count}))"
    )
    df.cute_state.register_tcgen05_epi_role_prelude_stmts([stmt])
    return exchange, [stmt]


def _row_stores(
    state: CodegenState,
    value: CuteTcgen05StoreValue,
    sinks: Sequence[Tcgen05RowReductionSink],
    partials: Sequence[str],
    coords: str,
    row: str,
    m_size: int,
    column: str,
    exchange: str | None,
) -> list[str]:
    """Reduce each partial fragment to its row(s) and store them; the warp
    pairs that share rows hand off through ``exchange``."""
    df = state.device_function
    env = CompileEnvironment.current()

    def store(sink: Tcgen05RowReductionSink, row_expr: str, value_expr: str) -> str:
        dest = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        pointer = _cute_scalar_pointer_expr(
            df.tensor_arg(dest).name, [row_expr, column]
        )
        return f"{pointer}.store({env.backend.dtype_str(dest.dtype)}({value_expr}))"

    ownership = _ownership(value)
    lines = [f"{row} = {coords}[0][0]"]
    folds = [df.new_var("tcgen05_red_row_value") for _ in sinks]
    if ownership == "lanes":
        return lines + _lane_row_stores(
            state, sinks, partials, coords, row, m_size, store
        )
    for sink, partial, fold in zip(sinks, partials, folds, strict=True):
        lines.append(
            f"{fold} = {_reduce(sink.reduction_type, f'{partial}.load()', sink.identity)}"
        )
    guard = f"{row} < cutlass.Int32({m_size})"
    barrier = None
    if ownership == "warp_pair":
        # Warp w + 2 hands its half row to warp w, which stores the row.
        assert exchange is not None
        slot = df.new_var("tcgen05_red_slot")
        barrier = df.new_var("tcgen05_red_barrier")
        warp = value.warp_idx
        lines += [
            f"{barrier} = cutlass.pipeline.NamedBarrier(barrier_id=cutlass.Int32({value.epilog_sync_barrier_id}), num_threads=cutlass.Int32(128))",
            f"{slot} = ({warp} % cutlass.Int32(2)) * cutlass.Int32(32) + cute.arch.lane_idx()",
            f"if {warp} >= cutlass.Int32(2):\n"
            + "\n".join(
                f"    {exchange}[{slot} + cutlass.Int32({64 * i})] = {fold}"
                for i, fold in enumerate(folds)
            ),
            f"{barrier}.arrive_and_wait()",
        ]
        for i, (sink, fold) in enumerate(zip(sinks, folds, strict=True)):
            other = f"{exchange}[{slot} + cutlass.Int32({64 * i})]"
            lines.append(
                f"{fold} = {_combine_scalar(sink.reduction_type, fold, other)}"
            )
        guard = f"{warp} < cutlass.Int32(2) and {guard}"
    lines.append(
        f"if {guard}:\n"
        + "\n".join(
            f"    {store(sink, row, fold)}"
            for sink, fold in zip(sinks, folds, strict=True)
        )
    )
    if barrier is not None:
        # The next tile's hand-off must not overwrite a value being read.
        lines.append(f"{barrier}.arrive_and_wait()")
    return lines


def _lane_row_stores(
    state: CodegenState,
    sinks: Sequence[Tcgen05RowReductionSink],
    partials: Sequence[str],
    coords: str,
    row: str,
    m_size: int,
    store: object,
) -> list[str]:
    """``"lanes"`` ownership: a thread holds two rows (``row`` and ``other``)
    and lanes of an aligned group share them. Each partial splits by row,
    then a butterfly over the lanes combines the values of lanes holding
    the same row; the lowest lane of each group stores."""
    df = state.device_function
    c0 = df.new_var("tcgen05_red_c0")
    same = df.new_var("tcgen05_red_same_row")
    other = df.new_var("tcgen05_red_other_row")
    lead = df.new_var("tcgen05_red_lead")
    lane = df.new_var("tcgen05_red_lane")
    lines = [
        f"{c0} = {coords}[(None, None, None, 0)]",
        f"{same} = cute.make_rmem_tensor({c0}.shape, cutlass.Boolean)",
        f"{other} = cutlass.Int32(-1)",
        (
            f"for _tcgen05_red_i in cutlass.range_constexpr(cute.size({same})):\n"
            f"    {same}[_tcgen05_red_i] = {c0}[_tcgen05_red_i][0] == {row}\n"
            f"    if {c0}[_tcgen05_red_i][0] != {row}:\n"
            f"        {other} = {c0}[_tcgen05_red_i][0]"
        ),
        f"{lane} = cute.arch.lane_idx()",
        f"{lead} = cutlass.Boolean(True)",
    ]
    rows = []
    for sink, partial in zip(sinks, partials, strict=True):
        identity = float_literal(sink.identity)
        mine = df.new_var("tcgen05_red_row_value")
        theirs = df.new_var("tcgen05_red_other_value")
        lines += [
            f"{mine} = {_reduce(sink.reduction_type, f'cute.where({same}.load(), {partial}.load(), {identity})', sink.identity)}",
            f"{theirs} = {_reduce(sink.reduction_type, f'cute.where({same}.load(), {identity}, {partial}.load())', sink.identity)}",
        ]
        rows.append((sink, mine, theirs))
    # The lanes of an aligned group hold the same two rows, so one row test
    # covers both values.
    exchange = [
        f"_tcgen05_red_peer_row = cute.arch.shuffle_sync_bfly({row}, offset=1 << _tcgen05_red_d)",
    ]
    combine = []
    for sink, mine, theirs in rows:
        exchange += [
            f"_tcgen05_red_peer_{mine} = cute.arch.shuffle_sync_bfly({mine}, offset=1 << _tcgen05_red_d)",
            f"_tcgen05_red_peer_{theirs} = cute.arch.shuffle_sync_bfly({theirs}, offset=1 << _tcgen05_red_d)",
        ]
        combine += [
            f"    {mine} = {_combine_scalar(sink.reduction_type, mine, f'_tcgen05_red_peer_{mine}')}",
            f"    {theirs} = {_combine_scalar(sink.reduction_type, theirs, f'_tcgen05_red_peer_{theirs}')}",
        ]
    lines.append(
        "for _tcgen05_red_d in cutlass.range_constexpr(5):\n"
        + textwrap.indent("\n".join(exchange), "    ")
        + f"\n    if _tcgen05_red_peer_row == {row}:\n"
        + textwrap.indent("\n".join(combine), "    ")
        + f"\n        if ({lane} & cutlass.Int32(1 << _tcgen05_red_d)) != cutlass.Int32(0):\n"
        f"            {lead} = cutlass.Boolean(False)"
    )
    assert callable(store)
    lines += [
        f"if {lead} and {row} < cutlass.Int32({m_size}):\n"
        + "\n".join(f"    {store(sink, row, mine)}" for sink, mine, _ in rows),
        f"if {lead} and {other} >= cutlass.Int32(0) and {other} < cutlass.Int32({m_size}):\n"
        + "\n".join(f"    {store(sink, other, theirs)}" for sink, _, theirs in rows),
    ]
    return lines
