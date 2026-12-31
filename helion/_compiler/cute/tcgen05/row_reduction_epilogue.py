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

A sink of a stored value rides the tile store that writes it instead
(``Tcgen05RowReductionRiders``): the store's own loop folds each subtile of
that value, whatever epilogue inputs produced it, then stores the rows with
the same three layouts.
"""

from __future__ import annotations

import dataclasses
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch

from .... import exc
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ..device_state import Tcgen05Orientation
from ..emitters.memory_access import _cute_scalar_pointer_expr
from ..emitters.memory_access import _cute_tile_begin_expr
from ..epilogue_fanout import FANOUT_CONFIG_KEY
from ..math_templates import float_literal
from ..strategies import tcgen05_resolve_epilogue_tile
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_C_STORE_MODE_NORMAL
from ..tcgen05_constants import TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY
from ..tcgen05_constants import TCGEN05_EPILOGUE_LAYOUT_NORMAL
from ..tcgen05_constants import TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES
from ..tcgen05_constants import tcgen05_col_reduction_exchange_bytes
from .pointwise_epilogue import emit_fx_dag
from .row_reduction import Tcgen05RowReductionSink
from .row_reduction import sink_uses_col_exchange

if TYPE_CHECKING:
    import ast
    from collections.abc import Sequence
    from typing import Protocol

    from ...inductor_lowering import CodegenState
    from ..cute_epilogue import Tcgen05UnaryEpilogueChain
    from ..device_state import CuteTcgen05StoreValue
    from .row_reduction import Tcgen05RowReductionRide

    class _SinkWithChain(Protocol):
        @property
        def chain(self) -> Tcgen05UnaryEpilogueChain: ...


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
    sinks: Sequence[_SinkWithChain],
    *,
    allow_aux: bool = False,
) -> str | None:
    """What the sinks need that this epilogue lacks, or ``None``."""
    plan = state.device_function.cute_state.tcgen05.matmul_plan
    if value.epi_warp_count != 4 or value.epi_warp_groups != 1:
        return "one group of 4 epilogue warps"
    if _ownership(value) is None:
        return "a 64- or 128-row tile per CTA"
    if (
        value.orientation is not Tcgen05Orientation.MN
        or value.transposed_output
        or value.row_union is not None
        or value.segment_store_m_offset
        or value.split_k_last
        or value.split_k_cluster_idx
        or plan is None
        or plan.grouped is not None
        or plan.m_subtile_count != 1
        or plan.n_subtile_count != 1
    ):
        return "a dense M,N tile without K splits"
    if plan.has_store_warp:
        return "no store warp"
    if not allow_aux and any(sink.chain.auxiliary_tensor_loads for sink in sinks):
        return "a chain without auxiliary loads"
    if any(
        isinstance(sink, Tcgen05RowReductionSink) and sink_uses_col_exchange(sink)
        for sink in sinks
    ):
        if _ownership(value) != "thread":
            return "a 128-row-per-CTA tile for column or 2-D tile reductions"
        if value.lifecycle_context.is_two_cta and (
            state.device_function.cute_state.tcgen05.col_reduction_ready_mbar_var
            is None
        ):
            return "two-CTA column-reduction cluster sync barriers"
    if value.lifecycle_context.is_two_cta:
        col_sinks = [
            sink
            for sink in sinks
            if isinstance(sink, Tcgen05RowReductionSink) and sink.axis == 0
        ]
        if any(sink.per_cta_128 for sink in col_sinks) and any(
            not sink.per_cta_128 for sink in col_sinks
        ):
            return "either all per-CTA 128-row or all ordinary column sinks on a 2-CTA tile"
    if any(
        isinstance(sink, Tcgen05RowReductionSink) and sink.per_strip_128
        for sink in sinks
    ):
        if value.bn == 256:
            if _ownership(value) != "thread" or (
                value.has_explicit_epilogue_tile
                and value.explicit_epi_tile_n is not None
                and 128 % value.explicit_epi_tile_n != 0
            ):
                return "a 128-row-per-CTA tile with subtile dividing 128 for 128-col strip reductions"
        elif value.bn != 128:
            return "a 128- or 256-column tile for 128-col strip reductions"
    return None


def _scalar_partial(
    value: CuteTcgen05StoreValue, sink: Tcgen05RowReductionSink
) -> bool:
    """Whether a rider folds the sink into one scalar, where each thread
    holds one row: a pairwise tree reduces each subtile's values in a
    transient fragment (a maximum of a widened 16-bit value reduces the
    stored values instead). A fragment-wide partial would stay live in registers
    through the store's whole loop: bf16 16384x768x3072 with LayerNorm
    statistics on the 256x256 CTA pair (GB300) ran 73.9 us with fragments,
    63.4 with scalars and 60.9 without the statistics."""
    return _ownership(value) != "lanes"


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
    if reduction_type == "amin":
        return f"cute.arch.fmin({partial}, {value}, nan=True)"
    return f"cute.arch.fmax({partial}, {value}, nan=True)"


def _reduce(reduction_type: str, fragment: str, identity: float) -> str:
    op = "ADD" if reduction_type == "sum" else "MAX"
    return f"{fragment}.reduce(cute.ReductionOp.{op}, {float_literal(identity)}, 0)"


def _leading_index_expr(state: CodegenState, leading_index: torch.fx.Node | int) -> str:
    """CuTe Int32 expression for a column-reduction sink's leading axis index."""
    if isinstance(leading_index, int):
        return f"cutlass.Int32({leading_index})"
    env = CompileEnvironment.current()
    block_id = env.resolve_block_id(leading_index.args[0].meta["val"])  # pyrefly: ignore [missing-attribute]
    assert block_id is not None
    return _cute_tile_begin_expr(state, env.block_sizes[block_id].var)


def _reduce_subtile_scalar_tree(
    tree: str, values: str, partial: str, reduction_type: str
) -> list[str]:
    """Fold ``values`` into ``partial`` via a balanced pairwise tree in ``tree``.

    The transient fragment folds pairwise: the upper half of the live entries
    into the lower one (the middle entry of an odd count stays), five steps for
    32 values. bf16 8192x30528x768 row sums of the stored value on the 256x256
    CTA pair (GB300) ran 245.1 us with the tree, 264.5 with ``TensorSSA.reduce``
    and 251.5 walking (222.1 without the sums); the row maxima 254.3 with the
    tree and 273.1 walking.
    """
    pair = _combine_scalar(
        reduction_type,
        f"{tree}[_tcgen05_red_i]",
        f"{tree}[_tcgen05_red_i + _tcgen05_red_n - _tcgen05_red_h]",
    )
    return [
        f"{tree}.store({values})",
        f"_tcgen05_red_n = cute.size({tree})",
        (
            "for _tcgen05_red_k in cutlass.range_constexpr(16):\n"
            "    if cutlass.const_expr(_tcgen05_red_n > 1):\n"
            "        _tcgen05_red_h = _tcgen05_red_n // 2\n"
            "        for _tcgen05_red_i in cutlass.range_constexpr(_tcgen05_red_h):\n"
            f"            {tree}[_tcgen05_red_i] = {pair}\n"
            "        _tcgen05_red_n = _tcgen05_red_n - _tcgen05_red_h"
        ),
        f"{partial} = {_combine_scalar(reduction_type, partial, f'{tree}[0]')}",
    ]


def _packed_col_sum_dtype(ride: Tcgen05RowReductionRide) -> torch.dtype | None:
    """Only defer an actual 16-bit -> fp32 widening through the first shuffle."""
    if ride.post_store_dag is not None or ride.suffix[-1:] != (torch.float32,):
        return None
    src = ride.suffix[-2] if len(ride.suffix) > 1 else ride.stored_dtype
    return (
        src
        if isinstance(src, torch.dtype) and src in (torch.bfloat16, torch.float16)
        else None
    )


def _packed_col_sum_first_step(
    dtype: torch.dtype, tree: str, rs_buf: str, col_lane: str, valid_row: str | None
) -> str:
    # For sum(y.float(), 0), keep y in its original dtype across the offset-16
    # shuffle. Each 32-column chunk exchanges eight words instead of sixteen.
    # The same adjacent columns are widened and added independently in fp32.
    # The warp MMA helper expands BF16 pairs with a shift and a mask,
    # saving a conversion on the dependency path after the shuffle.
    unpack = (
        "_cute_col_sum_unpack_bf16x2"
        if dtype == torch.bfloat16
        else "_cute_col_sum_unpack_f16x2"
    )
    mask = f" if {valid_row} else cutlass.Uint32(0)" if valid_row else ""
    return f"""    _tcgen05_words = cute.recast_tensor({tree}, cutlass.Uint32)
    _tcgen05_rs_hi = ({col_lane} & cutlass.Int32(16)) != cutlass.Int32(0)
    for _tcgen05_pair in cutlass.range_constexpr(8):
        _tcgen05_word = cutlass.const_expr(_tcgen05_col_ch * 16 + _tcgen05_pair)
        _tcgen05_lo = _tcgen05_words[_tcgen05_word]{mask}
        _tcgen05_hi = _tcgen05_words[_tcgen05_word + 8]{mask}
        _tcgen05_keep = _tcgen05_hi if _tcgen05_rs_hi else _tcgen05_lo
        _tcgen05_send = _tcgen05_lo if _tcgen05_rs_hi else _tcgen05_hi
        _tcgen05_peer = cute.arch.shuffle_sync_bfly(_tcgen05_send, offset=16)
        _tcgen05_pair_sum = cute.arch.add_packed_f32x2({unpack}(_tcgen05_keep), {unpack}(_tcgen05_peer))
        {rs_buf}[2 * _tcgen05_pair] = _tcgen05_pair_sum[0]
        {rs_buf}[2 * _tcgen05_pair + 1] = _tcgen05_pair_sum[1]
"""


def _col_subtile_scatter(
    state: CodegenState,
    value: CuteTcgen05StoreValue,
    sink: Tcgen05RowReductionSink,
    *,
    sink_slot: int,
    values: str,
    tree: str,
    coords: str,
    col_row: str,
    col_warp: str,
    col_lane: str,
    col_exchange: str,
    m_size: int,
    n_index: str,
    packed_dtype: torch.dtype | None = None,
) -> list[str]:
    """Warp-reduce one subtile's columns and scatter warp partials into
    ``col_exchange[sink_slot * 4 * bn + col_warp * bn + local_col]``.

    Runs inside the subtile loop with zero CTA barriers and zero cluster
    roundtrips: each subtile writes disjoint ``local_col`` columns, and
    :func:`_col_tile_combine_and_store` combines all subtiles and all column
    sinks in a single CTA barrier (and single 2-CTA DSMEM handshake) at tile
    exit.
    """
    df = state.device_function
    bn = value.bn
    slot_base = sink_slot * 4 * bn
    setup: list[str] = []
    if packed_dtype is not None:
        storage = (
            "cutlass.BFloat16" if packed_dtype == torch.bfloat16 else "cutlass.Float16"
        )
        packed = df.new_var("tcgen05_col_packed")
        setup.append(f"{packed} = cute.make_rmem_tensor({tree}.shape, {storage})")
        tree = packed
    valid_row = f"{col_row} < cutlass.Int32({m_size})" if m_size % value.bm else None

    def load(index: str) -> str:
        expr = f"{tree}[{index}]"
        if packed_dtype is not None:
            expr = f"cutlass.Float32({expr})"
        if valid_row:
            expr = f"({expr} if {valid_row} else cutlass.Float32({float_literal(sink.identity)}))"
        return expr

    val_expr = load("_tcgen05_col_i")
    bfly_combine = _combine_scalar(
        sink.reduction_type, "_tcgen05_col_v", "_tcgen05_col_p"
    )
    rs_combine = _combine_scalar(
        sink.reduction_type, "_tcgen05_rs_keep", "_tcgen05_rs_peer"
    )
    rs_buf = df.new_var("tcgen05_col_rs")
    rs_half_combine = _combine_scalar(
        sink.reduction_type, f"{rs_buf}[0]", "_tcgen05_rs_p16"
    )
    masked_val = load("_tcgen05_col_base + _tcgen05_col_j")
    if packed_dtype is None:
        init = (
            "    for _tcgen05_col_j in cutlass.range_constexpr(32):\n"
            f"        {rs_buf}[_tcgen05_col_j] = {masked_val}\n"
        )
        steps = 5
    else:
        init = _packed_col_sum_first_step(
            packed_dtype, tree, rs_buf, col_lane, valid_row
        )
        steps = 4
    return [
        *setup,
        f"{tree}.store({values})",
        f"_tcgen05_col_k = cutlass.const_expr(cute.size({tree}))",
        "assert cutlass.const_expr(_tcgen05_col_k <= 64)",
        "_tcgen05_col_chunks = cutlass.const_expr(_tcgen05_col_k // 32)",
        "_tcgen05_col_rem = cutlass.const_expr(_tcgen05_col_k - _tcgen05_col_chunks * 32)",
        "_tcgen05_col_has16 = cutlass.const_expr(_tcgen05_col_rem >= 16)",
        "_tcgen05_col_tail_start = cutlass.const_expr(_tcgen05_col_chunks * 32 + (16 if _tcgen05_col_has16 else 0))",
        f"_tcgen05_col_coords = {coords}[(None, None, None, cutlass.Int32(_tcgen05_subtile))]",
        f"_tcgen05_col_row_base = cutlass.Int32({slot_base}) + {col_warp} * cutlass.Int32({bn})",
        f"{rs_buf} = cute.make_rmem_tensor(32, cutlass.Float32)",
        # Reduce-scatter each 32-column chunk in 31 shuffles, or 23 for a
        # packed first step. At offsets 16, 8, 4, 2, 1 each lane keeps the
        # half matching its lane bit, ending with lane l holding
        # column (base + l) reduced over all 32 rows of the warp.
        (
            "for _tcgen05_col_ch in cutlass.range_constexpr(_tcgen05_col_chunks):\n"
            "    _tcgen05_col_base = cutlass.const_expr(_tcgen05_col_ch * 32)\n"
            f"{init}"
            f"    for _tcgen05_col_s in cutlass.range_constexpr({steps}):\n"
            f"        _tcgen05_col_half = cutlass.const_expr({1 << (steps - 1)} >> _tcgen05_col_s)\n"
            f"        _tcgen05_rs_hi = ({col_lane} & cutlass.Int32(_tcgen05_col_half)) != cutlass.Int32(0)\n"
            "        for _tcgen05_col_j in cutlass.range_constexpr(_tcgen05_col_half):\n"
            f"            _tcgen05_rs_lo_v = {rs_buf}[_tcgen05_col_j]\n"
            f"            _tcgen05_rs_hi_v = {rs_buf}[_tcgen05_col_j + _tcgen05_col_half]\n"
            "            _tcgen05_rs_keep = _tcgen05_rs_hi_v if _tcgen05_rs_hi else _tcgen05_rs_lo_v\n"
            "            _tcgen05_rs_send = _tcgen05_rs_lo_v if _tcgen05_rs_hi else _tcgen05_rs_hi_v\n"
            "            _tcgen05_rs_peer = cute.arch.shuffle_sync_bfly("
            "_tcgen05_rs_send, offset=_tcgen05_col_half)\n"
            f"            {rs_buf}[_tcgen05_col_j] = {rs_combine}\n"
            f"    _tcgen05_col_local = _tcgen05_col_coords[cutlass.Int32(_tcgen05_col_base) + {col_lane}][1] - cutlass.Int32({n_index})\n"
            f"    {col_exchange}[_tcgen05_col_row_base + _tcgen05_col_local] = {rs_buf}[0]"
        ),
        # Reduce-scatter a 16-column half-chunk (e.g. FP32 epi_tile_n=16) in
        # 16 shuffles (8 + 4 + 2 + 1 + final offset=16 combine between the two
        # 16-lane halves) instead of 16 * 5 = 80 shuffles.
        (
            "if cutlass.const_expr(_tcgen05_col_has16):\n"
            "    _tcgen05_col_base = cutlass.const_expr(_tcgen05_col_chunks * 32)\n"
            "    for _tcgen05_col_j in cutlass.range_constexpr(16):\n"
            f"        {rs_buf}[_tcgen05_col_j] = {masked_val}\n"
            "    for _tcgen05_col_s in cutlass.range_constexpr(4):\n"
            "        _tcgen05_col_half = cutlass.const_expr(8 >> _tcgen05_col_s)\n"
            f"        _tcgen05_rs_hi = ({col_lane} & cutlass.Int32(_tcgen05_col_half)) != cutlass.Int32(0)\n"
            "        for _tcgen05_col_j in cutlass.range_constexpr(_tcgen05_col_half):\n"
            f"            _tcgen05_rs_lo_v = {rs_buf}[_tcgen05_col_j]\n"
            f"            _tcgen05_rs_hi_v = {rs_buf}[_tcgen05_col_j + _tcgen05_col_half]\n"
            "            _tcgen05_rs_keep = _tcgen05_rs_hi_v if _tcgen05_rs_hi else _tcgen05_rs_lo_v\n"
            "            _tcgen05_rs_send = _tcgen05_rs_lo_v if _tcgen05_rs_hi else _tcgen05_rs_hi_v\n"
            "            _tcgen05_rs_peer = cute.arch.shuffle_sync_bfly("
            "_tcgen05_rs_send, offset=_tcgen05_col_half)\n"
            f"            {rs_buf}[_tcgen05_col_j] = {rs_combine}\n"
            f"    _tcgen05_rs_p16 = cute.arch.shuffle_sync_bfly({rs_buf}[0], offset=16)\n"
            f"    {rs_buf}[0] = {rs_half_combine}\n"
            f"    if {col_lane} < cutlass.Int32(16):\n"
            f"        {col_exchange}[_tcgen05_col_row_base + (_tcgen05_col_coords[cutlass.Int32(_tcgen05_col_base) + {col_lane}][1] - cutlass.Int32({n_index}))] = {rs_buf}[0]"
        ),
        (
            "for _tcgen05_col_i in cutlass.range_constexpr(_tcgen05_col_tail_start, _tcgen05_col_k):\n"
            f"    _tcgen05_col_v = {val_expr}\n"
            "    for _tcgen05_col_d in cutlass.range_constexpr(5):\n"
            "        _tcgen05_col_p = cute.arch.shuffle_sync_bfly("
            "_tcgen05_col_v, offset=1 << _tcgen05_col_d)\n"
            f"        _tcgen05_col_v = {bfly_combine}\n"
            f"    if {col_lane} == cutlass.Int32(_tcgen05_col_i % 32):\n"
            f"        {col_exchange}[_tcgen05_col_row_base + (_tcgen05_col_coords[cutlass.Int32(_tcgen05_col_i)][1] - cutlass.Int32({n_index}))] = _tcgen05_col_v"
        ),
    ]


def _col_tile_combine_and_store(
    state: CodegenState,
    value: CuteTcgen05StoreValue,
    col_sinks: Sequence[Tcgen05RowReductionSink],
    *,
    col_warp: str,
    col_lane: str,
    col_barrier: str,
    col_exchange: str,
    n_size: int,
    m_tile_id: str,
    n_index: str,
) -> list[str]:
    """Combine all ``col_sinks`` across the 4 epilogue warps (and across CTA 0 /
    CTA 1 via one DSMEM handshake on 2-CTA schedules) once per output tile,
    writing coalesced 128-thread partial outputs."""
    df = state.device_function
    env = CompileEnvironment.current()
    bn = value.bn
    col_blks = (bn + 127) // 128
    two_cta = value.lifecycle_context.is_two_cta
    tc_state = df.cute_state.tcgen05

    def _sink_store_spec(
        sink: Tcgen05RowReductionSink,
        *,
        row_id_expr: str = m_tile_id,
    ) -> tuple[str, str, str, str]:
        dest = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        dest_name = df.tensor_arg(dest).name
        dest_dtype = env.backend.dtype_str(dest.dtype)
        idx_prefix: list[str] = []
        if sink.leading_index is not None:
            idx_prefix.append(_leading_index_expr(state, sink.leading_index))
        idx_prefix.append(row_id_expr)
        pointer = _cute_scalar_pointer_expr(dest_name, [*idx_prefix, "_tcgen05_col_g"])
        c01 = _combine_scalar(sink.reduction_type, "_tcgen05_col_w0", "_tcgen05_col_w1")
        c23 = _combine_scalar(sink.reduction_type, "_tcgen05_col_w2", "_tcgen05_col_w3")
        ctot = _combine_scalar(sink.reduction_type, c01, c23)
        ctot_2cta = _combine_scalar(sink.reduction_type, ctot, "_tcgen05_col_peer")
        return pointer, dest_dtype, ctot, ctot_2cta

    tidx_line = f"_tcgen05_col_tidx = {col_warp} * cutlass.Int32(32) + {col_lane}"
    all_per_cta = all(sink.per_cta_128 for sink in col_sinks)
    if not two_cta or all_per_cta:
        # When ``all_per_cta`` holds on a 2-CTA schedule (bm=256), each CTA
        # already owns an exact 128-row slice and writes directly to
        # ``2 * m_tile_id + (cta_rank & 1)`` with zero DSMEM exchange.
        per_cta_row = (
            f"({m_tile_id} * cutlass.Int32(2) + "
            "(cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) & cutlass.Int32(1)))"
            if two_cta
            else m_tile_id
        )
        store_body: list[str] = []
        for slot, sink in enumerate(col_sinks):
            pointer, dest_dtype, ctot, _ = _sink_store_spec(
                sink, row_id_expr=per_cta_row
            )
            base = slot * 4 * bn
            store_body.extend(
                [
                    f"            _tcgen05_col_w0 = {col_exchange}[cutlass.Int32({base}) + _tcgen05_col_l]",
                    f"            _tcgen05_col_w1 = {col_exchange}[cutlass.Int32({base + bn}) + _tcgen05_col_l]",
                    f"            _tcgen05_col_w2 = {col_exchange}[cutlass.Int32({base + 2 * bn}) + _tcgen05_col_l]",
                    f"            _tcgen05_col_w3 = {col_exchange}[cutlass.Int32({base + 3 * bn}) + _tcgen05_col_l]",
                    f"            {pointer}.store({dest_dtype}({ctot}))",
                ]
            )
        return [
            f"{col_barrier}.arrive_and_wait()",
            tidx_line,
            (
                f"for _tcgen05_col_blk in cutlass.range_constexpr({col_blks}):\n"
                "    _tcgen05_col_l = cutlass.Int32(_tcgen05_col_blk * 128) + _tcgen05_col_tidx\n"
                f"    if _tcgen05_col_l < cutlass.Int32({bn}):\n"
                f"        _tcgen05_col_g = cutlass.Int32({n_index}) + _tcgen05_col_l\n"
                f"        if _tcgen05_col_g < cutlass.Int32({n_size}):\n"
                + "\n".join(store_body)
            ),
            f"{col_barrier}.arrive_and_wait()",
        ]

    ready_mbar = tc_state.col_reduction_ready_mbar_var
    done_mbar = tc_state.col_reduction_done_mbar_var
    phase_smem = tc_state.col_reduction_phase_var
    assert ready_mbar is not None and done_mbar is not None and phase_smem is not None
    cta0_body: list[str] = []
    cta1_body: list[str] = []
    for slot, sink in enumerate(col_sinks):
        pointer, dest_dtype, ctot, ctot_2cta = _sink_store_spec(sink)
        base = slot * 4 * bn
        cta0_body.extend(
            [
                f"                _tcgen05_col_w0 = {col_exchange}[cutlass.Int32({base}) + _tcgen05_col_l]",
                f"                _tcgen05_col_w1 = {col_exchange}[cutlass.Int32({base + bn}) + _tcgen05_col_l]",
                f"                _tcgen05_col_w2 = {col_exchange}[cutlass.Int32({base + 2 * bn}) + _tcgen05_col_l]",
                f"                _tcgen05_col_w3 = {col_exchange}[cutlass.Int32({base + 3 * bn}) + _tcgen05_col_l]",
                f"                _tcgen05_col_peer = _cute_cluster_load_remote_f32({col_exchange}.iterator + cutlass.Int32({base}) + _tcgen05_col_l, _tcgen05_col_peer_cta)",
                f"                {pointer}.store({dest_dtype}({ctot_2cta}))",
            ]
        )
        cta1_body.extend(
            [
                f"            _tcgen05_col_w0 = {col_exchange}[cutlass.Int32({base}) + _tcgen05_col_l]",
                f"            _tcgen05_col_w1 = {col_exchange}[cutlass.Int32({base + bn}) + _tcgen05_col_l]",
                f"            _tcgen05_col_w2 = {col_exchange}[cutlass.Int32({base + 2 * bn}) + _tcgen05_col_l]",
                f"            _tcgen05_col_w3 = {col_exchange}[cutlass.Int32({base + 3 * bn}) + _tcgen05_col_l]",
                f"            {col_exchange}[cutlass.Int32({base}) + _tcgen05_col_l] = {ctot}",
            ]
        )
    return [
        f"{col_barrier}.arrive_and_wait()",
        tidx_line,
        f"_tcgen05_col_ph = {phase_smem}[0]",
        "_tcgen05_col_cta = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())",
        "_tcgen05_col_peer_cta = _tcgen05_col_cta ^ cutlass.Int32(1)",
        (
            "if (_tcgen05_col_cta & cutlass.Int32(1)) == cutlass.Int32(0):\n"
            f"    _cute_mbar_wait_shared_cluster({ready_mbar}, _tcgen05_col_ph)\n"
            f"    for _tcgen05_col_blk in cutlass.range_constexpr({col_blks}):\n"
            "        _tcgen05_col_l = cutlass.Int32(_tcgen05_col_blk * 128) + _tcgen05_col_tidx\n"
            f"        if _tcgen05_col_l < cutlass.Int32({bn}):\n"
            f"            _tcgen05_col_g = cutlass.Int32({n_index}) + _tcgen05_col_l\n"
            f"            if _tcgen05_col_g < cutlass.Int32({n_size}):\n"
            + "\n".join(cta0_body)
            + "\n"
            f"    {col_barrier}.arrive_and_wait()\n"
            "    if _tcgen05_col_tidx == cutlass.Int32(0):\n"
            f"        {phase_smem}[0] = _tcgen05_col_ph ^ cutlass.Int32(1)\n"
            f"        _cute_mbar_arrive_relaxed_cluster({done_mbar}, _tcgen05_col_peer_cta)\n"
            f"    {col_barrier}.arrive_and_wait()\n"
            "else:\n"
            f"    for _tcgen05_col_blk in cutlass.range_constexpr({col_blks}):\n"
            "        _tcgen05_col_l = cutlass.Int32(_tcgen05_col_blk * 128) + _tcgen05_col_tidx\n"
            f"        if _tcgen05_col_l < cutlass.Int32({bn}):\n"
            + "\n".join(cta1_body)
            + "\n"
            f"    {col_barrier}.arrive_and_wait()\n"
            "    if _tcgen05_col_tidx == cutlass.Int32(0):\n"
            f"        {phase_smem}[0] = _tcgen05_col_ph ^ cutlass.Int32(1)\n"
            "        _cute_fence_release_shared_cluster()\n"
            f"        _cute_mbar_arrive_relaxed_cluster({ready_mbar}, _tcgen05_col_peer_cta)\n"
            f"    _cute_mbar_wait_shared_cluster({done_mbar}, _tcgen05_col_ph)\n"
            f"    {col_barrier}.arrive_and_wait()"
        ),
    ]


def _tile_reduce_and_store(
    state: CodegenState,
    value: CuteTcgen05StoreValue,
    sink: Tcgen05RowReductionSink,
    *,
    partial: str,
    col_row: str,
    col_warp: str,
    col_lane: str,
    col_barrier: str,
    col_exchange: str,
    m_size: int,
    m_tile_id: str,
    n_tile_id: str,
) -> list[str]:
    """Reduce a per-thread scalar partial over all 128 epilogue threads (and
    across CTA 0 / CTA 1 via DSMEM on 2-CTA schedules) and write one scalar to
    ``dest[[leading,] m_tile_id, n_tile_id]``."""
    df = state.device_function
    env = CompileEnvironment.current()
    dest = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
    dest_name = df.tensor_arg(dest).name
    dest_dtype = env.backend.dtype_str(dest.dtype)
    idx_prefix: list[str] = []
    if sink.leading_index is not None:
        idx_prefix.append(_leading_index_expr(state, sink.leading_index))
    pointer = _cute_scalar_pointer_expr(dest_name, [*idx_prefix, m_tile_id, n_tile_id])
    init_val = (
        f"({partial} if {col_row} < cutlass.Int32({m_size}) "
        f"else cutlass.Float32({float_literal(sink.identity)}))"
        if m_size % value.bm
        else partial
    )
    bfly = _combine_scalar(sink.reduction_type, "_tcgen05_t_v", "_tcgen05_t_p")
    c01 = _combine_scalar(sink.reduction_type, "_tcgen05_t_w0", "_tcgen05_t_w1")
    c23 = _combine_scalar(sink.reduction_type, "_tcgen05_t_w2", "_tcgen05_t_w3")
    cta_tot = _combine_scalar(sink.reduction_type, c01, c23)
    tot_2cta = _combine_scalar(sink.reduction_type, cta_tot, "_tcgen05_t_peer")
    two_cta = value.lifecycle_context.is_two_cta
    tc_state = df.cute_state.tcgen05
    if two_cta:
        ready_mbar = tc_state.col_reduction_ready_mbar_var
        done_mbar = tc_state.col_reduction_done_mbar_var
        phase_smem = tc_state.col_reduction_phase_var
        assert (
            ready_mbar is not None and done_mbar is not None and phase_smem is not None
        )
        pre = [
            f"_tcgen05_t_ph = {phase_smem}[0]",
            "_tcgen05_t_cta = cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster())",
            "_tcgen05_t_peer_cta = _tcgen05_t_cta ^ cutlass.Int32(1)",
        ]
        combine = [
            (
                "if (_tcgen05_t_cta & cutlass.Int32(1)) == cutlass.Int32(0):\n"
                f"    _cute_mbar_wait_shared_cluster({ready_mbar}, _tcgen05_t_ph)\n"
                f"    if {col_warp} == cutlass.Int32(0) and {col_lane} == cutlass.Int32(0):\n"
                f"        _tcgen05_t_w0 = {col_exchange}[0]\n"
                f"        _tcgen05_t_w1 = {col_exchange}[1]\n"
                f"        _tcgen05_t_w2 = {col_exchange}[2]\n"
                f"        _tcgen05_t_w3 = {col_exchange}[3]\n"
                f"        _tcgen05_t_peer = _cute_cluster_load_remote_f32({col_exchange}.iterator, _tcgen05_t_peer_cta)\n"
                f"        {pointer}.store({dest_dtype}({tot_2cta}))\n"
                f"    {col_barrier}.arrive_and_wait()\n"
                f"    if {col_warp} == cutlass.Int32(0) and {col_lane} == cutlass.Int32(0):\n"
                f"        {phase_smem}[0] = _tcgen05_t_ph ^ cutlass.Int32(1)\n"
                f"        _cute_mbar_arrive_relaxed_cluster({done_mbar}, _tcgen05_t_peer_cta)\n"
                f"    {col_barrier}.arrive_and_wait()\n"
                "else:\n"
                f"    if {col_warp} == cutlass.Int32(0) and {col_lane} == cutlass.Int32(0):\n"
                f"        _tcgen05_t_w0 = {col_exchange}[0]\n"
                f"        _tcgen05_t_w1 = {col_exchange}[1]\n"
                f"        _tcgen05_t_w2 = {col_exchange}[2]\n"
                f"        _tcgen05_t_w3 = {col_exchange}[3]\n"
                f"        {col_exchange}[0] = {cta_tot}\n"
                f"    {col_barrier}.arrive_and_wait()\n"
                f"    if {col_warp} == cutlass.Int32(0) and {col_lane} == cutlass.Int32(0):\n"
                f"        {phase_smem}[0] = _tcgen05_t_ph ^ cutlass.Int32(1)\n"
                "        _cute_fence_release_shared_cluster()\n"
                f"        _cute_mbar_arrive_relaxed_cluster({ready_mbar}, _tcgen05_t_peer_cta)\n"
                f"    _cute_mbar_wait_shared_cluster({done_mbar}, _tcgen05_t_ph)\n"
                f"    {col_barrier}.arrive_and_wait()"
            )
        ]
    else:
        pre = []
        combine = [
            (
                f"if {col_warp} == cutlass.Int32(0) and {col_lane} == cutlass.Int32(0):\n"
                f"    _tcgen05_t_w0 = {col_exchange}[0]\n"
                f"    _tcgen05_t_w1 = {col_exchange}[1]\n"
                f"    _tcgen05_t_w2 = {col_exchange}[2]\n"
                f"    _tcgen05_t_w3 = {col_exchange}[3]\n"
                f"    {pointer}.store({dest_dtype}({cta_tot}))"
            ),
            f"{col_barrier}.arrive_and_wait()",
        ]
    return [
        *pre,
        f"_tcgen05_t_v = {init_val}",
        (
            "for _tcgen05_t_d in cutlass.range_constexpr(5):\n"
            "    _tcgen05_t_p = cute.arch.shuffle_sync_bfly(_tcgen05_t_v, offset=1 << _tcgen05_t_d)\n"
            f"    _tcgen05_t_v = {bfly}"
        ),
        f"if {col_lane} == cutlass.Int32(0):\n    {col_exchange}[{col_warp}] = _tcgen05_t_v",
        f"{col_barrier}.arrive_and_wait()",
        *combine,
    ]


def tcgen05_rides_embeddable(
    state: CodegenState,
    value: CuteTcgen05StoreValue,
    sinks: Sequence[Tcgen05RowReductionSink],
) -> bool:
    """Whether the tile stores of ``value`` fold the sinks riding them in
    their own subtile walks (``Tcgen05RowReductionRide``): the plain TMA or
    SIMT store loop, without a cluster K split, shared fanout, epilogue
    rounds or a diagnostic layout, under an epilogue tile as tall as the
    CTA's rows, so that a thread keeps its rows through every subtile.
    Otherwise the sinks take their own walk."""
    config = state.device_function.config
    rows = value.bm // 2 if value.lifecycle_context.is_two_cta else value.bm
    has_col = any(sink.axis == 0 for sink in sinks)
    return (
        _refusal(state, value, sinks, allow_aux=True) is None
        and config.get(FANOUT_CONFIG_KEY, "off") != "shared"
        and config.get(TCGEN05_EPI_ROUND_SUBTILES_CONFIG_KEY, 1) == 1
        and config.get(
            TCGEN05_EPILOGUE_LAYOUT_CONFIG_KEY, TCGEN05_EPILOGUE_LAYOUT_NORMAL
        )
        == TCGEN05_EPILOGUE_LAYOUT_NORMAL
        and config.get(TCGEN05_C_STORE_MODE_CONFIG_KEY, TCGEN05_C_STORE_MODE_NORMAL)
        == TCGEN05_C_STORE_MODE_NORMAL
        and not value.split_k_cluster_recv
        and (not value.has_explicit_epilogue_tile or value.explicit_epi_tile_m == rows)
        and (
            not has_col
            or not value.has_explicit_epilogue_tile
            or (
                value.explicit_epi_tile_n is not None
                and value.explicit_epi_tile_n <= 64
            )
        )
        # an M-major 16-bit D loads TMEM with the 16-row atom, whose threads
        # hold four rows each (CUTLASS ``get_tmem_load_op``)
        and not value.output_column_major
    )


class Tcgen05RowReductionRiders:
    """The sinks a tile store's subtile walk folds as it passes.

    The store renders, per body (TMA or SIMT store loop), the riders' tile
    setup before its subtile loop, their fold after each subtile's value,
    and their row stores after the loop (``render``): each rider folds the
    subtile's value, in the store's dtype, through its suffix; the maximum
    of a widened 16-bit value reduces the stored values and widens once."""

    def __init__(
        self,
        state: CodegenState,
        value: CuteTcgen05StoreValue,
        sinks: Sequence[Tcgen05RowReductionSink],
        rides: Sequence[Tcgen05RowReductionRide],
    ) -> None:
        env = CompileEnvironment.current()
        m_block_id, n_block_id = (env.resolve_block_id(s) for s in sinks[0].tile_shape)
        assert m_block_id is not None and n_block_id is not None
        m_size = env.block_sizes[m_block_id].size
        n_size = env.block_sizes[n_block_id].size
        if type(m_size) is not int or type(n_size) is not int:
            raise exc.BackendUnsupported(
                "cute", "a tcgen05 row-reduction epilogue needs static M and N"
            )
        self.state, self.value = state, value
        self.sinks, self.rides = tuple(sinks), tuple(rides)
        self.m_size, self.n_size = m_size, n_size
        # The SMEM hand-off buffer(s), shared by the store's TMA and SIMT
        # bodies; the store returns ``prelude`` ahead of its own statements.
        self.exchange, self.col_exchange, self.prelude = _exchange_prelude(
            state, value, sinks
        )
        self.m_index = _cute_tile_begin_expr(state, env.block_sizes[m_block_id].var)
        self.n_index = _cute_tile_begin_expr(state, env.block_sizes[n_block_id].var)

    def render(
        self,
        *,
        carrier: str,
        stored: str,
        tiled_copy_t2r: str,
        epi_tile: str,
        retile: str | None,
        subtile_indent: str,
        aux_locals_by_expr: dict[object, str] | None = None,
        pre_cast_stored: str | None = None,
    ) -> tuple[str, str, str]:
        """``(setup, fold, stores)`` sources: ``setup`` and ``stores`` at the
        subtile loop's level, ``fold`` at ``subtile_indent`` after the line
        that binds ``stored``, the subtile's value. ``carrier`` holds the
        subtile's accumulator registers; ``retile`` is the tiled copy whose
        retiled view ``carrier`` is (``None``: the TMEM load's own)."""
        df = self.state.device_function
        env = CompileEnvironment.current()
        value = self.value
        bm, bn = value.bm, value.bn
        active = value.lifecycle_context.epi_active
        coords = df.new_var("tcgen05_red_tTR_cC")
        thr_copy = df.new_var("tcgen05_red_thr_t2r")
        row_indices = [i for i, s in enumerate(self.sinks) if s.axis == 1]
        col_indices = [i for i, s in enumerate(self.sinks) if s.axis == 0]
        tile_indices = [i for i, s in enumerate(self.sinks) if s.axis == 2]
        row_sinks = [self.sinks[i] for i in row_indices]
        tile_sinks = [self.sinks[i] for i in tile_indices]
        if any(s.per_cta_128 or s.per_strip_128 for s in self.sinks):
            df.cute_state.tcgen05.tile_factor_applied = True
        partials = [df.new_var("tcgen05_red") for _ in row_sinks]
        strip_hi_partials: list[str | None] = [
            df.new_var("tcgen05_red_hi") if (s.per_strip_128 and bn == 256) else None
            for s in row_sinks
        ]
        tile_partials = [df.new_var("tcgen05_tile_red") for _ in tile_sinks]
        setup = [
            f"{thr_copy} = {tiled_copy_t2r}.get_slice({value.epi_tidx})",
            f"{coords} = cute.local_tile(cute.make_identity_tensor(({self.m_size}, {self.n_size})), ({bm}, {bn}), (({self.m_index}) // cutlass.Int32({bm}), ({self.n_index}) // cutlass.Int32({bn})))",
            f"{coords} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({value.thr_mma}.partition_C({coords}))",
            f"{coords} = {thr_copy}.partition_D(cute.flat_divide({coords}, {epi_tile}))",
            *([f"{coords} = {retile}.retile({coords})"] if retile is not None else []),
            f"{coords} = cute.group_modes({coords}, 3, cute.rank({coords}))",
        ]
        scalar = [_scalar_partial(value, sink) for sink in row_sinks]
        tree = df.new_var("tcgen05_red_tree")
        if any(scalar) or col_indices or tile_indices:
            setup.append(
                f"{tree} = cute.make_rmem_tensor({carrier}.shape, cutlass.Float32)"
            )
        for sink, partial, hi_partial, is_scalar in zip(
            row_sinks, partials, strip_hi_partials, scalar, strict=True
        ):
            setup += (
                [f"{partial} = cutlass.Float32({float_literal(sink.identity)})"]
                if is_scalar
                else [
                    f"{partial} = cute.make_rmem_tensor({carrier}.shape, cutlass.Float32)",
                    f"{partial}.fill({float_literal(sink.identity)})",
                ]
            )
            if hi_partial is not None:
                setup.append(
                    f"{hi_partial} = cutlass.Float32({float_literal(sink.identity)})"
                )
        for sink, partial in zip(tile_sinks, tile_partials, strict=True):
            setup.append(f"{partial} = cutlass.Float32({float_literal(sink.identity)})")
        col_row = col_warp = col_lane = col_barrier = ""
        if col_indices or tile_indices:
            col_row = df.new_var("tcgen05_col_row")
            col_warp = df.new_var("tcgen05_col_warp")
            col_lane = df.new_var("tcgen05_col_lane")
            col_barrier = df.new_var("tcgen05_col_barrier")
            setup += [
                f"{col_row} = {coords}[0][0]",
                f"{col_warp} = {value.epi_tidx} // cutlass.Int32(32)",
                f"{col_lane} = {value.epi_tidx} % cutlass.Int32(32)",
                (
                    f"{col_barrier} = cutlass.pipeline.NamedBarrier("
                    f"barrier_id=cutlass.Int32({value.epilog_sync_barrier_id}), "
                    "num_threads=cutlass.Int32(128))"
                ),
            ]
        fold: list[str] = []
        raw_acc_var: str | None = None

        def _eval_rider_value(
            sink: Tcgen05RowReductionSink, ride: Tcgen05RowReductionRide
        ) -> str:
            nonlocal raw_acc_var
            if ride.post_store_dag is not None:
                assert ride.post_store_input is not None
                base_val = stored if ride.from_stored else pre_cast_stored
                assert base_val is not None
                if ride.stored_dtype in (torch.float16, torch.bfloat16):
                    widened = df.new_var("tcgen05_red_f32")
                    fold.append(f"{widened} = {base_val}.to(cutlass.Float32)")
                    base_val = widened
                bound = emit_fx_dag(
                    ride.post_store_dag,
                    {ride.post_store_input: base_val},
                    df.new_var,
                    fold,
                    prefix="tcgen05_red_pw",
                )
                return bound[sink.value]
            if ride.from_stored or (ride.from_pre_cast and pre_cast_stored is not None):
                if ride.from_stored:
                    values = stored
                else:
                    assert pre_cast_stored is not None
                    values = pre_cast_stored
                for op in ride.suffix:
                    step = df.new_var("tcgen05_red_step")
                    fold.append(
                        f"{step} = {values} * {values}"
                        if op == "square"
                        else f"{step} = {values}.to({env.backend.dtype_str(op)})"  # pyrefly: ignore [bad-argument-type]
                    )
                    values = step
                return values
            if raw_acc_var is None:
                raw_acc_var = df.new_var("tcgen05_red_acc")
                fold.append(f"{raw_acc_var} = {carrier}.load()")
            if not sink.chain.steps:
                return raw_acc_var
            allowed = frozenset(sink.chain.auxiliary_tensor_loads) | frozenset(
                sink.chain.runtime_scalars
            )
            bindings = {
                k: v for k, v in (aux_locals_by_expr or {}).items() if k in allowed
            }
            chain_prelude, result_expr = sink.chain.render_prelude_and_expr(
                raw_acc_var,
                df.new_var,
                "",
                aux_locals_by_expr=cast("Any", bindings) if bindings else None,
            )
            fold.extend(chain_prelude.splitlines())
            return result_expr

        col_ok = None
        if (row_sinks or tile_sinks) and self.n_size % bn:
            cols = df.new_var("tcgen05_red_cols")
            col_ok = df.new_var("tcgen05_red_col_ok")
            fold += [
                f"{cols} = {coords}[(None, None, None, cutlass.Int32(_tcgen05_subtile))]",
                f"{col_ok} = cute.make_rmem_tensor({carrier}.shape, cutlass.Boolean)",
                (
                    f"for _tcgen05_red_i in cutlass.range_constexpr(cute.size({col_ok})):\n"
                    f"    {col_ok}[_tcgen05_red_i] = {cols}[_tcgen05_red_i][1] < cutlass.Int32({self.n_size})"
                ),
            ]
        for idx, partial, hi_partial, is_scalar in zip(
            row_indices, partials, strip_hi_partials, scalar, strict=True
        ):
            sink, ride = self.sinks[idx], self.rides[idx]
            if (
                ride.from_stored
                and is_scalar
                and ride.post_store_dag is None
                and sink.reduction_type == "max"
                and ride.suffix == (torch.float32,)
                and ride.stored_dtype in (torch.bfloat16, torch.float16)
            ):
                # ``torch.amax(v.to(torch.float32), 1)`` of a 16-bit stored
                # value: widening is exact and monotone, so the stored values
                # reduce in their own dtype (NaN-propagating, as the FP32
                # maximum) and widen once. bf16 16384x50008x768 row maxima on
                # the 256x256 CTA pair (GB300) ran 824 us against 905 widening
                # each value first (798 without the maxima).
                narrow = stored
                if col_ok is not None:
                    # (the identity in the stored dtype: ``cute.where`` takes
                    # a Python float as FP32)
                    narrow = df.new_var("tcgen05_red_masked")
                    identity = f"{env.backend.dtype_str(ride.stored_dtype)}({float_literal(sink.identity)})"
                    fold.append(
                        f"{narrow} = cute.where({col_ok}.load(), {stored}, {identity})"
                    )
                subtile_max = df.new_var("tcgen05_red_max")
                fold.append(
                    f"{subtile_max} = cutlass.Float32({narrow}.reduce(cute.ReductionOp.MAX, {float_literal(sink.identity)}, 0))"
                )
                if hi_partial is not None:
                    fold.append(
                        f"if _tcgen05_subtile < cutlass.const_expr(cute.size({coords}.shape, mode=[3]) // 2):\n"
                        f"    {partial} = {_combine_scalar('max', partial, subtile_max)}\n"
                        f"else:\n"
                        f"    {hi_partial} = {_combine_scalar('max', hi_partial, subtile_max)}"
                    )
                else:
                    fold.append(
                        f"{partial} = {_combine_scalar('max', partial, subtile_max)}"
                    )
                continue
            values = _eval_rider_value(sink, ride)
            red_op = sink.reduction_type
            if col_ok is not None:
                masked = df.new_var("tcgen05_red_masked")
                fold.append(
                    f"{masked} = cute.where({col_ok}.load(), {values}, {float_literal(sink.identity)})"
                )
                values = masked
            if is_scalar:
                if hi_partial is not None:
                    tree_lines = _reduce_subtile_scalar_tree(
                        tree, values, partial, red_op
                    )
                    # Fold the subtile fragment ONCE before selecting the low
                    # vs high 128-col strip scalar accumulator (avoids
                    # duplicating the pairwise tree across both branches).
                    fold.extend(tree_lines[:-1])
                    fold.append(
                        f"if _tcgen05_subtile < cutlass.const_expr(cute.size({coords}.shape, mode=[3]) // 2):\n"
                        f"    {partial} = {_combine_scalar(red_op, partial, f'{tree}[0]')}\n"
                        f"else:\n"
                        f"    {hi_partial} = {_combine_scalar(red_op, hi_partial, f'{tree}[0]')}"
                    )
                else:
                    fold.extend(
                        _reduce_subtile_scalar_tree(tree, values, partial, red_op)
                    )
                continue
            fold.append(
                f"{partial}.store({_combine(sink.reduction_type, f'{partial}.load()', values)})"
            )
        for idx, partial in zip(tile_indices, tile_partials, strict=True):
            sink, ride = self.sinks[idx], self.rides[idx]
            values = _eval_rider_value(sink, ride)
            if col_ok is not None:
                masked = df.new_var("tcgen05_red_masked")
                fold.append(
                    f"{masked} = cute.where({col_ok}.load(), {values}, {float_literal(sink.identity)})"
                )
                values = masked
            fold.extend(
                _reduce_subtile_scalar_tree(tree, values, partial, sink.reduction_type)
            )
        m_tile_id = f"({self.m_index}) // cutlass.Int32({bm})"
        n_tile_id = f"({self.n_index}) // cutlass.Int32({bn})"
        for slot, idx in enumerate(col_indices):
            sink, ride = self.sinks[idx], self.rides[idx]
            packed_dtype = None
            # Keep the original schedule beside transcendental ops. On GB300
            # the packed first shuffle for sum(y.bfloat16().float(), 0) cut
            # 8192x1024x4096 with a mask from 52.40 to 51.25 us, but slowed
            # 16384x768x3072 with erf and exp from 120.74 to 147.40 us.
            if (
                sink.reduction_type == "sum"
                and not sink.chain.transcendental_op_count
                and (
                    ride.from_stored
                    or (ride.from_pre_cast and pre_cast_stored is not None)
                )
            ):
                packed_dtype = _packed_col_sum_dtype(ride)
                if packed_dtype is not None:
                    ride = dataclasses.replace(ride, suffix=ride.suffix[:-1])
            values = _eval_rider_value(sink, ride)
            assert self.col_exchange is not None
            fold.extend(
                _col_subtile_scatter(
                    self.state,
                    value,
                    sink,
                    sink_slot=slot,
                    values=values,
                    tree=tree,
                    coords=coords,
                    col_row=col_row,
                    col_warp=col_warp,
                    col_lane=col_lane,
                    col_exchange=self.col_exchange,
                    packed_dtype=packed_dtype,
                    m_size=self.m_size,
                    n_index=self.n_index,
                )
            )
        stores: list[str] = (
            _row_stores(
                self.state,
                value,
                row_sinks,
                partials,
                coords,
                df.new_var("tcgen05_red_row"),
                self.m_size,
                n_tile_id,
                self.exchange,
                scalar,
                strip_hi_partials=strip_hi_partials,
            )
            if row_sinks
            else []
        )
        col_sinks = [self.sinks[i] for i in col_indices]
        if col_sinks:
            assert self.col_exchange is not None
            stores.extend(
                _col_tile_combine_and_store(
                    self.state,
                    value,
                    col_sinks,
                    col_warp=col_warp,
                    col_lane=col_lane,
                    col_barrier=col_barrier,
                    col_exchange=self.col_exchange,
                    n_size=self.n_size,
                    m_tile_id=m_tile_id,
                    n_index=self.n_index,
                )
            )
        for sink, partial in zip(tile_sinks, tile_partials, strict=True):
            assert self.col_exchange is not None
            stores.extend(
                _tile_reduce_and_store(
                    self.state,
                    value,
                    sink,
                    partial=partial,
                    col_row=col_row,
                    col_warp=col_warp,
                    col_lane=col_lane,
                    col_barrier=col_barrier,
                    col_exchange=self.col_exchange,
                    m_size=self.m_size,
                    m_tile_id=m_tile_id,
                    n_tile_id=n_tile_id,
                )
            )
        # Only the epilogue warps store; a role-local tile body runs on them
        # alone, while every warp runs the flat kernel's.
        stores_source = "\n".join(stores)
        if stores_source and not value.use_role_local_epi:
            stores_source = f"if {active}:\n" + textwrap.indent(stores_source, "    ")
        return (
            "\n".join(setup) + "\n",
            textwrap.indent("\n".join(fold), subtile_indent) + "\n",
            (stores_source + "\n") if stores_source else "",
        )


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
    exchange, col_exchange, prelude = _exchange_prelude(state, value, sinks)
    row_sinks = [s for s in sinks if s.axis == 1]
    col_sinks = [s for s in sinks if s.axis == 0]
    tile_sinks = [s for s in sinks if s.axis == 2]
    if any(s.per_cta_128 or s.per_strip_128 for s in sinks):
        df.cute_state.tcgen05.tile_factor_applied = True
    partials = [df.new_var("tcgen05_red") for _ in row_sinks]
    strip_hi_partials: list[str | None] = [
        df.new_var("tcgen05_red_hi") if (s.per_strip_128 and bn == 256) else None
        for s in row_sinks
    ]
    tile_partials = [df.new_var("tcgen05_tile_red") for _ in tile_sinks]
    # The walk keeps a fragment per sink: its loop holds nothing else, and the
    # fragment's independent adds beat a per-subtile reduction (bf16
    # 4096x4096x512 relu + row sums, 256x256 CTA pair, GB300: 19.0 us
    # against 23.6, 18.8 without the sums).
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
    for sink, partial, hi_partial in zip(
        row_sinks, partials, strip_hi_partials, strict=True
    ):
        body += [
            f"{partial} = cute.make_rmem_tensor({n['tTR_rAcc']}.shape, cutlass.Float32)",
            f"{partial}.fill({float_literal(sink.identity)})",
        ]
        if hi_partial is not None:
            body += [
                f"{hi_partial} = cute.make_rmem_tensor({n['tTR_rAcc']}.shape, cutlass.Float32)",
                f"{hi_partial}.fill({float_literal(sink.identity)})",
            ]
    for sink, partial in zip(tile_sinks, tile_partials, strict=True):
        body.append(f"{partial} = cutlass.Float32({float_literal(sink.identity)})")
    col_tree = col_row = col_warp = col_lane = col_barrier = ""
    if col_sinks or tile_sinks:
        col_tree = df.new_var("tcgen05_col_tree")
        col_row = df.new_var("tcgen05_col_row")
        col_warp = df.new_var("tcgen05_col_warp")
        col_lane = df.new_var("tcgen05_col_lane")
        col_barrier = df.new_var("tcgen05_col_barrier")
        body += [
            f"{col_tree} = cute.make_rmem_tensor({n['tTR_rAcc']}.shape, cutlass.Float32)",
            f"{col_row} = {n['tTR_cC']}[0][0]",
            f"{col_warp} = {value.epi_tidx} // cutlass.Int32(32)",
            f"{col_lane} = {value.epi_tidx} % cutlass.Int32(32)",
            (
                f"{col_barrier} = cutlass.pipeline.NamedBarrier("
                f"barrier_id=cutlass.Int32({value.epilog_sync_barrier_id}), "
                "num_threads=cutlass.Int32(128))"
            ),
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
    if (row_sinks or tile_sinks) and n_size % bn:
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
    for sink, partial, hi_partial in zip(
        row_sinks, partials, strip_hi_partials, strict=True
    ):
        if sink.chain.steps:
            chain_prelude, values = sink.chain.render_prelude_and_expr(
                n["loaded"], df.new_var, ""
            )
            loop += chain_prelude.splitlines()
        else:
            values = n["loaded"]
        if n_size % bn:
            masked = df.new_var("tcgen05_red_masked")
            loop.append(
                f"{masked} = cute.where({n['col_ok']}.load(), {values}, {float_literal(sink.identity)})"
            )
            values = masked
        if hi_partial is not None:
            loop.append(
                f"if _tcgen05_subtile < cutlass.const_expr({n['subtile_count']} // 2):\n"
                f"    {partial}.store({_combine(sink.reduction_type, f'{partial}.load()', values)})\n"
                f"else:\n"
                f"    {hi_partial}.store({_combine(sink.reduction_type, f'{hi_partial}.load()', values)})"
            )
        else:
            loop.append(
                f"{partial}.store({_combine(sink.reduction_type, f'{partial}.load()', values)})"
            )
    for sink, partial in zip(tile_sinks, tile_partials, strict=True):
        if sink.chain.steps:
            chain_prelude, values = sink.chain.render_prelude_and_expr(
                n["loaded"], df.new_var, ""
            )
            loop += chain_prelude.splitlines()
        else:
            values = n["loaded"]
        if n_size % bn:
            masked = df.new_var("tcgen05_red_masked")
            loop.append(
                f"{masked} = cute.where({n['col_ok']}.load(), {values}, {float_literal(sink.identity)})"
            )
            values = masked
        loop.extend(
            _reduce_subtile_scalar_tree(col_tree, values, partial, sink.reduction_type)
        )
    m_tile_id = f"({m_index}) // cutlass.Int32({bm})"
    for slot, sink in enumerate(col_sinks):
        if sink.chain.steps:
            chain_prelude, values = sink.chain.render_prelude_and_expr(
                n["loaded"], df.new_var, ""
            )
            loop += chain_prelude.splitlines()
        else:
            values = n["loaded"]
        assert col_exchange is not None
        loop.extend(
            _col_subtile_scatter(
                state,
                value,
                sink,
                sink_slot=slot,
                values=values,
                tree=col_tree,
                coords=n["tTR_cC"],
                col_row=col_row,
                col_warp=col_warp,
                col_lane=col_lane,
                col_exchange=col_exchange,
                m_size=m_size,
                n_index=n_index,
            )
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
    stores = (
        _row_stores(
            state,
            value,
            row_sinks,
            partials,
            n["tTR_cC"],
            n["row"],
            m_size,
            column,
            exchange,
            [False] * len(row_sinks),
            strip_hi_partials=strip_hi_partials,
        )
        if row_sinks
        else []
    )
    body += stores
    if col_sinks:
        assert col_exchange is not None
        body.extend(
            _col_tile_combine_and_store(
                state,
                value,
                col_sinks,
                col_warp=col_warp,
                col_lane=col_lane,
                col_barrier=col_barrier,
                col_exchange=col_exchange,
                n_size=n_size,
                m_tile_id=m_tile_id,
                n_index=n_index,
            )
        )
    for sink, partial in zip(tile_sinks, tile_partials, strict=True):
        assert col_exchange is not None
        body.extend(
            _tile_reduce_and_store(
                state,
                value,
                sink,
                partial=partial,
                col_row=col_row,
                col_warp=col_warp,
                col_lane=col_lane,
                col_barrier=col_barrier,
                col_exchange=col_exchange,
                m_size=m_size,
                m_tile_id=m_tile_id,
                n_tile_id=column,
            )
        )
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
        [
            statement_from_string(line)
            for line in lifecycle.render_store_post_loop_lines()
        ]
        if df.cute_state.owns_tcgen05_teardown(
            value, is_secondary=claims[0][0], is_final=releases
        )
        else []
    )
    df.cute_state.register_tcgen05_post_loop_stmts(post_loop)
    return [*prelude, *stmts, *post_loop]


def _exchange_prelude(
    state: CodegenState,
    value: CuteTcgen05StoreValue,
    sinks: Sequence[Tcgen05RowReductionSink],
) -> tuple[str | None, str | None, list[ast.AST]]:
    """The shared-memory hand-off buffers: ``(row_exchange, col_exchange, stmts)``.

    ``row_exchange`` serves ``"warp_pair"`` row reductions
    (``TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES`` per row sink); ``col_exchange``
    serves 128-row-per-CTA column reductions (``axis=0``) and 2-D tile
    reductions (``axis=2``) on both 1-CTA ``bm=128`` and 2-CTA ``bm=256``
    schedules, sized via ``tcgen05_col_reduction_exchange_bytes(bn, sinks)`` to
    hold all 4 warps' partials across every column sink in a tile.
    """
    df = state.device_function
    row_exchange: str | None = None
    col_exchange: str | None = None
    stmts: list[ast.AST] = []
    row_sinks = [s for s in sinks if s.axis == 1]
    has_col = any(sink_uses_col_exchange(s) for s in sinks)
    if row_sinks and _ownership(value) == "warp_pair":
        row_exchange = df.new_var("tcgen05_red_exchange")
        count = TCGEN05_ROW_REDUCTION_EXCHANGE_BYTES // 4 * len(row_sinks)
        stmts.append(
            statement_from_string(
                f"{row_exchange} = cute.make_tensor(cute.arch.alloc_smem("
                f"cutlass.Float32, {count}), cute.make_layout({count}))"
            )
        )
    if has_col:
        all_col_sinks = max(
            (
                sum(1 for s in group if s.axis == 0)
                for group in df.cute_state.tcgen05.row_reduction_sinks.values()
            ),
            default=0,
        )
        col_sink_count = max(sum(1 for s in sinks if s.axis == 0), all_col_sinks)
        col_count = tcgen05_col_reduction_exchange_bytes(value.bn, col_sink_count) // 4
        existing = df.cute_state.tcgen05.col_reduction_exchange_var
        if (
            existing is not None
            and df.cute_state.tcgen05.col_reduction_exchange_capacity >= col_count
        ):
            col_exchange = existing
        else:
            col_exchange = df.new_var("tcgen05_col_exchange")
            df.cute_state.tcgen05.col_reduction_exchange_var = col_exchange
            df.cute_state.tcgen05.col_reduction_exchange_capacity = col_count
            stmts.append(
                statement_from_string(
                    f"{col_exchange} = cute.make_tensor(cute.arch.alloc_smem("
                    f"cutlass.Float32, {col_count}), cute.make_layout({col_count}))"
                )
            )
    if stmts:
        df.cute_state.register_tcgen05_epi_role_prelude_stmts(stmts)
    return row_exchange, col_exchange, stmts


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
    scalar: Sequence[bool],
    *,
    strip_hi_partials: Sequence[str | None] = (),
) -> list[str]:
    """Reduce each partial fragment to its row(s) (a ``scalar`` partial is
    its row's already) and store them; the warp pairs that share rows hand
    off through ``exchange``."""
    df = state.device_function
    env = CompileEnvironment.current()

    def store_at(
        sink: Tcgen05RowReductionSink, row_expr: str, col_expr: str, value_expr: str
    ) -> str:
        dest = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        tensor_name = df.tensor_arg(dest).name
        df.placeholder_args.add(tensor_name)
        if sink.is_atomic:
            from ..atomic_ops import _cute_atomic_callee
            from ..atomic_ops import _resolve_cute_atomic_kwargs
            from ..atomic_pointer import cute_coord_pointer_expr

            indices = [
                *(f"cutlass.Int32({idx})" for idx in sink.leading_indices),
                row_expr,
            ]
            pointer = cute_coord_pointer_expr(tensor_name, indices)
            callee = _cute_atomic_callee("atomic_add", dest.dtype)
            kw = _resolve_cute_atomic_kwargs("atomic_add", ["val"])[0]
            return (
                f"{callee}({pointer}, {kw}={env.backend.dtype_str(dest.dtype)}"
                f"({value_expr}), sem={sink.sem!r})"
            )
        idx_prefix: list[str] = []
        if sink.leading_index is not None:
            idx_prefix.append(_leading_index_expr(state, sink.leading_index))
        pointer = _cute_scalar_pointer_expr(
            tensor_name, [*idx_prefix, row_expr, col_expr]
        )
        return f"{pointer}.store({env.backend.dtype_str(dest.dtype)}({value_expr}))"

    def store(sink: Tcgen05RowReductionSink, row_expr: str, value_expr: str) -> str:
        return store_at(sink, row_expr, column, value_expr)

    ownership = _ownership(value)
    lines = [f"{row} = {coords}[0][0]"]
    folds = [df.new_var("tcgen05_red_row_value") for _ in sinks]
    hi_list: list[str | None] = (
        list(strip_hi_partials) if strip_hi_partials else [None] * len(sinks)
    )
    if ownership == "lanes":
        return lines + _lane_row_stores(
            state, sinks, partials, coords, row, m_size, store
        )
    hi_folds: list[str | None] = [
        df.new_var("tcgen05_red_row_value_hi") if hi is not None else None
        for hi in hi_list
    ]
    for sink, partial, fold, hi_partial, hi_fold, is_scalar in zip(
        sinks, partials, folds, hi_list, hi_folds, scalar, strict=True
    ):
        lines.append(
            f"{fold} = {partial}"
            if is_scalar
            else f"{fold} = {_reduce(sink.reduction_type, f'{partial}.load()', sink.identity)}"
        )
        if hi_partial is not None and hi_fold is not None:
            lines.append(
                f"{hi_fold} = {hi_partial}"
                if is_scalar
                else f"{hi_fold} = {_reduce(sink.reduction_type, f'{hi_partial}.load()', sink.identity)}"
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
    store_lines: list[str] = []
    for sink, fold, hi_fold in zip(sinks, folds, hi_folds, strict=True):
        if hi_fold is not None:
            col0 = f"(({column}) * cutlass.Int32(2))"
            col1 = f"(({column}) * cutlass.Int32(2) + cutlass.Int32(1))"
            dest = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
            dest_strides = dest.stride()
            from ..memory_ops import cute_tensor_base_is_aligned

            can_v2_f32 = (
                not sink.is_atomic
                and dest.dtype is torch.float32
                and len(dest_strides) >= 2
                and dest_strides[-1] == 1
                and cute_tensor_base_is_aligned(env, dest, 8)
                and all(
                    (type(s) is int and s % 2 == 0)
                    or (
                        isinstance(s, torch.SymInt)
                        and s.node.is_constant()
                        and isinstance(s.node.hint, int)
                        and s.node.hint % 2 == 0
                    )
                    for s in dest_strides[:-1]
                )
            )
            if can_v2_f32:
                tensor_name = df.tensor_arg(dest).name
                df.placeholder_args.add(tensor_name)
                idx_prefix: list[str] = []
                if sink.leading_index is not None:
                    idx_prefix.append(_leading_index_expr(state, sink.leading_index))
                ptr0 = _cute_scalar_pointer_expr(tensor_name, [*idx_prefix, row, col0])
                store_lines.append(
                    f"    _cute_stg_v2_f32(cutlass.Int64(({ptr0}).toint()), "
                    f"cutlass.Float32({fold}), cutlass.Float32({hi_fold}))"
                )
            else:
                store_lines.extend(
                    (
                        f"    {store_at(sink, row, col0, fold)}",
                        f"    {store_at(sink, row, col1, hi_fold)}",
                    )
                )
        else:
            store_lines.append(f"    {store(sink, row, fold)}")
    lines.append(f"if {guard}:\n" + "\n".join(store_lines))
    if barrier is not None:
        # The next tile's hand-off must not overwrite a value being read.
        lines.append(f"{barrier}.arrive_and_wait()")
    return lines


def other_row_lines(other: str, coords: str, row: str) -> list[str]:
    """Find the row of ``coords`` that is not ``row``, or -1, where a thread holds
    elements of two rows (``"lanes"`` ownership).

    A coordinate has the type of the kernel's indices, and is Int32 if one tile has all
    rows. The DSL refuses a variable with one type on one path and another on another."""
    index = CompileEnvironment.current().index_type()
    return [
        f"{other} = {index}(-1)",
        f"for _{other}_i in cutlass.range_constexpr(cute.size({coords})):",
        f"    if {coords}[_{other}_i][0] != {row}:",
        f"        {other} = {index}({coords}[_{other}_i][0])",
    ]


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
        f"{same} = cute.make_rmem_tensor({partials[0]}.shape, cutlass.Boolean)",
        (
            f"for _tcgen05_red_i in cutlass.range_constexpr(cute.size({same})):\n"
            f"    {same}[_tcgen05_red_i] = {c0}[_tcgen05_red_i][0] == {row}"
        ),
        "\n".join(other_row_lines(other, c0, row)),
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
