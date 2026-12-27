"""CuteBackend's plan for the matmuls helion.inductor lowers
(``Backend.inductor_matmul_plan``): the tcgen05 rules of
``tcgen05/search_plan.py`` and the CTA-pair tile model of
``dense_aligned_n.py``, for 16-bit products (and TF32 transposes) on
SM100-family GPUs."""

from __future__ import annotations

import functools
import hashlib
import math
import pathlib
import sys
from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor.runtime.hints import DeviceProperties

from ...runtime.cute import arg_signature
from .. import inductor_matmul
from ..inductor_matmul import MatmulPlan
from ..inductor_matmul import MatmulTile
from ..inductor_matmul import ReducedGrid
from . import cp_async_operand
from . import cute_mma_dag
from . import cute_warp_mma_gemm
from . import dense_aligned_n
from . import stage_aligned_operands
from . import tcgen05_constants
from . import unroll_lane_loads
from .autotune import config_keys
from .cute_mma_dag import mma_dag_takes_row
from .dense_aligned_n import dense_aligned_n_sixteen_bit
from .dense_aligned_n import transposed_pair_tile_orientation
from .selection import ordered_selection
from .stage_aligned_operands import STAGED_ALIGNMENT_BYTES
from .stage_aligned_operands import STAGING_MIN_ELEMENTS
from .tcgen05 import epilogue_dag
from .tcgen05 import fixed_n
from .tcgen05 import pointwise_epilogue
from .tcgen05 import row_operand_stage
from .tcgen05 import search_plan
from .tcgen05 import tile_factor
from .tcgen05.search_plan import tcgen05_copies_n_major_b
from .tcgen05.search_plan import tcgen05_min_n
from .tcgen05.search_plan import tcgen05_shape_rejected
from .tcgen05.search_plan import tcgen05_small_n_zero_fills
from .tcgen05.search_plan import tcgen05_transposes_epilogue_bound_product
from .tcgen05.search_plan import tcgen05_transposes_misaligned_a_rows
from .tcgen05.search_plan import tcgen05_transposes_misaligned_b_rows
from .tcgen05.search_plan import tcgen05_transposes_misaligned_batched_output
from .tcgen05.search_plan import tcgen05_transposes_n_edge_b_rows
from .tcgen05.search_plan import tcgen05_transposes_skinny_batched_product
from .tcgen05.search_plan import tcgen05_transposes_skinny_product
from .tcgen05.search_plan import tcgen05_transposes_wave_quantized_batched_product
from .tcgen05.search_plan import tcgen05_transposes_wide_tf32_product

if TYPE_CHECKING:
    from ..inductor_matmul import MatmulFacts

# The longest K a batch of small matrices reads whole (MatmulPlan.whole_k).
SMALL_MATRIX_WHOLE_K_MAX = 128

# The modules whose code decides the plan, which rules_key() hashes.
RULE_MODULES = (
    arg_signature,
    config_keys,
    cp_async_operand,
    cute_mma_dag,
    cute_warp_mma_gemm,
    dense_aligned_n,
    epilogue_dag,
    fixed_n,
    inductor_matmul,
    ordered_selection,
    pointwise_epilogue,
    row_operand_stage,
    stage_aligned_operands,
    search_plan,
    tile_factor,
    tcgen05_constants,
    unroll_lane_loads,
    sys.modules[__name__],
)


@functools.cache
def rules_key() -> str:
    """A hash of RULE_MODULES' sources."""
    sources = (
        pathlib.Path(str(module.__file__)).read_bytes() for module in RULE_MODULES
    )
    return hashlib.sha256(b"".join(sources)).hexdigest()


def supports_row_topk(
    dtype: torch.dtype, n: int, k: int, *, largest: bool, matmul: bool
) -> bool:
    if matmul:
        return (
            dtype in epilogue_dag._FLOAT_AUX_DTYPES
            and fixed_n.full_row_width(n) != 0
            and k <= n
            and epilogue_dag.supports_staged_topk(k, largest=largest)
        )
    if not ordered_selection.supports_row_topk(dtype, n, k):
        return False
    # The default is the first lane group that can hold the row, as in
    # enable_cute_topk_search. Bound its work before replacing aten.topk.
    for width in config_keys.CUTE_TOPK_CHOICES["cute_topk_lanes_per_row"]:
        lanes = int(width)
        if ordered_selection.topk_keys_may_fit(n, lanes):
            work = ordered_selection.topk_comparison_words(dtype, n, k, lanes)
            return work <= unroll_lane_loads._MAX_UNROLLED_STATEMENTS
    return False


def row_topk_ops(dtype: torch.dtype, rows: int, n: int, k: int, threads: int) -> int:
    if not threads:
        return rows * ordered_selection.register_topk_ops(dtype, n, k)
    # Every lane of a row keeps k values. More lanes per row take more
    # comparisons in all but fewer each, and few rows leave threads idle. The
    # maximum of two Int64 keys takes two compares and two selects.
    words = 2 if dtype == torch.float32 else 1
    return min(
        max(rows * lanes, threads)
        * words
        * ordered_selection.topk_comparison_words(dtype, n, k, lanes)
        for lanes in map(int, config_keys.CUTE_TOPK_CHOICES["cute_topk_lanes_per_row"])
        if ordered_selection.topk_keys_may_fit(n, lanes)
    )


def supports_matmul_side_output(
    products: int,
    full_tiles: bool,
    scalars: frozenset[torch.dtype],
    ops: frozenset[str],
    dtypes: frozenset[torch.dtype],
    per_row: bool,
) -> bool:
    # tcgen05_aux_only_epilogue_stores needs one accumulator. Its
    # auxiliary tensors are full tiles or floating-point scalars.
    return (
        products == 1
        and full_tiles
        and scalars <= epilogue_dag._FLOAT_AUX_DTYPES
        and all(
            pointwise_epilogue.supports_tensorssa_op(op, scalar=per_row) for op in ops
        )
        and all(pointwise_epilogue.is_tensorssa_dtype(dt) for dt in dtypes)
    )


def transposed_product_wins(
    m: int, n: int, k: int, device: torch.device, *, b_n_major: bool = False
) -> bool:
    """Whether the CTA-pair tile model runs a 16-bit m x n x k product of a
    row-major a better transposed on `device`, b K-major or, with b_n_major,
    N-major."""
    props = DeviceProperties.create(device)
    return _pair_transposes(
        m, n, k, props.major, props.multi_processor_count, b_n_major=b_n_major
    )


def _pair_transposes(
    m: int, n: int, k: int, major: int | None, sm_count: int, *, b_n_major: bool
) -> bool:
    return (
        major == 10
        and transposed_pair_tile_orientation(
            m, n, k, sm_pairs=sm_count // 2, b_n_major=b_n_major
        ).transposes
    )


def _group_epilogue_supported(facts: MatmulFacts) -> bool:
    # A complete row can be reread for e.g. (x - mean[:, None]).square().
    # Its output is one tile or two interleaved column streams.
    return (
        facts.column_lanes in (1, 2)
        and facts.out_dtype in epilogue_dag._DIRECT_TILE_STORE_DTYPES
        and all(dt in epilogue_dag._FLOAT_AUX_DTYPES for dt in facts.reduction_dtypes)
        and all(
            op
            in ("sum", "mean", "max", "min", "online_softmax_reduce", "welford_reduce")
            for op in facts.reductions
        )
        and all(
            pointwise_epilogue.supports_tensorssa_op(op) for op in facts.epilogue_ops
        )
        and all(
            pointwise_epilogue.is_tensorssa_dtype(dt) for dt in facts.epilogue_dtypes
        )
    )


def matmul_plan(facts: MatmulFacts) -> MatmulPlan:
    sixteen_bit = dense_aligned_n_sixteen_bit(facts.dtype)
    native = sixteen_bit and facts.major == 10
    plan: dict[str, Any] = {
        "may_transpose": sixteen_bit or facts.tf32,
        "may_rewrite": native,
    }
    m, n, k = facts.m, facts.n, facts.k
    if m is None or n is None or k is None:
        return MatmulPlan(**plan)
    a, b = facts.a_strides, facts.b_strides
    if native:
        small_n = facts.rank == 2 and tcgen05_small_n_zero_fills(m, n, k, facts.dtype)
        plan["keep_k_loop"] = not tcgen05_shape_rejected(
            m, n, k, facts.dtype, small_n_supported=small_n
        )
        if plan["keep_k_loop"] and facts.sm_count > 0:
            # Price a dense pair or one CTA for a narrow product. Use the
            # same widths and edge padding as the orientation search.
            c = tcgen05_constants
            widths = c.TCGEN05_TWO_CTA_PAIR_BLOCK_NS
            paired = m >= c.TCGEN05_TWO_CTA_BLOCK_M and n >= min(widths)
            bm = c.TCGEN05_TWO_CTA_BLOCK_M if paired else c.TCGEN05_ONE_CTA_MAX_BLOCK_M
            if facts.group_width is not None:
                # w[group.begin, :, tile_r].T gives a single accumulator
                # the entire reduction width. Its result stays in registers.
                bm = c.TCGEN05_ONE_CTA_MAX_BLOCK_M
                if (
                    facts.group_width != n
                    or not fixed_n.supports_group_width(n)
                    or not _group_epilogue_supported(facts)
                    or m % bm
                    or k % c.TCGEN05_WHOLE_K_TILE_MIN
                ):
                    return MatmulPlan(**plan)
                bn = n
                paired = False
                plan["column_group_macs"] = _column_group_macs(facts, m, n, k)
            elif n >= min(widths):
                _, bn = search_plan._pair_tile_columns(n, widths)
            else:
                bn = search_plan.tcgen05_n_cover(n, facts.dtype)
            partial_bytes = 0
            if facts.group_width is None and facts.reduction_dtypes:
                # A narrow product searches powers of two up to N, except
                # when a tall matrix can store whole rows in one bulk copy.
                if n < min(widths):
                    bn = search_plan.tcgen05_partial_columns(
                        m, n, facts.dtype, facts.sm_count
                    )
                # ws[row, tile_x.id] strides by the number of column tiles.
                # Its stores touch sectors across rows. The fold reads
                # contiguous partials along the column axis.
                parts = -(-n // bn)
                partial_bytes = sum(
                    min(search_plan.TCGEN05_L2_SECTOR_BYTES, parts * dt.itemsize)
                    + dt.itemsize
                    for dt in facts.reduction_dtypes
                )
            full = facts.rank == 2 and _tma_loads_rows(facts, m, k)
            full_width = (
                fixed_n.full_row_width(n) if full and n >= fixed_n.MIN_ROW_SUM else 0
            )

            full_width_strips = 0
            if full_width and not fixed_n.supports_group_width(full_width):
                strip = row_operand_stage.subtile_columns(
                    facts.dtype.itemsize, full_width
                )
                full_width_strips = full_width // math.gcd(strip, full_width)

            def reduced_grid(*widths: int) -> ReducedGrid:
                return dense_aligned_n.reduced_grid(
                    m,
                    n,
                    k,
                    widths=widths,
                    sm_pairs=max(1, facts.sm_count // 2),
                    batch=facts.batch or 1,
                    b_k_major=b is not None and b[-2] == 1,
                )

            plan["tile"] = MatmulTile(
                m,
                n,
                k,
                facts.batch or 1,
                facts.sm_count,
                bm,
                bn,
                2 if paired else 1,
                facts.dtype.itemsize,
                # A shorter tile has two rows per lane. The staged sum
                # needs one row per lane or cooperative ownership.
                partials=m >= c.TCGEN05_ONE_CTA_MAX_BLOCK_M
                and n >= tcgen05_min_n(facts.dtype)
                # No MMA fills the last rows or columns of a batched
                # tile this narrow and also sums it. [8, 1000, 24] ran
                # y, y.sum(-1) on scalar threads. A single product of these
                # sizes keeps its sums apart as well.
                and (
                    facts.batch is None
                    or n >= c.RAGGED_BATCHED_MIN_BLOCK_N
                    or (m % c.TCGEN05_ONE_CTA_MIN_BLOCK_M == 0 and n % 8 == 0)
                ),
                full_width=full_width,
                ranks_rows=full or (facts.rank == 2 and _cp_async_loads_a(facts, m, k)),
                partial_rows=c.TCGEN05_ONE_CTA_MAX_BLOCK_M,
                partials_grid=reduced_grid(64, 128, 256),
                full_width_grid=reduced_grid(full_width) if full_width else None,
                full_width_strips=full_width_strips,
                partial_bytes=partial_bytes,
            )
        # Asked without the batch: however many small matrices a batch holds,
        # the stored product runs them.
        plan["whole_k"] = (
            facts.rank == 3
            and facts.out_dtype == facts.dtype
            and tcgen05_shape_rejected(m, n, k, facts.dtype)
            and n >= tcgen05_min_n(facts.dtype)
            and k <= SMALL_MATRIX_WHOLE_K_MAX
            and mma_dag_takes_row(k)
        )
    if native and plan["keep_k_loop"] and (a is not None or b is not None):
        # A batch's next matrix must also start on a TMA boundary.
        plan["direct_loads"] = all(
            search_plan._tma_strides_aligned(
                (strides[-2], strides[-1]), facts.dtype.itemsize
            )
            and _aligned(facts, strides[0] if facts.rank == 3 else 0, offset)
            for strides, offset in ((a, facts.a_offset), (b, facts.b_offset))
            if strides is not None
        )
    if facts.rank == 3:
        if native and a is not None and b is not None and facts.batch is not None:
            a0, a1, a2 = a
            b0, b1, b2 = b
            plan["transpose"] = (
                tcgen05_transposes_skinny_batched_product(
                    facts.batch,
                    m,
                    n,
                    k,
                    facts.dtype,
                    a_strides=(a0, a1, a2),
                    b_strides=(b0, b1, b2),
                    num_sms=facts.sm_count,
                )
                or tcgen05_transposes_misaligned_batched_output(
                    facts.batch,
                    m,
                    n,
                    k,
                    facts.dtype,
                    a_strides=(a1, a2),
                    b_strides=(b1, b2),
                    num_sms=facts.sm_count,
                )
                or tcgen05_transposes_wave_quantized_batched_product(
                    facts.batch,
                    m,
                    n,
                    k,
                    facts.dtype,
                    a_strides=(a0, a1, a2),
                    b_strides=(b0, b1, b2),
                    num_sms=facts.sm_count,
                    a_offset=facts.a_offset or 0,
                    b_offset=facts.b_offset or 0,
                )
            )
        return MatmulPlan(**plan)
    if a is not None and b is not None:
        plan["transpose"] = _transposes(facts, m, n, k, (a[0], a[1]), (b[0], b[1]))
        if native:
            plan["copy_b_k_major"] = tcgen05_copies_n_major_b(
                m,
                n,
                k,
                facts.dtype,
                a_strides=(a[0], a[1]),
                b_strides=(b[0], b[1]),
                num_sms=facts.sm_count,
            )
    plan["stage"] = (
        _staged_row_stride(facts, k, 0, m * k, a, facts.a_offset),
        _staged_row_stride(facts, k, 1, k * n, b, facts.b_offset),
    )
    plan["pad_output"] = (
        _loads_k_major_rows(facts, 0, a, facts.a_offset),
        _loads_k_major_rows(facts, 1, b, facts.b_offset),
    )
    return MatmulPlan(**plan)


def _transposes(
    facts: MatmulFacts,
    m: int,
    n: int,
    k: int,
    a: tuple[int, int],
    b: tuple[int, int],
) -> bool:
    if facts.major != 10:
        return False
    rule_args: dict[str, Any] = {
        "a_strides": a,
        "b_strides": b,
        "num_sms": facts.sm_count,
    }
    if facts.tf32:
        return tcgen05_transposes_wide_tf32_product(m, n, k, facts.dtype, **rule_args)
    if not dense_aligned_n_sixteen_bit(facts.dtype):
        return False
    if (
        tcgen05_transposes_skinny_product(
            m,
            n,
            k,
            facts.dtype,
            **rule_args,
            a_offset=facts.a_offset or 0,
            b_offset=facts.b_offset or 0,
        )
        or tcgen05_transposes_misaligned_b_rows(m, n, k, facts.dtype, **rule_args)
        or tcgen05_transposes_n_edge_b_rows(m, n, k, facts.dtype, **rule_args)
        or tcgen05_transposes_misaligned_a_rows(m, n, k, facts.dtype, **rule_args)
        or tcgen05_transposes_epilogue_bound_product(m, n, k, facts.dtype, **rule_args)
    ):
        return True
    b_k_major = b[-2] == 1
    return (
        a[-1] == 1
        and (b_k_major or b[-1] == 1)
        and _pair_transposes(
            m, n, k, facts.major, facts.sm_count, b_n_major=not b_k_major
        )
    )


def _column_group_macs(facts: MatmulFacts, m: int, width: int, k: int) -> float:
    """What a normalization over groups of ``width`` columns costs a product.

    For y = (x @ w).view(m, groups, width) the tile holds whole groups:

        for tile_x, tile_y in hl.tile([m, groups], block_size=[None, 1]):
            acc = torch.addmm(acc, x[tile_x, tile_r], w[tile_y.begin, :, tile_r].T)
            tmp = torch.sum(acc * acc, -1)
            out[tile_x, tile_y.begin, :] = acc * torch.rsqrt(tmp / width)[:, None]

    The plain product takes any width in either orientation. On the 76 pairs
    of a GB300, 5248x1024 with K = 4096 has 21 * 4 = 84 tiles of 256x256, two
    waves of 17.5 us. The transposed product has 148 tiles of 256x144, two
    waves of 12.4 us. In one process the fused kernel took 34.3 us and the
    two kernels 29.4.
    """
    assert facts.batch is not None
    pairs = facts.sm_count // 2
    itemsize = facts.dtype.itemsize
    reloads = bool(facts.column_aux_sizes) and row_operand_stage.reloads_rows(
        row_operand_stage.RowOperandFacts(
            columns=width // facts.column_lanes,
            lanes=facts.column_lanes,
            itemsizes=facts.column_aux_sizes,
            output_itemsize=facts.out_dtype.itemsize,
            ring=True,
        ),
        facts.shared_memory,
        bn=width,
        input_itemsize=itemsize,
    )
    cost = dense_aligned_n.column_group_tile_cost(
        m,
        width,
        facts.batch,
        k,
        sm_pairs=pairs,
        factors=tile_factor.head_pair_factors(width, facts.batch),
        epilogue_macs=facts.epilogue_macs,
        row_bytes=m * (width // facts.column_lanes) * sum(facts.column_aux_sizes),
        reloads=reloads,
    ) - dense_aligned_n.plain_pair_tile_cost(m, width * facts.batch, k, sm_pairs=pairs)
    return (
        cost
        * pairs
        * tcgen05_constants.TCGEN05_TWO_CTA_BLOCK_M
        * dense_aligned_n.DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
    )


def _aligned(facts: MatmulFacts, row_stride: int, offset: int | None) -> bool:
    itemsize = facts.dtype.itemsize
    align = tcgen05_constants.TCGEN05_TMA_ROW_ALIGN_BYTES
    return (
        search_plan._tma_strides_aligned((row_stride, 1), itemsize)
        and ((offset or 0) * itemsize) % align == 0
    )


def _tma_loads_rows(facts: MatmulFacts, m: int, k: int) -> bool:
    """Can TMA load both operands of a tile that holds whole rows?

        for tile_r in hl.tile(1024):
            tmp0 = in0[tile_y, tile_r]
            tmp1 = in1[tile_r, :]
            acc = torch.addmm(acc, tmp0, tmp1)

    Their pitch has to be a multiple of 16 bytes. The 200 bytes of a BF16
    row in1[tile_r, :] with N = 100 are not. The host copies a large in0
    into aligned rows first. It does not where the epilogue reads in0, too:
    selects_in_matmul() asks MatmulPlan.direct_loads there, and
    _cp_async_loads_a() finds the in0 that needs no copy. Without strides,
    assume rows of K."""
    a, b = facts.a_strides, facts.b_strides
    return _aligned(facts, max(b) if b else k, facts.b_offset) and (
        _aligned(facts, max(a) if a else k, facts.a_offset)
        or m * k >= stage_aligned_operands.STAGING_MIN_ELEMENTS
    )


def _cp_async_loads_a(facts: MatmulFacts, m: int, k: int) -> bool:
    """Can the epilogue warps load in0[tile_r, tile_y] of any even pitch with
    cp.async, beside a B that TMA loads? Such a kernel can rank its rows,
    torch.topk(acc, 2, -1), but has no plan for torch.sum(acc, -1)."""
    a, b = facts.a_strides, facts.b_strides
    return (
        a is not None
        and b is not None
        and _aligned(facts, max(b), facts.b_offset)
        and _aligned(facts, 0, facts.a_offset)
        and cp_async_operand.tcgen05_cp_async_a_strided_layout(
            torch.empty_strided((m, k), a, dtype=facts.dtype, device="meta")
        )
        is not None
    )


def _staged_row_stride(
    facts: MatmulFacts,
    k: int,
    operand: int,
    numel: int,
    strides: tuple[int, ...] | None,
    offset: int | None,
) -> int | None:
    """The row stride of an aligned copy of K-major operand `operand` (0: a,
    1: b), whose rows the TMA producer cannot load as they are. An operand
    expanded along M or N (a 0 stride) is read as it is: a copy would write
    every repeat."""
    k_dim = 1 - operand
    if (
        strides is None
        or strides[k_dim] != 1
        or strides[1 - k_dim] == 0
        or numel < STAGING_MIN_ELEMENTS
        or _aligned(facts, strides[1 - k_dim], offset)
    ):
        return None
    align = STAGED_ALIGNMENT_BYTES // facts.dtype.itemsize
    return -(-k // align) * align


def _loads_k_major_rows(
    facts: MatmulFacts,
    operand: int,
    strides: tuple[int, ...] | None,
    offset: int | None,
) -> bool:
    """Whether the TMA producer loads operand `operand`'s K-major rows as they
    are."""
    k_dim = 1 - operand
    return (
        strides is not None
        and strides[k_dim] == 1
        and _aligned(facts, strides[1 - k_dim], offset)
    )
