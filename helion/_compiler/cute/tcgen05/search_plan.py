"""Planner: the tcgen05 GEMM search surface for one ``hl.dot`` / matmul candidate.

``_plan_cute_tcgen05_search_candidate`` turns a candidate's operand facts into
a frozen :class:`CuteTcgen05SearchPlan` (search limits, admitted families)
without touching shared compile state; ``enable_cute_tcgen05_search`` applies
one accepted plan to the bound kernel's ``ConfigSpec``.  ``device_ir`` calls
both while detecting the search surface.  Moved verbatim from
``helion/language/matmul_ops.py``, which keeps call-time forwarders.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from typing import TYPE_CHECKING
from typing import Literal
from typing import cast

import torch
from torch._dynamo.source import TensorPropertySource

from ....language.matmul_ops import _dot_dimensions
from ....language.matmul_ops import _problem_extent
from ....language.matmul_ops import _static_dim_value
from ....language.matmul_ops import _static_problem_extent
from ...compile_environment import CompileEnvironment
from ...compile_environment import FixedBlockSizeSource
from ...compile_environment import _is_supported_tensor_input_source
from ...compile_environment import _symint_free_symbols
from ..cp_async_operand import tcgen05_cp_async_a_strided_layout
from ..cute_simt_gemv import SimtGemvPrologueBCastFacts
from ..cute_simt_gemv import simt_gemv_admission_reason
from ..cute_warp_mma_gemm import WARP_MMA_MIN_BM
from ..cute_warp_mma_gemm import WARP_MMA_MIN_BN
from ..cute_warp_mma_gemm import tiling_fills_machine
from ..cute_warp_mma_gemm import warp_mma_admission_reason
from ..dense_aligned_n import DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
from ..dense_aligned_n import batched_transposed_pair_tile_gain
from ..dense_aligned_n import carrier_n
from ..dense_aligned_n import dense_aligned_n_mn_b_width
from ..dense_aligned_n import n_major_b_one_wave_pair128_gain
from ..dense_aligned_n import transposed_double_edge_without_pairs
from ..tcgen05_config import facts
from ..tcgen05_config import surface
from ..tcgen05_constants import RAGGED_BATCHED_MIN_BLOCK_N
from ..tcgen05_constants import TCGEN05_BATCHED_PAIR_TILE_MIN_GAIN
from ..tcgen05_constants import TCGEN05_EPILOGUE_BOUND_MIN_WAVES
from ..tcgen05_constants import TCGEN05_FEW_ROWS_MIN_K
from ..tcgen05_constants import TCGEN05_FIXED_N_TWO_CTA_TILES
from ..tcgen05_constants import TCGEN05_K_TAIL_PERSISTENT_MIN_N
from ..tcgen05_constants import TCGEN05_MANY_SMALL_BATCHES
from ..tcgen05_constants import TCGEN05_N_MAJOR_B_ONE_WAVE_MAX_K_BLOCKS
from ..tcgen05_constants import TCGEN05_ONE_CTA_MAX_BLOCK_M
from ..tcgen05_constants import TCGEN05_ONE_CTA_MIN_BLOCK_M
from ..tcgen05_constants import TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS
from ..tcgen05_constants import TCGEN05_ONE_ROW_TILE_BATCHED_BLOCK_N
from ..tcgen05_constants import TCGEN05_PAIR_TILE_FIXED_KBLOCKS
from ..tcgen05_constants import TCGEN05_PROLOGUE_SWAP_AB_MAX_M
from ..tcgen05_constants import TCGEN05_SMALL_N_MIN_K_BYTES
from ..tcgen05_constants import TCGEN05_SWAP_AB_BLOCK_NKS
from ..tcgen05_constants import TCGEN05_SWAP_AB_M64_MIN_N
from ..tcgen05_constants import TCGEN05_TMA_ROW_ALIGN_BYTES
from ..tcgen05_constants import TCGEN05_TRANSPOSED_BATCH_MIN_WAVES
from ..tcgen05_constants import TCGEN05_TRANSPOSED_PRODUCT_MIN_GAIN
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_M
from ..tcgen05_constants import TCGEN05_TWO_CTA_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_MIN_DIM
from ..tcgen05_constants import TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
from ..tcgen05_constants import TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
from ..tcgen05_constants import TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_NARROW_BLOCK_N
from ..tcgen05_constants import TCGEN05_TWO_CTA_ONE_WAVE_BLOCK_NS
from ..tcgen05_constants import TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS
from ..tcgen05_constants import TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES
from ..tcgen05_constants import TCGEN05_WHOLE_K_TILE_MIN
from ..tcgen05_constants import tcgen05_edge_pair128_narrow_width_fits
from ..tcgen05_constants import tcgen05_rows_straddle_l2_lines
from ..tcgen05_constants import tcgen05_swap_ab_block_ks
from ..tcgen05_constants import tcgen05_swap_ab_block_ms
from ..tcgen05_constants import tcgen05_transposed_pair_prefetch_fits
from ..tcgen05_constants import tcgen05_two_cta_max_k_tiles

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    import sympy

    from ..radix_store import RadixStoreLayout


def _cuda_num_sms_or_zero(device: torch.device) -> int:
    """Return the device SM count, or 0 on devices ``get_num_sm`` does not support.

    The wave-quantization gates of ``enable_cute_tcgen05_search`` and the
    flash, materialized-MMA and warp-MMA planners read it. The 0 fallback
    keeps cluster_m=2 search live for configuration round-trip tests that
    bind on CPU or other unsupported device types. Tests patch it here.
    """
    if device.type != "cuda":
        return 0
    # Local import: ``helion.runtime`` is in the import chain that loads
    # this module, so a top-level import would be circular.
    from ....runtime import get_num_sm

    try:
        return get_num_sm(device)
    except (AssertionError, NotImplementedError):
        return 0


def tcgen05_mma_k(dtype: torch.dtype, *, tf32: bool = False) -> int:
    """K extent of one tcgen05 MMA instruction for ``dtype`` operands."""
    return 32 if dtype == torch.float8_e4m3fn else (8 if tf32 else 16)


def tcgen05_min_n(dtype: torch.dtype, *, tf32: bool = False) -> int:
    """The narrowest tcgen05 N tile of one CTA for ``dtype`` operands (tf32's bn >= 32
    floor mirrors ``_mma_impl_matches_problem_shape``, where a pair needs 64)."""
    return 16 if dtype == torch.float8_e4m3fn else (32 if tf32 else 8)


def tcgen05_small_n_zero_fills(m: int, n: int, k: int, dtype: torch.dtype) -> bool:
    """Whether any ``m x n x k`` GEMM whose static ``n`` is below the
    narrowest tcgen05 N tile runs one zero-filled tile of that width, whatever
    else its kernel computes with the product: 16-bit operands of a
    memory-bound GEMM, ``m`` and ``k`` each at least 128, as a short M runs
    one zero-filled 64-row tile (``tcgen05_shape_rejected``). The planner
    (``_plan_cute_tcgen05_search_candidate``) asks it for an N of 1 to 4 whose
    N block may be 8 wide (``_n_block_admits``) and whose scalar-fallback block
    is narrower than 8 columns (an N of 5 to 7 rounds up to the 8-column tile
    anyway), and searches that tile where TMA loads B and the kernel's K block
    can be ``TCGEN05_SMALL_N_MIN_K_BYTES`` deep. A product that is stored as it
    is takes the tile at other sizes as well (``passes_the_ends`` there).
    helion.inductor asks this rule before it transposes an M under 8
    (``tcgen05_transposes_skinny_product``) and before it writes a loop over K:
    it has no kernel then whose stores the planner could look at."""
    return (
        n < tcgen05_min_n(dtype)
        and dtype in (torch.bfloat16, torch.float16)
        and m >= 128
        and k >= 128
    )


def _k_block_reaches(
    env: CompileEnvironment, k: int | torch.SymInt, minimum: int
) -> bool:
    """Whether a matmul's K tile, of size ``k`` (an operand tile's K extent),
    can be ``minimum`` deep: a K block whose range reaches it (a fixed
    integer ``block_size=`` at least that, an ``hl.register_block_size``
    range or the extent's power of two up to it), or a static K taken
    whole."""
    block_id = env.get_block_id(k)
    if block_id is None:
        static_k = _static_dim_value(env, k)
        return static_k is not None and static_k >= minimum
    try:
        spec = env.config_spec.block_sizes.block_id_lookup(block_id)
    except KeyError:
        source = env.block_sizes[block_id].block_size_source
        return (
            isinstance(source, FixedBlockSizeSource)
            and isinstance(source.value, int)
            and source.value >= minimum
        )
    return spec.max_size >= minimum


def _n_block_admits(env: CompileEnvironment, n: int | torch.SymInt, width: int) -> bool:
    """Whether a matmul's N (or M) tile, of size ``n`` (an operand tile's N or
    M extent), can be ``width`` wide: a block left to the search, one registered
    (``hl.register_block_size``) over a range holding ``width``, or one fixed
    at that integer ``block_size=``. A registered range bounds the search,
    and the block size may size the kernel's allocations, so a range that
    leaves ``width`` out (``hl.register_block_size(4, 4)``) keeps its tiles."""
    block_id = env.get_block_id(n)
    if block_id is None:
        return False
    try:
        spec = env.config_spec.block_sizes.block_id_lookup(block_id)
    except KeyError:
        source = env.block_sizes[block_id].block_size_source
        return (
            isinstance(source, FixedBlockSizeSource)
            and isinstance(source.value, int)
            and source.value == width
        )
    bounds = spec.registered_bounds
    return bounds is None or bounds[0] <= width <= bounds[1]


def _search_sizes_the_block(env: CompileEnvironment, size: int | torch.SymInt) -> bool:
    """Whether ``size`` is that of a block whose size the kernel leaves to the search: it
    neither fixes it nor registers a range for it."""
    block_id = env.get_block_id(size)
    if block_id is None:
        return False
    try:
        spec = env.config_spec.block_sizes.block_id_lookup(block_id)
    except KeyError:
        return False
    return spec.registered_bounds is None


def _m_has_narrow_registered_bounds(
    env: CompileEnvironment, m: int | torch.SymInt
) -> bool:
    """Whether ``m``'s block size was explicitly registered with an upper bound
    below the 256-row 2-CTA carrier (e.g. ``hl.register_block_size(128)``)."""
    block_id = env.get_block_id(m)
    if block_id is None:
        return False
    try:
        spec = env.config_spec.block_sizes.block_id_lookup(block_id)
    except KeyError:
        return False
    bounds = spec.registered_bounds
    return bounds is not None and bounds[1] < 256


def _tensor_tma_aligned(tensor: torch.Tensor | None) -> bool:
    """Whether ``tensor``'s static strides and storage offset are 16-byte
    aligned (the stride/offset half of TensorMap alignment; base-pointer
    residue is proved once bound in ``CuteTcgen05ClusterM2FfiHeuristic``)."""
    if tensor is None:
        return False
    raw_strides = tensor.stride()
    raw_offset = tensor.storage_offset()
    if not all(
        isinstance(value, int)
        or (isinstance(value, torch.SymInt) and value.node.is_constant())
        for value in (*raw_strides, raw_offset)
    ):
        return False
    offset = int(raw_offset) * tensor.element_size()
    return offset % TCGEN05_TMA_ROW_ALIGN_BYTES == 0 and strides_fit_tensor_map(
        [int(value) for value in raw_strides], tensor.element_size()
    )


def strides_fit_tensor_map(strides: Sequence[int], itemsize: int) -> bool:
    """Whether a TensorMap can have ``strides``: one is 1, and each other one is whole
    16-byte packets."""
    return sum(stride == 1 for stride in strides) == 1 and all(
        stride == 1
        or (stride != 0 and stride * itemsize % TCGEN05_TMA_ROW_ALIGN_BYTES == 0)
        for stride in strides
    )


def _single_column_tma_source(tensor: torch.Tensor | None) -> bool:
    """Whether a single column's B operand passes the TensorMap proof the
    tcgen05 pipeline asks (``cute_mma._tcgen05_tma_tensor_is_aligned``), which
    judges every axis, extent one included: a 16-byte aligned base, exactly
    one unit stride and every other stride a nonzero multiple of 16 bytes.
    a.T of a row-major a (strides (1, K)) passes; a contiguous column
    x.view(-1, 1) (strides (1, 1)) or a column of strides (1, 3) fails, and
    its tile would load both operands on the unmeasured scalar shared-memory
    producer."""
    return _tensor_tma_aligned(tensor)


def tcgen05_shape_rejected(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    tf32: bool = False,
    static_m: bool = True,
    static_n: bool = True,
    small_n_supported: bool = False,
    alone: bool = True,
    batch: int | None = None,
    allow_small_m_sibling: bool = False,
) -> bool:
    """Whether the planner leaves an ``m x n x k`` dot of ``dtype`` operands
    off the tcgen05 search for its shape alone (``m`` / ``n`` / ``k`` are the
    extents, or their hints where ``static_m`` / ``static_n`` say they are
    dynamic). ``small_n_supported``: an N below the narrowest tile has a lowering
    (role-local TMA or the scalar fallback). ``alone``: the kernel has no other product,
    does not reduce the tile, starts its loops at zero, in unit steps, and leaves M and N
    a block size of the tensor cores; ``batch``: of so many matrices, if there are several.
    helion.inductor asks it too, before it writes a dot's K loop
    (``helion.inductor.choices.dot_keeps_k_loop``)."""
    if not static_m:
        # A dynamic M keeps the 64-row floor.
        rows_rejected = m < 64
    else:
        # Fewer than 64 static rows, a single one included, run as one zero-filled tile of
        # 64 rows (``BlockSizeSpec.pads_unit_extent`` where there is one). Threads take
        # longer for them at any size of the output, from the smallest K that was timed
        # on. GB300, bf16, M x N x K, us, before any search:
        #     1 x 32 x 4096   498 -> 6.15      8 x 8 x 80   12.0 -> 1.7
        # Where the epilogue reduces the tile, or beside other products, it only pays for
        # longer rows and for many matrices. The pipeline takes a tile by its index, so that
        # a loop that starts elsewhere keeps the lowering that it had (KNOWN_GAPS.md,
        # cute-tcgen05-gemm-misaddresses-offset-roots).
        rows_rejected = m < 1 or (
            m < 64
            and (
                k < TCGEN05_FEW_ROWS_MIN_K
                if alone
                else (n < 128 or k < 128)
                and not (allow_small_m_sibling and m >= 8 and k >= 128)
                and (batch or 0) < TCGEN05_MANY_SMALL_BATCHES
            )
        )
    min_n = tcgen05_min_n(dtype, tf32=tf32)
    return (
        rows_rejected
        or (n < 1 if static_n else n < min_n)
        or (static_n and n < min_n and not small_n_supported)
        or k < tcgen05_mma_k(dtype, tf32=tf32)
    )


def _no_persistent_k_tile(
    env: CompileEnvironment, k: int | torch.SymInt, static_k: int | None
) -> bool:
    """Whether a kernel that has to stay persistent (``autotune_force_persistent``) has no
    K tile that K fills: a persistent CTA takes none that is deeper.  An fp32 product has K
    tiles of 16 and more where the warp MMA multiplies it too, and K may be 8."""
    block_id = env.get_block_id(k)
    if static_k is None or block_id is None:
        return False
    spec = env.config_spec
    if "flat" in spec.allowed_pid_types:
        return False
    try:
        block = spec.block_sizes.block_id_lookup(block_id)
    except KeyError:
        return False
    return static_k < block.min_size


def tcgen05_transposes_skinny_product(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int],
    b_strides: tuple[int, int],
    num_sms: int,
    a_offset: int = 0,
    b_offset: int = 0,
) -> bool:
    """Whether a 16-bit ``m x n x k`` product with a skinny ``m`` runs better
    as its transpose (``n x m x k``, out.T = b.T @ a.T) on the CuTe GEMM
    families, for a row-major ``a`` and a ``b`` that is K-major or N-major
    (``a_strides`` / ``b_strides``: the operands' element strides; any
    other layout stays as written). helion.inductor asks it before it
    lowers an ``aten.mm`` (``HelionChoices.transpose_matmul``).

    The tcgen05 MMA's M side holds 64 or more rows, its N side as few as 8
    columns. As written, a skinny M sits on the M side and the weight b
    streams on the N side in slabs as narrow as the grid needs. bf16
    128x768x1000 with an N-major b (a Linear's weight stored [K, N]):

        for tile_y, tile_x in hl.tile([128, 768]):  # [64, 32, 128]: 2 x 24 CTAs
            acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
            for tile_r in hl.tile(1000):
                tmp0 = in0[tile_y, tile_r]  # a: 64 x 128 box per stage
                tmp1 = in1[tile_r, tile_x]  # b: 128 rows of 32 contiguous
                                            # elements, a 64-byte TMA row each

    and every CTA re-reads 64 rows of a. Transposed, the weight is the MMA's
    A operand, 64-row slabs whose N-contiguous rows are 128-byte TMA rows,
    and torch M runs on the N side in 16-column tiles:

        for tile_y, tile_x in hl.tile([768, 128]):  # [64, 16, 128]: 12 x 8 CTAs
            acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
            for tile_r in hl.tile(1000):
                tmp0 = in0[tile_y, tile_r]  # b.T: 64 x 128 box, 128-byte rows
                tmp1 = in1[tile_r, tile_x]  # a.T: 16 x 128 box (K-major)

    GB300, both orientations autotuned at full effort in one process, of
    stock Inductor (cuBLAS): 0.711 -> 0.900 (128x640x1000, 32x1280x1000 the
    same). An N-major b transposes while 64-column slabs give the as-written
    grid fewer tiles than the device has SM pairs (narrower slabs are needed
    to fill it): 128x768x768 0.947 -> 0.987, 256x512x512 0.973 -> 0.995,
    64x4096x4096 (64 tiles) 0.976 -> 0.992, but 128x4096x4096 (128 tiles)
    0.991 -> 0.983 stays. A K-major b loads its slabs in 128-byte rows either
    way, so only an M below the one-CTA tile's 64 rows, which the as-written
    tile zero-fills, transposes: 32x1280x960 0.829 -> 0.925, while
    128x768x768 (1.003 -> 0.982) and 64x4096x4096 (1.004 -> 1.006) stay.
    Over whole 64-element K tiles, an N-major b of an M of one 128-row pair
    row also transposes where the transposed product runs a one-wave grid of
    128x64 CTA pairs whose operand footprint their L2 prefetch takes
    (``tcgen05_transposed_pair_prefetch_fits``, which counts b's row stride
    and the operands' offsets as the prefetch does), each CTA reading one
    whole line of b.T per K index where the as-written pair's CTAs read half
    lines of b: bf16 128x3072x768 (48 pairs) at full effort 0.95 as written
    (0.87 once the as-written pairs prefetch too: the search keeps a one-CTA
    tile) and 1.10 transposed; the best as-written and transposed configs
    by hand, of cuBLAS: 128x3072x768 1.05 / 1.11, 128x4096x768 1.03 / 1.09,
    128x4096x1024 1.03 / 1.09 (the same pair config either way: 1.05 ->
    1.09 at 128x3072x512, 1.03 -> 1.04 at 128x3072x1024). A K tail keeps it
    as written, where the 64-wide pair's 2x2 cluster with its shared
    prefetch runs at least as fast: 128x3072x1000 1.017 as written against
    1.002, 128x4096x1000 1.055 against 1.056. The pairs load both operands
    through TMA, so this clause asks both operands' strides on its 16-byte
    alignment (``_operands_tma_aligned``) and keeps other products as
    written, b's rows that the flat one-CTA kernel copies with ``cp.async``
    included: over b's rows sliced from [768, 3076] (6152 bytes apart) the
    CuTe backend leaves b.T, the transposed product's M-major A, to those
    copies and refuses the transposed 128x64 pair config. No clause
    transposes over an operand whose base (``a_offset`` / ``b_offset``) is
    off that alignment, which neither TMA nor ``cp.async`` loads either way
    round: bf16 128x768x1000 over a b 8 bytes into its storage runs the
    scalar producers as written and transposed.
    A quick-effort sweep of 60 shapes (M 16 to 512 by N x K in 768 x 768,
    1024 x 4096, 4096 x 1024, 4096 x 4096 and 1280 x 1000, both layouts),
    before the CTA pairs prefetched their operands, ran the shapes inside
    the slab rule 0.98 to 1.43 times as fast transposed and those outside it
    0.83 to 1.03 times (128x4096x1024 among them, which the pair clause
    above now transposes), but for three of the K-tail 1280 x 1000 shapes
    (1.06 to 1.16), which both orientations run on the flat one-CTA kernel
    at 0.61 to 0.80 of stock Inductor.

    The warp-MMA family tiles M in 16-row steps, so a skinny M fits it as
    written: a product it admits (``warp_mma_admission_reason``, the
    latency-bound regime) stays as written. bf16 16x768x768 with a K-major
    b: as written (warp MMA, [16, 32, 128]) 1.385 against 1.204 transposed
    (tcgen05 [64, 8, 128]); 32x768x768 1.387 against 1.158 (quick effort).
    An ``m`` below the narrowest tcgen05 N tile (8 for 16-bit operands) is
    the transposed product's N, which a memory-bound GEMM runs as one
    zero-filled 8-column tile (``tcgen05_small_n_zero_fills``). bf16
    4x4096x4096 with a K-major b, as written one zero-filled 64-row tile of
    a by 32-column slabs of b on 128 CTAs, every one of which reads all of
    a's 32 KB: 16.9 us (with a's four rows 64 KB apart instead, 8.6 us);
    transposed, 64 CTAs of [64, 8, 128] (a.T's 8 x 128 box, rows 4-7 zero):
    8.5 us, 1.06 of cuBLAS's split-K kernel.

    The measured operands loaded through TMA. An operand that TMA loads
    neither way round keeps the product as written, unmeasured either way
    (``_tma_strides_aligned``): a's rows off TMA's 16-byte alignment are
    a.T's, the transposed product's K-major B, and a K-major b's columns
    b.T's, its K-major A, either of which takes TMA off both operands (bf16
    32x768x768 over a's rows sliced from [32, 772], 1544 bytes apart and
    24,576 elements, too few for the CuTe backend to stage, renders the
    scalar producers both ways round), as does an overlapping view of
    strides (1, 1). An N-major b's rows off that alignment are b.T's
    columns, an M-major A, which the flat one-CTA kernel copies with
    ``cp.async`` beside a.T's TMA loads where its producer takes them
    (``tcgen05_cp_async_a_strided_layout``: rows an even count of elements
    apart over an even n), while as written TMA loads neither operand over
    them (the scalar producers run, or the CuTe backend can copy b into
    aligned rows first): such rows do not keep the
    product as written in the slab clauses (unmeasured; the pair clause
    above keeps them), the others do. The warp-MMA admission
    reads the real strides, as the planner's does: over b's rows sliced
    from [256, 776] (16-byte aligned) the family runs bf16 32x768x256 as
    written; from [256, 772] it admits no warp MMA, and the product
    transposes, a.T through TMA and b.T through ``cp.async`` (the scalar
    producers as written), but from [256, 771] (odd) it stays.
    """
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    b_k_major = b_strides[0] == 1
    if a_strides[1] != 1 or not (b_k_major or b_strides[1] == 1):
        return False
    if any(
        offset * dtype.itemsize % TCGEN05_TMA_ROW_ALIGN_BYTES
        for offset in (a_offset, b_offset)
    ):
        # (an operand based off TMA's 16-byte alignment: unmeasured either
        # way round)
        return False
    if not (1 < m < n) or tcgen05_shape_rejected(m, n, k, dtype):
        # (a product the planner leaves to the SIMT or warp-MMA lowering as
        # written is too small for its tiles to matter: bf16 40x96x64)
        return False
    if m < tcgen05_min_n(dtype) and not tcgen05_small_n_zero_fills(n, m, k, dtype):
        # (an M under the narrowest tcgen05 N tile is the transposed
        # product's N: its zero-filled N tile, or no tcgen05 tile)
        return False
    slabs = TCGEN05_ONE_CTA_MIN_BLOCK_M
    if not (
        m < slabs
        or (not b_k_major and -(-m // slabs) * -(-n // slabs) < num_sms // 2)
        or (
            not b_k_major
            # (one 128-row pair row as written, whose 64-wide pairs read half
            # lines of b: the shapes measured)
            and m <= TCGEN05_TWO_CTA_BLOCK_M // 2
            and k % TCGEN05_WHOLE_K_TILE_MIN == 0
            and tcgen05_transposed_pair_prefetch_fits(
                m,
                n,
                k,
                itemsize=dtype.itemsize,
                a_row_bytes=a_strides[0] * dtype.itemsize,
                b_row_bytes=b_strides[0] * dtype.itemsize,
                num_sms=num_sms,
                a_offset_bytes=a_offset * dtype.itemsize,
                b_offset_bytes=b_offset * dtype.itemsize,
            )
            # (the pairs load both operands through TMA)
            and _operands_tma_aligned(a_strides, b_strides, dtype.itemsize)
        )
    ):
        return False
    return (
        warp_mma_admission_reason(
            static_m=m,
            static_n=n,
            static_k=k,
            leading=1,
            dtype=dtype,
            lhs_major="row",
            rhs_major="col" if b_k_major else "row",
            num_sms=num_sms,
            lhs_strides=a_strides,
            rhs_strides=b_strides,
            # (the latency-bound regime the rule was measured against: a
            # short M the family runs on a K ring is found by a search, and
            # this rule serves callers that run the default config; so are
            # few columns, and an M the family runs on a partial last tile)
            admit_short=False,
            whole_m=True,
        )
        is not None
        # (operands TMA loads neither way round stay as written)
        and _tma_strides_aligned(a_strides, dtype.itemsize)
        and (
            _tma_strides_aligned(b_strides, dtype.itemsize)
            # (an N-major b's rows transposed are an M-major A's columns,
            # which the flat one-CTA kernel copies with cp.async)
            or (
                not b_k_major
                and tcgen05_cp_async_a_strided_layout(
                    torch.empty_strided(
                        (n, k), (1, b_strides[0]), dtype=dtype, device="meta"
                    )
                )
                is not None
            )
        )
    )


# Bytes per L2 sector: the granule a TMA row's L2 reads and an output row's
# stores move in.
TCGEN05_L2_SECTOR_BYTES = 32


def _tma_strides_aligned(strides: tuple[int, int], itemsize: int) -> bool:
    """Whether one operand's element strides pass the TensorMap rule the
    CuTe backend proves before it loads the operand through TMA
    (``cute_mma._tcgen05_tma_tensor_is_aligned``; over a kernel argument
    ``memory_ops.tensor_has_specialized_tma_alignment``): exactly one unit
    stride, and every other stride on TMA's 16-byte alignment. (The rule's
    16-byte aligned base is not in the strides.) An overlapping view fails
    it: ``torch.randn(639).unfold(0, 128, 1)`` is [512, 128] of strides
    (1, 1)."""
    return sum(stride == 1 for stride in strides) == 1 and all(
        stride == 1 or stride * itemsize % TCGEN05_TMA_ROW_ALIGN_BYTES == 0
        for stride in strides
    )


def _operands_tma_aligned(
    a_strides: tuple[int, int], b_strides: tuple[int, int], itemsize: int
) -> bool:
    """Whether both operands pass TMA's stride rule
    (``_tma_strides_aligned``), as the rules that transpose a product onto
    the CuTe CTA pairs ask. Transposed, a row-major a's rows are a.T's, the
    product's K-major B, and a K-major b's columns b.T's, its K-major A.
    Either way round an operand off the rule takes TMA off both operands
    (``plan_tcgen05_pipeline``: only an M-major A beside an aligned B keeps
    the pipeline, the flat one-CTA kernel copying A with ``cp.async``), and
    then no persistent CTA pair runs: 16-bit pairs fall back to the scalar
    producers behind a host guard that refuses every launch, and tf32 ones
    lower no tcgen05 pair. The transposed persistent 256x256x64 2x2 config
    of bf16 512x20008x128 loads neither operand through TMA over a's rows
    sliced from [512, 129] (258 bytes apart) or over an overlapping a of
    strides (1, 1), and both over a contiguous a. The CuTe backend copies
    such an operand to aligned rows (``stage_aligned_operands``): a large
    one, and a small one beside it, before it plans the kernel, another one
    as a choice of the search. These rules judge the layout they are given and
    assume no later copy."""
    return _tma_strides_aligned(a_strides, itemsize) and _tma_strides_aligned(
        b_strides, itemsize
    )


def tcgen05_transposes_misaligned_b_rows(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int],
    b_strides: tuple[int, int],
    num_sms: int,
) -> bool:
    """Whether a 16-bit ``m x n x k`` product over an N-major ``b`` whose
    rows straddle L2 sectors runs better as its transpose (out.T = b.T @
    a.T) on the CuTe CTA pairs, for a row-major ``a`` (``a_strides`` /
    ``b_strides``: element strides). helion.inductor asks it before it
    lowers an ``aten.mm`` (``HelionChoices.transpose_matmul``).

    TMA needs 16-byte aligned rows, not sector-aligned ones: bf16 b of
    shape [768, 20008] stores its rows 40016 bytes apart, an odd multiple
    of 16, so every other 128-byte TMA row of b starts mid-sector and moves
    five L2 sectors, in two requests, for four sectors of data. As written,
    each CTA of the pair loads its own half of b's N tile; transposed, b.T
    is the product's A operand, which the 2x2 cluster (``tcgen05_cluster_n=
    2``: two CTA pairs side by side in the transposed N, so over the same b.T
    rows) multicasts, halving those requests per CTA. cuBLAS runs the same
    multicast (nvjet ``2x2f``, B shared by two pairs).

        for tile_y, tile_x in hl.tile([2048, 20008]):  # as written
            ...
            tmp1 = in1[tile_r, tile_x]  # b: half its N tile per CTA
        for tile_y, tile_x in hl.tile([20008, 2048]):  # transposed: 2x2
            ...                                       # clusters of pairs
            tmp0 = in0[tile_y, tile_r]  # b.T: multicast to both pairs

    GB300, of cuBLAS in one process, 256x256 pair tiles: as written /
    transposed in 2x2 clusters (persistent over the 36 co-resident clusters,
    L2 grouping 4), and the full-effort transposed autotune: bf16
    2048x20008x768 0.880-0.887 / 1.008-1.018 / 1.008; 4096x128104x1536
    0.960-0.965 / 1.032-1.040 / 1.011; 4096x50264x2048 0.900-0.905 /
    0.936-0.939 / 0.941. Sector-aligned rows are not this rule's: without
    its pair fallback the 2x2 cluster idles the 8 SMs the 36 co-resident
    clusters leave (GB300's 152): 8192x50272x768 0.997-0.999 as written,
    0.96-0.97 transposed in 2x2 clusters; 8192x50272x1024 1.015-1.021 /
    0.92-0.94; 4096x50272x2048 0.986-0.993 / 0.93-0.94 (with the fallback,
    ``tcgen05_transposes_n_edge_b_rows`` transposes the first, whose K loop
    of 12 K blocks is short enough; 16 and 32 stay as written). The same
    4096xNx2048 config as written runs 0.991 at a 128-byte aligned N,
    0.984-0.988 at 32- and 64-byte aligned ones, and 0.905-0.909 at both
    odd-16-byte ones tried (N = 50248, 50264).

    The transposed 2x2 cluster pairs the transposed product's N tiles
    (``m / 256`` must be whole and even), and a grid of at least two waves
    of co-resident 2x2 clusters keeps the clusters busy
    (``_transposed_clusters_fill_two_waves``). Rows TMA cannot read
    (not 16-byte aligned: bf16 N = 20001, 40002 bytes apart) are b.T's rows
    too, so neither orientation multicasts them, nor does either over a's
    rows off that alignment, a.T's rows (``_operands_tma_aligned``: bf16
    512x20008x128 over a's rows sliced from [512, 129]), and a product the
    tcgen05 planner rejects (``tcgen05_shape_rejected``: bf16 K = 8) runs
    neither orientation on the pairs; all stay as written.
    """
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    itemsize = 2
    if a_strides[1] != 1 or b_strides[1] != 1:
        return False
    if b_strides[0] * itemsize % TCGEN05_L2_SECTOR_BYTES != TCGEN05_TMA_ROW_ALIGN_BYTES:
        # (sector-aligned rows need no multicast; rows off TMA's 16-byte
        # alignment cannot take it)
        return False
    if not _operands_tma_aligned(a_strides, b_strides, itemsize):
        return False
    if tcgen05_shape_rejected(m, n, k, dtype):
        return False
    if min(m, n) < TCGEN05_TWO_CTA_BLOCK_M:
        # (a skinny product is ``tcgen05_transposes_skinny_product``'s)
        return False
    return _transposed_clusters_fill_two_waves(m, n, num_sms)


def _transposed_clusters_fill_two_waves(m: int, n: int, num_sms: int) -> bool:
    """Whether the transposed product (out.T = b.T @ a.T) of an ``m x n``
    output runs its 2x2 clusters of 256x256 CTA pairs over whole cluster
    columns, at least two waves of them: the transposed product tiles ``m``
    by its 256-column pair width and ``n`` by its 256-row pair height, the
    cluster pairs two of its ``m / 256`` N tiles, and a wave counts
    ``num_sms // 4`` clusters, an upper bound on the co-resident ones
    (GB300's 152 SMs hold 36: ``tcgen05_transposes_misaligned_b_rows``).

    The transposed N tiles must be whole as well as even, as measured: ``n``
    may already end in a partial tile (the transposed M's; it always does
    under ``tcgen05_transposes_n_edge_b_rows``), and a partial N tile on top
    of it makes a double edge, which leaves the transposed product without
    the CTA pair's search family where 64-row tiles divide ``n``
    (``transposed_double_edge_without_pairs``: bf16 [2040, 512] @ [512,
    20032] transposed binds no ``cluster_m2_search_constraints`` and
    defaults to a flat one-CTA 128x16x16 tile, where as written it runs
    256x256 pairs)."""
    if m % (2 * TCGEN05_TWO_CTA_BLOCK_N):
        return False
    clusters = m // (2 * TCGEN05_TWO_CTA_BLOCK_N) * -(-n // TCGEN05_TWO_CTA_BLOCK_M)
    return clusters >= 2 * (num_sms // 4)


# The K loops, in 64-wide K blocks, over which the transposed 2x2 cluster's
# multicast of b.T outruns the as-written CTA pair on an N edge
# (``tcgen05_transposes_n_edge_b_rows``).
TCGEN05_N_EDGE_MULTICAST_MIN_K_BLOCKS = 6
TCGEN05_N_EDGE_MULTICAST_MAX_K_BLOCKS = 12
# The fewest 256-wide N tiles of such a product: its partial last tile then
# costs the transposed product at most a 64th of its 256-row tiles (the
# measured products run 120 to 197 N tiles).
TCGEN05_N_EDGE_MULTICAST_MIN_N_TILES = 64


def tcgen05_transposes_n_edge_b_rows(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int],
    b_strides: tuple[int, int],
    num_sms: int,
) -> bool:
    """Whether a 16-bit ``m x n x k`` product over an N-major ``b`` whose N
    ends in a partial 256-wide pair tile runs better as its transpose
    (out.T = b.T @ a.T) on the CuTe CTA pairs, for a row-major ``a``
    (``a_strides`` / ``b_strides``: element strides). helion.inductor asks
    it before it lowers an ``aten.mm`` (``HelionChoices.transpose_matmul``).

    As written no cluster multicasts such a ``b``: the 2x2 cluster's
    partial-N family reads a K-major B only
    (``n_edge_cluster_geometry_supported``: bf16 32768x30528x768 with b
    stored [K, N] refuses ``tcgen05_cluster_n=2``), and the M-paired
    512-row tile needs whole N tiles. Each CTA of the pair loads its own
    half of b's N tile:

        for tile_y, tile_x in hl.tile([32768, 30528]):  # as written
            ...
            tmp1 = in1[tile_r, tile_x]  # b: half its N tile per CTA

    Transposed, b.T is the product's A operand and the N edge is the
    transposed M's, which the 2x2 cluster takes, its pair fallback
    (``tcgen05_fallback_cluster``) keeping the SMs the co-resident 4-CTA
    clusters leave busy; the two pairs of a cluster share one b.T tile, a
    quarter of each pair tile's operand bytes from L2:

        for tile_y, tile_x in hl.tile([30528, 32768]):  # transposed: 2x2
            ...                                       # clusters of pairs
            tmp0 = in0[tile_y, tile_r]  # b.T: multicast to both pairs

    At the power cap the fewer L2 reads run at a higher clock. GB300, each
    alone in CUDA graphs over cold inputs (the blocks metric), of cuBLAS,
    the best of two as-written pair configs (256x256x64, six stages, L2
    grouping 32; 256x256x128, three stages, grouping 64) against the best
    transposed 2x2 config with the pair fallback (static or CLC schedule,
    grouping 32):

        K       16384x50272    32768x30528    8192x50272
        256     1.040 / 1.035  1.041 / 1.047
        384     1.026 / 1.034  1.012 / 1.025
        512     1.019 / 1.050  1.003 / 1.029  1.009 / 1.044
        640     1.010 / 1.046
        768     1.004 / 1.025  1.002 / 1.021  1.005 / 1.023
        1024    1.017 / 1.018  1.006 / 1.019  1.016 / 1.013
        1536    1.016 / 1.012

    and 4096x50272x768 1.001 / 1.021. A K loop of
    ``TCGEN05_N_EDGE_MULTICAST_MIN_K_BLOCKS`` to
    ``TCGEN05_N_EDGE_MULTICAST_MAX_K_BLOCKS`` K blocks of 64 transposes.
    Shorter ones are epilogue-bound, where the 2x2 cluster and its fallback
    gain nothing (32768x30528x128, two K blocks: 1.07 as written or
    transposed without the cluster, 0.99 with it); four and sixteen tie.
    Rows that straddle L2 sectors are
    ``tcgen05_transposes_misaligned_b_rows``'s, and the transposed 2x2
    cluster needs what that rule's cluster needs: a's rows on TMA's 16-byte
    alignment (``_operands_tma_aligned``: bf16 512x20032x384 over a's rows
    sliced from [512, 385] stays as written) and whole transposed N tiles
    (``_transposed_clusters_fill_two_waves``). A narrow N is not this
    rule's: N = 288 (two pair tiles) transposed would compute 512 rows for
    288, and ``tcgen05_copies_n_major_b`` runs it over a K-major copy of b
    instead (bf16 131072x288x576: 0.929 of cuBLAS as written, 1.064 over
    the copy); the rule asks ``TCGEN05_N_EDGE_MULTICAST_MIN_N_TILES``.
    """
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    itemsize = 2
    if a_strides[1] != 1 or b_strides[1] != 1:
        return False
    if b_strides[0] * itemsize % TCGEN05_L2_SECTOR_BYTES:
        # (rows that straddle sectors are
        # ``tcgen05_transposes_misaligned_b_rows``'s; rows off TMA's 16-byte
        # alignment take no multicast either way round)
        return False
    if not _operands_tma_aligned(a_strides, b_strides, itemsize):
        return False
    if n % TCGEN05_TWO_CTA_BLOCK_N == 0:
        # (whole N tiles keep the as-written paired forms: the 2x2 cluster
        # over an even count, the M-paired 512-row tile)
        return False
    if -(-n // TCGEN05_TWO_CTA_BLOCK_N) < TCGEN05_N_EDGE_MULTICAST_MIN_N_TILES:
        return False
    k_blocks, k_tail = divmod(k, 64)
    if k_tail or not (
        TCGEN05_N_EDGE_MULTICAST_MIN_K_BLOCKS
        <= k_blocks
        <= TCGEN05_N_EDGE_MULTICAST_MAX_K_BLOCKS
    ):
        return False
    if tcgen05_shape_rejected(m, n, k, dtype):
        return False
    if min(m, n) < TCGEN05_TWO_CTA_BLOCK_M:
        return False
    return _transposed_clusters_fill_two_waves(m, n, num_sms)


def tcgen05_transposes_misaligned_a_rows(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int],
    b_strides: tuple[int, int],
    num_sms: int,
) -> bool:
    """Whether a 16-bit one-wave ``m x n x k`` product of a row-major ``a``
    whose rows straddle L2 sectors and an N-major ``b`` runs better as its
    transpose (out.T = b.T @ a.T) on the CuTe CTA pairs (``a_strides`` /
    ``b_strides``: element strides). helion.inductor asks it before it
    lowers an ``aten.mm`` (``HelionChoices.transpose_matmul``).

    bf16 a of shape [512, 1000] stores its rows 2000 bytes apart, an odd
    multiple of 16, so every other TMA row of a starts mid-sector; and b of
    shape [1000, 1280], stored [K, N], leaves the as-written 128-row CTA
    pairs (each CTA 64 rows of the tile) only the widths whose half rows of b
    hold 64-byte swizzle atoms. Its 2 x 5 tiles of 256x256 are one wave of
    GB300's 76 SM pairs, and so is either orientation's best grid:

        for tile_y, tile_x in hl.tile([512, 1280]):  # as written: 40 pairs
            ...                                       # of 128x128
            tmp0 = in0[tile_y, tile_r]  # a: 64 straddling rows per CTA
        for tile_y, tile_x in hl.tile([1280, 512]):  # transposed: 70 pairs
            ...                                       # of 128x80
            tmp1 = in1[tile_r, tile_x]  # a.T: 40 straddling rows per CTA

    (``dense_aligned_n.n_major_b_one_wave_pair128_gain`` prices the two grids
    at 1.13.) GB300, cold full-effort autotunes, both orientations forced, of
    cuBLAS (CUDA graphs over cold inputs, each mode in its own blocks), as
    written / transposed: 512x1280x1000 0.779 / 0.903, 640x2048x1000 0.674 /
    0.910. Padding a's rows to 2048 bytes speeds the as-written pick up 12%
    and the transposed one 4% (cuBLAS 3-4%). Over 1152 rows the transposed
    pairs run no aligned width (the pricing's gate), and 768x1152x1000
    (0.831 / 0.826) and 640x1152x1000 (0.793 / 0.797) stay as written.
    Sector-aligned rows of a stay as written too, where the model's gains
    (1.08-1.09) do not hold: 1024x768x1024 0.968 / 0.952 (1024x1280x1024,
    0.825 / 0.958, stays too). Measured at K = 1000 (16 K blocks); a K loop no
    longer than the pair tile's fixed cost (``TCGEN05_PAIR_TILE_FIXED_KBLOCKS``)
    or past ``TCGEN05_N_MAJOR_B_ONE_WAVE_MAX_K_BLOCKS`` keeps the
    orientation, as do a K-major b, a grid of a wave or more, and a skinny
    side (``tcgen05_transposes_skinny_product``'s).

    Both grids are CTA pairs, which load both operands through TMA, so b's
    rows off TMA's 16-byte alignment keep the product as written too
    (``_operands_tma_aligned``): as written they are the product's N-major
    B, transposed b.T's columns, an M-major A that only the flat one-CTA
    kernel copies (``cp.async``), and either way round TMA loads neither
    operand. bf16 960x640x360 over b's rows sliced from [360, 644] (1288
    bytes apart; 230,400 elements, too few to stage): the transposed 128x64
    pair and the as-written 128x128 one fall back to the scalar producers
    behind a host guard that refuses every launch, where over b's rows from
    [360, 640] the transposed pair loads both operands through TMA, and the
    product transposes there and over rows from [360, 648]. The CuTe
    backend can copy b into aligned rows
    (``stage_aligned_operands``), row-major, which makes the transposed
    product's b.T K-major, unless it leaves b.T to the flat one-CTA
    kernel's ``cp.async`` (beside an a.T at most ``CP_ASYNC_MAX_N`` wide):
    layouts the rule did not measure."""
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    itemsize = 2
    if a_strides[1] != 1 or b_strides[1] != 1 or b_strides[0] == 1:
        return False
    if a_strides[0] * itemsize % TCGEN05_L2_SECTOR_BYTES != TCGEN05_TMA_ROW_ALIGN_BYTES:
        return False
    if not _operands_tma_aligned(a_strides, b_strides, itemsize):
        # (b's rows off TMA's alignment: neither orientation's pairs load
        # through TMA)
        return False
    if tcgen05_shape_rejected(m, n, k, dtype):
        return False
    if min(m, n) < TCGEN05_TWO_CTA_BLOCK_M:
        # (a skinny product is ``tcgen05_transposes_skinny_product``'s)
        return False
    sm_pairs = num_sms // 2
    if -(-m // TCGEN05_TWO_CTA_BLOCK_M) * -(-n // TCGEN05_TWO_CTA_BLOCK_N) >= sm_pairs:
        return False
    if not (
        TCGEN05_PAIR_TILE_FIXED_KBLOCKS
        < -(-k // DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K)
        <= TCGEN05_N_MAJOR_B_ONE_WAVE_MAX_K_BLOCKS
    ):
        return False
    gain = n_major_b_one_wave_pair128_gain(m, n, k, sm_pairs=sm_pairs)
    return gain is not None and gain >= TCGEN05_TRANSPOSED_PRODUCT_MIN_GAIN


# The longest K loop, in 64-wide K blocks, under which the epilogue bounds a
# 16-bit 256x256 pair tile (``tcgen05_transposes_epilogue_bound_product``).
TCGEN05_EPILOGUE_BOUND_MAX_K_BLOCKS = 8


def tcgen05_transposes_epilogue_bound_product(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int],
    b_strides: tuple[int, int],
    num_sms: int,
) -> bool:
    """Whether a wide 16-bit ``m x n x k`` product over a K-major ``b``,
    whose 256x256 pair tiles the epilogue bounds and whose odd count of
    256-wide N tiles leaves out the as-written 2x2 cluster, runs better as
    its transpose (out.T = b.T @ a.T) on the CuTe CTA pairs, for a
    row-major ``a`` (``a_strides`` / ``b_strides``: element strides).
    helion.inductor asks it before it lowers an ``aten.mm``
    (``HelionChoices.transpose_matmul``).

    A K loop of at most ``TCGEN05_EPILOGUE_BOUND_MAX_K_BLOCKS`` K blocks of
    64 is shorter than its tile's epilogue, whose TMA stores share the TMA
    unit and the L2 path with the next tile's loads: bf16 4096x250112x512
    with its epilogue skipped (no TMEM loads, no stores) runs 1.18x cuBLAS
    on GB300, with it 0.96x.
    As written the output is row-major, and the epilogue stores each CTA's
    128x256 accumulator in (128, 32) subtiles, 128 TMA rows of 64 bytes:

        tcgen05_c_layout = cutlass.utils.layout.LayoutEnum.ROW_MAJOR
        tcgen05_epi_tile = (cute.make_layout(128), cute.make_layout(32))

    Transposed, out.T is column-major: the product's N runs down the TMEM
    lanes, and the epilogue stores CUTLASS's (128, 64) subtiles, 64 TMA rows
    of 256 bytes, a quarter of the rows for the same bytes (cuBLAS's
    column-major convention stores so too):

        tcgen05_c_layout = cutlass.utils.layout.LayoutEnum.COL_MAJOR
        tcgen05_epi_tile = cutlass.utils.blackwell_helpers.compute_epilogue_tile_shape(
            (256, 256), False, tcgen05_c_layout, cutlass.BFloat16, ...)  # (128, 64)

    The as-written 2x2 cluster (``tcgen05_cluster_n=2``) relieves those
    tiles about as much, multicasting each A tile to two pairs, but it pairs
    the 256-wide N tiles, which an odd count leaves out; the transposed
    product pairs ``cdiv(m, 256)`` of them instead, and its full-effort
    autotune of 4096x250112x512 runs both (2x2 clusters, L2 grouping 4):
    1.023-1.031 of cuBLAS, against 0.965 as written. GB300, of cuBLAS in
    one process, the same 256x256 pair configs (64-wide K blocks, six
    stages), as written / as written in 2x2 clusters / transposed:
    4096x250112x512 (977 N tiles) 0.972 / - / 0.995, 4096x65632x512 (257)
    0.970 / - / 0.996, 2048x131200x512 (513) 0.967 / - / 0.991,
    8192x32896x512 (129) 0.967 / - / 0.981; even counts, where the 2x2
    cluster ties the transposed product: 4096x65536x512 0.972 / 1.010 /
    1.000, 8192x32768x512 0.964 / 1.004 / 0.983, 2048x131072x512 0.965 /
    0.972 / 0.993, 4096x65536x256 1.017 / 1.044 / 1.053. With odd counts,
    the best of three such configs either way round, transposed over as
    written: 6144x24832x384 1.026, 4096x16640x256 1.017, 4096x8448x512
    (6.9 waves) 1.027, 2048x16640x512 (6.8 waves) 1.015, 8192x8448x512
    (n ~ m) 1.010, but the tall 16384x8448x512 0.981. Deeper K loops hide
    the epilogue, the more so the larger m (the transposed product's N):
    K = 640 1.012 (4096x250112), K = 768 0.952 (8192x50432), 0.950
    (8192x50272, 8192x65536); K = 1024 1.002 at m = 2048, 0.984-0.986 at
    4096, 0.970 at 8192; K = 2048 0.990 (4096x65536).

    The measured products tile ``m`` whole. A ragged ``m`` over a ragged
    ``n`` that 64-row tiles divide stays as written: the transposed product
    is a double edge, which over whole K tiles the search runs on no CTA
    pair (``transposed_double_edge_without_pairs``: bf16 2040x20032x512;
    over a K tail both orientations run the edge + K-tail pairs, unmeasured
    here). So does a product of an operand off TMA's 16-byte alignment, a's
    rows or b's columns, over which neither orientation runs the pairs
    (``_operands_tma_aligned``: bf16 2048x131200x64 over a's rows sliced
    from [2048, 65]).
    """
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if a_strides[1] != 1 or b_strides[0] != 1:
        return False
    if not _operands_tma_aligned(a_strides, b_strides, dtype.itemsize):
        return False
    if -(-k // 64) > TCGEN05_EPILOGUE_BOUND_MAX_K_BLOCKS:
        return False
    if tcgen05_shape_rejected(m, n, k, dtype):
        # (no pair tiles either way round: bf16 4096x11008x8, a rank-8 LoRA
        # up-projection, runs the SIMT or warp-MMA lowering as written)
        return False
    if m < TCGEN05_TWO_CTA_BLOCK_M or n < m:
        # measured on wide products; tall ones stay with the pair-tile
        # orientation model (``transposed_pair_tile_orientation``)
        return False
    if transposed_double_edge_without_pairs(m, n):
        return False
    n_tiles = -(-n // TCGEN05_TWO_CTA_BLOCK_N)
    if n_tiles % 2 == 0:
        return False
    tiles = -(-m // TCGEN05_TWO_CTA_BLOCK_M) * n_tiles
    return tiles >= TCGEN05_EPILOGUE_BOUND_MIN_WAVES * (num_sms // 2)


# The longest K under which that rule measured its gain: one 64-wide K block.
# Deeper K loops hide the epilogue either way round (GB300, bf16 64 x
# 1000x1000, as written -> transposed: K = 64 0.935 -> 0.994, K = 256 1.068 ->
# 1.066, K = 512 0.997 -> 0.999; 64 x 1024x1024x512 0.986 -> 0.959).
TCGEN05_MISALIGNED_OUTPUT_MAX_K = 64


def tcgen05_transposes_misaligned_batched_output(
    batch: int,
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int],
    b_strides: tuple[int, int],
    num_sms: int,
) -> bool:
    """Whether a batched 16-bit ``batch x m x n x k`` product over a
    K-major ``b``, whose single K block leaves its pair tiles bound by the
    epilogue and whose output rows straddle L2 lines, runs better as its
    transpose (``out[i].T = b[i].T @ a[i].T``) on the CuTe CTA pairs, for a
    row-major ``a`` (``a_strides`` / ``b_strides``: element strides of one
    matrix). helion.inductor asks it before it lowers an ``aten.bmm``
    (``HelionChoices.transpose_bmm``).

    Either way round the epilogue's TMA boxes write 128-byte row pieces.
    As written the output is row-major and each (128, 64) subtile is one
    box of 128 rows (SASS: one ``UTMASTG.3D`` per subtile):

        tcgen05_c_layout = cutlass.utils.layout.LayoutEnum.ROW_MAJOR

    so where a row of ``n * 2`` bytes is not a multiple of 128, every piece
    shares its first and last L2 lines with the pieces of the neighbouring
    subtiles, which later stores write. Transposed the output is
    column-major, the product's N runs down the TMEM lanes, and each (128,
    64) subtile is two boxes of the same 64 rows, stored back to back (SASS:
    two ``UTMASTG.3D`` per subtile), the second completing the lines the
    first splits:

        tcgen05_c_layout = cutlass.utils.layout.LayoutEnum.COL_MAJOR

    The bytes, the L2 write sectors and requests are the same either way
    round (bmm 64 x 1000x1000x64 back to back: 125 MB written, 4.51M
    sectors, 1.90M requests); DRAM is busy 51.5% of the as-written kernel's
    33.8 us and 58.7% of the transposed one's 29.8 us (cuBLAS: 61.9% of
    28.2 us).

    GB300, bf16, K = 64, outputs of ~128 MB, two configs of the 256x256 pair
    either way round (the best of each), of cuBLAS in one process (CUDA
    graphs over cold inputs): rows split across lines, as written ->
    transposed: 116 x 744x744 1.085 -> 1.183, 64 x 1000x1000 0.935 -> 0.994,
    63 x 1008x1008 1.230 -> 1.257, 42 x 1240x1240 0.947 -> 1.030, 16 x
    2000x2000 1.375 -> 1.413, but 60 x 1032x1032 (16 bytes off, an 8-column
    edge tile) 0.936 -> 0.924; whole lines stay as written: 109 x 768x768
    1.022 -> 0.972, 61 x 1024x1024 1.051 -> 0.982, 39 x 1280x1280 1.049 ->
    0.970 (odd counts of 256-wide N tiles too, which the unbatched
    ``tcgen05_transposes_epilogue_bound_product`` transposes).

    The pairs run such ragged matrices only over operands TMA loads
    (``batched_pair_matrix``'s ``ab_tma``), and the measured operands were
    contiguous, so an outer stride off TMA's 16-byte alignment keeps the
    product as written: a's rows sliced from [2, 256, 65], 130 bytes apart,
    leave both orientations off the pairs (transposed, a.T is the product's
    B), and an operand large enough for the CuTe backend to stage first
    (``stage_aligned_operands``) is unmeasured.
    """
    if batch < 2 or dtype not in (torch.bfloat16, torch.float16):
        return False
    if a_strides[1] != 1 or b_strides[0] != 1:
        return False
    if (
        a_strides[0] * dtype.itemsize % TCGEN05_TMA_ROW_ALIGN_BYTES
        or b_strides[1] * dtype.itemsize % TCGEN05_TMA_ROW_ALIGN_BYTES
    ):
        return False
    if k > TCGEN05_MISALIGNED_OUTPUT_MAX_K:
        return False
    if not tcgen05_rows_straddle_l2_lines(n * dtype.itemsize):
        # (rows off TMA's 16-byte alignment take the SIMT store either way
        # round; whole-line rows keep the row-major subtiles)
        return False
    if tcgen05_shape_rejected(m, n, k, dtype):
        return False
    if m < TCGEN05_TWO_CTA_BLOCK_M or n < m:
        # measured on square products
        return False
    tiles = batch * -(-m // TCGEN05_TWO_CTA_BLOCK_M) * -(-n // TCGEN05_TWO_CTA_BLOCK_N)
    return tiles >= TCGEN05_EPILOGUE_BOUND_MIN_WAVES * (num_sms // 2)


# The measured region of ``tcgen05_transposes_wide_tf32_product``: wide tf32
# products over 32 or more rows of 256-row pair tiles, K up to 2048.
TCGEN05_WIDE_TF32_MIN_M_TILES = 32
TCGEN05_WIDE_TF32_MAX_K = 2048


def tcgen05_transposes_wide_tf32_product(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int],
    b_strides: tuple[int, int],
    num_sms: int,
) -> bool:
    """Whether a wide fp32 ``m x n x k`` product computed as tf32, over a
    row-major ``a`` and a K-major ``b`` (``a_strides`` / ``b_strides``:
    element strides), runs better as its transpose (out.T = b.T @ a.T) on
    the CuTe CTA pairs. helion.inductor asks it before it lowers an
    ``aten.mm`` of fp32 operands under
    ``torch.backends.cuda.matmul.fp32_precision = "tf32"``
    (``HelionChoices.transpose_matmul``).

    The pair's persistent raster walks its tiles in groups of
    ``l2_groupings`` M tiles, M fastest. As written, N is the output's
    contiguous dimension, so a wave of 76 pairs at grouping 32 stores runs
    of only 2.4 tiles (2.4 KB of fp32) of each row, and each CTA's epilogue
    stores its 128x256 accumulator in (128, 32) TMA boxes of 128-byte rows:

        for tile_y, tile_x in hl.tile([16384, 32000]):
            ...
            out0[tile_y, tile_x] = acc  # row-major out: 128 B per box row

    Transposed, out.T is column-major: the grouped M' axis is the output's
    contiguous dimension, so the same wave stores runs of 32 tiles (32 KB)
    of each row, and the boxes store 512-byte rows:

        for tile_y, tile_x in hl.tile([32000, 16384]):
            ...
            out0[tile_y, tile_x] = acc  # column-major out.T: 512 B per box row

    GB300, of stock Inductor (cuBLAS) in one process, CUDA graphs over cold
    inputs (blocks metric, mean of two runs), the 256x256x32 x 6 pair as
    written / transposed, CLC-persistent at grouping 32 and static at
    grouping 8:

        16384x32000x768   0.991 / 1.006   0.951 / 0.957
        16384x32768x768   0.995 / 1.013   0.957 / 0.966
        16384x16640x768   1.001 / 1.018   0.966 / 0.973
        16384x32000x1024  0.988 / 1.006   0.958 / 0.966
        16384x32000x2048  1.145 / 1.153   1.221 / 1.223
        8192x32000x768    1.007 / 1.015   0.963 / 0.972
        8192x50272x768    1.004 / 1.011   0.960 / 0.974
        8192x32768x1024   0.980 / 0.982   0.943 / 0.953
        4096x50272x768    0.987 / 0.986   0.954 / 0.980
        4096x128000x768   0.981 / 0.975   0.942 / 0.975

    From 32 rows of pair tiles the transposed product leads by 0.2-1.8% in
    either schedule, odd and even counts of N tiles alike; at 16 rows (m =
    4096) the as-written grouping covers all of M, its runs grow to 4.75
    tiles, and the best of each orientation ties (0.987 / 0.986) or runs as
    written (0.981 / 0.975). A tall product (n < m) stays as written: its
    transpose groups the short axis (16384x3072x768 transposed 0.89-0.97,
    as written 0.98-1.00). So does a product of an operand off TMA's
    16-byte alignment, a's rows or b's columns, over which neither
    orientation runs the pairs (``_operands_tma_aligned``: 8192x32768x16
    over a's rows sliced from [8192, 17], 68 bytes apart, lowers no
    persistent tcgen05 pair either way round).
    """
    if dtype != torch.float32:
        return False
    if a_strides[1] != 1 or b_strides[0] != 1:
        return False
    if not _operands_tma_aligned(a_strides, b_strides, dtype.itemsize):
        return False
    if tcgen05_shape_rejected(m, n, k, dtype, tf32=True):
        return False
    m_tiles = -(-m // TCGEN05_TWO_CTA_BLOCK_M)
    if n < m or m_tiles < TCGEN05_WIDE_TF32_MIN_M_TILES or k > TCGEN05_WIDE_TF32_MAX_K:
        return False
    tiles = m_tiles * -(-n // TCGEN05_TWO_CTA_BLOCK_N)
    return tiles >= TCGEN05_EPILOGUE_BOUND_MIN_WAVES * (num_sms // 2)


def _pair_tile_columns(n: int, widths: Iterable[int]) -> tuple[int, int]:
    """``(columns, width)``: the fewest columns ``ceil(n / width) * width``
    that a 16-bit pair of one of ``widths`` (none wider than ``n``) computes
    over ``n``, the wider width on a tie."""
    columns, negative_width = min(
        (-(-n // width) * width, -width) for width in widths if width <= n
    )
    return columns, -negative_width


def tcgen05_one_row_tile_batched_narrow_n(
    *,
    batched_operand: bool,
    a_m_major: bool,
    itemsize: int,
    static_m: int | None,
    static_n: int | None,
    static_k: int | None,
    batch: int,
    num_sms: int,
) -> bool:
    """Whether the tcgen05 search tiles a batched 16-bit GEMM's N 64 wide
    (``TCGEN05_ONE_ROW_TILE_BATCHED_BLOCK_N``): each matrix one 64-row tile
    tall over an M-major A, N 128 to 512 and K 256 to 512 in whole 64-wide
    steps, the grid two 64x64 tiles a SM or more (the shapes measured; a
    row-major A keeps its 64x256 default, 1.03 of the ATen bmm on B200 at 384
    x 64x512x512). Memory-bound: every N tile of a matrix reads its whole 64 x
    K block of A, and B once.

    The final selection's per-call timing (an L2 flush before each launch)
    reads 64x128 tiles 0.2-0.5% ahead of the 64x64 tiles on a deep ring
    (``seeds._batched_one_row_tile_seed_configs``), but back to back in a
    CUDA graph they run 1-1.5% behind it, and the selection keeps them. bf16
    256 x 64x512x512 with A stored M-major (GB300, of cuBLAS, CUDA graphs over
    cold inputs): full-effort pick [1, 64, 128, 64] ab7 0.988 (its final
    selection read it 31.79 us, the other finalists 31.84-32.03), the 64x64
    ring by hand 0.999-1.000; 384 x 64x512x512: [1, 64, 128, 64] ab7 0.978
    (45.17 against 45.31-45.41 us), the ring 0.993. No measured shape runs a
    wider tile faster in the graph: 192 x 64x512x512 64x64 1.016-1.017
    against 64x256 0.978, 512 x 64x512x512 1.006-1.014 against 0.985, 1024 x
    64x256x256 0.969-0.972 against 64x128 0.966-0.973 and 64x256 0.960.
    """
    return (
        batched_operand
        and a_m_major
        and itemsize == 2
        and static_m is not None
        and static_n is not None
        and static_k is not None
        and 0 < static_m <= TCGEN05_ONE_CTA_MIN_BLOCK_M
        and static_n % TCGEN05_ONE_ROW_TILE_BATCHED_BLOCK_N == 0
        and 2 * TCGEN05_ONE_ROW_TILE_BATCHED_BLOCK_N <= static_n <= 512
        and static_k % TCGEN05_WHOLE_K_TILE_MIN == 0
        and 4 * TCGEN05_WHOLE_K_TILE_MIN <= static_k <= 8 * TCGEN05_WHOLE_K_TILE_MIN
        and num_sms > 0
        and batch * (static_n // TCGEN05_ONE_ROW_TILE_BATCHED_BLOCK_N) >= 2 * num_sms
    )


def tcgen05_copies_n_major_b(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int],
    b_strides: tuple[int, int],
    num_sms: int,
) -> bool:
    """Whether a 16-bit ``m x n x k`` product of a row-major ``a`` and an
    N-major ``b`` runs better as written over a K-major copy of ``b`` on the
    CuTe CTA pairs (``a_strides`` / ``b_strides``: element strides).
    helion.inductor asks it before it lowers an ``aten.mm`` that it keeps
    as written (``HelionChoices.copy_matmul_b``).

    Each CTA of the pair stages half of b's N tile as SMEM rows; over an
    N-major b the pair runs the widths whose half rows hold whole 64-byte
    swizzle atoms (``dense_aligned_n_mn_b_width``: 128, 192 and 256 columns
    from 128 up), over a K-major b every 16-column multiple. Where the
    N-major widths compute a third more columns than N needs and the K-major
    ones tile it (nearly) whole, the copy wins: bf16 131072x288x144 with b
    stored [K, N] runs 256x192 pairs over 288 columns (384 computed: the
    second tile 96 of 192 columns), over a K-major copy of b 256x144 pairs
    (288 computed):

        for tile_y, tile_x in hl.tile([131072, 288]):
            ...
            tmp1 = in1[tile_r, tile_x]  # in1: b itself ([144, 288], N-major)
        # with the copy, in1 is a [144, 288] buffer of strides (1, 144),
        # written by a copy kernel (16x16 tiles) ahead of the product

    The copy is a small fixed cost (1.5-1.8 us on GB300 for b up to 332 KB),
    which a product of at least ``TCGEN05_EPILOGUE_BOUND_MIN_WAVES`` waves of
    pair tiles at the K-major width repays; its columns are k elements
    apart, so K must keep them on TMA's 16-byte alignment
    (``TCGEN05_TMA_ROW_ALIGN_BYTES``). GB300, cold full-effort
    autotunes, cuBLAS time / Helion time (CUDA graphs over cold inputs, each
    mode in its own blocks), as written / over the copy: 131072x288x144 0.947
    / 1.055, 131072x288x576 0.929 / 1.064, 131072x288x1152 0.900 / 1.040,
    131072x160x144 0.576 / 1.047 (as written no pair width serves 160
    columns: 192 and 256 run past N); but 131072x416x144 (256-wide tiles
    either way: 512 of 416 columns) 1.170 / 1.107, 16384x288x144 (1.7 waves
    at 144 columns) 1.016 / 1.011, and 8192x288x144 (0.8 waves) 0.937 /
    0.803."""
    if dtype not in (torch.bfloat16, torch.float16):
        return False
    if a_strides[1] != 1 or b_strides[1] != 1 or b_strides[0] == 1:
        return False
    if n < TCGEN05_TWO_CTA_BLOCK_N // 2:
        return False
    if k * dtype.itemsize % TCGEN05_TMA_ROW_ALIGN_BYTES:
        # (the copy's columns, k elements apart, would be off TMA's 16-byte
        # alignment where b's rows are on it: bf16 K = 100 leaves a 200-byte
        # stride, whose operands fall back to the scalar SMEM producers)
        return False
    if tcgen05_shape_rejected(m, n, k, dtype):
        return False
    widths = range(TCGEN05_TWO_CTA_BLOCK_N // 2, TCGEN05_TWO_CTA_BLOCK_N + 1, 16)
    n_major_columns, _ = _pair_tile_columns(
        n, (w for w in widths if dense_aligned_n_mn_b_width(w, dtype.itemsize))
    )
    k_major_columns, k_major_width = _pair_tile_columns(n, widths)
    tiles = -(-m // TCGEN05_TWO_CTA_BLOCK_M) * -(-n // k_major_width)
    return (
        3 * n_major_columns >= 4 * k_major_columns
        and tiles >= TCGEN05_EPILOGUE_BOUND_MIN_WAVES * (num_sms // 2)
    )


def tcgen05_transposes_skinny_batched_product(
    batch: int,
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int, int],
    b_strides: tuple[int, int, int],
    num_sms: int,
) -> bool:
    """Whether a 16-bit batched ``batch x (m x n x k)`` product whose matrices
    are one 64-row tile tall runs better as its transpose (``out[i].T =
    b[i].T @ a[i].T`` over ``[batch, n, m]``) on the CuTe GEMM families, for
    an M-major ``a`` and an N-major ``b`` (``a_strides`` / ``b_strides``: the
    operands' element strides; the transposed product has the same majors).
    helion.inductor asks it before it lowers an ``aten.bmm``
    (``HelionChoices.transpose_bmm``).

    As written each matrix is one 64-row MMA tile, every N tile of which
    reads the matrix's whole 64 x K block of ``a``; an M under 64 rows fills
    half of it and runs the flat launch only. bf16 1024 x 32x128x128 with
    ``a`` stored [1024, 128, 32] (attention's ``attn.transpose(1, 2)``):

        for tile_z, tile_y, tile_x in hl.tile([1024, 32, 128]):
            ...  # full-effort pick [1, 64, 64, 64] flat: 15.01 us

    Transposed, N runs on the MMA's M side in 128-row tiles and M on its N
    side, as cuBLAS runs these products (the transposed product on 128x64
    CTA pairs: ``nvjet_sm103_tst_128x64_64x10_2x1_2cta_v_bz_NTT``); the
    transposed product is the as-written ``batch x n x m x k`` one with a
    column-major output:

        for tile_z, tile_y, tile_x in hl.tile([1024, 128, 32]):
            ...  # [1, 128, 32, 128] persistent: 9.35 us
            # out0 [1024, 128, 32] N-contiguous: its transpose is the result

    GB300, cold full-effort autotunes through helion.inductor, CUDA graphs
    over cold inputs: 1024 x 32x128x128 0.688 -> 1.104 of stock Inductor (a
    Triton template), 1024 x 64x128x128 0.980 -> 0.996 of cuBLAS (12.05 ->
    11.86 us; no as-written config by hand above 0.987), 3072 x 64x128x128
    31.84 -> 31.82 us. A short grid runs the as-written tiles faster, so the
    batch holds six waves of the transposed product's tiles (one a matrix)
    at least: 128-row CTA pairs at M = 64 over a K loop of two or more
    64-deep k-blocks, the transposed one-tile matrices whose search runs only
    the pairs (``repair.batched_pair128_one_tile_matrices``), a wave of
    which holds half as many matrices (456 on GB300's 152 SMs); one-CTA
    128-row tiles otherwise (912): an M under 64, whose N' = M no CTA pair
    takes, or one K tile, whose transposed search keeps one-CTA tiles. Cold
    full-effort autotunes of 64x128x128, transposed against as written:
    512 matrices (6.7 waves of pairs) 6.94-6.98 against 7.14-7.15 us on the
    128x64 pair (6.93 for cuBLAS), 768 (10.1) 9.58 against 10.47. Those
    and the shorter grids, 384 (5.1) 6.14 against 5.88, 256 (3.4) 4.53
    both, 192 (2.5) 4.02 against 4.00, were timed before the transposed
    search ran only the pairs (its one-CTA picks); 192 by hand, the pair
    3.96-3.97 against 4.00 us. N is one 128-row tile: over two (1024 x 64x256x256)
    the tiles of a matrix share its a.mT only on a batch-slowest walk (the
    pairs by hand 0.976-0.987, batch-fastest 0.87, where the pair seeds
    start), against 0.977 as written. A longer K loop runs the as-written
    64x64 ring as fast (192 x 64x512x512: 1.016 / 1.024 by hand), so K holds
    at most four 64-deep k-blocks. a.mT is the transposed product's B
    operand, whose rows (a's K stride) and matrices (its batch stride) TMA
    reads on 16-byte boundaries: in attention's layout an M off a multiple of
    8 would stage B (1024 x 50x128x128: 100-byte rows) or, under 8 columns
    (M = 4), leave the tcgen05 search, so those stay as written.
    """
    if dtype not in (torch.float16, torch.bfloat16) or num_sms <= 0:
        return False
    if a_strides[1] != 1 or b_strides[2] != 1:
        return False
    if any(
        (stride * dtype.itemsize) % TCGEN05_TMA_ROW_ALIGN_BYTES
        for stride in (a_strides[0], a_strides[2])
    ):
        return False
    tile_rows = TCGEN05_TWO_CTA_BLOCK_M // 2
    # The transposed product's tile a matrix is a 128-row CTA pair where its
    # N (this M) reaches the narrowest pair width and its K loop spans two
    # or more 64-deep k-blocks (its search then runs only the pairs:
    # ``repair.batched_pair128_one_tile_matrices``), else one CTA: a wave of
    # pairs holds half as many matrices.
    pairs = (
        m >= min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS)
        and k > TCGEN05_WHOLE_K_TILE_MIN
    )
    tiles_a_wave = num_sms // 2 if pairs else num_sms
    return (
        0 < m <= TCGEN05_ONE_CTA_MIN_BLOCK_M
        and n == tile_rows
        and k % TCGEN05_WHOLE_K_TILE_MIN == 0
        and k <= 4 * TCGEN05_WHOLE_K_TILE_MIN
        and batch >= TCGEN05_TRANSPOSED_BATCH_MIN_WAVES * tiles_a_wave
    )


def tcgen05_transposes_wave_quantized_batched_product(
    batch: int,
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    *,
    a_strides: tuple[int, int, int],
    b_strides: tuple[int, int, int],
    num_sms: int,
    a_offset: int = 0,
    b_offset: int = 0,
) -> bool:
    """Whether a batched 16-bit ``batch x (m x n x k)`` product whose N is
    one CTA-pair tile runs better as its transpose (``out[i].T = b[i].T @
    a[i].T`` over ``[batch, n, m]``) on the CuTe CTA pairs, for a row-major
    ``a`` and a ``b`` of either major (``a_strides`` / ``b_strides``: the
    operands' element strides, ``a_offset`` / ``b_offset`` their storage
    offsets). helion.inductor asks it before it lowers an ``aten.bmm``
    (``HelionChoices.transpose_bmm``).

    With N one whole 128-row pair tile of the transposed product (and one N
    tile as written), both orientations read each matrix's ``a`` once from
    HBM and its ``b`` from L2 (every tile of the matrix shares it), so the
    product is memory-bound and its time is the wave quantization of the
    long side m: as written the pair tiles m in 128- or 256-row steps,
    transposed in 16-column steps (the aligned widths behind a power-of-two
    carrier, ``dense_aligned_n``).
    It transposes where the transposed tiling's modeled time
    (``dense_aligned_n.batched_transposed_pair_tile_gain``) leads by
    ``TCGEN05_BATCHED_PAIR_TILE_MIN_GAIN``. bf16 32 x 4096x128x4096 with b
    stored [K, N]:

        for tile_z, tile_y, tile_x in hl.tile([32, 4096, 128]):
            ...  # 32 x 16 = 512 tiles of 256x128: 6.74 waves of 76 pairs
        for tile_z, tile_y, tile_x in hl.tile([32, 128, 4096]):
            ...  # transposed: 32 x 26 = 832 tiles of 128x160: 10.95 waves
            # out0 [32, 128, 4096] N-contiguous: its transpose is the result

    modeled 1.019; GB300, CUTLASS's 2-CTA tiles in one process (us, burst /
    sustained): as written 256x128 170.14 / 167.75, transposed 128x160
    166.68 / 165.83 (QuACK's swap-AB 128x160 165.01 / 164.07, cuBLAS's
    128x256 2-CTA tiles 168.40 / 166.36).

    The transposed side counts only the tile its default runs, a clipped
    aligned width (``dense_aligned_n.batched_transposed_pair_tile_gain``),
    over an m of whole 64-wide pair tiles, whose search keeps the
    persistent pairs.

    Where its premise does not hold it keeps the product as written: N
    under one 128-row pair (the skinny products of
    ``tcgen05_transposes_skinny_batched_product`` and the one-CTA tiles) or
    past it (a partial transposed M tile, or the 256-row pairs, unmeasured;
    past 256 the tiles re-read ``a``), an M under N (a skinny M), a K loop
    no longer than the pair tile's fixed prologue and epilogue
    (``TCGEN05_PAIR_TILE_FIXED_KBLOCKS`` K blocks, where the transposed
    product's column-major epilogue costs more: 512 x [80, 128] @ [128,
    128] 3% behind transposed, ``tcgen05_batched_pair128_m_edge``), longer
    than the pair's ``TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES`` K blocks (no
    aligned-N plan either way round) or ending in a partial K tile, a grid
    of fewer than ``TCGEN05_EPILOGUE_BOUND_MIN_WAVES`` waves of as-written
    256-row pair tiles (unmeasured: the model hides each tile's prologue and
    epilogue under the next one's stream), and operands off TMA's 16-byte
    rule, by their strides or their base (an operand that TMA cannot load
    runs no CTA pair either way round). Its transposed widths need a
    K-major B, a[i].T: an M-major ``a`` would stage only the widths of whole
    64-byte swizzle atoms.
    """
    if batch < 2 or dtype not in (torch.float16, torch.bfloat16) or num_sms < 2:
        return False
    if a_strides[2] != 1:
        return False
    if not (
        _tma_strides_aligned(a_strides[1:], dtype.itemsize)
        and _tma_strides_aligned(b_strides[1:], dtype.itemsize)
        # (a matrix of its own per batch: an operand expanded over the batch
        # is read once for all of them, which the model does not price)
        and min(a_strides[0], b_strides[0]) > 0
        and all(
            value * dtype.itemsize % TCGEN05_TMA_ROW_ALIGN_BYTES == 0
            for value in (a_strides[0], b_strides[0], a_offset, b_offset)
        )
    ):
        return False
    k_blocks, k_tail = divmod(k, DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K)
    if not (
        n == TCGEN05_TWO_CTA_BLOCK_M // 2
        and n <= m
        # whole 128x64 pair tiles over the transposed product's N: over a
        # ragged one its search keeps the pairs off (256 x 288x128x320
        # transposed defaults to a flat 64x16 one-CTA tile)
        and m % 64 == 0
        and k_tail == 0
        and TCGEN05_PAIR_TILE_FIXED_KBLOCKS
        < k_blocks
        <= TCGEN05_TWO_CTA_SIXTEEN_BIT_MAX_K_TILES
        # the steady state the model prices: as many waves of the as-written
        # 256-row pair tiles as the persistent pair needs to hide each
        # tile's prologue and epilogue
        and batch * -(-m // TCGEN05_TWO_CTA_BLOCK_M)
        >= TCGEN05_EPILOGUE_BOUND_MIN_WAVES * (num_sms // 2)
    ):
        return False
    gain = batched_transposed_pair_tile_gain(
        batch, m, n, k, sm_pairs=num_sms // 2, b_n_major=b_strides[2] == 1
    )
    return gain >= TCGEN05_BATCHED_PAIR_TILE_MIN_GAIN


def batched_pair_matrix(
    *,
    itemsize: int,
    rank3_operand: bool,
    static_m: int | None,
    static_n: int | None,
    static_k: int | None,
    ab_tma: bool,
) -> bool:
    """Whether a batched 16-bit GEMM runs its matrices on the persistent CTA
    pairs: each matrix taller and wider than a 128 x 128 tile, and either
    within one 256 x 256 CtaGroup.TWO tile or ragged against it in M or N
    (however many pair tiles it spans), which the persistent pair schedules
    run over the whole matrix. TMA zero-fills the A rows and B columns past
    the matrix, and the pair's 3-D TMA store clips the tiles at each matrix's
    edges (the batch is its own tensor-map dim). bf16 768 x 200x200x64
    (ViT-style attention scores): the 256x256 pair 19.9 us against the flat
    one-CTA 128x128 tiles' 27.2 (2 x 2 tiles per matrix, every one a fresh
    launch slot) and cuBLAS's 19.9; bf16 64 x 1000x1000x64, 4 x 4 pair tiles
    a matrix: the full-effort pick ran 27.7 us on the pairs against the flat
    tiles' 42.8 (cuBLAS 26.2).

    ``ab_tma``: both operands load through TMA (``cute_mma``'s
    ``batched_ab_tma_provable``), which the pairs need over ragged matrices
    (``_ragged_batched_pair_config``). bf16 40 x [200, 32] @ [32, 196] has
    392-byte B rows no TensorMap addresses and too few elements to stage:
    its pair seed would be the shared scalar-copy kernel, which refuses the
    double edge (``BackendUnsupported: tcgen05 SIMT edge epilogue
    double-edge output tiles ...``), so it keeps the flat one-CTA tiles."""
    return (
        itemsize in (2, 4)
        and ab_tma
        and rank3_operand
        and static_m is not None
        and static_n is not None
        and static_k is not None
        and static_m > 128
        and static_n > 128
        and (
            (
                static_m <= TCGEN05_TWO_CTA_BLOCK_M
                and static_n <= TCGEN05_TWO_CTA_BLOCK_N
            )
            or static_m % TCGEN05_TWO_CTA_BLOCK_M != 0
            or static_n % TCGEN05_TWO_CTA_BLOCK_N != 0
        )
    )


def tcgen05_batched_pair128_m_edge(static_m: int) -> bool:
    """Whether a batched GEMM's matrices are one partial 128-row CTA pair
    tile tall with rows for both CTAs: more than the 64 rows of the pair's
    first CTA, fewer than the pair tile's 128 (``batched_pair128_matrix``).

    The power-of-two floor of such an M (64 for 80) splits each matrix into a
    whole and a partial 64-row one-CTA tile, the second reading the matrix's
    B again. bf16 512 x [80, 128] @ [128, 128] (a M-major), the full-effort
    pick before:

        for tile_z, tile_y, tile_x in hl.tile([512, 80, 128]):
            ...  # [1, 64, 128, 32] flat: 1024 CTAs, 10.08 us

    and on one 128-row pair per matrix, its second CTA's A box zero-filled
    past row 80 and its 3-D TMA store clipped there (cuBLAS runs one 2-CTA
    pair of 128x96 a matrix, transposed):

        ...  # [1, 128, 128, 64] persistent pair: 7.53-7.59 us

    GB300, CUDA graphs over cold inputs, of cuBLAS's 7.45-7.49 us: 0.740 ->
    0.987-0.990; M = 96 / 112 run 0.980-0.982 / 0.988 as written. The
    transposed product (out.mT = b.mT @ a.mT: the same pair over N' = 80 on a
    128-wide carrier) runs 3.0-3.7% behind at every M (0.951-0.955): its
    column-major output's epilogue costs that much on a tile of two k-blocks,
    so these matrices stay as written. At 64 rows or fewer the pair's second
    CTA would hold none (``tcgen05_transposes_skinny_batched_product``
    transposes those)."""
    return TCGEN05_ONE_CTA_MIN_BLOCK_M < static_m < TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK


def batched_pair128_matrix(
    *,
    itemsize: int,
    rank3_operand: bool,
    static_m: int | None,
    static_n: int | None,
    static_k: int | None,
    ab_tma: bool,
    batch: int | None,
) -> bool:
    """Whether a batched 16-bit GEMM runs its matrices on the persistent
    128-row CTA pairs (``tcgen05_cta_group="two"`` on ``block_m=128``: each
    CTA owns 64 rows of the pair tile) over an M edge, an N edge or a K
    tail: matrices whole in 128-row tiles whose N no 64-wide pair tile
    divides (wider than one, and ``batched_pair_matrix``'s 256-row pairs not
    taking them), or whose K ends in a tail past the first 64-deep k-block,
    or matrices whose M no 128-row tile divides: shorter than one pair tile
    with rows for the pair's second CTA (``tcgen05_batched_pair128_m_edge``),
    or, in a batch of two or more (``batch``), taller with an M that no
    one-CTA tile height (64, 128 rows) divides (``_one_cta_heights_miss_m``),
    over several pair tiles the last of which is partial. The role-local TMA
    producer zero-fills each matrix's A rows
    past M, its B rows past N and its K tail (the batch is its own
    tensor-map dim), and the pair's 3-D TMA store clips the tile at the
    matrix's M and N edges. bf16
    512 x [128, 128] @ [128, 80] (b K-major) runs one 128x128 pair per
    matrix, as cuBLAS runs one 2-CTA pair of 128x80; before, only the flat
    one-CTA tiles ran it (the surface's paired pipeline takes whole 64-wide N
    and K tiles only). A taller ragged matrix runs the same pairs, a
    partial last pair tile per matrix whose second CTA may hold no row (its
    A box is zero-filled whole and its store clipped whole, as on the
    256-row pairs over 300-row matrices). An M whole in 64-row tiles keeps
    its one-CTA schedules alone: bf16 64 x [576, 576] @ [576, 64] would
    default to the persistent 64x64 tile at 0.75 of cuBLASLt against the
    flat one's 0.94; a single matrix (a batch of one) keeps the families of
    its shape as well. bf16 64 x [1000, 1000] @ [1000, 64] (b N-major, M =
    7 x 128 + 104, K = 15 x 64 + 40), whose N no 256-row pair tile takes
    (``batched_pair_matrix`` needs N > 128), ran only flat one-CTA tiles,
    the full-effort pick 128x64 at 26.43 us; 76 persistent
    128x64 pairs at nine or ten AB stages run it in 24.77-24.78 us, where
    cuBLASLt's best takes 24.72 (GB300, CUDA graphs over cold inputs, burst;
    the pairs and cuBLASLt in one process).

    ``ab_tma`` as for ``batched_pair_matrix``: without TMA the pair would be
    the shared scalar-copy kernel (``_ragged_batched_pair_config``)."""
    if not (
        itemsize == 2
        and ab_tma
        and rank3_operand
        and static_m is not None
        and static_n is not None
        and static_k is not None
    ):
        return False
    # a matrix shorter than one pair tile, or a taller one of a batch whose M
    # no one-CTA tile height divides (its last pair tile partial)
    m_edge = tcgen05_batched_pair128_m_edge(static_m) or (
        static_m > TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
        and _one_cta_heights_miss_m(static_m)
        and batch is not None
        and batch > 1
    )
    if not (m_edge or static_m % TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK == 0):
        return False
    pair_k = TCGEN05_TWO_CTA_EDGE_K_TAIL_DEEP_BLOCK_K
    pair_n = min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS)
    n_edge = static_n % pair_n != 0 and static_n > pair_n
    k_tail = static_k % pair_k != 0 and static_k > pair_k
    return (
        (m_edge or n_edge or k_tail)
        # the narrowest pair tile is 64 wide: under it (N = 32) no pair tile
        # fits the search's N range, and the admission's persistent schedules
        # would only reach the one-CTA tiles
        and static_n >= pair_n
        # the pair's k-blocks are 64 deep and its K tail rides only past the
        # first (``cute_mma``'s ``_ragged_batched_pair_config``): K = 48 runs
        # on no pair
        and (static_k % pair_k == 0 or static_k > pair_k)
        and not batched_pair_matrix(
            itemsize=itemsize,
            rank3_operand=rank3_operand,
            static_m=static_m,
            static_n=static_n,
            static_k=static_k,
            ab_tma=ab_tma,
        )
    )


def _one_cta_heights_miss_m(static_m: int) -> bool:
    """Whether no one-CTA tile height (64 or 128 rows) divides M: no
    persistent one-CTA schedule runs it, only the CtaGroup.TWO pairs, whose
    TMA store clips the partial last M tile."""
    return static_m % (TCGEN05_ONE_CTA_MAX_BLOCK_M // 2) != 0


def _double_edge_pair_shape(
    *,
    itemsize: int,
    has_leading_passthrough: bool,
    static_m: int,
    static_n: int,
    static_k: int,
    max_search_k: int,
) -> bool:
    """Whether a GEMM ragged in both M and N runs on the 256-row pairs.

    16-bit operands, whole K tiles (a K tail on both edges is the edge +
    K-tail family's shape) and an M that no one-CTA tile height (64, 128
    rows) divides: no persistent one-CTA schedule runs it, and the pair's TMA
    store clips both edges. ``_plan_cute_tcgen05_search_candidate`` keeps its
    256-row M ceiling and ``enable_cute_tcgen05_search`` admits it as an
    output edge on this one test.

    K is whole in ``max_search_k`` tiles, or in 64-deep ones under an extent
    below the edge + K-tail family's floor
    (``TCGEN05_TWO_CTA_EDGE_K_TAIL_MIN_DIM``; that family runs the double
    edges at or above it, a 64-deep K packet included): the output edge caps
    the K tile at the largest power of two dividing K
    (``enable_cute_tcgen05_search``), the pairs' deep-pipeline tile. bf16
    39200x176x192 (K = 128 + 64) was flat-only, its full-effort pick
    128x64x64 at 9.71 us against QuACK's 6.81; the persistent 128-row pair
    over one 256-wide N tile runs it in 6.66 (GB300, CUDA graphs over 12
    input banks).
    """
    whole_k = static_k % max_search_k == 0 or (
        static_k % TCGEN05_WHOLE_K_TILE_MIN == 0
        and min(static_m, static_n, static_k) < TCGEN05_TWO_CTA_EDGE_K_TAIL_MIN_DIM
    )
    return (
        itemsize == 2
        and not has_leading_passthrough
        and whole_k
        and _one_cta_heights_miss_m(static_m)
    )


def _pairs_clip(
    dtype: torch.dtype,
    row_bytes: tuple[int | None, int | None],
    *,
    has_leading_passthrough: bool,
    static_m: int,
    static_n: int,
    num_sms: int,
) -> bool:
    """Whether the CTA pairs run a GEMM of any extents: their TMA loads zero-fill what
    lies past M, N and K, and their stores clip it.

    Each CTA of a pair loads one half of its tile's rows of A and of its columns of B.
    The families of edge tiles below need extents that their tiles nearly cover, so the
    other GEMMs ran one-CTA tiles alone. It pays where the CTAs wait for their loads.
    GB300, the best measured one-CTA tile and the best pair, in us:

    - An fp32 GEMM (as tf32): 1500 x 1500 x 1500 21.5 and 16.6, 3000 x 3000 x 300 24.1
      and 19.9, 10000 x 1000 x 100 17.9 and 11.8, 100000 x 256 x 130 70.8 and 54.4.
      As for every pair, a quarter of the SMs has to get one, of 256 x 64 here.
    - A 16-bit one whose rows (``row_bytes`` apart) are not whole cache lines, which TMA
      loads more slowly: 10000 x 1000 x 104 9.4 and 8.0, 30000 x 504 x 200 16.9 and
      12.9. Its smallest pairs have 128 rows.
    """
    if has_leading_passthrough:
        return False
    if dtype == torch.float32:
        rows = TCGEN05_TWO_CTA_BLOCK_M
    elif dtype in (torch.bfloat16, torch.float16) and any(
        row is not None and row % 128 for row in row_bytes
    ):
        rows = TCGEN05_ONE_CTA_MAX_BLOCK_M
    else:
        return False
    return _clipped_pairs_fill(static_m, static_n, rows=rows, num_sms=num_sms)


def _clipped_pairs_fill(
    static_m: int, static_n: int, *, rows: int, num_sms: int, matrices: int = 1
) -> bool:
    """Whether a quarter of the SMs get a pair of CTAs for a tile of ``rows`` x 64 of one
    of the ``matrices``, the last ones cut at M and N, and both CTAs have rows of it."""
    return (
        num_sms > 0
        and static_m > rows // 2
        and matrices * -(-static_m // rows) * -(-static_n // 64) >= num_sms // 4
    )


@dataclasses.dataclass(frozen=True)
class CuteTcgen05SearchPlan:
    """Immutable tcgen05 search limits for one MMA candidate.

    Planning does not mutate shared compile state. ``static_*`` are proven
    compile-time extents; dynamic cache requirements live in the surrounding
    planning result so rejected candidates retain them too.
    """

    m: int | torch.SymInt
    n: int | torch.SymInt
    k: int | torch.SymInt
    static_m: int | None
    static_n: int | None
    static_k: int | None
    leading_work_multiplier: int
    # Whether that multiplier is the leading (batch) extents' product: False
    # for a batched GEMM whose leading extent is not static, which counts as
    # one batch.
    leading_extent_static: bool
    is_fp8: bool
    is_small_n: bool
    # Small N is necessarily a partial tcgen05 N tile, so it needs explicit
    # edge-path capabilities. Regular N uses the existing full-tile
    # divisibility and validated edge-family gates instead.
    small_n_supports_role_local_tma: bool
    small_n_requires_role_local_tma: bool
    mma_k: int
    max_tcgen05_m: int
    max_tcgen05_n: int
    max_search_m: int
    max_search_n: int
    max_search_k: int
    min_search_m: int
    min_search_n: int
    # The source layout's floors apply only to defaults and search.
    fragment_tile_min: tuple[int, int] | None = None
    # The register-MMA GEMM family (``cute_matmul_family="warp_mma"``) is
    # searched only on static problems that are latency-bound or have few rows
    # or columns, with the operand layouts its ldmatrix paths move (see
    # ``warp_mma_admission_reason``).
    warp_mma_admitted: bool = False
    # Whether it is admitted in the latency-bound regime its whole-K tiles
    # were measured in (whole 16-row atoms below ``WARP_MMA_MAX_MACS``), not
    # for a short M on a K ring, for few columns or for a partial M tile alone
    # (``warp_mma_admission_reason``'s ``admit_short``, ``whole_m``).
    # helion.inductor's ``tcgen05_transposes_skinny_product`` asks this, and
    # so does the default of a few-row GEMM that a bind-time swap would run
    # transposed (``search_surface.register_search_surface``): admitted
    # beyond this regime it stays plain and takes the swapped tile as its
    # default (``CuteTcgen05Config.swap_ab_default_preferred``).
    warp_mma_latency_bound: bool = False
    # Whether it is admitted to a kernel of whole M tiles alone, too
    # (``warp_mma_admission_reason``'s ``whole_m``).
    warp_mma_admitted_whole_m: bool = False
    simt_gemv_admitted: bool = False
    # False when an operand is a cast the tcgen05 pipeline cannot feed to the
    # tensor core (a bare ``load.to(bf16)`` of an int16 tile): only the
    # register-MMA family runs the kernel and the search offers that family
    # alone.
    tcgen05_family_admitted: bool = True
    # True for a GEMM of one static row (a vector times a matrix) on which
    # the register-MMA family is offered beside the tcgen05 family's
    # zero-filled tile (``tcgen05_shape_rejected``): the family runs the row
    # as one partial 16-row tile, where it admits the shape and is sure of a
    # config that runs the kernel
    # (``_plan_cute_tcgen05_search_candidate``'s ``single_row_family``).
    single_row: bool = False
    # True when the kernel's host code is proven to change no tensor in
    # place (``promote_output_axis.host_changes_no_tensor_in_place``), so
    # the layouts the operands were bound with are the ones the kernel
    # launches on. The register-MMA family, which addresses its operands by
    # the bound strides, runs whole M tiles alone where that is not proven
    # (``warp_mma_admission_reason``'s ``whole_m``). False as well in a
    # binding made for an unversioned AOT bundle, whose export does not
    # take the family's code (``search_surface.register_search_surface``).
    host_layouts_bound: bool = False
    # The bytes from one row of A, and of B, to the next in the direction in which its
    # elements are contiguous (``None`` where the strides are not known).
    operand_row_bytes: tuple[int | None, int | None] = (None, None)
    # The widest step of a K loop over the elements of one head, where a search has wider
    # ones than the default (``cute_mma.hier_k_steps``).
    widest_step: int = 0
    # ``_pairs_clip``, and the most rows of a tile where the kernel's pairs do not.
    pairs_clip: bool = False
    unclipped_max_m: int = TCGEN05_TWO_CTA_BLOCK_M
    # True when the search takes a small N's zero-filled tcgen05 tile (of a
    # product that is stored as it is, or by ``tcgen05_small_n_zero_fills``)
    # over ``min_search_n``, the scalar fallback's block, which stays the
    # floor a provided config keeps.
    small_n_zero_fills: bool = False
    # A small matrix (``cute_mma_dag.is_small_matrix``) has the zero-filled tile from the
    # search and the default alone, too, and a provided config keeps its tiles.
    is_small_matrix: bool = False
    # An 8-column tile of a K-major B that TMA loads: its rows need a K tile
    # of ``TCGEN05_SMALL_N_MIN_K_BYTES`` (``enable_cute_tcgen05_search``).
    narrow_k_major_b: bool = False
    # ``batched_pair_matrix``: the search reaches the 256 x 256 pair tile
    # over each ragged matrix of a batch.
    batched_pair_matrix: bool = False
    # ``tcgen05_one_row_tile_batched_narrow_n``: the search tiles N 64 wide,
    # and so does the default.
    one_row_tile_narrow_n: bool = False
    # ``batched_pair128_matrix``: the search reaches the 128-row pairs over
    # each matrix's M edge, N edge or K tail.
    batched_pair128_matrix: bool = False
    # Ragged 16-bit batched GEMM (whole N >= 64, M edge and/or K tail > 64)
    # admitted to the 1-CTA role-local persistent pipeline (bm=128).
    batched_one_cta_ragged_persistent: bool = False
    # ``contraction_under_device_if`` from planning: persistent-only
    # admissions skip kernels whose contraction sits inside a device ``if``
    # (KNOWN_GAPS.md ``cute-persistent-tcgen05-contraction-under-an-if``).
    contraction_under_device_if: bool = False
    # A batched GEMM's N of one runs as one zero-filled
    # ``RAGGED_BATCHED_MIN_BLOCK_N``-column tile (``batched_unit_n``).
    batched_unit_n: bool = False
    # A swapped decode prologue GEMM with 1 <= N < 32 (original 1 <= M < 32)
    # runs as one zero-filled narrow tile (bn in {8, 16, 32}) on 1-CTA.
    swapped_prologue_narrow_n: bool = False
    # Skinny-M (1 <= M < 64) 16-bit or K-major FP8 e4m3 rank-2 dense GEMM over
    # whole 64-wide N and 64-wide (16-bit) / 128-wide (FP8) K tiles: eligible
    # for one-CTA ``tcgen05_swap_ab``.
    dense_swap_ab_eligible: bool = False
    rhs_is_grouped: bool = False


@dataclasses.dataclass(frozen=True)
class _CuteTcgen05SearchPlanningResult:
    """One side-effect-free candidate decision and its cache requirements.

    ``guards_complete`` is false when a dynamic extent cannot be traced back to
    runtime inputs. Such a candidate makes the whole tcgen05 search unsafe to
    cache, even when this particular binding rejects the candidate.
    """

    plan: CuteTcgen05SearchPlan | None
    required_specialized_vars: frozenset[sympy.Symbol]
    guards_complete: bool


def tcgen05_tf32_layout_supported(lhs: str | None, rhs: str | None) -> bool:
    """Whether TMA loads both operands of an fp32 product for the tensor cores, which
    take the rows and the columns of either.  Nothing else loads them as TFloat32: the
    tiles of other operands would hold loops over single elements,

        dot_acc = dot_acc + dot_product_0

    or a split K that needs the TMA pipeline.

    A kernel with a loop that starts behind 0, or with an ``if``, loads no A by columns
    (``CuteTcgen05Config.plain_loops``).  The pipeline would drop the start
    of the loop inside a tile, and has no persistent schedule under the ``if``
    (KNOWN_GAPS.md, cute-tcgen05-gemm-misaddresses-offset-roots and
    cute-persistent-tcgen05-contraction-under-an-if).  The lowering that computed
    these products before TMA loaded their A handles both."""
    return rhs in ("row", "col") and (
        lhs == "row"
        or (
            lhs == "col"
            and CompileEnvironment.current().config_spec.tcgen05.plain_loops
        )
    )


def _plan_cute_tcgen05_search_candidate(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    has_leading_passthrough: bool,
    leading_passthrough_block_ids: tuple[int, ...] = (),
    supports_small_n_role_local_tma: bool = False,
    supports_small_n_scalar_fallback: bool = False,
    allow_dynamic_hints: bool = False,
    lhs_source: torch.Tensor | None = None,
    rhs_source: torch.Tensor | None = None,
    rhs_is_grouped: bool = False,
    operands_permuted: bool = False,
    lhs_permuted: bool = False,
    rhs_permuted: bool = False,
    operand_casts: bool = False,
    batched_ab_tma: bool = False,
    contraction_under_device_if: bool = False,
    dual_b_count: int = 1,
    override_static_n: int | None = None,
    override_static_k: int | None = None,
    prologue_static_k: int | None = None,
    swapped_prologue: bool = False,
    has_prologue: bool = False,
    simt_gemv_b_cast: SimtGemvPrologueBCastFacts | None = None,
    single_row_family: bool = False,
    host_layouts_bound: bool = False,
    alone: bool = True,
    operands_copied: bool = False,
    tma_loads: bool = False,
    stored_as_it_is: bool = False,
    allow_small_m_sibling: bool = False,
) -> _CuteTcgen05SearchPlanningResult:
    """Plan one candidate and retain guards even when the candidate is rejected.

    ``lhs`` / ``rhs`` are the matmul's operand values (the loaded tiles);
    ``lhs_source`` / ``rhs_source`` are the host tensors they were loaded
    from, whose layouts decide the register-MMA family's admission.
    ``operand_casts`` says an operand is an in-register integer cast only
    the register-MMA family lowers: the candidate is rejected unless that
    family is admitted, and the plan withholds the tcgen05 family.
    ``single_row_family`` says the register-MMA family is sure of a config
    that runs the candidate's kernel
    (``cute_warp_mma_gemm.warp_mma_sole_family_reason``): a GEMM of one
    static row, which the tcgen05 family runs as one zero-filled tile, is
    offered that family beside it where it is, and not where it is not.
    ``host_layouts_bound`` says the kernel's host code is proven to change
    no tensor in place (``CuteTcgen05SearchPlan.host_layouts_bound``).
    ``batched_ab_tma`` says the tcgen05 pipeline loads both operands of a
    batched candidate through TMA (``batched_pair_matrix``); without the
    operand analysis (``plan_cute_tcgen05_search``) it is not proved.
    ``contraction_under_device_if`` says the kernel may run the contraction
    under an ``if`` the device decides, which compiles on the flat one-CTA
    tile alone: the tall narrow-N carrier, whose tiles are persistent, stays
    off for it.
    ``alone`` says the kernel has no other product and does not reduce the tile
    (to which the plan adds that a tile has the block sizes of M and N that the
    kernel gives or registers), and ``allow_small_m_sibling`` that all of its
    products are swapped (``tcgen05_shape_rejected``).
    ``operands_copied`` says the launch copies every operand that TMA cannot load
    as it is, ``stored_as_it_is`` that the kernel does no more than compute this one
    product and store it once, each element in a place of its own, and ``tma_loads``
    that TMA is proven to load both operands of such a product or their copies, at
    the addresses of this bind.
    """
    m, n, k = _dot_dimensions(lhs, rhs)
    env = CompileEnvironment.current()

    problem_extents = (
        _problem_extent(env, m),
        _problem_extent(env, n),
        prologue_static_k if prologue_static_k is not None else _problem_extent(env, k),
    )
    static_m, static_n, static_k = (
        None if problem_extent is None else _static_dim_value(env, problem_extent)
        for problem_extent in problem_extents
    )
    if override_static_n is not None:
        static_n = override_static_n
    if override_static_k is not None:
        static_k = override_static_k
    required_specialized_vars: set[sympy.Symbol] = set()
    guards_complete = True
    if allow_dynamic_hints:
        for problem_extent, static_size in zip(
            problem_extents,
            (static_m, static_n, static_k),
            strict=True,
        ):
            if static_size is not None:
                continue
            if not isinstance(problem_extent, torch.SymInt):
                guards_complete = False
                continue
            dynamic_symbols = _symint_free_symbols(problem_extent)
            if not dynamic_symbols:
                guards_complete = False
                continue
            for symbol in dynamic_symbols:
                sources = env.shape_env.var_to_sources.get(symbol)
                # The runtime builds guards from the first source. A traced
                # global (e.g. an AOT module's tile extent) has a source too,
                # but cannot be extracted from the kernel's arguments.
                if sources and (
                    _is_supported_tensor_input_source(sources[0])
                    or (
                        isinstance(sources[0], TensorPropertySource)
                        and _is_supported_tensor_input_source(sources[0].base)
                    )
                ):
                    required_specialized_vars.add(symbol)
                else:
                    guards_complete = False
    frozen_required_specialized_vars = frozenset(required_specialized_vars)

    def reject() -> _CuteTcgen05SearchPlanningResult:
        return _CuteTcgen05SearchPlanningResult(
            plan=None,
            required_specialized_vars=frozen_required_specialized_vars,
            guards_complete=guards_complete,
        )

    if not guards_complete:
        return reject()
    if not allow_dynamic_hints and (
        static_m is None or static_n is None or static_k is None
    ):
        return reject()
    m_hint = static_m if static_m is not None else env.size_hint(m)
    n_hint = static_n if static_n is not None else env.size_hint(n)
    k_hint = static_k if static_k is not None else env.size_hint(k)
    from ..mma_support import cute_fp32_dot_uses_tf32

    is_fp8 = lhs.dtype == torch.float8_e4m3fn
    is_tf32 = lhs.dtype == torch.float32 and cute_fp32_dot_uses_tf32()
    mma_k = tcgen05_mma_k(lhs.dtype, tf32=is_tf32)
    min_tcgen05_n = tcgen05_min_n(lhs.dtype, tf32=is_tf32)
    # A few rows with a block size, given or registered, that no tile of the tensor cores
    # has (``hl.register_block_size(4, 4)`` for N) keep the lowering that has it.
    if alone and static_m is not None and static_m < 64:
        alone = all(
            any(_n_block_admits(env, extent, size) for size in sizes)
            for extent, sizes in (
                (m, (64, 128, 256)),
                (n, [2**e for e in range(3, 9) if 2**e >= min_tcgen05_n]),
            )
        )
    # A batched GEMM's single column (the transposed product of a decode
    # bmm, out[i].T = b[i].T @ a[i].T over a one-row a[i]) runs as one
    # zero-filled tile of the narrowest N the ragged batched pipeline lowers:
    # its edge TMA fills a.T's rows past the column with zeros and its store
    # skips the output columns past it, as a short M runs one zero-filled
    # 64-row tile.
    is_rank4_nested = (
        has_leading_passthrough and len(leading_passthrough_block_ids) == 2
    )
    batched_unit_n_bn: int | None = None
    if (
        static_n == 1
        and not swapped_prologue
        and has_leading_passthrough
        and (lhs.ndim == 3 or rhs.ndim == 3 or is_rank4_nested)
        and env.settings.cute_flat_edge_tma
        and lhs.dtype in (torch.float16, torch.bfloat16)
        and _single_column_tma_source(rhs_source)
    ):
        for cand_bn in (RAGGED_BATCHED_MIN_BLOCK_N, 16):
            if _n_block_admits(env, n, cand_bn):
                batched_unit_n_bn = cand_bn
                break
    batched_unit_n = batched_unit_n_bn is not None
    swapped_prologue_narrow_n = (
        swapped_prologue
        and static_n is not None
        and 0 < static_n < TCGEN05_PROLOGUE_SWAP_AB_MAX_M
        and lhs.dtype in (torch.float16, torch.bfloat16)
        and _n_block_admits(
            env, n, max(min_tcgen05_n, 1 << (static_n - 1).bit_length())
        )
    )
    is_small_n = (
        static_n is not None
        and static_n < min_tcgen05_n
        and not batched_unit_n
        and not swapped_prologue_narrow_n
    )

    def _static_extent_product(sizes: Sequence[object]) -> int | None:
        extents: list[int] = []
        for size in sizes:
            ext = (
                _static_problem_extent(env, size)
                if isinstance(size, (int, torch.SymInt))
                else None
            )
            if ext is None:
                return None
            extents.append(ext)
        return math.prod(extents) if extents else None

    rank4_batch_extent = (
        _static_extent_product(
            [env.block_sizes[bid].size for bid in leading_passthrough_block_ids]
        )
        if is_rank4_nested
        else None
    )
    shape_batch_extent = (
        rank4_batch_extent
        if is_rank4_nested
        else (
            _static_problem_extent(env, (lhs if lhs.ndim == 3 else rhs).shape[0])
            if has_leading_passthrough and (lhs.ndim == 3 or rhs.ndim == 3)
            else None
        )
    )
    if (
        env.backend_name != "cute"
        or (
            lhs.dtype not in (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
            and not is_tf32
        )
        or rhs.dtype != lhs.dtype
        or tcgen05_shape_rejected(
            m_hint,
            n_hint * dual_b_count,
            k_hint,
            lhs.dtype,
            tf32=is_tf32,
            static_m=static_m is not None,
            static_n=static_n is not None,
            small_n_supported=(
                supports_small_n_role_local_tma
                or supports_small_n_scalar_fallback
                or batched_unit_n
                or swapped_prologue_narrow_n
            ),
            alone=alone,
            allow_small_m_sibling=allow_small_m_sibling,
            # (the leading dimension of a rank-3 operand, or the two axes in front of a
            # rank-4 nested one; a leading passthrough over two rank-2 operands has none)
            batch=shape_batch_extent,
        )
        # (A 16-bit K of 33 to 63 has a tile of 64, which a CTA pair fills with zeros.)
        or (lhs.dtype == torch.float32 and _no_persistent_k_tile(env, k, static_k))
    ):
        return reject()
    small_n_requires_role_local_tma = (
        is_small_n and not supports_small_n_scalar_fallback
    )
    from ..stage_aligned_operands import _bound_base_misaligned
    from ..stage_aligned_operands import _tma_aligned

    if (
        small_n_requires_role_local_tma
        and not operands_copied
        and any(
            source is not None and _bound_base_misaligned(env, source)
            for source in (lhs_source, rhs_source)
        )
    ):
        # Nothing but TMA loads the operands of this tile, and it loads whole packets.
        return reject()

    from ..cute_mma_dag import is_small_matrix
    from ..mma_support import get_cute_mma_support

    support = get_cute_mma_support()
    from ..mma_support import tcgen05_supports_input_dtype

    if not tcgen05_supports_input_dtype(support, lhs.dtype):
        return reject()

    def pow2_floor_at_least(value: int, minimum: int) -> int:
        return 1 << (max(minimum, value).bit_length() - 1)

    max_tcgen05_n = (
        256
        if static_n is None
        else min(256, pow2_floor_at_least(static_n, min_tcgen05_n))
    )
    if batched_unit_n:
        assert batched_unit_n_bn is not None
        max_tcgen05_n = batched_unit_n_bn
    elif swapped_prologue_narrow_n:
        assert static_n is not None
        max_tcgen05_n = max(16, 1 << (static_n - 1).bit_length())
    if (
        static_n is not None
        and lhs.dtype in (torch.bfloat16, torch.float16)
        and not has_leading_passthrough
        and 128 < static_n < 256
        and static_n % 16 == 0
    ):
        # A 16-bit N between 128 and 256 is itself an aligned pair width
        # (``dense_aligned_n.ALIGNED_N_CHOICES``), whose public carrier is
        # the 256-wide N tile: bf16 25216x192x768 then runs one 128x192 pair
        # tile per 128 rows (block_sizes [128, 256, 64], tcgen05_tile_n=192)
        # instead of two N tiles of 128 + 64 that read A twice, 10.14 us
        # against 11.31 (GB300, cuBLAS 10.47).
        max_tcgen05_n = 256
    tall_narrow_base = (
        static_n is not None
        and static_m is not None
        and lhs.dtype in (torch.bfloat16, torch.float16)
        and not has_leading_passthrough
        and not contraction_under_device_if
        and -(-static_m // TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK)
        >= _cuda_num_sms_or_zero(lhs.device)
        > 0
    )
    narrow_n = cast("int", static_n) if tall_narrow_base else 0
    narrow_tma_aligned = (
        narrow_n * lhs.dtype.itemsize % TCGEN05_TMA_ROW_ALIGN_BYTES == 0
    )
    # (``facts.narrow_n_pair_gemm``'s N: more than half the pair's tile, with
    # output rows the TMA store can address)
    tall_narrow_tma_rows = (
        tall_narrow_base
        and TCGEN05_TWO_CTA_NARROW_BLOCK_N // 2
        < narrow_n
        < TCGEN05_TWO_CTA_NARROW_BLOCK_N
        and narrow_tma_aligned
    )
    # Rows no TMA store addresses (16-bit inputs with N * 2 % 16 != 0, which
    # also excludes powers of two in (16, 128); the planner cannot see the
    # output dtype, and ``smem.one_cta_odd_row_bulk_shape`` checks output
    # element size) take their ``carrier_n`` (32, 64 or 128) on one CTA: the
    # staged store packs each tile of whole rows into one bulk copy
    # (``store_epilogue``'s ``_staged_store_bulk``), where the pair's edge
    # store writes them through the predicated SIMT store (45.9 us on bf16
    # 51200x85x256's 256x128 pair; persistent 128x128x64 at five AB stages
    # runs 8.19 us vs cuBLAS 37.2; on bf16 44800x36x2304, one 64-wide N tile
    # avoids re-reading A twice and cuts the kernel from 53.8 us to 34.2 us
    # on GB300).
    tall_narrow_odd_rows = (
        tall_narrow_base
        and min(TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS) // 2
        < narrow_n
        < max(TCGEN05_ONE_CTA_ODD_ROW_BULK_BLOCK_NS)
        and not narrow_tma_aligned
    )
    if tall_narrow_odd_rows:
        max_tcgen05_n = carrier_n(narrow_n)
    if tall_narrow_tma_rows:
        # Likewise a tall 16-bit GEMM (a 128-row tile per SM at least) with
        # N between 64 and 128 columns runs one N tile on the 128-wide
        # carrier, on the CTA pairs, whose TMA store clips it at N
        # (``facts.narrow_n_pair_gemm``), where the power-of-two floor (64
        # for 88) reads A once per N tile and keeps the pairs off: bf16
        # 51200x88x256 (a detection head's 80 + 4 + 4 columns) had no seed,
        # and its 256x128 pair at the 96-wide aligned width runs 7.07 us
        # (GB300; cuBLAS 8.04). The M ceiling follows the pair (256, or the
        # 512-row M pair where M allows it, which repair keeps off an N
        # edge), and the M floor rises to 128 rows with it.
        max_tcgen05_n = TCGEN05_TWO_CTA_NARROW_BLOCK_N
    max_tcgen05_m = (
        256
        if (max_tcgen05_n >= 128 or (dual_b_count > 1 and max_tcgen05_n >= 32))
        and (static_m is None or static_m >= 256)
        # (the one-CTA carrier of rows no TMA store addresses, above)
        and not tall_narrow_odd_rows
        else 128
    )
    max_search_m = (
        max_tcgen05_m
        if static_m is None
        else min(max_tcgen05_m, pow2_floor_at_least(static_m, 64))
    )
    # block_m=512 (tcgen05 M-paired tiles): two 256-row CtaGroup.TWO UMMA
    # subtiles share each K stage's B buffer, halving B's SMEM/L2/DRAM
    # traffic (fp16 16384^3: 0.92 -> 1.01 vs cuBLAS). Searchable on the
    # 16-bit plain family over whole 512-row M tiles or M-edge shapes with
    # M > 512, M % 512 > 256, whole 256-wide N and whole 64-deep K; the
    # tcgen05 config projections demote ineligible 512 samples back to 256.
    if (
        max_tcgen05_m == 256
        and not is_fp8
        and not is_tf32
        and static_m is not None
        and static_n is not None
        and (
            static_m % 512 == 0
            or (
                static_m > 512
                and static_m % 512 > 256
                and static_n % 256 == 0
                and static_k is not None
                and static_k % 64 == 0
            )
        )
        and max_tcgen05_n >= 128
    ):
        max_search_m = 512
    max_search_n = max_tcgen05_n
    has_3d_operand = (
        lhs.ndim == 3
        or rhs.ndim == 3
        or is_rank4_nested
        or (
            not rhs_is_grouped
            and (
                (lhs_source is not None and lhs_source.ndim == 3)
                or (rhs_source is not None and rhs_source.ndim == 3)
            )
        )
    )
    leading_operand = (
        lhs
        if lhs.ndim == 3
        else rhs
        if rhs.ndim == 3
        else lhs_source
        if not rhs_is_grouped and lhs_source is not None and lhs_source.ndim == 3
        else rhs_source
        if not rhs_is_grouped and rhs_source is not None and rhs_source.ndim == 3
        else rhs
    )
    pair_matrix = (
        has_leading_passthrough
        and env.settings.cute_flat_edge_tma
        and batched_pair_matrix(
            itemsize=lhs.dtype.itemsize,
            rank3_operand=has_3d_operand,
            static_m=static_m,
            static_n=static_n,
            static_k=static_k,
            ab_tma=batched_ab_tma,
        )
    )
    if pair_matrix:
        # The power-of-two floors (128 for 200) would split a matrix within
        # one pair tile into 2 x 2 tiles; the pair's tile covers it whole (a
        # larger ragged matrix keeps the 256 x 256 ceilings it has).
        max_tcgen05_m = max_search_m = TCGEN05_TWO_CTA_BLOCK_M
        max_tcgen05_n = max_search_n = TCGEN05_TWO_CTA_BLOCK_N
    pair128_matrix = (
        has_leading_passthrough
        and env.settings.cute_flat_edge_tma
        and batched_pair128_matrix(
            itemsize=lhs.dtype.itemsize,
            rank3_operand=has_3d_operand,
            static_m=static_m,
            static_n=static_n,
            static_k=static_k,
            ab_tma=batched_ab_tma,
            batch=(
                rank4_batch_extent
                if is_rank4_nested
                else (
                    _static_problem_extent(env, leading_operand.shape[0])
                    if has_3d_operand
                    else None
                )
            ),
        )
    )
    max_search_k = (
        128 if static_k is None else min(128, pow2_floor_at_least(static_k, mma_k))
    )
    min_search_m = 128 if max_tcgen05_m >= 256 else 64
    if (
        static_n is not None
        and is_small_n
        and supports_small_n_scalar_fallback
        and not is_fp8
    ):
        min_search_n = 1 << (static_n - 1).bit_length()
    elif batched_unit_n:
        assert batched_unit_n_bn is not None
        min_search_n = batched_unit_n_bn
    else:
        min_search_n = min_tcgen05_n
    # A product that is stored as it is takes one zero-filled tile of the narrowest
    # width, 32 columns in FP32 and 8 in 16 bits, for 2 columns or more and any M and K
    # (``passes_the_ends``): each element of the output is one of the product, so that
    # the store can skip what lies past the last row and column.  (One row or one column
    # is a sum over K, which threads can share out.)  TMA has to load both operands, or
    # copies of them, and zeros past their ends: no other producer has such tiles.  The
    # steps along K are those of the search, 32 deep for a weight with its rows along K:
    # a kernel that fixes them, or registers a range for them, keeps its program.
    #
    # Beside other operands a 16-bit N of 1 to 4 columns, whose scalar-fallback block
    # above is narrower than the narrowest tcgen05 N tile (5 to 7 round up to 8
    # columns anyway), runs one zero-filled 8-column tile on the flat
    # pipeline, whose edge TMA fills the B rows past N with zeros and whose
    # store skips the output columns past it, as a short M runs one
    # zero-filled 64-row tile (``tcgen05_shape_rejected``) -- where the GEMM
    # is memory-bound, M and K each at least 128. helion.inductor's
    # transposed GEMV (bf16 4x4096x4096 with a K-major b, out.T = b.T @ a.T,
    # N = 4): the 8-column tile
    #     for tile_y, tile_x in hl.tile([4096, 4]):  # [64, 8, 128]: 64 CTAs
    #         ...
    #             tmp1 = in1[tile_r, tile_x]  # a.T: an 8 x 128 box, rows 4-7 zero
    # runs 8.48 us (GB300, 1.06 of cuBLAS's split-K kernel); the scalar
    # fallback's 4-column block ([64, 4, 16]) runs SIMT, 206 us.
    # The search and the default take that tile (``enable_cute_tcgen05_search``
    # raises the N search floor to it and the K one to
    # ``TCGEN05_SMALL_N_MIN_K_BYTES``) where the kernel's K block reaches
    # that depth (``zero_fills_fit``); one that cannot (``hl.register_block_size(16, 16)``) keeps
    # the scalar fallback's search, its only working tiles. So does a kernel
    # whose N block cannot be 8 wide (``_n_block_admits``): a registered
    # range that leaves 8 out (``hl.register_block_size(4, 4)``, a bound on
    # the search whose value may size the kernel's allocations) or a fixed
    # ``block_size=`` other than 8. The block floor stays the scalar
    # fallback's, so a provided config keeps its tiles: a block_n of 2 or 4
    # runs the SIMT dot it ran before, where raising it to 8 would turn
    # [64, 4, 16] into the 32-byte K-major B stage CuTe refuses.
    # Beside them only a B that TMA loads takes the tile (the TensorMap rule on its
    # static layout, ``stage_aligned_operands._tma_aligned``): an N-major B
    # of 8-byte rows (x @ w, w (K, 4) row-major) would run it on the scalar
    # shared-memory producer, which was not measured, and keeps the scalar
    # fallback. (The fake operands sit at storage offset 0: a base the bound
    # input misaligns is not visible in this rule and runs the tile on that
    # producer.)
    narrow_min_k = TCGEN05_SMALL_N_MIN_K_BYTES // lhs.dtype.itemsize

    def zero_fills_fit() -> bool:
        return (
            env.settings.cute_flat_edge_tma
            and _k_block_reaches(env, k, narrow_min_k)
            and _n_block_admits(env, n, min_tcgen05_n)
        )

    passes_the_ends = (
        stored_as_it_is
        and tma_loads
        # (``facts.one_cta_clips``)
        and not is_fp8
        and 1 not in (static_m, static_n)
        and _search_sizes_the_block(env, k)
        and zero_fills_fit()
    )
    small_n_zero_fills = (
        min_search_n < min_tcgen05_n
        and static_m is not None
        and static_n is not None
        and static_k is not None
        and not has_leading_passthrough
        and (
            passes_the_ends
            or (
                tcgen05_small_n_zero_fills(static_m, static_n, static_k, lhs.dtype)
                and rhs_source is not None
                and _tma_aligned(rhs_source)
                and (static_n != 1 or _single_column_tma_source(rhs_source))
                and zero_fills_fit()
            )
        )
    )
    if static_n == 1 and not (
        small_n_zero_fills or batched_unit_n or swapped_prologue_narrow_n
    ):
        # A single column has a tcgen05 tile only where its block overshoots
        # the extent of one (``BlockSizeSpec.pads_unit_extent``): the
        # zero-filled tile of a 16-bit small N or a batched single column.
        # Any other size-one N block resolves to one column
        # (``LoopSpecBlockSizeSource.from_config``), which carries no MMA
        # tile, and keeps the SIMT lowering.
        return reject()
    if (
        static_m is not None
        and static_m < min_search_m
        and not _n_block_admits(env, m, min_search_m)
    ):
        # Likewise a short M's one zero-filled tile of ``min_search_m`` rows
        # needs an M block that may take it: left to the search, registered
        # over a range holding it, or fixed at it. A block fixed shorter
        # (``hl.tile([m, n], block_size=[1, 64])``) or registered below it
        # keeps the SIMT lowering.
        return reject()
    leading_work_multiplier = 1
    leading_extent_static = True
    if has_leading_passthrough:
        rank4_dual_b_rhs = (
            dual_b_count > 1 and rhs_source is not None and rhs_source.ndim == 4
        )
        lead_tensor = (
            rhs_source if (not has_3d_operand and rank4_dual_b_rhs) else leading_operand
        )
        if rank4_batch_extent is not None:
            leading_work_multiplier = max(rank4_batch_extent, 1)
        elif is_rank4_nested:
            leading_extent_static = False
        else:
            static_leading = (
                _static_problem_extent(env, lead_tensor.shape[0])
                if lead_tensor is not None
                else None
            )
            leading_extent_static = static_leading is not None
            if static_leading is not None:
                leading_work_multiplier = max(static_leading, 1)
        if static_m is not None and static_n is not None and static_k is not None:
            if static_m % min_search_m != 0:
                min_search_m = 64
            if (
                (not has_3d_operand and not rank4_dual_b_rhs)
                or (
                    not batched_unit_n
                    and not swapped_prologue_narrow_n
                    and max_search_n * dual_b_count < RAGGED_BATCHED_MIN_BLOCK_N
                )
                or not env.settings.cute_flat_edge_tma
            ):
                # The passthrough axis is the kernel's, not an operand's (a
                # grouped GEMM whose group tile selects rows through offsets;
                # its families register whole native tiles), or N admits no
                # tile the ragged batched pipeline lowers: the search keeps
                # the power-of-two divisors of the extents. For device-offset
                # grouped worklists (``allow_dynamic_hints``), ``static_m`` is
                # the total packed rows across all groups rather than a single
                # group's row count, so ragged totals divisible by 32 (e.g.
                # 4000 or 32) still admit a carrier tile.
                m_div = static_m & -static_m
                if (
                    allow_dynamic_hints
                    and lhs.ndim < 3
                    and rhs.ndim < 3
                    and static_m >= 32
                    and 32 <= m_div < min_search_m
                    and _m_has_narrow_registered_bounds(env, m)
                ):
                    if static_m >= 128:
                        max_search_m = min(max_search_m, 128)
                    else:
                        min_search_m = min(min_search_m, m_div)
                        max_search_m = min(max_search_m, m_div)
                else:
                    max_search_m = min(max_search_m, m_div)
                max_search_n = min(max_search_n, static_n & -static_n)
                max_search_k = min(max_search_k, static_k & -static_k)
                if (
                    max_search_m < min_search_m
                    or max_search_n < min_search_n
                    or max_search_k < mma_k
                ):
                    return reject()
            # Ragged batched extents keep the plain GEMM's search ceilings:
            # the flat one-CTA pipeline loads partial tiles and the K tail
            # through TMA and stores them with predicated SIMT copies, as it
            # does for a rank-2 GEMM (bf16 16x1000^3 ran the SIMT fallback at
            # 182 us against cuBLAS's 37 us when the tiles had to divide the
            # extents).

    def static_strides(tensor: torch.Tensor | None) -> tuple[int, ...] | None:
        if tensor is None:
            return None
        strides = [_static_dim_value(env, stride) for stride in tensor.stride()]
        if any(stride is None for stride in strides):
            return None
        return tuple(cast("list[int]", strides))

    def row_bytes(tensor: torch.Tensor | None) -> int | None:
        strides = static_strides(tensor)
        if tensor is None or strides is None or 1 not in strides[-2:]:
            return None
        return max(strides[-2:]) * tensor.element_size()

    if (
        is_tf32
        and not has_prologue
        and not operands_copied
        and any(
            (strides := static_strides(source)) is not None
            and not strides_fit_tensor_map(strides, lhs.element_size())
            for source in (lhs_source, rhs_source)
        )
    ):
        # Nothing else loads the operands of a TF32 program.  (A plain sum over K gets no
        # copy where threads take less time, ``plain_products``.)
        return reject()
    operand_row_bytes = (row_bytes(lhs_source), row_bytes(rhs_source))
    pairs_clip = (
        static_m is not None
        and static_n is not None
        and _pairs_clip(
            lhs.dtype,
            operand_row_bytes,
            has_leading_passthrough=has_leading_passthrough,
            static_m=static_m,
            static_n=static_n,
            num_sms=_cuda_num_sms_or_zero(lhs.device),
        )
    )
    unclipped_max_m = max_search_m
    if (
        static_m is not None
        and static_n is not None
        and static_m % max_search_m != 0
        and static_n % max_search_n != 0
        # the 256-row pairs' double edges keep the pair tile
        and not (
            static_k is not None
            and _double_edge_pair_shape(
                itemsize=lhs.dtype.itemsize,
                has_leading_passthrough=has_leading_passthrough,
                static_m=static_m,
                static_n=static_n,
                static_k=static_k,
                max_search_k=max_search_k,
            )
        )
        and not pair_matrix
    ):
        unclipped_max_m = min(max_search_m, 128)
        if not pairs_clip:
            max_search_m = unclipped_max_m
    # A GEMM with fewer 128x128 output tiles than SMs is bound by per-CTA
    # fixed latency, not MMA throughput: more, narrower CTAs spread the work
    # (cuBLAS runs 256^3 as 128 CTAs of 64x8 tiles).  Operands that admit
    # 256-row tiles keep 128 rows as the search floor only when the grid can
    # fill the machine; below that the 64-row one-CTA tile is searchable.
    if (
        min_search_m > 64
        and static_m is not None
        and static_n is not None
        and static_m % 64 == 0
    ):
        num_sms = _cuda_num_sms_or_zero(lhs.device)
        if (
            num_sms > 0
            and leading_work_multiplier * -(-static_m // 128) * -(-static_n // 128)
            < num_sms
        ):
            min_search_m = 64
    from ..cute_mma import _tcgen05_tma_matrix_major

    one_row_tile_narrow_n = tcgen05_one_row_tile_batched_narrow_n(
        batched_operand=has_leading_passthrough and has_3d_operand,
        a_m_major=_tcgen05_tma_matrix_major(lhs if lhs_source is None else lhs_source)
        == "col",
        itemsize=lhs.dtype.itemsize,
        static_m=static_m,
        static_n=static_n,
        static_k=static_k,
        batch=leading_work_multiplier,
        num_sms=_cuda_num_sms_or_zero(lhs.device),
    )
    if one_row_tile_narrow_n:
        max_search_n = min(max_search_n, TCGEN05_ONE_ROW_TILE_BATCHED_BLOCK_N)
    if small_n_requires_role_local_tma and (
        static_m is None
        or static_k is None
        or (
            (static_m % max_search_m != 0 or static_k % max_search_k != 0)
            # (The persistent pipeline of this tile issues no load for a K shorter than
            # its step.)
            and not (passes_the_ends and static_k >= narrow_min_k)
        )
    ):
        return reject()

    lhs_source_major = _tcgen05_tma_matrix_major(
        lhs if lhs_source is None else lhs_source
    )
    rhs_source_major = _tcgen05_tma_matrix_major(
        rhs if rhs_source is None else rhs_source
    )

    def warp_mma_reason(*, admit_short: bool, whole_m: bool) -> str | None:
        return warp_mma_admission_reason(
            static_m=static_m,
            static_n=static_n,
            static_k=static_k,
            leading=leading_work_multiplier,
            dtype=lhs.dtype,
            lhs_major=lhs_source_major,
            rhs_major=rhs_source_major,
            num_sms=_cuda_num_sms_or_zero(lhs.device),
            lhs_strides=static_strides(lhs_source),
            rhs_strides=static_strides(rhs_source),
            operands_permuted=operands_permuted,
            admit_short=admit_short,
            # (a cast operand is staged over the whole K: no ring, so no
            # short-M admission past what the whole K holds)
            whole_k=operand_casts,
            whole_m=whole_m,
        )

    warp_mma_admitted = (
        # (A batch whose extent is not static has no register-MMA lowering,
        # ``detect_warp_mma_gemm``; ``leading_work_multiplier`` is 1 there.)
        leading_extent_static
        and warp_mma_reason(admit_short=True, whole_m=not host_layouts_bound) is None
    )
    # (``CuteTcgen05SearchPlan.warp_mma_latency_bound``)
    warp_mma_latency_bound = (
        warp_mma_admitted and warp_mma_reason(admit_short=False, whole_m=True) is None
    )
    warp_mma_admitted_whole_m = warp_mma_reason(admit_short=True, whole_m=True) is None
    # One static row (a vector times a matrix) runs the tcgen05 family's
    # zero-filled tile (``tcgen05_shape_rejected``; bf16 1x4096x4096 on GB300
    # ran 15.0 us on the SIMT lowering it had before that tile, against 9.5
    # for the Triton backend's mma.sync kernel and 8.8 for the register-MMA
    # family on 8 and on 16 rows of the same B). The register-MMA family
    # runs the row as one partial 16-row tile (``warp_mma_tile_reason``) and
    # is offered beside the tcgen05 family where it admits the shape and is
    # sure of a config that runs the kernel (``single_row_family``); any
    # other one-row GEMM (a batch of rows among them) keeps its plan without
    # this family. So does a row whose columns fill the machine: the family's
    # tile would be its default as well, and 24 such products ran between 0.47x
    # and 15x as fast on it (GB300, 20000 to 212000 columns).
    single_row = (
        single_row_family
        and static_m == 1
        and not has_leading_passthrough
        and warp_mma_admitted
        and static_n is not None
        and not tiling_fills_machine(
            static_m, static_n, num_sms=_cuda_num_sms_or_zero(lhs.device)
        )
    )
    if static_m == 1 and not single_row:
        warp_mma_admitted = False
    if has_prologue and simt_gemv_b_cast is None:
        simt_gemv_admitted = False
    else:
        if simt_gemv_b_cast is not None:
            sg_m, sg_n, sg_k = (
                simt_gemv_b_cast.orig_m,
                simt_gemv_b_cast.orig_n,
                simt_gemv_b_cast.orig_k,
            )
            sg_lhs_dt, sg_rhs_dt = (
                simt_gemv_b_cast.lhs_dtype,
                simt_gemv_b_cast.rhs_dtype,
            )
            sg_lhs_maj = _tcgen05_tma_matrix_major(simt_gemv_b_cast.lhs_fake)
            sg_rhs_maj = _tcgen05_tma_matrix_major(simt_gemv_b_cast.rhs_fake)
            sg_lhs_st = static_strides(simt_gemv_b_cast.lhs_fake)
            sg_rhs_st = static_strides(simt_gemv_b_cast.rhs_fake)
            sg_permuted, sg_casts = False, False
            sg_rhs_raw_dt = simt_gemv_b_cast.rhs_raw_dtype
            sg_rhs_n_dim = simt_gemv_b_cast.rhs_n_stride_dim
        else:
            sg_m, sg_n, sg_k = static_m, static_n, static_k
            sg_lhs_dt, sg_rhs_dt = lhs.dtype, rhs.dtype
            sg_lhs_maj, sg_rhs_maj = lhs_source_major, rhs_source_major
            sg_lhs_st = static_strides(lhs_source)
            sg_rhs_st = static_strides(rhs_source)
            sg_permuted, sg_casts = operands_permuted, operand_casts
            sg_rhs_raw_dt, sg_rhs_n_dim = None, 1
        simt_gemv_admitted = (
            not contraction_under_device_if
            and not rhs_is_grouped
            and not is_tf32
            and simt_gemv_admission_reason(
                static_m=sg_m,
                static_n=sg_n,
                static_k=sg_k,
                leading=leading_work_multiplier,
                lhs_dtype=sg_lhs_dt,
                rhs_dtype=sg_rhs_dt,
                lhs_major=sg_lhs_maj,
                rhs_major=sg_rhs_maj,
                lhs_strides=sg_lhs_st,
                rhs_strides=sg_rhs_st,
                operands_permuted=sg_permuted,
                operand_casts=sg_casts,
                rhs_raw_dtype=sg_rhs_raw_dt,
                rhs_n_stride_dim=sg_rhs_n_dim,
            )
            is None
        )
    if operand_casts and not warp_mma_admitted:
        return reject()

    def _logical_major(source_major: str | None, permuted: bool) -> str | None:
        if not permuted:
            return source_major
        if source_major == "row":
            return "col"
        if source_major == "col":
            return "row"
        return None

    lhs_logical_major = _logical_major(lhs_source_major, lhs_permuted)
    rhs_logical_major = _logical_major(rhs_source_major, rhs_permuted)
    if is_tf32 and not tcgen05_tf32_layout_supported(
        lhs_logical_major, rhs_logical_major
    ):
        return reject()
    swap_n_granularity = min(TCGEN05_SWAP_AB_BLOCK_NKS)
    swap_k_granularity = min(tcgen05_swap_ab_block_ks(is_fp8))
    dense_swap_ab_eligible = (
        not has_leading_passthrough
        and not contraction_under_device_if
        and not rhs_is_grouped
        and not operand_casts
        and not is_tf32
        and lhs.dtype in (torch.float16, torch.bfloat16, torch.float8_e4m3fn)
        and rhs.dtype == lhs.dtype
        and lhs_logical_major == "row"
        and (not is_fp8 or rhs_logical_major == "col")
        and static_m is not None
        and (
            1 <= static_m < TCGEN05_ONE_CTA_MIN_BLOCK_M
            or (
                static_m == TCGEN05_ONE_CTA_MIN_BLOCK_M
                and not is_fp8
                and static_n is not None
                and static_n >= TCGEN05_SWAP_AB_M64_MIN_N
            )
        )
        and static_n is not None
        and static_n >= swap_n_granularity
        and static_n % swap_n_granularity == 0
        and static_k is not None
        and static_k >= swap_k_granularity
        and static_k % swap_k_granularity == 0
    )
    batched_one_cta_ragged_persistent = (
        has_leading_passthrough
        and not rhs_is_grouped
        and override_static_k is None
        and env.settings.cute_flat_edge_tma
        and batched_ab_tma
        and lhs.dtype in (torch.float16, torch.bfloat16)
        and not pair_matrix
        and not pair128_matrix
        and static_m is not None
        and static_n is not None
        and static_k is not None
        and static_m >= TCGEN05_ONE_CTA_MAX_BLOCK_M
        and static_n >= 64
        and static_n % max_search_n == 0
        and (
            static_m % TCGEN05_ONE_CTA_MAX_BLOCK_M != 0 or static_k % max_search_k != 0
        )
        and (static_k % 64 == 0 or static_k > 64)
        and max_search_m >= TCGEN05_ONE_CTA_MAX_BLOCK_M
        and max_search_k >= 64
    )
    return _CuteTcgen05SearchPlanningResult(
        plan=CuteTcgen05SearchPlan(
            m=m,
            n=n,
            k=k,
            static_m=static_m,
            static_n=static_n,
            static_k=static_k,
            leading_work_multiplier=leading_work_multiplier,
            leading_extent_static=leading_extent_static,
            is_fp8=is_fp8,
            is_small_n=is_small_n,
            small_n_supports_role_local_tma=supports_small_n_role_local_tma,
            small_n_requires_role_local_tma=small_n_requires_role_local_tma,
            mma_k=mma_k,
            max_tcgen05_m=max_tcgen05_m,
            max_tcgen05_n=max_tcgen05_n,
            max_search_m=max_search_m,
            max_search_n=max_search_n,
            max_search_k=max_search_k,
            min_search_m=min_search_m,
            min_search_n=min_search_n,
            warp_mma_admitted=warp_mma_admitted,
            warp_mma_latency_bound=warp_mma_latency_bound,
            warp_mma_admitted_whole_m=warp_mma_admitted_whole_m,
            simt_gemv_admitted=simt_gemv_admitted,
            tcgen05_family_admitted=not operand_casts,
            single_row=single_row,
            host_layouts_bound=host_layouts_bound,
            operand_row_bytes=operand_row_bytes,
            pairs_clip=pairs_clip,
            unclipped_max_m=unclipped_max_m,
            small_n_zero_fills=small_n_zero_fills,
            is_small_matrix=(
                static_m is not None
                and is_small_matrix(static_m, n_hint * dual_b_count, k_hint)
                and (shape_batch_extent or 0) < TCGEN05_MANY_SMALL_BATCHES
            ),
            narrow_k_major_b=(
                max_search_n == 8
                and (min_search_n == 8 or small_n_zero_fills)
                and static_k is not None
                and rhs_source is not None
                and _tma_aligned(rhs_source)
                and rhs_logical_major == "col"
                and lhs.dtype in (torch.float16, torch.bfloat16)
            ),
            batched_pair_matrix=pair_matrix,
            one_row_tile_narrow_n=one_row_tile_narrow_n,
            batched_pair128_matrix=pair128_matrix,
            batched_one_cta_ragged_persistent=batched_one_cta_ragged_persistent,
            contraction_under_device_if=contraction_under_device_if,
            batched_unit_n=batched_unit_n,
            swapped_prologue_narrow_n=swapped_prologue_narrow_n,
            dense_swap_ab_eligible=dense_swap_ab_eligible,
            rhs_is_grouped=rhs_is_grouped,
        ),
        required_specialized_vars=frozen_required_specialized_vars,
        guards_complete=True,
    )


def plan_cute_tcgen05_search(
    lhs: torch.Tensor,
    rhs: torch.Tensor,
    *,
    has_leading_passthrough: bool,
    supports_small_n_role_local_tma: bool = False,
    supports_small_n_scalar_fallback: bool = False,
    allow_dynamic_hints: bool = False,
) -> CuteTcgen05SearchPlan | None:
    """Return search limits without mutating shared compilation state."""
    return _plan_cute_tcgen05_search_candidate(
        lhs,
        rhs,
        has_leading_passthrough=has_leading_passthrough,
        supports_small_n_role_local_tma=supports_small_n_role_local_tma,
        supports_small_n_scalar_fallback=supports_small_n_scalar_fallback,
        allow_dynamic_hints=allow_dynamic_hints,
    ).plan


def enable_cute_tcgen05_search(
    lhs: torch.Tensor,
    *,
    plan: CuteTcgen05SearchPlan,
    m_block_id: int,
    n_block_id: int,
    k_block_id: int,
    input_dtype: torch.dtype,
    has_leading_passthrough: bool,
    explicit_epi_tile_compatible: bool,
    leading_block_id: int | None = None,
    warp_mma_plain_kernel: bool = True,
    dense_swap_ab_plain_kernel: bool = False,
    simt_gemv_plain_kernel: bool = False,
    flat_only: bool = False,
    output_dtype_bytes: int | None = None,
    output_stores: int = 1,
    epilogue_operands: Literal["none", "vectors", "other"] = "other",
    radix_store: tuple[RadixStoreLayout, int] | None = None,
    operands_tma_aligned: bool = True,
    inputs_tma_aligned: bool = True,
    member_count: int = 1,
    member_b_k_major: bool = True,
    member_major: bool = False,
    member_major_offered: bool = False,
    dual_b_count: int = 1,
    dual_b_shared_rhs: bool = False,
    dual_b_has_preact: bool = False,
    dual_b_preact_dtype_bytes: int = 0,
    dual_b_interleaved_only: bool = False,
    has_col_reduction_sink: bool = False,
    fixed_n_width: int | None = None,
    prologue_side: str | None = None,
    prologue_fixed_k: bool = False,
    prologue_fixed_bk: int = 64,
    prologue_paired_k: bool = False,
    prologue_paired_half_k: int = 0,
    prologue_raw_mode: str = "inplace",
    prologue_raw_itemsize: int = 2,
    prologue_is_packed_int4: bool = False,
    prologue_is_mn_major: bool = False,
    prologue_is_batched: bool = False,
    prologue_can_coop_n2: bool = False,
    prologue_min_bn: int = 8,
    prologue_side_2d_modes: tuple[str, ...] = (),
    prologue_side_2d_itemsizes: tuple[int, ...] = (),
    prologue_side_2d_sides: tuple[str, ...] = (),
    prologue_has_group_vecs: bool = False,
    prologue_has_side_store: bool = False,
    prologue_primary_tma_aligned: bool = True,
    prologue_tma_store_available: bool = True,
    prologue_has_k_vecs: bool = False,
    a_prologue_k_vec_count: int = 0,
    a_side_k_reduction: bool = False,
    a_side_k_reduction_with_prologue: bool = False,
    a_side_k_reduction_term_count: int = 0,
    a_side_k_reduction_post_count: int = 0,
) -> None:
    """Apply one preflighted tcgen05 search plan to the shared config.

    ``flat_only``: a store beside the pipeline keeps the persistent pid types,
    and with them the CTA pairs, out of the search
    (``search_surface._stores_beside_the_epilogue``);
    ``output_dtype_bytes`` / ``output_stores`` size the TMA-store rings the
    AB-stage fit estimate charges (``None``: AB-only estimate);
    ``epilogue_operands``: what an epilogue that stores the tile once reads
    beside it (``search_surface._cute_tcgen05_epilogue_operands``; ``"none"``
    for the 128-row pairs' plain GEMMs); ``radix_store``: the
    hierarchical (view/permute) destination layout that it stores through
    and the element size (``radix_store``), which the 128-row pairs do not
    render;
    ``member_count``: a members loop stacking that many B tiles into one MMA
    (``CuteTcgen05Config.member_count``); ``member_major``: on member-major
    tiles instead, ``member_major_offered``: either, by the
    ``tcgen05_member_major`` knob.
    """
    env = CompileEnvironment.current()
    spec = env.config_spec
    if flat_only:
        # These admit families of persistent tiles.
        epilogue_operands = "other"
        dense_swap_ab_plain_kernel = False
    plain_epilogue = epilogue_operands == "none"
    if radix_store is not None:
        # Sequences of 64 tokens are runs of 64 rows, which the 128-row
        # floor of a tall search would cross.
        layout, element_bytes = radix_store
        tallest, _ = layout.one_cta_tiles(element_bytes)[0]
        plan = dataclasses.replace(plan, min_search_m=min(plan.min_search_m, tallest))
    plain_products = (
        plain_epilogue
        and radix_store is None
        and member_count == 1
        and dual_b_count == 1
        and prologue_side is None
        and not a_side_k_reduction
        and not spec.tcgen05.has_reduction_sink
        and not plan.contraction_under_device_if
    )
    plain_product = plain_products and not has_leading_passthrough
    pairs_clip = (
        plan.pairs_clip
        and plain_product
        and (
            inputs_tma_aligned
            or (input_dtype is torch.float32 and bool(spec.tcgen05.precopies))
        )
    )
    # The pairs of a batch take any K that is longer than a tile, as those above (us on
    # GB300, against tiles that are launched one by one, for 32 matrices of M x N x K =
    # 1000 x 1024 x 96: 13.8 and 26.8 in bf16, 25.7 and 55.3 in fp32).
    batch_pairs_clip = (
        plan.batched_pair_matrix
        and plain_products
        and plan.static_m is not None
        and plan.static_n is not None
        and _clipped_pairs_fill(
            plan.static_m,
            plan.static_n,
            rows=TCGEN05_TWO_CTA_BLOCK_M,
            num_sms=_cuda_num_sms_or_zero(lhs.device),
            matrices=plan.leading_work_multiplier,
        )
    )
    pairs_clip |= batch_pairs_clip
    if plan.pairs_clip and not pairs_clip:
        # (the planner kept 256 rows for them where neither M nor N is whole)
        plan = dataclasses.replace(
            plan, max_search_m=min(plan.max_search_m, plan.unclipped_max_m)
        )
    spec.tcgen05.member_count = member_count
    spec.tcgen05.member_b_k_major = member_b_k_major
    spec.tcgen05.member_major = member_major
    spec.tcgen05.member_major_offered = member_major_offered

    def _fixed_matmul_block_size(block_id: int) -> int | None:
        src = env.block_sizes[block_id].block_size_source
        if isinstance(src, FixedBlockSizeSource) and not src.varies_with_config:
            val = _static_problem_extent(env, src.value)
            if val is not None and val > 0:
                return val
        return None

    facts.register_mma_analysis(
        spec.tcgen05,
        m_block_id=m_block_id,
        n_block_id=n_block_id,
        k_block_id=k_block_id,
        compile_time_static_extents=(plan.static_m, plan.static_n, plan.static_k),
        input_dtype=input_dtype,
        has_leading_passthrough=has_leading_passthrough,
        explicit_epi_tile_compatible=explicit_epi_tile_compatible,
        leading_work_multiplier=plan.leading_work_multiplier,
        leading_extent_static=plan.leading_extent_static,
        fixed_block_sizes=(
            (
                _fixed_matmul_block_size(m_block_id),
                _fixed_matmul_block_size(n_block_id),
                prologue_fixed_bk
                if prologue_fixed_k
                else _fixed_matmul_block_size(k_block_id),
            )
            if (
                has_leading_passthrough
                or has_col_reduction_sink
                or spec.tcgen05.staged_epilogue
                or spec.tcgen05.tile_factor is not None
                or prologue_fixed_k
            )
            else (None, None, None)
        ),
        fixed_n_width=fixed_n_width,
    )
    static_m = plan.static_m
    static_n = plan.static_n
    static_k = plan.static_k
    max_search_m = plan.max_search_m
    max_search_n = plan.max_search_n
    max_search_k = plan.max_search_k
    # The batched 128-row pairs (``batched_pair128_matrix``) run plain
    # epilogues: an auxiliary epilogue below one full N tile keeps the SIMT
    # edge store (``cute_mma``'s ``tcgen05_use_output_edge_tma_store_for_full_tiles``),
    # and a head merge's hierarchical store renders from one-CTA tiles only.
    batched_pair128 = (
        plan.batched_pair128_matrix and plain_epilogue and radix_store is None
    )
    batched_one_cta_ragged = (
        plan.batched_one_cta_ragged_persistent
        and plain_epilogue
        and radix_store is None
        and not plan.contraction_under_device_if
        and not batched_pair128
        and not plan.batched_pair_matrix
        and _n_block_admits(env, plan.m, TCGEN05_ONE_CTA_MAX_BLOCK_M)
        and _n_block_admits(env, plan.k, 64)
    )
    pair128_widths = TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS
    if batched_pair128 and static_n is not None and static_n < max(pair128_widths):
        # The power-of-two floor of a ragged N under 128 columns (64 for 80)
        # would split each matrix into a whole and a 16-column tile, the
        # second reading the matrix's A again; the 128-wide pair tile covers
        # it whole, its MMA columns past N computing zeros (B's TMA box
        # zero-fills those rows) that the 3-D TMA store clips. bf16 512 x
        # [128, 128] @ [128, 80] (GB300, CUDA graphs over cold inputs, of
        # cuBLAS): block_sizes [1, 128, 128, 128] 1.037, [1, 128, 64, 128]
        # (64 + 16 columns) 1.015. A wider N keeps its power-of-two floor
        # (128 for 200): a 256-wide pair over it is unmeasured, and past six
        # AB stages beside four C stages its edge store no longer fits SMEM
        # and falls back to the SIMT store
        # (``cute_mma``'s ``tcgen05_output_edge_tma_store_fits_smem``).
        max_search_n = carrier_n(static_n)
    if (
        batched_pair128
        and static_m is not None
        and tcgen05_batched_pair128_m_edge(static_m)
    ):
        # Likewise the power-of-two floor of an M under 128 rows (64 for 80)
        # would split each matrix into a whole and a partial 64-row one-CTA
        # tile, the second reading its B again; the 128-row pair tile covers
        # it whole, its second CTA's A box zero-filled past M and the 3-D TMA
        # store clipped there (``tcgen05_batched_pair128_m_edge``).
        max_search_m = TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
    spec.tcgen05.search_enabled = True
    spec.tcgen05.epilogue_operands = "other" if radix_store else epilogue_operands
    spec.tcgen05.operand_row_bytes = plan.operand_row_bytes
    spec.tcgen05.widest_step = plan.widest_step
    spec.tcgen05.dual_b_count = dual_b_count
    spec.tcgen05.dual_b_shared_rhs = dual_b_shared_rhs
    spec.tcgen05.dual_b_has_preact = dual_b_has_preact
    spec.tcgen05.dual_b_preact_dtype_bytes = dual_b_preact_dtype_bytes
    spec.tcgen05.dual_b_interleaved_only = dual_b_interleaved_only
    if prologue_side is not None:
        spec.tcgen05.prologue_active = True
        spec.tcgen05.prologue_side = prologue_side
        spec.tcgen05.prologue_raw_mode = prologue_raw_mode
        spec.tcgen05.prologue_raw_itemsize = prologue_raw_itemsize
        spec.tcgen05.prologue_is_packed_int4 = prologue_is_packed_int4
        spec.tcgen05.prologue_is_mn_major = prologue_is_mn_major
        spec.tcgen05.prologue_is_batched = prologue_is_batched
        spec.tcgen05.prologue_can_coop_n2 = prologue_can_coop_n2
        spec.tcgen05.prologue_fixed_k = prologue_fixed_k
        spec.tcgen05.prologue_paired_k = prologue_paired_k
        spec.tcgen05.prologue_paired_half_k = prologue_paired_half_k
        spec.tcgen05.prologue_min_bn = prologue_min_bn
        spec.tcgen05.prologue_side_2d_modes = prologue_side_2d_modes
        spec.tcgen05.prologue_side_2d_itemsizes = prologue_side_2d_itemsizes
        spec.tcgen05.prologue_side_2d_sides = prologue_side_2d_sides
        spec.tcgen05.prologue_has_group_vecs = prologue_has_group_vecs
        spec.tcgen05.prologue_has_side_store = prologue_has_side_store
        spec.tcgen05.prologue_primary_tma_aligned = prologue_primary_tma_aligned
        spec.tcgen05.prologue_tma_store_available = prologue_tma_store_available
        spec.tcgen05.prologue_has_k_vecs = prologue_has_k_vecs
        spec.tcgen05.a_prologue_k_vec_count = a_prologue_k_vec_count
    if a_side_k_reduction:
        spec.tcgen05.prologue_active = True
        spec.tcgen05.prologue_side = "A"
        spec.tcgen05.prologue_can_coop_n2 = False
        spec.tcgen05.a_side_k_reduction = True
        spec.tcgen05.a_side_k_reduction_with_prologue = a_side_k_reduction_with_prologue
        spec.tcgen05.a_side_k_reduction_term_count = a_side_k_reduction_term_count
        spec.tcgen05.a_side_k_reduction_post_count = a_side_k_reduction_post_count
        if static_m is not None and static_m < 256 and static_m != 128:
            max_search_m = max(max_search_m, 256)
            with contextlib.suppress(KeyError):
                m_block_spec = spec.block_sizes.block_id_lookup(m_block_id)
                m_block_spec.allow_overshoot(256)
                m_block_spec.pads_unit_extent = True
    if prologue_side is not None or a_side_k_reduction:
        # Unified operand prologues lower at bm in (64, 128, 256) and
        # effective bk in (64, 128); M-paired bm=512 and bk=256 tiles are
        # plain-GEMM only and otherwise fall back to slow scalar SIMT loops
        # during autotune search.
        max_search_m = min(max_search_m, TCGEN05_TWO_CTA_BLOCK_M)
        if not prologue_fixed_k and not prologue_paired_k:
            max_search_k = min(max_search_k, 128)
    if dual_b_count > 1:
        max_search_n = min(max_search_n, TCGEN05_TWO_CTA_BLOCK_N // dual_b_count)
    if (
        static_m is not None
        and static_m < TCGEN05_ONE_CTA_MAX_BLOCK_M
        and (
            spec.tcgen05.staged_epilogue
            or (dual_b_count > 1 and static_k is not None and static_k >= 128)
        )
        and _n_block_admits(env, lhs.shape[-2], TCGEN05_ONE_CTA_MAX_BLOCK_M)
    ):
        # Dual-B decode uses 128 rows across a CTA pair. A staged epilogue
        # on one CTA also needs 128 rows: the 64-row default assigns two
        # lanes per row and fails the staged epilogue ownership check, or
        # leaves the products of sums[i] = a.sum(1) to the threads.
        max_search_m = max(max_search_m, TCGEN05_ONE_CTA_MAX_BLOCK_M)
        with contextlib.suppress(KeyError):
            m_block_spec = spec.block_sizes.block_id_lookup(m_block_id)
            m_block_spec.allow_overshoot(TCGEN05_ONE_CTA_MAX_BLOCK_M)
            m_block_spec.pads_unit_extent = True
    if static_m is not None and static_m < plan.min_search_m:
        # The frontend left the M search ceiling at the extent; the tcgen05
        # tile needs ``min_search_m`` rows (TMA zero-fills the rows past M
        # and the SIMT epilogue masks their stores). bf16 16x14336x4096 ran
        # the SIMT fallback at 358 us against cuBLAS's 25 us without it.
        # (a block fixed by ``block_size=`` has no spec and keeps its size)
        with contextlib.suppress(KeyError):
            m_block_spec = spec.block_sizes.block_id_lookup(m_block_id)
            m_block_spec.allow_overshoot(plan.min_search_m)
            # A single row takes the same tile, past its extent of one.
            m_block_spec.pads_unit_extent = True
    if plan.batched_unit_n or plan.swapped_prologue_narrow_n:
        with contextlib.suppress(KeyError):
            n_block_spec = spec.block_sizes.block_id_lookup(n_block_id)
            n_block_spec.allow_overshoot(
                plan.max_search_n
                if plan.swapped_prologue_narrow_n
                else plan.min_search_n
            )
            n_block_spec.pads_unit_extent = True
    spec._cute_tcgen05_config.batched_unit_n = plan.batched_unit_n
    spec._cute_tcgen05_config.matmul_rhs_is_grouped = plan.rhs_is_grouped
    spec._cute_tcgen05_config.contraction_under_device_if = (
        plan.contraction_under_device_if
    )
    only_pairs = False
    edge_k_tail_shape = False
    # 16-bit output edges (M or N not a multiple of the widest tile, K whole)
    # that the persistent schedules run: TMA zero-fills the A/B rows past the
    # extent and clips the D store. A ragged M runs only through CtaGroup.TWO
    # pairs (persistent cluster_m=1 needs whole M tiles: the host multi-tile
    # guard rejects it, so those samples are flattened by
    # ``_fix_cluster_m1_persistent_search_config``), so it needs the 256-row
    # pair tile. Shapes ragged in both M and N take the same pairs when K is
    # whole and no one-CTA tile height divides M (no persistent one-CTA
    # schedule runs them): the store clips both edges (bf16 1000x2880x4096:
    # the flat one-CTA winner ran 0.64 of cuBLAS, the 256x160 pair 1.03). An
    # M whole in one-CTA tiles keeps the one-CTA N-edge family's schedules,
    # and a K tail on both edges is the edge + K-tail family's shape.
    output_edge_shape = False
    unbatched_pair128_m_edge = False
    # (whether M is ragged in the search's M tiles)
    m_edge = False
    # the K tile ceiling before an output edge's whole-K cap below
    flat_max_search_k = max_search_k
    # (a batch of ragged matrices on the CTA pairs over a K tail: below)
    batched_pair_k_tail = False
    if static_m is not None and static_n is not None and static_k is not None:
        # The edge + K-tail CtaGroup.TWO family (``allow_edge_cluster_m2_search``
        # below also asks for a K tail): ragged in both M and N, or, for
        # 16-bit operands, whole in both with a K that no 64-deep tile
        # divides (the family's edges with nothing clipped; bf16
        # 2048x2560x8008, fp32 out: 0.92 of cuBLAS on the family's
        # 256x256x64 seed, 0.75 on the flat pipeline's autotuned winner),
        # or ragged in one of them with a 16-bit K tail. That edge runs on
        # its 128-row pairs too (``cute_mma``'s single-edge K tail), so its
        # floor is one 128 x 128 pair tile: GB300, CUDA graphs over cold
        # inputs, full-effort autotune, of cuBLAS, flat winner -> family:
        # bf16 8192x240x240 0.85 -> 1.03 (the 128x128 pair, two tiles per
        # CTA), 4096x240x240 0.94 -> 1.02, 1280x1600x1000 0.70 -> 0.99,
        # 320x2048x1000 0.57 -> 0.71, 1000x2560x8008 0.39 -> 0.69.
        narrow_pair_n = min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS)
        m_ragged = static_m % TCGEN05_TWO_CTA_BLOCK_M != 0
        n_ragged = static_n % TCGEN05_TWO_CTA_BLOCK_N != 0
        k_tail = static_k % TCGEN05_WHOLE_K_TILE_MIN != 0
        edge_k_tail_shape = (
            not has_leading_passthrough
            and plan.max_tcgen05_m >= TCGEN05_TWO_CTA_BLOCK_M
            and plan.max_tcgen05_n >= TCGEN05_TWO_CTA_BLOCK_N
            and min(static_m, static_n, static_k) >= TCGEN05_TWO_CTA_EDGE_K_TAIL_MIN_DIM
            and m_ragged == n_ragged
            and (m_ragged or (k_tail and input_dtype.itemsize == 2))
        ) or (
            not has_leading_passthrough
            and input_dtype.itemsize == 2
            and k_tail
            and m_ragged != n_ragged
            and plan.max_tcgen05_m >= TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
            and min(static_m, static_k) >= TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
            and (
                min(plan.max_tcgen05_n, static_n) >= TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
                # or one N tile of the 64-wide pair, where a wave of them fits
                # (``tcgen05_edge_pair128_narrow_width_fits``): bf16
                # 16384x64x1000 would take 256 CTAs and stays one-CTA
                or (
                    plan.max_tcgen05_n == static_n == narrow_pair_n
                    and tcgen05_edge_pair128_narrow_width_fits(
                        rows=plan.leading_work_multiplier
                        * -(-static_m // TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK),
                        n=static_n,
                        num_sms=_cuda_num_sms_or_zero(lhs.device),
                    )
                )
            )
        )
        m_edge = static_m % max_search_m != 0
        n_edge = static_n % max_search_n != 0
        # A batch of matrices on the CTA pairs (``batched_pair_matrix``) whose
        # K ends in a partial k-block past the first one of any K tile the
        # pairs run: their role-local TMA producer zero-fills it
        # (``cute_mma``'s ``_ragged_batched_pair_config``), as over the
        # 128-row pairs' K tail (``batched_pair128_matrix``, which keeps its
        # own family). bf16 16 x 1000x1000x1000 (GB300, CUDA graphs over
        # cold inputs; cuBLAS 36.7 us, 256x112 tiles in 4x1 clusters): the
        # flat one-CTA winner of the search without the pairs 49.0, the
        # persistent 256x256x64 pair on a six-stage ring 38.7, on a grid of
        # even rounds 36.6 to 36.8.
        batched_pair_k_tail = (
            plan.batched_pair_matrix
            and not batched_pair128
            and static_k > max_search_k
            and static_k % max_search_k != 0
        )
        # An unbatched plain 16-bit GEMM whose N = 64 holds max_tcgen05_m at
        # 128 (so max_tcgen05_n == 64; wide-N shapes with 128 < M < 256 keep
        # max_tcgen05_n >= 128 and stay off), with TMA-aligned operands and
        # output, no device ``if`` around the contraction, whole 64-deep K,
        # at least a quarter wave of 128x64 pair CTAs, and M ending in a
        # partial 128-row tile (e.g. transposed decode projections
        # 8256x64x4096 and 8200x64x4096): the 128-row pair's TMA loads
        # zero-fill past M and its TMA store clips M, matching cuBLASLt's
        # 64x64 2-CTA 16-stage kernel (GB300: 13.03 / 12.22 us vs 12.97 /
        # 12.22 at 8256; 13.23 / 12.16 vs 13.39 / 12.22 at 8200).
        narrow_pair_width = min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS)
        unbatched_pair128_m_edge = (
            m_edge
            and not n_edge
            and not has_leading_passthrough
            and member_count == 1
            and not plan.contraction_under_device_if
            and operands_tma_aligned
            and input_dtype.itemsize == 2
            and plain_epilogue
            and radix_store is None
            and plan.max_tcgen05_m == TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
            and plan.max_tcgen05_n == narrow_pair_width
            and max_search_n == narrow_pair_width
            and static_m > TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
            and static_k % TCGEN05_WHOLE_K_TILE_MIN == 0
            and -(-static_m // TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK)
            * (static_n // narrow_pair_width)
            * 2
            >= _cuda_num_sms_or_zero(lhs.device) // 4
            and _cuda_num_sms_or_zero(lhs.device) > 0
        )
        output_edge_shape = (
            # one ragged edge of a 16-bit GEMM
            (
                m_edge != n_edge
                and not has_leading_passthrough
                and input_dtype.itemsize == 2
            )
            # a batch of matrices on the CTA pairs (``batched_pair_matrix``),
            # K whole or ending in a tail past the first k-block
            or (
                plan.batched_pair_matrix
                and (static_k % max_search_k == 0 or batched_pair_k_tail)
            )
            # or on the 128-row pairs over an M edge, an N edge or a K tail
            # (``batched_pair128_matrix``)
            or batched_pair128
            # both: the pairs' double-edge shape
            or (
                m_edge
                and n_edge
                and _double_edge_pair_shape(
                    itemsize=input_dtype.itemsize,
                    has_leading_passthrough=has_leading_passthrough,
                    static_m=static_m,
                    static_n=static_n,
                    static_k=static_k,
                    max_search_k=max_search_k,
                )
            )
        ) and (
            not m_edge
            or max_search_m >= TCGEN05_TWO_CTA_BLOCK_M
            # the 128-row pairs clip a matrix's M edge too
            # (``batched_pair128_matrix``, ``unbatched_pair128_m_edge``)
            or batched_pair128
            or unbatched_pair128_m_edge
        )
        whole_k_tile = static_k & -static_k
        if (
            input_dtype.itemsize == 2
            and static_k % max_search_k != 0
            and not edge_k_tail_shape
            # (the batched 128-row pairs issue a K tail past their first
            # k-block themselves, and the flat tiles keep their 128-deep
            # k-blocks: bf16 512 x [128, 192] @ [192, 80] searches K up to 128)
            and not batched_pair128
            and (output_edge_shape or not (m_edge or n_edge))
            and whole_k_tile >= TCGEN05_WHOLE_K_TILE_MIN
        ):
            # Only the edge + K-tail family clamps a 16-bit K tail box (FP8
            # keeps its K128 tiles and the proved paired K-tail protocol);
            # any other K tail confines the search to the flat one-CTA
            # pipeline. Whole K tiles cost nothing there (bk=64 is the
            # deep-pipeline tile anyway), so where whole K tiles admit the
            # persistent and CtaGroup.TWO schedules, cap the K tile at the
            # largest power of two dividing K: bf16 1000x4096x2880 ran its
            # 64-deep two-CTA tile at 26.9 us against cuBLAS's 26.6 and the
            # flat winner's 30.7.
            max_search_k = whole_k_tile
    cluster_m2_max_k_tiles = tcgen05_two_cta_max_k_tiles(input_dtype.itemsize)
    max_cluster_m2_search_k = cluster_m2_max_k_tiles * max_search_k
    # The batched pairs' K tail (``batched_pair_k_tail`` above), where no
    # whole K tile was left to cap the search to.
    allow_batched_pair_k_tail = False
    fixed_n_tile = spec.tcgen05.matmul_fixed_block_sizes[1]
    fixed_n_two_cta_tile = (
        fixed_n_tile
        if (spec.tcgen05.staged_epilogue or has_col_reduction_sink)
        and fixed_n_tile in TCGEN05_FIXED_N_TWO_CTA_TILES
        else None
    )
    if flat_only or static_m is None or static_n is None or static_k is None:
        allow_whole_k_persistent_pid_types = False
        allow_small_n_persistent_pid_types = False
        allow_k_tail_persistent_pid_types = False
        allow_single_k_tile_two_cta_search = False
        allow_full_tile_cluster_m2_search = False
        allow_edge_cluster_m2_search = False
        allow_fp8_small_grid_cluster_m2_search = False
        allow_one_wave_cluster_m2_search = False
    else:
        # Whole tiles, or a 16-bit output edge (``output_edge_shape``) with K
        # whole: only a K tail needs the edge family's clamped K box, and FP8
        # keeps its proved exact-tile restoration. (25216x768x3072 and
        # 4096x8008x2560 came out exact on the two-CTA tile as well.)
        # (Also where TMA cannot load the rows as they are. The repair gives such a
        # kernel the flat program, and ``autotune_multi`` takes shapes with and
        # without copies of the operands together.)
        spec._cute_tcgen05_config.one_cta_clips = (
            plain_product
            and not spec._cute_tcgen05_config.swap_ab
            and input_dtype in (torch.float32, torch.float16, torch.bfloat16)
        )
        if (
            spec._cute_tcgen05_config.one_cta_clips
            and plan.min_search_m > TCGEN05_ONE_CTA_MIN_BLOCK_M
            and -(-static_m // 128) * -(-static_n // 128)
            < _cuda_num_sms_or_zero(lhs.device)
        ):
            # The planner has tiles of 64 rows for few tiles, where they divide M.
            plan = dataclasses.replace(plan, min_search_m=TCGEN05_ONE_CTA_MIN_BLOCK_M)
        # The pairs of an fp32 GEMM, and of a batch, are the family that it has.
        only_pairs = pairs_clip and (input_dtype is torch.float32 or batch_pairs_clip)
        allow_whole_k_persistent_pid_types = (
            only_pairs
            or static_k % max_search_k == 0
            and (
                output_edge_shape
                or (static_m % max_search_m == 0 and static_n % max_search_n == 0)
                # a members loop runs on the persistent producer only, its edge
                # tiles clipped by the TMA loads and stores (8000x1000x4096 and
                # 4000x712x1024 exact on GB300)
                or member_count > 1
                or (dual_b_count > 1 and static_n % max_search_n == 0)
            )
        )
        allow_small_n_persistent_pid_types = (
            plan.is_small_n
            and plan.small_n_supports_role_local_tma
            and 0 < static_n < max_search_n
            and static_m % max_search_m == 0
            and static_k % max_search_k == 0
        )
        spec._cute_tcgen05_config.small_n_persistent_zero_fill = (
            allow_small_n_persistent_pid_types and plan.small_n_zero_fills
        )
        # A 16-bit K tail over whole output tiles runs the persistent one-CTA
        # kernel, whose role-local producer issues the partial last K tile as
        # a whole box (``cute_mma``'s ``tcgen05_preserve_tma_for_one_cta_k_tail``);
        # without it the search ran only flat tiles. helion.inductor's
        # transposed bf16 128x768x1000 with b stored [K, N] (768 x 128, K =
        # 7 x 128 + 104), GB300, of cuBLAS: flat [64, 16, 128] 0.900, the same
        # tile persistent 0.935. The tiles are whole where N is a multiple of
        # the search's widest N tile, or of a narrower power-of-two tile of at
        # least 128 columns (``k_tail_persistent_n``), to which the persistent
        # samples are narrowed (``repair._fix_cluster_m1_persistent_search_config``;
        # a wider one would drop TMA and stop at the host guard of more than
        # one partial tile), unless a registered N block size leaves that
        # tile out (``hl.register_block_size(256, 256)``: the kernel keeps its
        # 256 columns, which the narrowing would not change). bf16
        # 16384x384x54 over its copy of a (helion.inductor's
        # stage_matmul_operand: K = 32 + 22): three 128-wide tiles of N, one
        # and a half 256-wide ones; flat tiles only, each CTA serializing its
        # loads, MMA and epilogue, 9.1 us; the search's persistent 128x128
        # pick 4.9 us (GB300, CUDA graphs over cold inputs; copy and product
        # 0.63 -> 0.99 of stock Inductor's Triton template).
        widest_whole_n = static_n & -static_n
        k_tail_fragments = facts._matmul_block_fragments(spec.tcgen05)
        narrow_whole_n = (
            static_n % max_search_n != 0
            and TCGEN05_K_TAIL_PERSISTENT_MIN_N <= widest_whole_n < max_search_n
            and k_tail_fragments is not None
            and k_tail_fragments[1].low <= widest_whole_n <= k_tail_fragments[1].high
        )
        allow_k_tail_persistent_pid_types = (
            static_k % max_search_k != 0
            and static_m % min(max_search_m, TCGEN05_ONE_CTA_MAX_BLOCK_M) == 0
            and (static_n % max_search_n == 0 or narrow_whole_n)
            and lhs.dtype in (torch.bfloat16, torch.float16)
            and not has_leading_passthrough
        )
        # Single partial K tile (32 < K < 64, 16-byte TMA-aligned, e.g. K=40)
        # on a persistent CtaGroup.TWO 256x64 2x1 schedule: raise max_search_k
        # to 64 (next_power_of_2(K)) so the TMA box covers K in one k-block and
        # hardware zero-fills the tail.
        allow_single_k_tile_two_cta_search = (
            not has_leading_passthrough
            and lhs.dtype in (torch.bfloat16, torch.float16)
            and 32 < static_k < TCGEN05_WHOLE_K_TILE_MIN
            and (static_k * input_dtype.itemsize) % TCGEN05_TMA_ROW_ALIGN_BYTES == 0
            and static_m >= TCGEN05_TWO_CTA_BLOCK_M
            and static_n >= 64
            and (static_m % TCGEN05_TWO_CTA_BLOCK_M == 0 or static_n % 64 == 0)
            and plan.max_tcgen05_m >= TCGEN05_TWO_CTA_BLOCK_M
            and _n_block_admits(env, plan.m, TCGEN05_TWO_CTA_BLOCK_M)
            and _n_block_admits(env, plan.n, 64)
            and _n_block_admits(env, plan.k, TCGEN05_WHOLE_K_TILE_MIN)
        )
        if allow_single_k_tile_two_cta_search:
            max_search_k = max(max_search_k, TCGEN05_WHOLE_K_TILE_MIN)
            max_cluster_m2_search_k = max(
                max_cluster_m2_search_k, cluster_m2_max_k_tiles * max_search_k
            )
        if allow_k_tail_persistent_pid_types and narrow_whole_n:
            spec._cute_tcgen05_config.k_tail_persistent_n = widest_whole_n
        allow_batched_pair_k_tail = (
            batched_pair_k_tail
            and output_edge_shape
            and static_k % max_search_k != 0
            and max_search_n >= TCGEN05_TWO_CTA_BLOCK_N
        )
        allow_full_tile_cluster_m2_search = only_pairs or (
            (allow_whole_k_persistent_pid_types or allow_batched_pair_k_tail)
            and (
                (
                    max_search_m >= 128
                    and (
                        _n_block_admits(env, lhs.shape[-2], 128)
                        or _n_block_admits(env, lhs.shape[-2], TCGEN05_TWO_CTA_BLOCK_M)
                    )
                )
                if dual_b_count > 1
                else max_search_m >= TCGEN05_TWO_CTA_BLOCK_M
            )
            and (
                # a members loop's pair stacks its members' B tiles: a
                # 192-column stack (three 64-wide members) runs it as well
                (
                    max_search_n * member_count >= 192
                    if member_count > 1 and not member_major
                    else max_search_n >= TCGEN05_TWO_CTA_BLOCK_N // dual_b_count
                )
                or (dual_b_count > 1 and max_search_n >= 32)
                # a GEMM one narrow N tile wide runs the 256 x N pair, unless
                # a registered block size leaves its 256 x 128 tile out
                or facts.narrow_n_pair_gemm(spec.tcgen05)
                or (
                    fixed_n_two_cta_tile is not None
                    and static_n % fixed_n_two_cta_tile == 0
                )
            )
            and static_k <= max_cluster_m2_search_k
        )
        allow_edge_cluster_m2_search = (
            edge_k_tail_shape
            and not allow_whole_k_persistent_pid_types
            and static_k <= max_cluster_m2_search_k
            and static_k % max_search_k != 0
        )
        allow_fp8_small_grid_cluster_m2_search = (
            not has_leading_passthrough
            and plan.is_fp8
            and allow_whole_k_persistent_pid_types
            and max_search_m >= TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
            and max_search_n >= TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N
            and static_k <= max_cluster_m2_search_k
        )
        # One-wave 256 x {128, 64} CtaGroup.TWO tiles for GEMMs whose
        # 256x256 two-CTA grid leaves most SMs idle (below, the small-grid
        # demotion turns cluster_m=2 search off when even the narrowest of
        # these tiles cannot fill a quarter of the SMs).
        allow_one_wave_cluster_m2_search = only_pairs or (
            allow_full_tile_cluster_m2_search
            # (a K tail runs on the 256x256 pairs alone)
            and not allow_batched_pair_k_tail
            # the one-wave two-CTA tiles run whole M tiles, or a 16-bit
            # output edge's partial last M tile, which the pair's TMA store
            # clips (bf16 1000x2304x2048: 72 256x128 pairs, one per SM pair,
            # 0.97 of cuBLAS against 0.77 for the flat one-CTA winner), and
            # whole N tiles, or a single N edge's partial last N tile (M
            # whole in the search's M tiles), which it clips too: the
            # transposed bf16 1000x1024x2048 (out.T 1024 x 1000) runs 72
            # pairs of 128x112 (``dense_aligned_n_block_ms``), 0.96 of
            # cuBLAS, where without this the search ran only the flat
            # one-CTA pipeline (16 pairs of 256x256 are under the
            # quarter-wave gate below). ``transposed_pair_tile_gain``
            # prices that pair on these grids only.
            and (static_m % TCGEN05_TWO_CTA_BLOCK_M == 0 or output_edge_shape)
            and (
                static_n % min(TCGEN05_TWO_CTA_ONE_WAVE_BLOCK_NS) == 0
                or (output_edge_shape and not m_edge)
            )
            and plan.leading_work_multiplier
            * -(-static_m // TCGEN05_TWO_CTA_BLOCK_M)
            * -(-static_n // TCGEN05_TWO_CTA_BLOCK_N)
            * 2
            < _cuda_num_sms_or_zero(lhs.device)
        )
    allow_cluster_m2_search = (
        allow_full_tile_cluster_m2_search
        or allow_edge_cluster_m2_search
        or allow_fp8_small_grid_cluster_m2_search
        or allow_single_k_tile_two_cta_search
        or pairs_clip
    )
    # True when only the one-wave tiles clear the quarter-wave gate below:
    # the 256x256 two-CTA families then stay off (their seeds, the FFI
    # coordinate and the aux-TMA surface) and the search keeps just the
    # narrow tiles.
    one_wave_only_cluster_m2_search = False
    num_sms = _cuda_num_sms_or_zero(lhs.device)
    spec._cute_tcgen05_config.device_sm_count = num_sms
    spec._cute_tcgen05_config.persistent_reserved_sms = (
        env.settings.persistent_reserved_sms
    )
    # The register-MMA family replaces the whole device body of ONE GEMM (its
    # root tile loop around its K loop; ``detect_warp_mma_gemm`` proves that
    # root holds nothing else); kernels with several matmuls keep the tcgen05
    # surface alone.
    warp_mma_admitted = plan.warp_mma_admitted and warp_mma_plain_kernel
    # Final simt_gemv admission (including epilogue/aux/prologue checks) and
    # its M/N floor widening run in runtime_hooks once host facts are recorded.
    assert plan.tcgen05_family_admitted or warp_mma_admitted
    spec._cute_tcgen05_config.warp_mma_admitted = warp_mma_admitted
    spec._cute_tcgen05_config.warp_mma_admitted_whole_m = plan.warp_mma_admitted_whole_m
    spec._cute_tcgen05_config.simt_gemv_admitted = (
        plan.simt_gemv_admitted
        and simt_gemv_plain_kernel
        and radix_store is None
        and member_count == 1
        and output_stores == 1
        and not spec._cute_tcgen05_config.staged_epilogue
        and spec._cute_tcgen05_config.tile_factor is None
    )
    spec._cute_tcgen05_config.tcgen05_family_admitted = plan.tcgen05_family_admitted
    spec._cute_tcgen05_config.single_row_gemm = plan.single_row and warp_mma_admitted
    spec._cute_tcgen05_config.host_layouts_bound = plan.host_layouts_bound
    spec._cute_tcgen05_config.tcgen05_min_search_m = plan.min_search_m
    spec._cute_tcgen05_config.matmul_is_small = plan.is_small_matrix
    dense_swap_ab_admitted = (
        plan.dense_swap_ab_eligible
        and dense_swap_ab_plain_kernel
        and not spec._cute_tcgen05_config.swap_ab
    )
    spec._cute_tcgen05_config.output_edge_persistent_admitted = output_edge_shape and (
        allow_whole_k_persistent_pid_types
        or batched_pair128
        or allow_batched_pair_k_tail
    )
    spec._cute_tcgen05_config.dense_swap_ab_eligible = dense_swap_ab_admitted
    spec._cute_tcgen05_config.batched_pair128_matrix = batched_pair128
    spec._cute_tcgen05_config.batched_one_cta_ragged_persistent = batched_one_cta_ragged
    spec._cute_tcgen05_config.unbatched_pair128_m_edge = unbatched_pair128_m_edge
    if unbatched_pair128_m_edge:
        # Record the effective pre-cap K ceiling (respecting any user-registered
        # K bound; None when K is fixed via ``block_size=``) so ``register_facts``
        # can restore it if the bound base-pointer TMA proof declines TMA.
        with contextlib.suppress(KeyError):
            k_spec = spec.block_sizes.block_id_lookup(k_block_id)
            spec._cute_tcgen05_config.unbatched_pair128_m_edge_flat_max_k = min(
                k_spec.max_size, flat_max_search_k
            )
    spec._cute_tcgen05_config.matmul_radix_store = radix_store
    spec._cute_tcgen05_config.tcgen05_min_search_n = plan.min_search_n
    spec._cute_tcgen05_config.one_row_tile_narrow_n = plan.one_row_tile_narrow_n
    spec._cute_tcgen05_config.matmul_leading_block_id = leading_block_id
    # True when the edge K-tail family clears the quarter-wave gate on its
    # 64-wide pairs alone (``repair.plain_pair128_widths``): the search then
    # keeps just those pairs.
    edge_pair128_only = False
    if allow_cluster_m2_search:
        assert static_m is not None and static_n is not None and static_k is not None
        if num_sms > 0:
            if allow_fp8_small_grid_cluster_m2_search:
                cluster_m = TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_M
                cluster_n = TCGEN05_TWO_CTA_FP8_SMALL_GRID_BLOCK_N
            else:
                cluster_m = TCGEN05_TWO_CTA_BLOCK_M
                cluster_n = (
                    fixed_n_two_cta_tile
                    if fixed_n_two_cta_tile is not None
                    else TCGEN05_TWO_CTA_BLOCK_N // dual_b_count
                )
            # Partial last tiles run too (the persistent pair schedules clip
            # them): a 1000x2560 GEMM is 40 256x256 pairs, not 30.
            work_clusters = (
                plan.leading_work_multiplier
                * -(-static_m // cluster_m)
                * -(-static_n // cluster_n)
            )
            if allow_one_wave_cluster_m2_search:
                one_wave_work_clusters = (
                    plan.leading_work_multiplier
                    * -(-static_m // TCGEN05_TWO_CTA_BLOCK_M)
                    * -(-static_n // min(TCGEN05_TWO_CTA_ONE_WAVE_BLOCK_NS))
                )
                pair128_n = min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS)
                if (
                    input_dtype.itemsize == 2
                    and plain_epilogue
                    and static_m % (TCGEN05_TWO_CTA_BLOCK_M // 2) != 0
                    and static_n % pair128_n == 0
                ):
                    # The 16-bit family also runs 128-row CTA pairs, each
                    # CTA 64 rows (``tcgen05_config.repair.plain_pair128_widths``),
                    # so its work is counted in its narrowest pair tile too:
                    # bf16 1500x384x384 has 36 tiles of 256x64, under a
                    # quarter of GB300's 152 SMs, but 72 pairs of 128x64
                    # (cuBLAS's tile), which ran 2.69 us against the flat
                    # one-CTA winner's 3.12 (cuBLAS 2.55). Only where the
                    # family takes those pairs: a plain epilogue (an
                    # auxiliary operand keeps its 256-row tiles) over an M
                    # whole 128-row tiles do not cover (over whole tiles
                    # the paired-pipeline search runs the 128-row pairs
                    # without this family).
                    one_wave_work_clusters = max(
                        one_wave_work_clusters,
                        plan.leading_work_multiplier
                        * -(-static_m // (TCGEN05_TWO_CTA_BLOCK_M // 2))
                        * (static_n // pair128_n),
                    )
                one_wave_only_cluster_m2_search = (
                    work_clusters < num_sms // 4 <= one_wave_work_clusters
                )
                work_clusters = max(work_clusters, one_wave_work_clusters)
            if allow_edge_cluster_m2_search and input_dtype.itemsize == 2:
                # The 16-bit edge family also runs 128x128 CTA pairs
                # (``tcgen05_config.repair.plain_pair128_admitted``: each CTA
                # owns 64 rows), so its work is counted in 128x128 tiles,
                # partial ones included: a ragged bf16 1000^3 GEMM has 16
                # 256x256 pairs but 64 of 128x128, enough to keep the two-CTA
                # search on (cuBLAS runs it as a 2x1-cluster 64x112 kernel;
                # the 128x128 pair ran 7.2 us against the flat one-CTA
                # winner's 8.4). fp8 kernels keep the pair count above.
                # Auxiliary epilogues are detected after planning
                # (``tcgen05.aux_kernel_detected``), so a 16-bit kernel
                # with one is admitted on this count too: a row-vector
                # epilogue runs the 128-row pairs as well
                # (``repair.edge_pair128_rowvec_aux``), any other the
                # family's 256x256 pairs, which the pair-128 gate leaves it.
                edge_rows = plan.leading_work_multiplier * -(
                    -static_m // TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
                )
                edge_work_clusters = edge_rows * -(
                    -static_n // TCGEN05_TWO_CTA_EDGE_PAIR128_BLOCK
                )
                narrow_n = min(TCGEN05_TWO_CTA_PAIR128_ONE_WAVE_BLOCK_NS)
                if plain_epilogue and tcgen05_edge_pair128_narrow_width_fits(
                    rows=edge_rows, n=static_n, num_sms=num_sms
                ):
                    # A plain epilogue's family also runs its 64-wide pairs on
                    # a grid of one wave of them, whose CTAs keep it on where
                    # the 128x128 pairs sit under the gate but they fill a
                    # quarter of the SMs, alone (``edge_pair128_only``): the
                    # transposed bf16 128x2304x1000 with b stored [K, N]
                    # (out.T 2304 x 128) has 18 tiles of 128x128 and 36 pairs
                    # of 128x64, 72 CTAs, which ran 0.90 of cuBLAS against the
                    # one-CTA pick's 0.79 (GB300, CUDA graphs over cold
                    # inputs). An auxiliary epilogue, which runs no 128-row
                    # pair, stays under the gate.
                    narrow_pairs = edge_rows * (static_n // narrow_n)
                    edge_pair128_only = (
                        max(work_clusters, edge_work_clusters) < num_sms // 4
                        and 2 * narrow_pairs >= num_sms // 4
                    )
                work_clusters = max(work_clusters, edge_work_clusters)
            if allow_single_k_tile_two_cta_search:
                work_clusters = max(
                    work_clusters,
                    plan.leading_work_multiplier
                    * -(-static_m // TCGEN05_TWO_CTA_BLOCK_M)
                    * -(-static_n // 64),
                )
            if (
                work_clusters < num_sms // 4
                and not edge_pair128_only
                and not pairs_clip
            ):
                allow_cluster_m2_search = False
                allow_edge_cluster_m2_search = False
                allow_fp8_small_grid_cluster_m2_search = False
                allow_one_wave_cluster_m2_search = False
                allow_single_k_tile_two_cta_search = False
    # (its persistent schedules are the pairs': none without them)
    allow_batched_pair_k_tail = allow_batched_pair_k_tail and allow_cluster_m2_search
    if (
        not allow_cluster_m2_search
        and plain_product
        and inputs_tma_aligned
        and input_dtype in (torch.float16, torch.bfloat16)
        and static_m is not None
        and static_n is not None
        and static_k is not None
        and static_m % TCGEN05_ONE_CTA_MAX_BLOCK_M != 0
        and static_n > 64
        and _clipped_pairs_fill(
            static_m, static_n, rows=TCGEN05_ONE_CTA_MAX_BLOCK_M, num_sms=num_sms
        )
    ):
        # No family above has a pair for these rows: they fill no tile of 128, and too few
        # of 256.  The pairs of ``_pairs_clip`` run them.  GB300, bf16 operands in whole
        # cache lines, the best one-CTA tile and the best pair: 1000 x 504 x 4096 7.96 and
        # 7.14 us, 500 x 1000 x 2048 4.76 and 4.13, 1000 x 1000 x 1024 4.11 and 3.78.
        pairs_clip = allow_cluster_m2_search = True
    if (
        output_edge_shape
        and allow_whole_k_persistent_pid_types
        and static_m is not None
        and _one_cta_heights_miss_m(static_m)
        and not allow_cluster_m2_search
        # (the 128-row pairs reach a ragged M through the paired pipeline:
        # ``batched_pair128_matrix``, ``unbatched_pair128_m_edge``)
        and not batched_pair128
        and not unbatched_pair128_m_edge
    ):
        # An M ragged for every one-CTA tile height runs persistent only
        # through the CtaGroup.TWO pairs: where none is reachable (bf16
        # 1000x128x2880: four pairs, under the quarter-wave gate) the
        # persistent pid types and the K cap would only cost the flat
        # pipeline its 128-deep K tiles. The admission flag stays set, so
        # the search repair still flattens a persistent one-CTA sample
        # (``_fix_cluster_m1_persistent_search_config``).
        allow_whole_k_persistent_pid_types = False
        max_search_k = flat_max_search_k
        if static_n is not None and static_n % max_search_n != 0:
            # A double edge kept the 256-row M ceiling for its pairs alone
            # (``_double_edge_pair_shape``); with none reachable it takes the
            # planner's one-CTA ceiling back (bf16 1000x1000x4096, 16 pairs).
            # A single M edge keeps 256 rows: the cp.async-A pipeline runs
            # them as two 128-row MMAs, and the repair projects the TMA
            # kernels' flat samples to 128 rows
            # (``_fix_cluster_m1_flat_block_m_search_config``).
            max_search_m = min(max_search_m, TCGEN05_ONE_CTA_MAX_BLOCK_M)
    # A batched 16-bit GEMM whose K is one K tile (64 deep at most) is
    # output-bound: every tile loads once and stores its whole output. Its
    # CTA pairs take that K in one k-block. A pair that splits it (bf16 512 x
    # 512x512x64: block_sizes [1, 256, 256, 16], four 16-deep k-blocks a
    # tile)
    #     for tile_r in hl.tile(64):  # _BLOCK_SIZE_3 = 16: four AB stages
    # issues four TMA stages per tile where one carries the same bytes; the
    # final selection's per-call timing (an L2 flush before each launch)
    # reads it 1-8% ahead of the K-whole tiles, but back to back in a CUDA
    # graph it runs behind them: 512^2 pair over k-blocks of 16 read 51.3 us
    # and ran 55.2 (0.947 of cuBLAS), the 128x64 one-CTA tile 50.9 / 52.0
    # (0.993); 256 x 512x512x64 27.3 / 28.0-29.4 against 28.2 / 27.2;
    # 384 x 512x512x64 39.9 / 42.4 against 38.9 / 39.4 (GB300). With K
    # whole the pairs read what they run (512^2: 57.0 / 57.3), so the
    # selection keeps the tile that wins in the graph. One-CTA tiles keep
    # their k-blocks: 256x512 runs 128x128 over 32-deep k-blocks at 1.056 of
    # cuBLAS against 0.96 over K whole. A K block size the kernel bounds
    # below K (``hl.register_block_size(16, 32)`` for K = 64) keeps its pairs
    # over its own k-blocks.
    matmul_fragments = facts._matmul_block_fragments(spec.tcgen05)
    cluster_m2_whole_k = (
        has_leading_passthrough
        and input_dtype.itemsize == 2
        and static_k is not None
        and static_k == max_search_k
        and static_k <= TCGEN05_WHOLE_K_TILE_MIN
        and matmul_fragments is not None
        and matmul_fragments[2].low <= static_k <= matmul_fragments[2].high
    )
    surface.narrow_autotune_to_validated_configs(
        spec.tcgen05,
        allow_persistent_pid_types=(
            allow_whole_k_persistent_pid_types
            or allow_small_n_persistent_pid_types
            or allow_k_tail_persistent_pid_types
            or allow_single_k_tile_two_cta_search
            or spec._cute_tcgen05_config.one_cta_clips
            # (also of a swapped product, whose tiles of one CTA do not clip)
            or pairs_clip
            # (the 128-row pairs' own schedules: ``batched_pair128_matrix``)
            or batched_pair128
            or batched_one_cta_ragged
            or allow_batched_pair_k_tail
            or dense_swap_ab_admitted
            or plan.swapped_prologue_narrow_n
            or prologue_raw_mode == "tma_shifted"
        ),
        enable_cluster_m2_search=allow_cluster_m2_search,
        cluster_m2_static_k=static_k if allow_cluster_m2_search else None,
        cluster_m2_max_k_tiles=cluster_m2_max_k_tiles,
        allow_cluster_m2_edge_k_tail_family=allow_edge_cluster_m2_search,
        allow_cluster_m2_single_k_tile=allow_single_k_tile_two_cta_search,
        allow_cluster_m2_fp8_small_grid=allow_fp8_small_grid_cluster_m2_search,
        allow_cluster_m2_one_wave_tiles=allow_one_wave_cluster_m2_search,
        cluster_m2_one_wave_only=one_wave_only_cluster_m2_search,
        cluster_m2_edge_pair128_only=edge_pair128_only,
        cluster_m2_whole_k=cluster_m2_whole_k,
        cluster_m2_k_tail=allow_batched_pair_k_tail,
        cluster_m2_clips=pairs_clip,
        ab_stages_three_dtype_bytes=lhs.dtype.itemsize,
        ab_stages_three_device=lhs.device,
        ab_stages_three_output_dtype_bytes=output_dtype_bytes,
        ab_stages_three_output_stores=output_stores,
        reason="matmul kernel with CuTe tcgen05 backend",
    )
    if member_count > 1 and any(
        pid_type.startswith("persistent") for pid_type in spec.allowed_pid_types
    ):
        # A members loop's stacked B loads run on the persistent role-local
        # producer (``cute_mma._tcgen05_member_partition_lines``).
        spec.disallow_pid_type(
            "flat", reason="a members loop runs on the persistent producer"
        )
        spec.disallow_pid_type(
            "xyz", reason="a members loop runs on the persistent producer"
        )
    if plan.small_n_requires_role_local_tma:
        spec.disallow_pid_type(
            "flat",
            reason="small-N MMA operands require role-local TMA loads",
        )
        spec.disallow_pid_type(
            "xyz",
            reason="small-N MMA operands require role-local TMA loads",
        )
    depth = TCGEN05_SMALL_N_MIN_K_BYTES // lhs.dtype.itemsize
    if plan.narrow_k_major_b and max_search_k < depth:
        # An 8-column K-major B tile needs 64-byte rows. This applies
        # even to N=13, which uses two such tiles. For BF16 at K=16 or
        # K=24 the only block was 16, whose TMA copies are misaligned.
        # Let TMA zero-fill the rest of the last block. A registered or
        # fixed block keeps its bounds and explicit configs keep their tiles.
        with contextlib.suppress(KeyError):
            k_spec = spec.block_sizes.block_id_lookup(k_block_id)
            if k_spec.registered_bounds is None and k_spec.declared_max_size is None:
                k_spec.allow_overshoot(depth)
                max_search_k = max(max_search_k, depth)
            k_spec.autotuner_min = max(k_spec.autotuner_min, depth)
    for axis_name, shape, max_size in (
        ("m", plan.m, max_search_m),
        ("n", plan.n, max_search_n),
        ("k", plan.k, max_search_k),
    ):
        block_idx = env.get_block_id(shape)
        if block_idx is None:
            continue
        if axis_name == "k":
            floor = min_size = plan.mma_k
        elif axis_name == "m":
            # The register-MMA family's 16-row tiles widen the M (and N)
            # search floor where it is admitted; ``cute_matmul_family=
            # "tcgen05"`` configs are clamped back to the tcgen05 floor by
            # ``tcgen05_config.repair._normalize_warp_mma_family``.
            floor = plan.min_search_m
            min_size = WARP_MMA_MIN_BM if warp_mma_admitted else floor
            if dense_swap_ab_admitted:
                min_size = min(min_size, *tcgen05_swap_ab_block_ms(plan.is_fp8))
        else:
            floor = plan.min_search_n
            min_size = min(WARP_MMA_MIN_BN, floor) if warp_mma_admitted else floor
        if plan.is_small_matrix:
            # block_sizes=[8, 4, 16] for 32 x 64 x 64 is a tile of the universal MMA. As
            # one of [64, 8, 16] CuTe could not load its rows of 32 bytes of a K-major B.
            with contextlib.suppress(KeyError):
                block_spec = spec.block_sizes.block_id_lookup(block_idx)
                if block_spec.registered_bounds is None:
                    block_spec.allow_overshoot(min_size)
                    block_spec.autotuner_min = max(block_spec.autotuner_min, min_size)
        else:
            env.block_sizes[block_idx].update_min_block(min_size, allow_flattened=True)
        if plan.fragment_tile_min is not None and axis_name in ("m", "n"):
            # Raising min_size would also resize an explicit [16, 16, 16]
            # to a 128x64 store instead of reporting its missing layout.
            with contextlib.suppress(KeyError):
                block_spec = spec.block_sizes.block_id_lookup(block_idx)
                minimum = plan.fragment_tile_min[0 if axis_name == "m" else 1]
                block_spec.autotuner_min = max(block_spec.autotuner_min, minimum)
        if axis_name == "k":
            surface.cap_k_search(
                spec._cute_tcgen05_config, env.block_sizes[block_idx], max_size
            )
        elif axis_name == "m":
            surface.cap_m_search(
                spec._cute_tcgen05_config, env.block_sizes[block_idx], max_size
            )
            # Staged epilogues cannot fold a single CTA's 64-row tile: its
            # lanes hold two rows each. Keep it out of defaults and search
            # without silently resizing an explicit block_sizes=[64, ...].
            if spec.tcgen05.staged_epilogue and max_size >= TCGEN05_ONE_CTA_MAX_BLOCK_M:
                with contextlib.suppress(KeyError):
                    block_spec = spec.block_sizes.block_id_lookup(block_idx)
                    block_spec.autotuner_min = max(
                        block_spec.autotuner_min, TCGEN05_ONE_CTA_MAX_BLOCK_M
                    )
        else:
            env.block_sizes[block_idx].update_max_block(max_size)
        if min_size < floor:
            # The widened floor must not move the default (non-autotuned)
            # block: the default config stays the tcgen05 tile it was, and the
            # autotuner's flat default round-trips through normalization.
            with contextlib.suppress(KeyError):
                block_spec = spec.block_sizes.block_id_lookup(block_idx)
                if block_spec.default_size is None:
                    block_spec.default_size = max(
                        block_spec._fragment(spec).default(), floor
                    )
    if plan.small_n_zero_fills:
        # A small N's zero-filled tile (``_plan_cute_tcgen05_search_candidate``)
        # raises the search floors only, so the default and the search take
        # it and a provided config keeps its tiles: the N tile of 8 columns (32
        # in FP32), past the N extent's power of two, and the K tiles that feed
        # it a K-major B (``TCGEN05_SMALL_N_MIN_K_BYTES``; the planner proved the
        # K block reaches them and the N block's range holds the N tile).
        for overshoots, shape, search_floor in (
            (
                True,
                plan.n,
                tcgen05_min_n(lhs.dtype, tf32=lhs.dtype == torch.float32),
            ),
            (False, plan.k, TCGEN05_SMALL_N_MIN_K_BYTES // lhs.dtype.itemsize),
        ):
            block_idx = env.get_block_id(shape)
            if block_idx is None:
                continue
            with contextlib.suppress(KeyError):
                block_spec = spec.block_sizes.block_id_lookup(block_idx)
                if overshoots:
                    block_spec.allow_overshoot(search_floor)
                    # A single column takes the same tile, past its extent
                    # of one.
                    block_spec.pads_unit_extent = True
                block_spec.autotuner_min = max(block_spec.autotuner_min, search_floor)
    if prologue_side is not None:
        surface.widen_prologue_n_pair_search(spec.tcgen05)
    if (
        prologue_side is not None
        and not prologue_fixed_k
        and not prologue_paired_k
        and static_k is not None
        and static_k >= 64
        and (prologue_raw_mode == "tma_shifted" or static_k % 64 == 0)
    ):
        k_block_idx = env.get_block_id(plan.k)
        if k_block_idx is not None:
            with contextlib.suppress(KeyError):
                k_block_spec = spec.block_sizes.block_id_lookup(k_block_idx)
                if k_block_spec.max_size >= 64:
                    k_block_spec.autotuner_min = max(k_block_spec.autotuner_min, 64)
