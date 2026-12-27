"""CuteBackend's plan for the matmuls helion.inductor lowers
(``Backend.inductor_matmul_plan``): the tcgen05 rules of
``tcgen05/search_plan.py`` and the CTA-pair tile model of
``dense_aligned_n.py``, for 16-bit and TF32 products on
SM100-family GPUs, and the scalar work of exact FP32 products
that share a loop."""

from __future__ import annotations

import functools
import hashlib
from itertools import starmap
import pathlib
import sys
from typing import TYPE_CHECKING
from typing import Any

import torch
from torch._inductor.runtime.hints import DeviceProperties

from ..._utils import cdiv
from ..._utils import next_power_of_2
from ..._utils import prev_power_of_2
from ...runtime.cute import arg_signature
from .. import inductor_matmul
from ..inductor_matmul import WHOLE_K_MAX
from ..inductor_matmul import EpilogueShares
from ..inductor_matmul import IdleLoop
from ..inductor_matmul import MatmulPlan
from ..inductor_matmul import MatmulTile
from . import cp_async_operand
from . import cute_mma_dag
from . import cute_mma_dag_tcgen05
from . import cute_warp_mma_gemm
from . import dense_aligned_n
from . import radix_store
from . import stage_aligned_operands
from . import strategies
from . import target_facts
from . import tcgen05_constants
from .cute_mma_dag import mma_dag_takes_row
from .dense_aligned_n import dense_aligned_n_sixteen_bit
from .dense_aligned_n import transposed_pair_tile_orientation
from .stage_aligned_operands import STAGED_ALIGNMENT_BYTES
from .tcgen05 import dual_b
from .tcgen05 import epilogue_dag
from .tcgen05 import pointwise_epilogue
from .tcgen05 import search_plan
from .tcgen05.search_plan import batched_narrow_n_rejected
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
from .tcgen05_config import seeds
from .tcgen05_config import surface

if TYPE_CHECKING:
    from collections.abc import Callable

    from ..inductor_matmul import MatmulFacts

# The longest K a batch of small matrices reads whole (MatmulPlan.whole_k).
SMALL_MATRIX_WHOLE_K_MAX = 128

# The modules whose code decides the plan, which rules_key() hashes.
RULE_MODULES = (
    arg_signature,
    cp_async_operand,
    cute_mma_dag,
    cute_mma_dag_tcgen05,
    cute_warp_mma_gemm,
    dense_aligned_n,
    dual_b,
    epilogue_dag,
    inductor_matmul,
    pointwise_epilogue,
    radix_store,
    stage_aligned_operands,
    strategies,
    search_plan,
    arg_signature,
    seeds,
    surface,
    target_facts,
    tcgen05_constants,
    sys.modules[__name__],
)


@functools.cache
def rules_key() -> str:
    """A hash of RULE_MODULES' sources."""
    sources = (
        pathlib.Path(str(module.__file__)).read_bytes() for module in RULE_MODULES
    )
    return hashlib.sha256(b"".join(sources)).hexdigest()


def supports_matmul_side_output(
    products: int,
    full_tiles: bool,
    scalars: frozenset[torch.dtype],
    ops: frozenset[str],
    dtypes: frozenset[torch.dtype],
    integer_ops: frozenset[tuple[str, torch.dtype, float | None]],
    scalar_ops: frozenset[str],
) -> bool:
    # tcgen05_aux_only_epilogue_stores needs one accumulator. Its
    # auxiliary tensors are full tiles or floating-point scalars.
    return (
        products == 1
        and full_tiles
        and scalars <= epilogue_dag._FLOAT_AUX_DTYPES
        and all(pointwise_epilogue.supports_tensorssa_op(op) for op in ops)
        and all(starmap(pointwise_epilogue.supports_tensorssa_integer_op, integer_ops))
        # torch.sign(s), torch.pow(s, t) and torch.where(s > 0, x, y) have no
        # fragment to work on.
        and scalar_ops.isdisjoint(("sign", "where", "pow", "atan2", "copysign"))
        and all(pointwise_epilogue.is_tensorssa_dtype(dt) for dt in dtypes)
    )


def _idle_loop(
    m: int, n: int, k: int, facts: MatmulFacts, *, pairs: bool
) -> IdleLoop | None:
    """The smallest tiles of a dot on tcgen05 that fill at most one wave.

    128 x 128 outputs have four tiles of 64 x 64. Alone, sixteen CTAs per
    tile can each run 256 of 4096 columns of K:

        tcgen05_split_k=16
    """
    c = tcgen05_constants
    if facts.rank != 2:
        return None

    def smallest(ctas: int) -> tuple[int, int] | None:
        # One CTA copies the rows and columns of its tile in each K step, a CTA
        # of a pair half of the columns.
        tiles = (
            (bm, bn)
            for bm in (c.TCGEN05_ONE_CTA_MIN_BLOCK_M, c.TCGEN05_ONE_CTA_MAX_BLOCK_M)
            for bn in (64, 128, 256)
            if cdiv(m, ctas * bm) * cdiv(n, bn) * ctas <= facts.sm_count
        )
        return min(tiles, key=lambda t: t[0] + t[1] / ctas, default=None)

    several = smallest(1)
    if several is None:
        return None
    blocks = cdiv(k, dense_aligned_n.DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K)
    slices = min(
        facts.sm_count // (cdiv(m, several[0]) * cdiv(n, several[1])),
        blocks // c.TCGEN05_SPLIT_K_MIN_SLICE_K_TILES,
        max(c.TCGEN05_SPLIT_K_SEARCH_CHOICES),
    )
    return IdleLoop(
        several,
        pair=smallest(2) if pairs else None,
        slices=prev_power_of_2(slices) if slices > 1 else 1,
    )


def supports_batched_vectors(result: torch.dtype) -> bool:
    # The staged epilogue reads whole matrices and one bias[tile_x]. Others go
    # through fragment_epilogue, which declines to store
    # out0[tile_z, tile_y, tile_x] in FP32 ("E-STORE").
    return dense_aligned_n_sixteen_bit(result)


def takes_tcgen05(facts: MatmulFacts, *, small_n: bool = False) -> bool:
    """Do the types and the shape admit the tcgen05 pipeline? small_n counts
    the 16-bit products of 2 to 7 columns it computes in a tile of 8."""
    m, n, k = facts.m, facts.n, facts.k
    assert m is not None and n is not None and k is not None
    return (
        facts.major == 10
        and (dense_aligned_n_sixteen_bit(facts.dtype) or facts.tf32)
        and not tcgen05_shape_rejected(
            m,
            n,
            k,
            facts.dtype,
            tf32=facts.tf32,
            batch=facts.batch,
            small_n_supported=small_n
            and facts.batch is None
            and not facts.tf32
            and n > 1
            and (n > 4 or tcgen05_small_n_zero_fills(m, n, k, facts.dtype)),
        )
    )


def supports_matmul_store(
    facts: MatmulFacts,
    addresses: Callable[..., torch.Tensor],
    output_dtype: torch.dtype,
) -> bool:
    m, n, k = facts.m, facts.n, facts.k
    assert m is not None and n is not None and k is not None
    # The SIMT lowerings write any address from each thread. Only a
    # product that can run on tcgen05 has a tile store to lose.
    if not takes_tcgen05(facts):
        return True
    extents = (m, n) if facts.batch is None else (facts.batch, m, n)
    layout = radix_store.store_layout(addresses, extents, whole=False)
    if layout is None:
        return False
    # A transposed or padded matrix has one stride per axis. The kernel
    # writes it as an [M, N] tensor, with no layout to prove.
    if all(len(modes) <= 1 for modes in (layout.rows, layout.cols, layout.batch)):
        return True
    return (
        sum(facts.products_per_loop) == 1
        and not facts.epilogue_load
        and radix_store.radix_tile_exists(
            layout, k, facts.dtype.itemsize, output_dtype.itemsize
        )
    )


def transposed_product_wins(
    m: int, n: int, k: int, device: torch.device, *, b_n_major: bool = False
) -> bool:
    """Whether the CTA-pair tile model runs a 16-bit m x n x k product of a
    row-major a better transposed on `device`, b K-major or, with b_n_major,
    N-major."""
    props = DeviceProperties.create(device)
    return (
        props.major == 10
        and transposed_pair_tile_orientation(
            m, n, k, sm_pairs=props.multi_processor_count // 2, b_n_major=b_n_major
        ).transposes
    )


def _matrix_stores(facts: MatmulFacts) -> bool:
    # Neither member stores nor the MMA DAG can scatter a fragment
    # into out[m * d + n % d + (n // d) * stride].
    return 0 not in facts.combined_rows and all(
        a > 0 and b > 0 for dest in facts.output_strides for a, b, _ in dest
    )


def _dag_tile(m: int, n: int, k: int) -> tuple[int, int] | None:
    """The region emitter needs whole output and reduction tiles."""
    dag = cute_mma_dag_tcgen05
    bm = max((t for t in dag.TCGEN05_TILE_LADDER if m % t == 0), default=0)
    bn = max((t for t in dag.TCGEN05_N_LADDER if n % t == 0), default=0)
    if bm and bn and any(k % t == 0 for t in dag.TCGEN05_N_LADDER):
        return bm, bn
    return None


def dag_covers(facts: MatmulFacts, k: int) -> bool:
    """Whether the MMA DAG computes the operands of a loop and stores its results."""
    return cute_mma_dag.mma_dag_stores(facts.output_dtypes) and all(
        cute_mma_dag.mma_dag_takes_transform(k, facts.dtype, t.loads, masks=t.masks)
        for t in facts.transforms
    )


def _register_tiles(products: int, *, swap: bool) -> tuple[tuple[int, int], ...]:
    """The tiles of the warp MMA DAG that keep the sums of all products in
    registers, with the 16 rows of its smallest one on N if ``swap``."""
    dag = cute_mma_dag
    warps = max(dag.MMA_DAG_WARP_CHOICES)
    return tuple(
        (columns, rows) if swap else (rows, columns)
        for rows in dag.MMA_DAG_TILE_LADDER
        for columns in (dag.MMA_DAG_MIN_BN, *dag.MMA_DAG_TILE_LADDER)
        if products * dag.mma_dag_frag_regs(rows, columns, warps)
        <= dag.MMA_DAG_MAX_FRAG_REGS
    )


def _shared_loop_tile(
    facts: MatmulFacts, m: int, n: int, k: int, dense: tuple[int, int]
) -> tuple[int, int] | None:
    """Output sharing per product for a single loop over a common input."""
    if facts.rank != 2 or facts.shared_rhs is None or len(facts.products_per_loop) != 1:
        return None
    if facts.indexed_operand or (0, 0) in facts.member_strides:
        return None
    outputs = facts.output_strides
    if not _matrix_stores(facts):
        return None
    (count,) = facts.products_per_loop
    c = tcgen05_constants
    # transpose_dot_tiles moves a common B to the left, except when
    # one extent is below the MMA row floor or the schedule includes
    # pointwise nodes, e.g. out0 = acc * acc1, out1 = acc + acc1.
    swap = (
        facts.shared_rhs
        and facts.plain_products
        and not facts.combined_rows
        and min(m, n) >= c.TCGEN05_ONE_CTA_MIN_BLOCK_M
    )
    height, width = (n, m) if swap else (m, n)
    shared = facts.b_strides if facts.shared_rhs else facts.a_strides
    own = facts.a_strides if facts.shared_rhs else facts.b_strides
    members = facts.member_strides or ((own,) if own else ())
    # The K axis of the members, x[m, k] if they share w[k, n].
    k_axis = int(facts.shared_rhs)
    size = facts.dtype.itemsize
    if facts.combined_rows:
        # match_dual_b_pair needs matching weights and just one shared
        # matrix store. The swapped variant needs a persistent PID.
        if (
            count == 2
            and not any(outputs)
            and len(set(facts.member_strides)) <= 1
            and len(facts.combined_rows) == 1
            and dual_b.dual_b_row_aligned(facts.combined_rows[0])
        ):
            if (
                facts.shared_rhs
                and n <= c.TCGEN05_SWAP_AB_MAX_M
                and n not in c.TCGEN05_SWAP_AB_BLOCK_MS
            ):
                # A partial swapped tile is repaired to flat, leaving
                # scalar dot_acc updates.
                return None
            if (
                not facts.shared_rhs
                and n < strategies.dual_b_smem_columns(size)
                and any(s[0] != 1 for s in facts.member_strides)
            ):
                # An N-major w and u share a stage of 2 * bn columns. Each
                # half has to start a swizzle atom of 64 BF16 columns, and the
                # tile of a narrower output cannot (_dual_b_config_supported).
                return None
            return dense
    else:
        # _member_chains_have_tensor_maps requires one layout across
        # members. Inductor passes its destinations as arguments. Only
        # stacked members qualify since member-major needs fresh outputs.
        majors = {s[k_axis] == 1 for s in facts.member_strides}
        k_major = all(majors)
        if (
            # Narrowing an FP32 load prevents the members producer
            # from fetching the operands through 16-bit TensorMaps.
            # The warp DAG can stage the conversions on a flat grid.
            torch.float32 not in facts.member_dtypes
            and len(majors) <= 1
            # For x[:, 1:] @ w, x[:, 1:] @ v the common pitch or
            # either weight pitch can exclude the members producer.
            # Then its persistent grid is irrelevant: the MMA DAG can
            # load both fragments with threads instead of TensorMaps.
            and all(
                len(s) == 2 and search_plan._tma_strides_aligned(s, size)
                for s in (shared, *members)
                if s is not None
            )
            and all(len(dest) == 1 for dest in outputs)
            and not c.member_major_required(
                count, shared_rhs=facts.shared_rhs and not swap, k_major=k_major
            )
            and c.member_stack_has_tile(count, height, width, k_major=k_major)
        ):
            if search_plan.member_grid_supported(
                m,
                n,
                k,
                products=count,
                shared_rhs=facts.shared_rhs,
                num_sms=facts.sm_count,
            ):
                return dense
            # tcgen05 leaves the loop to the MMA DAG (_members_have_tile).
    # e.g. out0 = acc, out1 = acc1, out2 = acc1. The tensor-memory
    # DAG can still emit all stores with whole tiles. On an edge the
    # warp DAG predicates the loads and stores of its MMA fragments.
    region = _dag_tile(height, width, k)
    if region is not None:
        return (region[1], region[0]) if swap else region
    # The warp DAG loads x[m, 40] in packets of 16 bytes if its rows are a
    # multiple of that apart. For k = 36 the last packet would add
    #     x[y, 36:40] * w[36:40, col]
    # to the sums. Past row m or column n it only fills sums that no store
    # writes.
    for strides, axis in ((shared, 1 - k_axis), *((s, k_axis) for s in members)):
        if (
            strides
            and strides[axis] == 1
            and k * size % cute_mma_dag.move_granule_bytes(strides, size)
        ):
            return None
    fragment = cute_mma_dag.MMA_DAG_MIN_BM, cute_mma_dag.MMA_DAG_MIN_BN
    return (fragment[1], fragment[0]) if swap else fragment


def _tf32_dag_fits(facts: MatmulFacts, m: int, n: int, k: int) -> bool:
    """Whether the MMA DAG can load the inputs of a TF32 loop: K-major reads on
    both sides and whole warp fragments. A transposed activation or indirect row
    may lose it."""
    warp = cute_mma_dag
    if (
        facts.indexed_operand
        or len(facts.member_strides) != facts.products_per_loop[0]
        or m % warp.MMA_DAG_MIN_BM
        or n % warp.MMA_DAG_MIN_BN
        or k % warp.MMA_DAG_K_STEP
        or not _matrix_stores(facts)
    ):
        return False
    common = facts.b_strides if facts.shared_rhs else facts.a_strides
    member_k = int(bool(facts.shared_rhs))
    return (
        common is not None
        and common[1 - member_k] == 1
        and common[member_k] >= k
        and all(
            own[member_k] == 1 and own[1 - member_k] >= k
            for own in facts.member_strides
        )
    )


def _tf32_products(facts: MatmulFacts, m: int, n: int, k: int) -> MatmulPlan | None:
    """Compare standalone tcgen05 with the MMA DAG over the same loads."""
    warp = cute_mma_dag
    if (
        facts.major != 10
        or len(facts.products_per_loop) != 1
        or facts.shared_rhs is None
    ):
        return None
    # A loop that computes an operand also gets a plan where only register MMA
    # or scalar threads take it. The scheduler compares the two.
    fits = _tf32_dag_fits(facts, m, n, k)
    rejected = tcgen05_shape_rejected(m, n, k, facts.dtype, tf32=True)
    if (rejected or not fits) and not facts.transforms:
        return None
    size = facts.dtype.itemsize

    # The 16-bit estimate can use CTA pairs. Here we model one-CTA
    # TF32 seeds and their workspace exchange on a short grid.
    # The flat split-K seeds include a square tile even on a short grid
    # if each slice has enough K steps. Otherwise price a narrower N to
    # spread the independent dots over more SMs.
    c = tcgen05_constants
    dag = cute_mma_dag_tcgen05
    bm = max(
        (t for t in dag.TCGEN05_TILE_LADDER if t <= m),
        default=c.TCGEN05_ONE_CTA_MIN_BLOCK_M,
    )
    min_n = tcgen05_min_n(facts.dtype, tf32=True)
    widths = [t for t in dag.TCGEN05_N_LADDER if min_n <= t <= n]
    bn = max(widths, default=min_n)
    bk = min(dense_aligned_n.ONE_CTA_ALIGNED_N_BLOCK_KS)
    tiles = -(-m // bm) * -(-n // bn)
    splits: tuple[int, ...] = ()
    if tiles < facts.sm_count:
        # As in _split_k_seed_configs, the exchange needs a power of
        # two and each CTA must keep enough steps of the K loop.
        splits = tuple(
            split
            for split in c.TCGEN05_SPLIT_K_SEARCH_CHOICES
            if split > 1
            and split & (split - 1) == 0
            and -(-k // bk) // split >= c.TCGEN05_SPLIT_K_MIN_SLICE_K_TILES
        )
        if not splits:
            bn = max((t for t in widths if t < bn), default=bn)

    # In a single loop, independent stores use warp mma_tf32. A
    # derived value such as silu(acc) * acc1 can use the tcgen05
    # region emitter on whole tiles. Price the largest square warp
    # seed whose accumulators fit in the default fragment budget.
    count = facts.products_per_loop[0]
    region = _dag_tile(m, n, k) if facts.combined_rows else None
    side = max(
        (
            t
            for t in warp.MMA_DAG_TILE_LADDER
            if count * warp.mma_dag_frag_regs(t, t, warp.MMA_DAG_DEFAULT_WARPS)
            <= warp.MMA_DAG_MAX_FRAG_REGS
        ),
        default=None,
    )
    if side is None:
        return None
    shared = region or (min(m, side), min(n, side))
    return MatmulPlan(
        may_transpose=True,
        shared_k_loop=region == (bm, bn) and not splits,
        row_alignment=c.TCGEN05_TMA_ROW_ALIGN_BYTES // size,
        tile=MatmulTile(
            m,
            n,
            k,
            1,
            facts.sm_count,
            bm,
            bn,
            itemsize=size,
            ctas=1,
            k_splits=splits,
            loop_tile=shared,
            # A loop that also computes an operand, e.g. x + pos, is priced
            # like one of BF16 products, on this tile.
            register_tiles=(shared,) if facts.transforms else (),
            register_covers=fits and dag_covers(facts, k),
            scalar_prologue=rejected,
            warp_side=side,
            bk=bk,
            a_rows=bm,
            a_columns=bn,
            a_ctas=1,
        ),
    )


def matmul_plan(facts: MatmulFacts) -> MatmulPlan:
    sixteen_bit = dense_aligned_n_sixteen_bit(facts.dtype)
    native = sixteen_bit and facts.major == 10
    plan: dict[str, Any] = {
        "may_transpose": sixteen_bit or facts.tf32,
        "may_rewrite": native,
        "sm_count": facts.sm_count,
        "row_alignment": tcgen05_constants.TCGEN05_TMA_ROW_ALIGN_BYTES
        // facts.dtype.itemsize
        if native
        else 1,
    }
    m, n, k = facts.m, facts.n, facts.k
    if m is None or n is None or k is None:
        return MatmulPlan(**plan)
    if facts.major == 10 and facts.sm_count > 0:
        plan["transformed_dot"] = _transformed_dot(facts, m, n, k)
    a, b = facts.a_strides, facts.b_strides
    if (
        facts.rank == 2
        and facts.dtype == torch.float32
        and (not facts.tf32 or facts.shared_rhs is not None)
    ):
        if facts.tf32:
            shared_tf32 = _tf32_products(facts, m, n, k)
            if shared_tf32 is not None:
                return shared_tf32
        # Each IEEE dot alone can use the register-blocked SIMT GEMM.
        # With both updates in one loop
        #     acc = torch.addmm(acc, x, g)
        #     acc1 = torch.addmm(acc1, x, u)
        # analyze_cute_mma_node requires a dual-B or members match.
        # Neither accepts IEEE operands, leaving scalar reductions.
        if (
            not facts.tf32
            and facts.shared_rhs is not None
            and len(facts.member_strides) == sum(facts.products_per_loop)
        ):
            # In acc += x * g and acc1 += x * u, each output thread
            # loads x once and g and u separately.
            plan["scalar_issues"] = 1 + len(facts.member_strides)
        elif (
            not facts.tf32
            and len(facts.products_per_loop) > 1
            and all(q == 1 for q in facts.products_per_loop)
        ):
            # In two serial loops, each thread runs
            #     acc += a[y, r] * w[r, x]
            # before starting the second product. No other accumulator
            # can overlap these two loads and their dependent FMA.
            plan["scalar_issues"] = (2 + 1) * len(facts.products_per_loop)
        # tcgen05 takes no TF32 product of 16 columns. Alone, it runs on scalar
        # threads, where two of them can share a loop on register MMA.
        plan["shared_k_loop"] = (
            facts.tf32
            and len(facts.products_per_loop) == 1
            and tcgen05_shape_rejected(m, n, k, facts.dtype, tf32=True)
        )
    elif facts.tf32 and facts.rank == 3:
        # Alone, a batched product runs its K loop on tcgen05. No tensor core
        # lowering takes two of them in one loop:
        #     acc = torch.baddbmm(acc, x, w)
        #     acc1 = torch.baddbmm(acc1, x, v)
        plan["shared_k_loop"] = False
    if native:
        small_n = facts.rank == 2 and tcgen05_small_n_zero_fills(m, n, k, facts.dtype)
        # The tcgen05 pipeline streams K in tiles. A product too small for it
        # reads K whole, and the warp MMA DAG runs that dot in either dtype:
        #     tmp2 = torch.mm(in0[tile_y, :], in1[:, tile_x])
        #     tmp2 = hl.dot(in0[tile_y, :], in1[:, tile_x], out_dtype=torch.float32)
        # In a loop over tile_r of a K shorter than one MMA it would lose
        # that DAG and accumulate in the threads.
        single_tcgen05 = not tcgen05_shape_rejected(
            m, n, k, facts.dtype, small_n_supported=small_n
        )
        plan["keep_k_loop"] = single_tcgen05
        # out[y, x] = torch.where(y.index[:, None] < rows, acc, 0.)
        # needs coordinates the TensorSSA handler cannot supply. The
        # fragment epilogue can recover them for a batched store, but
        # a plain matrix would fall back to a warp MMA.
        plan["epilogue_coordinates"] = not single_tcgen05 or facts.rank != 2
        # A shifted TMA load is itself a prologue. The matcher can use
        # it for a plain dot but cannot combine it with a transform.
        # Use the same TensorMap test as the device matcher, including
        # the stride between matrices in a batch.
        itemsize = facts.dtype.itemsize
        direct = all(
            offset is not None
            and arg_signature.tensor_map_describes(
                offset * itemsize,
                ((s == 1, s * itemsize) for s in strides),
            )
            for strides, offset in ((a, facts.a_offset), (b, facts.b_offset))
            if strides is not None
        )
        # A small dot can use aligned rows without a tcgen05 K loop.
        # It can then pad its output instead of copying either input.
        if a is not None or b is not None:
            plan["direct_loads"] = direct
        # A product of [8, 7514, 104] and [8, 104, 8] accumulates scalars
        # even in a kernel of its own.
        narrow = facts.rank == 3 and batched_narrow_n_rejected(m, n, k, facts.dtype)
        if plan["keep_k_loop"] and not narrow and facts.sm_count > 0:
            # Price a dense pair or one CTA for a narrow product. Use the
            # same widths and edge padding as the orientation search.
            c = tcgen05_constants
            widths = c.TCGEN05_TWO_CTA_PAIR_BLOCK_NS
            paired = m >= c.TCGEN05_TWO_CTA_BLOCK_M and n >= min(widths)
            bm = c.TCGEN05_TWO_CTA_BLOCK_M if paired else c.TCGEN05_ONE_CTA_MAX_BLOCK_M
            if n >= min(widths):
                _, bn = search_plan._pair_tile_columns(n, widths)
            else:
                bn = search_plan.tcgen05_n_cover(n, facts.dtype)
            bk = dense_aligned_n.DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
            # The A transform in a plain 2-D product can span two
            # N subtiles and share the work across cooperating CTA pairs.
            # Price the same envelope the search can widen to.
            ctas = 2 if paired else 1
            pair = c.prologue_n_pair(m, n, k) if facts.rank == 2 and paired else None
            a_n, cluster_n = pair or (bn, 1)
            aux_load = _aligned(facts, facts.aux_stride or n, facts.aux_offset)
            min_side = min(tcgen05_constants.COLLECTIVE_M_SIZES)
            spans = (1, 1)
            if not direct:
                # For b = buf[:, ::2], fetch every other word of B per
                # 32 rows of A, bounding gaps by a sector per element.
                sector = search_plan.TCGEN05_L2_SECTOR_BYTES // itemsize

                def span(strides: tuple[int, ...] | None) -> int:
                    return max(1, min(sector, *strides[-2:])) if strides else 1

                spans = (span(a), span(b))
            # A thread-indexed operand loses the dense TMA tile but
            # can still share the inputs of a warp MMA instruction.
            if facts.indexed_operand:
                plan["operand_block"] = (
                    cute_mma_dag.MMA_DAG_MIN_BM,
                    cute_mma_dag.MMA_DAG_MIN_BN,
                )
            prologue_k = c.supports_unfixed_prologue_k(k)
            # x.bfloat16() @ w.bfloat16().T of fp32 x and w leaves the TMA
            # pipeline, also over whole tiles. So does relu(x) @ relu(w) for a w
            # of [K, N]. Its tiles copy both operands:
            #     cute.gemm(collective_mma, acc, a_smem, b_smem, acc)
            peers = facts.peer_inputs
            staged = peers is not None and (
                not facts.prologue_by_k
                or any(
                    source != facts.dtype for source in (*facts.prologue_inputs, *peers)
                )
            )
            clipped = False
            narrow = None
            if facts.indexed_operand:
                # w[idx[r], x] in a plain matrix keeps the warp fragments
                # of operand_block above. With another tensor in the epilogue,
                # e.g. residual[y, x] + acc, they need whole rows.
                row_tail = m % c.TCGEN05_ONE_CTA_MIN_BLOCK_M != 0
                clipped = facts.epilogue_load and row_tail
                if facts.rank == 2:
                    # A single fragment of 16 rows or columns has none to share
                    # the rows with. Every output then loads w[idx[r], x] itself.
                    covered = min(m, n) > cute_mma_dag.MMA_DAG_MIN_BM
                    if not covered:
                        plan["operand_block"] = (1, 1)
                else:
                    covered = not row_tail and (
                        not prologue_k or n % tcgen05_min_n(facts.dtype) == 0
                    )
            else:
                covered = not staged and search_plan.prologue_covers(
                    m,
                    n,
                    k,
                    facts.dtype,
                    batch=(facts.batch or 1) if facts.rank == 3 else None,
                    left=facts.prologue_left,
                    inputs=facts.prologue_inputs,
                    residual=facts.epilogue_load,
                    both=facts.peer_inputs is not None,
                    num_sms=facts.sm_count,
                    b_by_n=b is None or b[-2] == 1,
                    epilogue=facts.epilogue,
                    by_k=facts.prologue_by_k,
                )
                if prologue_k and not covered and not staged:
                    narrow = c.narrow_prologue_tile(m, n)
            # Without tcgen05 tiles, the ordinary lowering can still stage
            # a masked K tail for a warp MMA, e.g.
            #     b_smem[i] = cute.math.tanh(b[r, x])
            #     cute.gemm(collective_mma, acc, a, b_smem, acc)
            # Charge the smallest collective seed within the block bounds.
            collective = None
            if not covered and (staged or not prologue_k):
                rows, cols, depth = map(next_power_of_2, (m, n, k))
                collective = min(
                    (
                        (y, x)
                        for y, x, r in c.COLLECTIVE_SEED_TILES
                        if y <= rows and x <= cols and r <= depth
                    ),
                    default=None,
                )
                if (
                    collective is None
                    and staged
                    and k % search_plan.tcgen05_mma_k(facts.dtype) == 0
                ):
                    # Tiles of 16 rows or columns convert both in registers:
                    #     cute.gemm(warp_mma, acc_frag, a_frag, b_frag, acc_frag)
                    # Their warps share what a CTA reads.
                    collective = max(16, min(rows, 128)), max(16, min(cols, 64))
            loop_tile = None
            register_tiles: tuple[tuple[int, int], ...] = ()
            if (
                all(count == 1 for count in facts.products_per_loop)
                and next_power_of_2(min(m, n)) >= min_side
            ):
                # No tcgen05 pipeline takes a second K loop. For a @ w + b @ u
                # a warp stages both inputs of each product and runs
                #     cute.gemm(collective_mma, acc, a_smem, b_smem, acc)
                # over 32 columns: wider tiles lost all of 40 searches.
                # A loop with multiple unrelated updates falls back to scalar.
                # So does an output of 15 rows, whose tiles have at most 16.
                loop_tile = (min_side, min_side)
            if facts.rank != 2:
                plan["shared_k_loop"] = False
            elif facts.shared_rhs is not None:
                loop_tile = _shared_loop_tile(facts, m, n, k, (bm, bn))
                plan["shared_k_loop"] = not single_tcgen05 or loop_tile == (bm, bn)
            if facts.rank == 2 and len(facts.products_per_loop) == 1:
                fragment = cute_mma_dag.MMA_DAG_MIN_BM, cute_mma_dag.MMA_DAG_MIN_BN
                register_tiles = _register_tiles(
                    facts.products_per_loop[0], swap=loop_tile == fragment[::-1]
                )
            plan["tile"] = MatmulTile(
                m,
                n,
                k,
                facts.batch or 1,
                facts.sm_count,
                bm,
                bn,
                bk,
                ctas,
                facts.dtype.itemsize,
                # A producer warp can stage residual[tile_y, tile_x] on
                # edge tiles too. Its row stride and base must admit TMA.
                aux_load=aux_load,
                loop_tile=loop_tile,
                register_tiles=register_tiles,
                # 5 to 7 columns round up to that tile in any case.
                tma_columns=small_n and n <= 4,
                register_covers=dag_covers(facts, k),
                threads_store=any(
                    max(row, column) * size % c.TCGEN05_TMA_ROW_ALIGN_BYTES
                    for dest in facts.output_strides
                    for row, column, size in dest
                ),
                warp_side=min_side,
                input_spans=spans,
                idle_loop=(
                    # One column does not run on tcgen05 in any case.
                    _idle_loop(m, n, k, facts, pairs=ctas == 2)
                    if single_tcgen05 and n > 1
                    else None
                ),
                # Fitted on GB300 to 42 BF16 and FP16 products of 32 to 16384
                # rows. For x @ w.T + b with 1024x3072 outputs and K = 768,
                # storing gelu(y) and its gradient takes 14.3 us, against
                # 5.3 us for the dot and 4.5 us for a kernel of their own.
                epilogue_shares=EpilogueShares(
                    paired=0.8, small=0.15, clipped=0.08, compute=0.5, loaded=0.3
                ),
                # Keep the output tile fixed. The epilogue ring needs
                # whole tiles, but K can shrink to a single instruction.
                aux_epilogue=aux_load
                and m % bm == n % bn == 0
                and k % search_plan.tcgen05_mma_k(facts.dtype) == 0,
                # A narrow A transform can run on the N side of a
                # swapped dot, reading a[tile_y, tile_r] only across
                # its covering tile. The plain dot keeps its own bm.
                a_rows=min(bm, search_plan.tcgen05_n_cover(m, facts.dtype)),
                a_columns=a_n * cluster_n,
                a_ctas=ctas * cluster_n,
                # When the pointwise matcher cannot own K (e.g. an odd
                # tail), the ordinary kernel still owns both loads.
                operand_prologue=direct or not prologue_k,
                collective_prologue=collective,
                narrow_prologue=narrow,
                # No tcgen05 tile and no masked K tail fits. The product then
                # runs on scalar updates.
                scalar_prologue=collective is None
                and narrow is None
                and (clipped or not covered),
            )
        # Asked without the batch: however many small matrices a batch holds,
        # the stored product runs them.
        plan["whole_k"] = (
            facts.rank == 3
            and tcgen05_shape_rejected(m, n, k, facts.dtype)
            and n >= tcgen05_min_n(facts.dtype)
            and k <= SMALL_MATRIX_WHOLE_K_MAX
            and mma_dag_takes_row(k)
        )
    if facts.rank == 3:
        if plan.get("direct_loads") is False:
            plan["scalar_peer"] = _scalar_peer(facts, m, n, k)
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
    if "tile" not in plan and facts.major == 10:
        # A collective stages the scalar recipe into shared memory, e.g.
        #     if m < M and r < K:
        #         packet[lane] = cvt_f32_tf32(x[r, m] * y[m, r])
        #     cute.gemm(collective_mma, acc, a, b, acc)
        # It can mask partial tiles and mix row and column loads. No
        # common input pitch or TMA alignment is needed for this path.
        # Charge only the reuse within one instruction, as for the DAG.
        if facts.tf32 and min(m, n, k) >= min(tcgen05_constants.COLLECTIVE_M_SIZES):
            plan["operand_block"] = (
                cute_mma_dag.MMA_DAG_MIN_BM,
                cute_mma_dag.MMA_DAG_MIN_BN,
            )
        elif a is not None and b is not None and (sixteen_bit or facts.tf32):
            plan["operand_block"] = cute_mma_dag.operand_block(
                m, n, k, a, b, facts.dtype.itemsize
            )
    if a is not None and b is not None:
        (
            plan["transpose"],
            plan["plain_store_macs"],
            plan["transpose_macs"],
            plan["plain_grid_macs"],
        ) = _store_plan(facts, m, n, k, (a[0], a[1]), (b[0], b[1]), plan.get("tile"))
        # With one CTA, if both the dot and the residual need a
        # fallback load, a plain store does not recover a direct TMA
        # pipeline. Keep the orientation but leave that tie unpriced.
        # For example, with unaligned B and r rows we can keep
        #     out[y, x] = (acc + r[y, x]).to(torch.bfloat16)
        # without moving the add to a separate row sum.
        tile = plan.get("tile")
        if (
            tile is not None
            and tile.ctas == 1
            and not tile.aux_load
            and not plan["direct_loads"]
        ):
            plan["plain_store_macs"] = None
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
            # If pad_mm already writes a dense B, a K-major copy can
            # split a TMA row across an extra L2 sector. For example,
            # in1[tile_r, tile_x] on K-major B[40, 1056] has an
            # 80-byte pitch. A 32-element bf16 load touches three
            # sectors on odd rows and two on even rows. N-major
            # rows start aligned when their pitch is a sector multiple.
            # A final partial tile touches the same number of sectors
            # from either start. Count full tiles at a representative
            # power-of-two depth that fits K. Charge one pass over B
            # for losing coalescing in the copy. Check the pair width
            # even on grids too small to pay for another copy.
            sector = search_plan.TCGEN05_L2_SECTOR_BYTES
            pitch = k * facts.dtype.itemsize
            if (
                tile is not None
                and not plan["transpose"]
                and b[-1] == 1
                and b[-2] * facts.dtype.itemsize % sector == 0
                and pitch % sector == sector // 2
                and search_plan.tcgen05_k_major_b_width(n, facts.dtype) is None
            ):
                full_tiles = k // prev_power_of_2(k, tile.bk)
                reads = cdiv(m, tile.bm) * full_tiles
                plan["prefer_n_major_b"] = reads * (sector // 2) > pitch
    if (
        facts.padding_split_k is not None
        and native
        and plan.get("direct_loads")
        and "tile" in plan
    ):
        # Estimate one wave at the representative single-CTA width.
        # A pair or a cluster can divide that work among several SMs.
        # After a transpose the padded rows are the search's columns.
        rows, cols = (n, m) if plan["transpose"] else (m, n)
        ctas = 2 if surface.paired_pipeline_full_tiles(rows, cols, k) else 1
        if facts.padding_split_k:
            for _, _, _, splits in seeds.one_cta_cluster_split_tiles(
                rows,
                cols,
                k,
                num_sms=facts.sm_count,
                capability=facts.capability,
                choices=tcgen05_constants.TCGEN05_SPLIT_K_SEARCH_CHOICES,
                tma_store=True,
            ):
                ctas = max(ctas, splits)
        width = tcgen05_constants.TCGEN05_ONE_CTA_MAX_BLOCK_M
        columns = min(width, search_plan.tcgen05_n_cover(cols, facts.dtype))
        wave = facts.sm_count * width * columns // ctas
        plan["padding_macs"] = max(m * n, wave) * k
    plan["stage"] = (
        _staged_row_stride(facts, k, 0, m * k, a, facts.a_offset),
        _staged_row_stride(facts, k, 1, k * n, b, facts.b_offset),
    )
    if (
        facts.rank == 2
        and plan.get("direct_loads") is False
        and plan["stage"] == (None, None)
    ):
        plan["scalar_peer"] = _scalar_peer(facts, m, n, k)
    if facts.rank == 2 and native:
        plan["tile_loads"] = _tile_loads(facts, m, n, k)
    if (
        facts.rank == 2
        and facts.tf32
        and facts.major == 10
        and not tcgen05_shape_rejected(m, n, k, facts.dtype, tf32=True)
    ):
        # TMA loads whole 16-byte rows of a TF32 operand, too.
        plan["tile_loads"] = _tile_loads(facts, m, n, k)
        plan["row_alignment"] = (
            tcgen05_constants.TCGEN05_TMA_ROW_ALIGN_BYTES // facts.dtype.itemsize
        )
    return MatmulPlan(**plan)


def _transformed_dot(facts: MatmulFacts, m: int, n: int, k: int) -> str | None:
    """How an fp32 dot runs once an operand is transformed in its K loop, where
    the plain dot is faster."""
    if facts.dtype != torch.float32:
        return None
    if not facts.tf32:
        # With a loop over K, the plain dot stages both tiles in shared
        # memory (simt_gemm). With relu(in0[tile_y, tile_r]) each output
        # has a K loop of its own, which loads both operands from global
        # memory. The outputs of a batch always do. A vector reads the
        # matrix once in either loop.
        if k <= WHOLE_K_MAX or min(m, n) == 1:
            return None
        return "loads" if facts.rank == 2 else "waits"
    if min(m, n) < cute_mma_dag.MMA_DAG_MIN_BN:
        return None
    if k <= WHOLE_K_MAX:
        # The plain dot loads both rows into shared memory for a warp
        # MMA, with zeros after a K of 4 or 12. A transform keeps its row
        # in registers, leaving
        #     torch.mm(torch.relu(in0[tile_y, :]), in1[:, tile_x])
        #     torch.mm(in0[tile_y, :] * in1[tile_y, :], in2[:, tile_x])
        # to scalar FMAs.
        return "scalar"
    if facts.rank != 2:
        return None
    # With a loop over K, a warp MMA can stage relu(in0[tile_y, tile_r]).
    # The tcgen05 pipeline loads aligned rows, or a copy of a large operand
    # (stage_aligned_operands), and it cannot load aligned columns of A.
    a = facts.a_strides
    if a is None or tcgen05_shape_rejected(m, n, k, facts.dtype):
        return None
    if a[1] != 1 and _tma_aligned_rows(facts, a):
        return None
    return "staged" if _tile_loads(facts, m, n, k) else None


def _tma_aligned_rows(facts: MatmulFacts, strides: tuple[int, ...]) -> bool:
    return search_plan._tma_strides_aligned(
        (strides[0], strides[1]), facts.dtype.itemsize
    )


def _tile_loads(facts: MatmulFacts, m: int, n: int, k: int) -> bool:
    """Can a tcgen05 kernel load the given operands of a plain dot through TMA, from
    an aligned copy where they are large (stage_aligned_operands)?"""
    return all(
        _tma_aligned_rows(facts, strides)
        or (0 not in strides and stage_aligned_operands.stages_by_default(rows * k))
        for strides, rows in ((facts.a_strides, m), (facts.b_strides, n))
        if strides is not None
    )


def _scalar_peer(facts: MatmulFacts, m: int, n: int, k: int) -> bool:
    """Would a plain dot still need thread loads for the known peer?"""
    a, b = facts.a_strides, facts.b_strides
    if a is not None and b is None:
        sizes, strides = (m, k), a[-2:]
    elif b is not None and a is None:
        sizes, strides = (k, n), b[-2:]
    else:
        return False
    # A plain dot can use shifted TMA on aligned rows, e.g.
    # in0[tile_y, tile_r] starting one element into the allocation.
    if len(strides) != 2 or search_plan._tma_strides_aligned(
        (strides[0], strides[1]), facts.dtype.itemsize
    ):
        return False
    return 0 in strides or not stage_aligned_operands.stages_by_default(
        sizes[0] * sizes[1]
    )


def _store_plan(
    facts: MatmulFacts,
    m: int,
    n: int,
    k: int,
    a: tuple[int, int],
    b: tuple[int, int],
    tile: MatmulTile | None,
) -> tuple[bool, float | None, float | None, float | None]:
    """Whether to transpose the dot, and the equivalent multiply-adds saved
    by moving a residual out of the dot, by the transposed grid, and by the
    best plain grid alone."""
    if facts.major != 10:
        return False, None, None, None
    rule_args: dict[str, Any] = {
        "a_strides": a,
        "b_strides": b,
        "num_sms": facts.sm_count,
    }
    if facts.tf32:
        return (
            tcgen05_transposes_wide_tf32_product(m, n, k, facts.dtype, **rule_args),
            None,
            None,
            None,
        )
    if not dense_aligned_n_sixteen_bit(facts.dtype):
        return False, None, None, None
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
        return True, None, None, None
    b_k_major = b[-2] == 1
    if a[-1] != 1 or not (b_k_major or b[-1] == 1):
        return False, None, None, None
    pair = transposed_pair_tile_orientation(
        m,
        n,
        k,
        sm_pairs=facts.sm_count // 2,
        b_n_major=not b_k_major,
        column_major_aux=facts.column_major_aux,
    )
    saved = pair.plain_store_macs
    # Skinny, deep and short grids over an N-major b are not modeled. A store
    # of acc + r loses the same narrow pairs there as over a K-major one.
    grid = (
        saved
        or transposed_pair_tile_orientation(
            m, n, k, sm_pairs=facts.sm_count // 2
        ).plain_store_macs
    )
    if facts.aux_stride is not None and tile is not None and not tile.aux_epilogue:
        # The warp MMA tiles M in 16-row steps. A masked tcgen05
        # epilogue need not be masked on the warp grid.
        if (
            cute_warp_mma_gemm.warp_mma_admission_reason(
                static_m=m,
                static_n=n,
                static_k=k,
                leading=1,
                dtype=facts.dtype,
                lhs_major="row",
                rhs_major="col" if b_k_major else "row",
                num_sms=facts.sm_count,
                lhs_strides=a,
                rhs_strides=b,
            )
            is None
        ):
            return pair.transposes, None, pair.transposed_macs, grid
        # The producer can overlap a masked load with the next tile.
        # Price the exposed tail as one pipeline fill/drain, not one
        # per wave. Use the larger of this and the change of grid
        # since that already prices the pipeline on each wave.
        fixed = (
            dense_aligned_n.PAIR_TILE_FIXED_WORK
            * (facts.sm_count // 2)
            * tcgen05_constants.TCGEN05_TWO_CTA_BLOCK_M
            * dense_aligned_n.DENSE_ALIGNED_N_SIXTEEN_BIT_BLOCK_K
        )
        saved = max(saved, fixed)
    return pair.transposes, saved, pair.transposed_macs, grid


def _aligned(facts: MatmulFacts, row_stride: int, offset: int | None) -> bool:
    itemsize = facts.dtype.itemsize
    align = tcgen05_constants.TCGEN05_TMA_ROW_ALIGN_BYTES
    return (
        search_plan._tma_strides_aligned((row_stride, 1), itemsize)
        and ((offset or 0) * itemsize) % align == 0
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
        or (
            not stage_aligned_operands.stages_by_default(numel)
            and not facts.aligned_peer
        )
        or _aligned(facts, strides[1 - k_dim], offset)
    ):
        return None
    # Both operands must support the same TMA pipeline. With only one
    # aligned, each runs a scalar loop copying in0[_gm, _gk] into sA
    # or in1[_gk, _gn] into sB. Finish the pair with the minimum pitch.
    align = (
        tcgen05_constants.TCGEN05_TMA_ROW_ALIGN_BYTES
        if facts.aligned_peer
        else STAGED_ALIGNMENT_BYTES
    ) // facts.dtype.itemsize
    return -(-k // align) * align
