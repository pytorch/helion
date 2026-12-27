from __future__ import annotations

import copy
import dataclasses
import functools
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import cast
from unittest.mock import patch
import weakref

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor.choices import FusionScore
from torch._inductor.choices import InductorChoices
from torch._inductor.choices import Sortable
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.custom_graph_pass import CustomSchedulerPass
from torch._inductor.dependencies import MemoryDep
from torch._inductor.ir import REDUCTION_COMBINE_FN
from torch._inductor.ir import BaseView
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import FlexibleLayout
from torch._inductor.ir import InputBuffer
from torch._inductor.ir import MultiOutputReduction
from torch._inductor.ir import MutableBox
from torch._inductor.ir import Pointwise
from torch._inductor.ir import Reduction
from torch._inductor.ir import ReinterpretView
from torch._inductor.ir import StorageBox
from torch._inductor.ir import TensorBox
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import OutputNode
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.scheduler import refresh_group_node_dependencies
from torch._inductor.sizevars import join_dimensions
from torch._inductor.utils import decompose_index
from torch._inductor.utils import is_view
from torch._inductor.utils import sympy_product
from torch._inductor.utils import sympy_subs
from torch._inductor.virtualized import V
from torch.fx.operator_schemas import normalize_function
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Identity

from .._compiler.backend import Backend
from .._compiler.backend_registry import get_backend
from .._compiler.inductor_matmul import MatmulFacts
from .._compiler.inductor_matmul import MatmulPlan
from .._compiler.inductor_matmul import MatmulTile
from .._compiler.inductor_matmul import matmul_rates
from .._compiler.metal._constants import MAX_THREADS_PER_THREADGROUP
from . import config
from .codegen.kernel import MATMUL_WELFORD
from .codegen.kernel import ONE_TRIP_PACKET_BYTES
from .codegen.kernel import PARTS_KEPT_WHOLE
from .codegen.kernel import RDIM_SEGMENT_MIN
from .codegen.kernel import RDIM_SEGMENTS_MAX
from .codegen.kernel import SPLIT_LAYOUT
from .codegen.kernel import UNROLL_RUNS_MAX
from .codegen.kernel import HelionKernel
from .codegen.kernel import accumulator_dtype
from .codegen.kernel import binade_sums_exact
from .codegen.kernel import kept_whole
from .codegen.kernel import matmul_welford_stage
from .codegen.kernel import partial_is_result
from .codegen.tiling import REDUCTION_RUNS_MAX
from .codegen.tiling import UNROLLED_RDIM_MAX
from .column_groups import column_lanes
from .column_groups import column_work
from .column_groups import contiguous_product
from .column_groups import group_width
from .column_groups import local_column_reads
from .column_groups import private_buffers
from .support import HALF_DTYPES
from .support import MATMUL_DTYPES
from .support import MIX_ORDER_FINISHES
from .support import MIX_ORDER_REDUCTION
from .support import TOPK_REDUCTIONS
from .support import dot_layouts
from .support import factory_names_rdim
from .support import is_native_matmul
from .support import mix_order_split
from .support import native_matmul_enabled
from .support import python_wrapper
from .support import rank_node
from .support import rounded_dot
from .support import split_readers

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch._inductor.codegen.simd import SIMDScheduling
    from torch._inductor.ir import IRNode
    from torch._inductor.loop_body import LoopBody
    from torch._inductor.scheduler import Scheduler


# The reductions that keep Triton's rule for a persistent rdim
# (should_use_persistent_reduction()): a matmul's dot, whose K loop accumulates
# into acc, and those whose loop over tile_r reads each rdim once, combining as
# it goes, where the rdim written as one block reduces it twice (an argmax's
# max, then the first index of it: HelionKernel.arg_reduce()).
LOOPED_REDUCTIONS = OrderedSet(
    [
        "dot",
        "welford_reduce",
        "welford_combine",
        "online_softmax_reduce",
        "argmax",
        "argmin",
    ]
)

# The reductions of a matrix product whose tiles write partial results that a
# second kernel folds (HelionChoices.matmul_reduction()), and the ATen
# operators that lower to one of them.
MATRIX_FOLDS = ("sum", "max", "min")
MATMULS = OrderedSet(
    [
        torch.ops.aten.mm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.addmm.default,
        torch.ops.aten.baddbmm.default,
    ]
)
MATRIX_REDUCTIONS = OrderedSet(
    [
        torch.ops.aten.sum.dim_IntList,
        torch.ops.aten.mean.dim,
        torch.ops.aten.amax.default,
        torch.ops.aten.amin.default,
        torch.ops.aten.max.dim,
        torch.ops.aten.min.dim,
    ]
)

# The longest rdim of an online-softmax reduction that the CuTe backend reads as
# one block all the same: its max and its sum of exps each pass over an rdim the
# autotuner can keep in registers (cute_reduction_reloads), or in a cluster's.
# The loop reads the rdim again for softmax(x, -1). For logsumexp(x, -1) it reads
# it once, but merges the max and the sum of every chunk: 19.7 us over [1024,
# 32768] bf16 on GB300, and 14.5 as one block. Rdims of 262144 are the longest
# measured faster so.
PERSISTENT_SOFTMAX_RDIM = 2**18
# The same for an rdim of an odd number of elements (holds_softmax_row()).
UNPACKED_SOFTMAX_RDIM = 2**14
# Instructions per element of the online softmax of a row and the maximum
# that selects a target (max, subtract, exp, sum, compare, select, max): in a
# kernel of their own, and in the epilogue of the matmul that computes the
# row (HelionChoices.softmax_epilogue_pays()). Fitted on GB300 to 26 products
# of 2 to 34 million elements with K from 160 to 2048.
SOFTMAX_ROW_OPS = 12
SOFTMAX_EPILOGUE_OPS = 14
# The epilogue of a kernel that stores several results runs at this part of the
# rate of a kernel that only reads the product.
SOFTMAX_EPILOGUE_SHARE = 0.5
# The threads of a CTA, which one block of a softmax row spreads over.
CTA_THREADS = 1024
# The same for a Welford reduction in a kernel that reads each rdim again after
# it (rereads_rdim()), as a LayerNorm's var_mean before the pass
# that normalizes each element: one block computes the mean, then the sum of
# squared deviations from it and the normalized values, each over an rdim the
# autotuner can keep in registers, where the loop reads the rdim twice (its
# Welford pass, then the normalize pass). A LayerNorm with dropout over rdims
# of 1536 ([4096, 1536] bf16, its RNG draws in the normalize pass) took half
# the time of the loop (GB300).
PERSISTENT_WELFORD_RDIM = 2**18
# The longest rdim stock Inductor's persistent kernel takes under
# config.triton.multi_kernel, as better-benchmark's inductor_cdmk compiles it:
# InductorChoices.should_use_persistent_reduction()'s threshold (1024 elements
# for a ReductionHint.INNER reduction, 64 otherwise), which multi_kernel raises
# 16-fold (stock_persistent_variant() asks that rule of a kernel's features;
# HelionChoices.parts_stay_persistent() asks it while lowering, where only the
# split's inner_reduction is known).
STOCK_PERSISTENT_RDIM = {"inner": 1024 * 16, "other": 64 * 16}


def rereads_rdim(features: SIMDKernelFeatures, reduction_type: str) -> bool:
    """Whether a kernel with a reduction of ``reduction_type`` (a Welford
    reduction, say) reads each rdim again after it: another reduction over the
    rdim or a value of each element of it that depends on the reduction's
    results, as a LayerNorm's normalized values. Its loop then reads the rdim
    twice, where one block reads it once. A kernel that only reduces the rdim,
    as var_mean(x, -1), reads it once either way. So does one that also writes
    a value of each element the reduction's results do not reach, as y = x * 2
    beside the variance of y: the loop writes it in the pass that reduces the
    rdim."""
    total = sympy.Mul(features.numel, features.reduction_numel)
    nodes = features.scheduler_nodes()
    # The buffers the reduction's results reach, in kernel order: its own, then
    # those of the nodes that read one of them.
    reached = OrderedSet(
        name
        for node in nodes
        if isinstance(node.node, ComputedBuffer)
        and node.node.get_reduction_type() == reduction_type
        for name in node.get_buffer_names()
    )
    for node in nodes:
        if not isinstance(node.node, ComputedBuffer) or not any(
            dep.name in reached for dep in node.read_writes.reads
        ):
            continue
        if node.is_reduction() or V.graph.sizevars.statically_known_equals(
            sympy_product(node.get_ranges()[0]), total
        ):
            return True
        reached.update(node.get_buffer_names())
    return False


def holds_softmax_row(rdim: sympy.Expr) -> bool:
    """Whether one block should compute the max of a row and its sum of exps.

    The second pass needs the row again, and 1024 threads can hold it. Rows of
    50257 logits start at odd addresses, where no packet loads two of them:

        load = in0[row, col].load() if col < 50257 else 0
        cache[i] = load

    Each value takes a register of its own then, 50 a thread, and a second CTA
    does not fit on the SM. A loop with a few threads per row holds nothing.
    """
    sizevars = V.graph.sizevars
    return sizevars.statically_known_multiple_of(
        rdim, 2
    ) or sizevars.statically_known_leq(rdim, UNPACKED_SOFTMAX_RDIM)


def combines_softmax_chunks(features: SIMDKernelFeatures) -> bool:
    """Whether the kernel computes the statistics of chunks of rows, which a
    second online softmax combines. Inductor splits a few long rows:

        for tile_y, tile_x in hl.tile([501, 257]):
            for tile_r in hl.tile(256):
                tmp0 = in0[tile_y, tile_r, tile_x]

    holds_softmax_row() spreads one row over the threads of a CTA. A chunk of
    at most CTA_THREADS elements leaves them to the 128757 chunks instead, and
    each thread of the block holds its whole chunk of 256: 41.7 instead of
    32.1 us for the cross entropy of [257, 128256] FP32 logits in columns on a
    GB300, and 26.3 instead of 21.4 for 393 chunks of 128 of 512 rows of 50257
    in BF16. Chunks of 65536 of 256 rows of 131072 stay one block (17.3 us, a
    loop 25.3). The first kernel of every other split reduction loops (its
    _split_size). OnlineSoftmaxReduction.create_multilayer() sets none, so ask
    its readers.
    """
    for node in features.scheduler_nodes():
        if not (
            isinstance(node.node, ComputedBuffer)
            and node.node.get_reduction_type() == "online_softmax_reduce"
        ):
            continue
        for output in node.get_outputs():
            for user in output.users:
                reader = user.node
                if (
                    isinstance(reader, SchedulerNode)
                    and isinstance(reader.node, ComputedBuffer)
                    and reader.node.get_reduction_type() == "online_softmax_reduce"
                ):
                    return True
    return False


def rereads_one_pass_rdim(features: SIMDKernelFeatures) -> bool:
    """Whether a kernel of sums, maxes and the like, none in LOOPED_REDUCTIONS
    or split, reads its rdim again after a reduction over it (rereads_rdim())
    and the rdim fits one pass of a Metal threadgroup, one element a thread
    (MAX_THREADS_PER_THREADGROUP). Triton's rule loops such a kernel above 64
    elements unless its reduction hint is INNER, and the loop stores each
    value its second pass reads: T5's attention backward, whose position bias
    is read with a stride along the rdim, wrote the softmax backward's fp32
    [8, 8, 1024, 1024] product in the first pass and read it in the second,
    256 MiB each way. One block keeps it in registers. A longer rdim keeps the
    loop, the form the Metal backend's heuristics seed and default (one row
    per threadgroup, counted scans)."""
    if not V.graph.sizevars.statically_known_leq(
        features.reduction_numel, MAX_THREADS_PER_THREADGROUP
    ):
        return False
    types = OrderedSet[str]()
    for node in features.scheduler_nodes():
        if not isinstance(node.node, ComputedBuffer):
            continue
        if node.node._split_size is not None:
            return False
        if (reduction_type := node.node.get_reduction_type()) is not None:
            types.add(reduction_type)
    return (
        bool(types)
        and not any(t in LOOPED_REDUCTIONS for t in types)
        and any(rereads_rdim(features, t) for t in types)
    )


# The shortest contiguous run a split reduction's chunk is made of
# (HelionChoices.layout_split()): over fewer values, the first kernel's
# partials cost about what its reductions over r do.
MIN_SPLIT_RUN = 32
# The fewest values a reduction that Inductor would not split reads for
# HelionChoices.layout_split() to split it all the same, which adds a kernel
# and a workspace: var_mean_42fad's NCHW [32, 128, 28, 28], 3.2M values, went
# from 0.20x to 0.88x of inductor_cd split, and a BatchNorm over [2, 64, 8,
# 8], 8192 values, keeps its one kernel, whose launch the second's would
# double.
MIN_LAYOUT_SPLIT_VALUES = 2**20
# Below WIDE_LAYOUT_SPLIT_VALUES values, the layout split under the CuTe
# backend also needs an rdim longer than MAX_UNSPLIT_RDIM
# (layout_split_pays()): the unsplit kernel
# reduces each output in one CTA, which reads a short rdim faster than the
# split's two kernels and launch, and a long one slower (it then also has
# fewer than 256 outputs to spread over the SMs). BatchNorms in training
# over NCHW bf16 on a GB300 (full autotune, trace timer, unsplit vs split):
# rdims of 1568-6144 over 192-1024 channels 0.68-0.86x the split's time
# ([8, 1024, 14, 14] 6.19 vs 7.36 us, [96, 256, 8, 8] 5.26 vs 7.44, [8, 640,
# 16, 16] 3.94 vs 5.81); rdims of 9408-32768 over 32-160 channels mostly
# 1.25-2.2x ([16, 96, 28, 28] 10.25 vs 6.44, [128, 32, 16, 16] 14.35 vs
# 6.67), two of seven searches drawing a faster unsplit config; from 2.3M
# values the split wins ([18, 512, 16, 16] 10.06 vs 7.58). For BatchNorms
# in training these figures are out of date: batch_norm_stays_whole() now
# keeps them whole below WHOLE_BATCH_NORM_VALUES, and [18, 512, 16, 16]
# (with its running statistics, a residual and a ReLU) reads 4.03 us with
# its one kernel against 7.35 split.
WIDE_LAYOUT_SPLIT_VALUES = 2**21
MAX_UNSPLIT_RDIM = 8192
# Under the CuTe backend, a BatchNorm in training keeps its one kernel where
# layout_split_pays() would split it (batch_norm_stays_whole()), below
# WHOLE_BATCH_NORM_VALUES values over at most WHOLE_BATCH_NORM_OUTPUTS
# channels: since the measurements above, its one kernel, which loops over
# the rdim, has become faster than the split's three kernels. Both bounds
# come from 24 train points of the better-benchmark corpus, BatchNorms in
# training over NCHW bf16 on a GB300 (full autotune, trace timer, median of
# 3 processes; the one kernel's time over the split's):
#
#   values  channels  shape: one / split
#   1.0M    32        [128, 32, 16, 16]: 0.69 and 0.91 (two graphs)
#   1.8M    72        [32, 72, 28, 28]: 0.60
#   2.9M    116       [128, 116, 14, 14]: 0.63
#   3.1M    128       [96, 128, 16, 16]: 0.57
#   3.2M    128, 512  [32, 128, 28, 28]: 0.61, [32, 512, 14, 14]: 0.53
#   3.2M    2048      [32, 2048, 7, 7]: 1.05
#   3.6M    192, 576  [96, 192, 14, 14]: 0.79, [32, 576, 14, 14]: 0.53
#   4.5M    960       [96, 960, 7, 7]: 0.88
#   5.8M    232       [128, 232, 14, 14]: 0.89
#   6.4M    256-1024  [32, 256, 28, 28]: 0.81, [128, 256, 14, 14]: 0.84,
#                     [32, 1024, 14, 14]: 0.68
#   7.2M    384       [96, 384, 14, 14]: 0.90
#   12.8M   512-2048  [128, 512, 14, 14]: 1.02, [32, 512, 28, 28]: 0.96,
#                     [128, 2048, 7, 7]: 1.45
#   25.7M   1024      [128, 1024, 14, 14]: 1.30
#   51.4M   512       [128, 512, 28, 28]: 1.15
#
# [32, 512, 14, 14]'s one kernel (4.70 us) is also faster than stock
# Inductor's persistent kernel (4.74). The values bound falls between 7.2M,
# where every point but the 2048-channel one wins, and 12.8M, where the
# advantage is gone. The outputs bound rests on one point, [32, 2048, 7, 7],
# against 0.68 at 1024 channels and 0.88 at 960: a conservative edge. A
# BatchNorm over a cat (2.45) and two sums (2.32, 1.09) keep the split. A
# BatchNorm backward's sums (gradient_sum_of_normalize()) take the same
# bounds on the evidence of NCHW bf16 points of 2.1M-4.2M values (128 images
# of 16 x 16 over 64-128 channels), whose one kernel ran 6-30% faster than
# the split (GB300); past that the bounds are the forward's.
WHOLE_BATCH_NORM_VALUES = 2**23
WHOLE_BATCH_NORM_OUTPUTS = 1024
# The fewest channels per SM for which a BatchNorm in training whose channel
# one trip cannot hold keeps its persistent kernel (fills_the_sms()). That
# kernel puts each channel on one CTA, and past ONE_TRIP_PACKET_BYTES its runs
# unroll into a block that holds the whole channel in registers
# (one_trip_runs()): each CTA runs alone on its SM, its loads, block sums and
# stores one after the other, where the layout split spreads N x C runs over
# the SMs. A bf16 [8, 256, 56, 56] with a residual, 256 channels (1.7 per SM)
# of 25088 values on the 152 SMs of a GB300, read 9.4 us in its one kernel
# where the split's three kernels took 8.0 to 8.5 us (11.9 against 11.3 us for
# the graph; better-benchmark's var_mean_0c1c9fc832f4_39fb619f, each at its
# searched configs). The bound is that point's side of 2 channels per SM: no
# train point of the corpus has a channel one trip cannot hold at more, and
# where it is unmeasured, at 2 channels per SM or more, the one kernel the
# earlier rules chose stays.
PERSISTENT_CHANNELS_PER_SM = 2
# The Welfords HelionKernel reads by runs when it is persistent and unrolls them
# (HelionKernel.rdim_runs(), unroll_runs()).
WELFORD_RUN_REDUCTIONS = OrderedSet([torch.ops.aten.var_mean])
# The reductions HelionKernel reads as a tile of their runs (rdim_runs()):
# those whose partials of the runs combine as their blocks' do.
RUN_REDUCTIONS = OrderedSet(
    [
        torch.ops.aten.sum,
        torch.ops.aten.mean,
        torch.ops.aten.prod,
        torch.ops.aten.amax,
        torch.ops.aten.amin,
        torch.ops.aten.any,
    ]
)

# The most chunks a layout split takes where no count of them is within a
# factor of 2 of Inductor's split, as a multiple of that split
# (HelionChoices.split_runs()): the reduction over the partials, which
# Inductor does not split again (create_multilayer_helper()), reads that many
# per output.
MAX_SPLIT_RUNS_OVERSHOOT = 16


def contiguous_run(value: torch.Tensor, dims: Sequence[int], *, stride: int = 1) -> int:
    """The number of values in `value`'s last reduced `dims`, by dim index,
    that are one contiguous run of memory: H and W, 3136 values, of an NCHW
    [32, 256, 56, 56] reduced over N, H and W; 1 when the last reduced dim
    is not the innermost of memory, as NHWC's C, or of a permuted layout
    whose dims are not in memory order (x.transpose(2, 3)), which then keeps
    Inductor's split. Dims of size 1 do not count. For a column reduction,
    start with the contiguous row of `stride` values kept by the reduction."""
    run = stride
    for dim in sorted({d % value.dim() for d in dims}, reverse=True):
        if value.shape[dim] == 1:
            continue
        if value.stride(dim) != run:
            break
        run *= value.shape[dim]
    return run


def matmul_welford_parts(
    x: torch.fx.Node,
    value: torch.Tensor,
    dims: Sequence[int],
    rows: int,
    columns: int,
    split: int,
) -> int | None:
    """Split a tall matmul's column statistics into two persistent reductions.

    For [65536, 256] the first reads in0[tile_y, :, tile_x] over 256
    rows and the second in0[:, tile_x] over 256 partials. Inductor's
    recursive split takes three kernels over 128, 128 and 4 rows.
    """
    if (
        value.dtype != torch.float32
        or len(dims) + 1 != value.ndim
        or (columns, 1) not in zip(value.shape, value.stride(), strict=True)
        or contiguous_run(value, dims, stride=columns) != value.numel()
    ):
        return None
    # Views and casts of the matmul may feed the reduction. Codegen
    # keeps the casts and the guarded mean of a layout split.
    while isinstance(x.target, torch._ops.OpOverload) and (
        x.target.is_view or x.target in CONVERSIONS
    ):
        source = x.all_input_nodes[0]
        # A bitcast can reinterpret pairs of BF16 values as full FP32.
        if x.target.is_view:
            before, after = source.meta.get("val"), x.meta.get("val")
            if (
                not isinstance(before, torch.Tensor)
                or not isinstance(after, torch.Tensor)
                or before.dtype != after.dtype
            ):
                return None
        x = source
    if x.target not in (
        torch.ops.aten.mm.default,
        torch.ops.aten.bmm.default,
        torch.ops.aten.addmm.default,
    ):
        return None
    if not isinstance(product := x.meta.get("val"), torch.Tensor):
        return None
    # Balance the two reductions. For 25088 rows, groups of 256
    # produce 98 partials. For 6272 rows, groups of 128 produce 49.
    # A power-of-two divisor gives every group equal weight and an
    # exact scale for its mean. Rounding the mean of a constant column
    # can otherwise make (x - mean) ** 2 overflow.
    # For a wide output the fold can be smaller than the square
    # root. Grow the first group to fit Inductor's partials budget.
    target = next_power_of_2(max(math.isqrt(rows - 1) + 1, (rows + split - 1) // split))
    # [4096, 2048] takes groups of 128 rows from Inductor's split of 32
    # (ceil(4096 / 32); the square root alone would give 64):
    #     for tile_y, tile_x in hl.tile([32, 2048]):
    #         tmp0 = in0[tile_y, :, tile_x]
    # Over a matrix of this size 16 groups fill the SMs as well, and the
    # fold reads half as many partials. The variance took 9.4 us, not 11.4.
    if rows >= 16 * 256 and rows * columns >= 2**22:
        target = max(target, 256)
    group = math.gcd(rows, target)
    parts = rows // group
    if (
        1 < group <= UNROLLED_RDIM_MAX
        and 1 < parts <= min(split, UNROLLED_RDIM_MAX)
        and binade_sums_exact(product.dtype, group)
    ):
        return parts
    return None


def _backend() -> Backend | None:
    """The backend whose kernels helion.inductor emits (config.backend), if it
    plans matmuls (overrides Backend.inductor_matmul_plan)."""
    backend = get_backend(config.backend)
    if type(backend).inductor_matmul_plan is Backend.inductor_matmul_plan:
        return None
    return backend


def _tf32(dtype: torch.dtype) -> bool:
    return (
        dtype == torch.float32 and torch.backends.cuda.matmul.fp32_precision == "tf32"
    )


def _facts(
    dtype: torch.dtype,
    device: torch.device,
    out_dtype: torch.dtype | None = None,
    **sizes: Any,  # noqa: ANN401
) -> MatmulFacts:
    props = DeviceProperties.create(device)
    return MatmulFacts(
        dtype=dtype,
        out_dtype=dtype if out_dtype is None else out_dtype,
        tf32=_tf32(dtype),
        major=props.major,
        sm_count=props.multi_processor_count,
        **sizes,
    )


def _matmul_plan(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    batch: int = 1,
    **layout: Any,  # noqa: ANN401
) -> MatmulPlan:
    backend = _backend()
    if backend is None or device.type != "cuda":
        return MatmulPlan()
    facts = _facts(
        dtype, device, rank=3 if batch > 1 else 2, batch=batch, m=m, n=n, k=k, **layout
    )
    return backend.inductor_matmul_plan(facts)


def matmul_tile(
    m: int,
    n: int,
    k: int,
    dtype: torch.dtype,
    device: torch.device,
    *,
    batch: int = 1,
    **layout: Any,  # noqa: ANN401
) -> MatmulTile | None:
    tile = _matmul_plan(m, n, k, dtype, device, batch=batch, **layout).tile
    if tile is None:
        return None
    return dataclasses.replace(tile, rates=matmul_rates(dtype, device))


def epilogue_dtypes(nodes: Sequence[SchedulerNode]) -> frozenset[torch.dtype]:
    dtypes = {cast("ComputedBuffer", sn.node).get_dtype() for sn in nodes}
    for sn in nodes:
        body = sn._body
        for block in (body.root_block, *body.subblocks.values()):
            for op in block.graph.nodes:
                # local_column_reads proves index_expr is a literal in
                # each lane. Its comparisons use Python integers,
                # e.g. 0 < 1, with no int64 register fragment.
                if op.target not in ("index_expr", "constant"):
                    dtypes.update(
                        arg for arg in op.args if isinstance(arg, torch.dtype)
                    )
        dtypes.update(
            V.graph.get_dtype(read.buffer_name)
            for read in body.memory_usage[MemoryUsageType.LOAD]
            if read.buffer_name is not None
        )
    return frozenset(dtypes)


def reduction_fusion_pays(
    tile: MatmulTile | None,
    *,
    ops: int = 1,
    reads: int = 1,
    launches: int = 0,
    added_ops: int = 0,
    bytes_per_tile_row: int = 0,
    whole_row: bool = False,
    stored: bool = False,
) -> bool:
    """Charge only work additional to a separate reduction, in seconds."""
    if tile is None or not tile.partials or tile.rates is None:
        return False
    rates = tile.rates
    elements = tile.batch * tile.m * tile.n
    grid = tile.full_width_grid if whole_row else tile.partials_grid
    # Both paths reduce the live matrix once. A tiled reduction spends
    # scalar instructions on padded slots and the last wave's idle SMs.
    slots = (
        grid.elements
        if grid is not None
        else tile.waves * tile.sm_count * tile.bm * tile.bn // tile.ctas
    )
    extra = (slots - elements) * ops / rates.scalar
    # New operations also run on live lanes. Count the traffic for each
    # row in each column tile, including the partials read by the fold.
    extra += slots * added_ops / rates.scalar
    tile_rows = tile.batch * tile.m * -(-tile.n // tile.bn)
    extra += tile_rows * bytes_per_tile_row / rates.bandwidth
    # The dot alone could use other tile widths, or split K across SMs
    # that its grid leaves idle.
    if grid is not None:
        extra += grid.lost_macs / rates.mma
    if whole_row and stored and tile.full_width_strips:
        # y, y.sum(1) of 200 columns stores y in thirteen strips of one tile:
        #     out0[tile_x, :] = acc.to(torch.bfloat16)
        #     out1[tile_x] = torch.sum(acc.to(torch.bfloat16).float(), -1)
        # The dot alone spreads the columns over CTAs that run side by side.
        # Each of them still stores at least 64 columns in two strips.
        extra += max(
            0.0,
            (tile.full_width_strips - 2) * rates.strip
            + (tile.full_width - 64) * rates.strip_column,
        )
    # A partials fold replaces the old reduction launch. A full row
    # removes it (1.05 us per launch measured with one-warp GPU kernels).
    saved = elements * tile.itemsize * reads / rates.bandwidth
    return extra <= saved + launches * rates.launch


def operand_layouts(body: LoopBody, dtype: torch.dtype) -> dict[str, Any]:
    """The strides and offsets at which a 2-D dot reads its dense operands,
    a[y, r] and b[r, x], each in either order."""
    # Prove the operand pitches in the loop body. A normalized
    # dependency can collapse b[x, r] to b[flat_index] after fusion.
    # A graph input may also have a nonzero storage offset.
    if len(body.iter_vars) != 2 or len(body.reduce_vars) != 1:
        return {}
    y, x = body.iter_vars
    (r,) = body.reduce_vars
    layouts: dict[str, Any] = {}
    for load in body.memory_usage[MemoryUsageType.LOAD]:
        assert load.buffer_name is not None
        index = body.indexing_exprs[load.index_name]
        index = sympy.expand(index.replace(Identity, lambda arg: arg))
        axes = [v for v in (y, r, x) if index.has(v)]
        order = memory_order(
            index, axes, body.var_ranges, row_alignment=16 // dtype.itemsize
        )
        if order is None or axes not in ([y, r], [r, x]):
            continue
        name = "a" if axes == [y, r] else "b"
        layouts[f"{name}_strides"] = tuple(int(index.coeff(v)) for v in axes)
        layouts[f"{name}_offset"] = storage_offset(V.graph.get_buffer(load.buffer_name))
    return layouts


def selection_fusion_pays(
    tile: MatmulTile, *, ops: int, ops_apart: int, bytes_apart: int
) -> bool:
    """Compare ranking the rows of a product in its kernel and in a second one.

    `ops` integer instructions rank a row in the first and `ops_apart` the
    whole matrix in the second, which also moves `bytes_apart`.
    """
    rates = tile.rates
    if rates is None or not tile.partial_rows:
        return False
    sms = tile.sm_count
    # An SM compares integers at half the rate of FP32 multiply-adds.
    integers = rates.scalar / 2

    def seconds(rows: int) -> float:
        # One SM computes all columns of its rows. While it ranks them, the
        # next rows can use the matrix unit.
        waves = -(-tile.m // (rows * sms))
        product = rows * sms * tile.n * tile.k / rates.mma
        ranking = rows * sms * ops / integers
        return product + ranking + (waves - 1) * max(product, ranking)

    together = seconds(tile.partial_rows)
    if tile.m > tile.partial_rows // 2:
        # Two CTAs can share a tile of as many rows.
        together = min(together, seconds(tile.partial_rows // 2))
    # A product of its own can also spread its columns over the SMs.
    product = tile.m * tile.n * tile.k / rates.mma
    return together <= (
        product + rates.reader + bytes_apart / rates.bandwidth + ops_apart / integers
    )


def matmul_sum_plan(
    product: ComputedBuffer,
    m: int,
    n: int,
    k: int,
    *,
    batch: int = 1,
    columns: bool = False,
    stored: bool = False,
    launches: int = 0,
) -> Literal["row", "partials"] | None:
    # addmm can keep its product in FP32 until the bias is added.
    # The matrix instruction still consumes the operand dtype.
    assert isinstance(product.data, Reduction)
    dtype, device = product.data.src_dtype, product.get_device_or_error()
    # On its own, a sum over the rows of a [1536, 2048] product also
    # stores partial sums, [2048, 12] of them, for a second kernel.
    launches += int(
        InductorChoices.reduction_split_factor(
            HelionChoices(), device, n, batch * m, inner_reduction=not columns
        )
        > 1
    )
    # The dot alone stores the product, and the sum then reads it.
    pays = functools.partial(reduction_fusion_pays, reads=2)
    tile = matmul_tile(m, n, k, dtype, device, batch=batch)
    # A full-column sum transposes the product. If another user needs its
    # layout, keep the product and write column partials.
    if tile is not None and tile.full_width and not (columns and stored):
        # A single accumulator per row gives up the N dimension of
        # the grid. Compare that loss with the eliminated fold.
        row = dataclasses.replace(tile, bn=tile.full_width)
        # TMA must also be able to read every row of in1[tile_r, :].
        layouts = operand_layouts(tentative_loop_body(product), dtype)
        if (
            pays(row, launches=launches + 1, whole_row=True, stored=stored)
            and (whole := matmul_tile(m, n, k, dtype, device, **layouts)) is not None
            and whole.full_width
        ):
            return "row"
    if columns:
        # Partial sums keep the original orientation, even when lowering
        # reordered the loops to put the reduction on the inner axis.
        tile = matmul_tile(n, m, k, dtype, device, batch=batch)
        # The kernel sums groups of 128 rows. After a single group, the
        # second kernel copies ws[0], which takes as long as summing the
        # 128 rows there. CuTe also refuses the store of that group:
        #     ws[tile_y.begin // 128 + hl.arange(0, parts), tile_x] = ...
        #     cannot infer unique ownership for a thread-varying store
        if tile is not None and tile.m == tile.partial_rows:
            return None
    if pays(tile, launches=launches):
        return "partials"
    return None


def _dot_plans(features: SIMDKernelFeatures) -> Iterator[MatmulPlan]:
    """The backend's plan for each dot of a kernel on a GPU, with cuda_backend
    "helion"."""
    backend = _backend()
    if backend is None or inductor_config.cuda_backend != "helion":
        return
    for node in features.node_schedule:
        if not (
            isinstance(node, SchedulerNode)
            and isinstance(node.node, ComputedBuffer)
            and node.node.get_reduction_type() == "dot"
        ):
            continue
        reduction = node.node.data
        assert isinstance(reduction, Reduction)
        device = node.node.get_device_or_error()
        if device.type != "cuda":
            continue
        facts = _facts(reduction.src_dtype, device, reduction.dtype)
        if not backend.inductor_matmul_plan(facts).may_rewrite:
            continue
        size = node.node.get_size()
        m, n = (int(dim) for dim in size[-2:])
        (k,) = (int(dim) for dim in node.node.get_reduction_size())
        yield backend.inductor_matmul_plan(
            dataclasses.replace(facts, rank=len(size), m=m, n=n, k=k)
        )


def dot_partial_rows(features: SIMDKernelFeatures) -> int | None:
    plan = next(_dot_plans(features), None)
    return plan.tile.partial_rows if plan and plan.tile else None


def dot_keeps_k_loop(features: SIMDKernelFeatures) -> bool:
    """Whether a kernel's dot keeps its loop over K however short K is
    (MatmulPlan.keep_k_loop): K in one block is written as a stored
    torch.mm / torch.bmm, which a backend may run on another path."""
    return any(plan.keep_k_loop for plan in _dot_plans(features))


def dot_reads_k_whole(features: SIMDKernelFeatures) -> bool:
    """Whether a kernel's dot reads K as one block where Inductor's rule would
    loop over it (MatmulPlan.whole_k)."""
    return inductor_config.triton.persistent_reductions and any(
        plan.whole_k for plan in _dot_plans(features)
    )


def memory_order(
    index: sympy.Expr,
    variables: Sequence[sympy.Symbol],
    ranges: dict[Any, Any],
    *,
    padded: bool = False,
    row_alignment: int | None = None,
    batch_stride: sympy.Integer | None = None,
) -> list[sympy.Symbol] | None:
    """`variables` (those of more than one element) in the order of their
    strides in `index`, outermost first, when `index` lays them out in C order
    and contiguous, each element once at an offset of 0: 100352*y + c + 64*r
    over y of 1024, c of 64 and r of 1568 is [y, r, c]. None for any other
    index: a stride that leaves gaps or overlaps, a // or %, an offset.
    With padded=True, allow gaps between rows, still without overlaps.
    With row_alignment, accept an aligned pitch for partial packets.
    For a batched operand, prove that the last read stays in the batch.
    E.g. 520*y + r is aligned for both 509 and 512 BF16 values of r."""
    index = sympy.expand(index.replace(Identity, lambda arg: arg))
    index = index.xreplace({v: sympy.S.Zero for v in variables if ranges[v] == 1})
    kept = [v for v in variables if ranges[v] != 1]
    # A symbolic range (a dynamic size) fails the int() below.
    if not all(isinstance(ranges[v], (int, sympy.Integer)) for v in kept):
        return None
    strides = {v: index.coeff(v) for v in kept}
    if not all(isinstance(s, sympy.Integer) and s > 0 for s in strides.values()):
        return None
    if sympy.expand(index - sum(s * v for v, s in strides.items())) != 0:
        return None
    order = sorted(kept, key=lambda v: -strides[v])
    step = 1
    for pos, v in enumerate(reversed(order)):
        if strides[v] != step:
            if pos != 1 or strides[v] < step:
                return None
            if not padded:
                if (
                    row_alignment is None
                    or len(order) != 2
                    or strides[v] % row_alignment != 0
                ):
                    return None
                if batch_stride is None:
                    # Keep the dense-row requirement for 2-D residual
                    # placement when the logical width is already aligned.
                    if step % row_alignment == 0:
                        return None
                elif strides[v] * (ranges[v] - 1) + step > batch_stride:
                    return None
        step = int(strides[v]) * int(ranges[v])
    return order


def body_indices(node: SchedulerNode, name: str, *, stores: bool) -> list[sympy.Expr]:
    """The indices at which `node`'s loop body accesses buffer `name`: its
    stores (with `stores`), then its loads."""
    body = node._body
    kinds = (MemoryUsageType.STORE, MemoryUsageType.STORE_REDUCTION) if stores else ()
    return [
        body.indexing_exprs[entry.index_name]
        for kind in (*kinds, MemoryUsageType.LOAD)
        for entry in body.memory_usage[kind]
        if entry.buffer_name == name
    ]


def shared_inner_loop(snodes: list[SchedulerNode], name: str) -> int | None:
    """The position, among the loops of the nodes of a pointwise node all
    reindexed onto a reduction's loops, of the loop along the contiguous dim
    of buffer `name`, read from the first node that accesses it; None when
    none does in a layout of its loops (memory_order())."""
    for sn in snodes:
        body = sn._body
        iter_vars = list(body.iter_vars)
        shared = body_indices(sn, name, stores=True)
        order = memory_order(shared[0], iter_vars, body.var_ranges) if shared else None
        if order:
            return iter_vars.index(order[-1])
    return None


def transposes_onto(node: SchedulerNode, name: str, inner_loop: int) -> bool:
    """Whether `node`, reindexed onto a reduction's loops, accesses some buffer
    other than `name` (the buffer the reduction shares) along loop
    `inner_loop`, the one along the contiguous dim of `name`
    (shared_inner_loop()), with a stride of more than one element, while
    another of its loops is the buffer's contiguous dim: a transposing copy.
    A node of a fused one that does not access `name` itself is checked
    against the loop of the node that does.

    The [32, 4, 128, 768] copy of sum_35b8acdece58 reads its input contiguous
    along r (x0[z, y, r, x] at 393216*z + 128*y + r + 512*x) and writes the
    buffer the split sum over r reads contiguous along x. On its own the copy is
    a pointwise kernel, which the CuTe backend tiles with a transpose through
    shared memory (7.6 us on GB300), and the split reads the copy back (3.1
    us). Fused, the reduction kernel reads x0 512 elements apart along x, one
    element of each 32-byte sector it fetches, in 18.0 us."""
    body = node._body
    iter_vars = list(body.iter_vars)
    inner = iter_vars[inner_loop]
    loops = [v for v in iter_vars if body.var_ranges[v] != 1]
    origin: dict[sympy.Expr, Any] = dict.fromkeys(loops, sympy.S.Zero)
    for entry in (
        body.memory_usage[MemoryUsageType.LOAD]
        + body.memory_usage[MemoryUsageType.STORE]
    ):
        if entry.buffer_name == name:
            continue
        # The index's step along each loop from the first element: the
        # input's view's strides, which a // or % of the reindexed loops
        # (512*p1 + 393216*(p0//4) + ModularIndexing(128*p0 + p2, 1, 512) for
        # the copy above) keeps from sympy's coefficients.
        index = body.indexing_exprs[entry.index_name]
        first = sympy_subs(index, origin)
        steps = {
            v: sympy_subs(index, {**origin, v: 1}) - first  # pyrefly: ignore [unsupported-operation]
            for v in loops
        }
        step = steps.get(inner)
        if (
            isinstance(step, sympy.Integer)
            and abs(step) > 1
            and any(steps[v] == 1 for v in loops if v != inner)
        ):
            return True
    return False


def reindex_onto_reduction(
    scheduler: Scheduler, node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> int:
    """With cuda_backend "helion", reindex a pointwise node onto the loops of
    a reduction it shares a buffer with, when both access the buffer once per
    element in different orders, so that the two fuse; the bytes the fusion
    then saves (Scheduler.score_fusion_memory()), or 0 when it declines. The
    scheduler asks can_fuse() of every candidate pair, and keeps the loops
    of a pair it accepts whether or not it fuses it later: a pointwise node
    that no reduction takes gets its own loops back before it is emitted
    (restore_unfused_reindex()), where its kernel would otherwise walk the
    reduction's order, the r of each split innermost.

    The first kernel of a split sum over r reads the [x, r] buffer a pointwise
    node writes in an order of its own: the SiLU backward that writes the
    channels-last [128, 64, 112, 112] output y of better-benchmark's
    sum_4a4493837e6e, whose channel sums Inductor splits in 1024 chunks of
    1568 elements along r for the 64 channels (c), writes y[p] over a flat p and reads
    it back at 100352*y + c + 64*r. Inductor fuses a pointwise node into a
    reduction only where their accesses already match (or match after a
    permutation of the loops, or after a flat reindex, which keeps the
    order), so it runs three kernels and reads y back:

        for tile_x in hl.tile(102760448):                    # y = f(x0, x1)
            out0[tile_x] = tmp8.to(torch.bfloat16)
        for tile_y, tile_x in hl.tile([1024, 64]):           # partial sums
            for tile_r in hl.tile(1568):
                tmp0 = in0[tile_y, tile_r, tile_x].to(torch.float32)
                acc = acc + torch.sum(tmp0, -2)

    The pointwise node's loops, reindexed to the buffer's dims in memory order
    ([1024, 1568, 64]) and permuted to the reduction's ([1024, 64, 1568]),
    write y where the reduction reads it, so the two become one kernel that
    computes y, stores it and sums it:

        for tile_y, tile_x in hl.tile([1024, 64]):
            for tile_r in hl.tile(1568):
                tmp0 = in0[tile_y, tile_r, tile_x].to(torch.float32)
                ...
                out0[tile_y, tile_r, tile_x] = tmp8.to(torch.bfloat16)
                acc = acc + torch.sum(tmp8, -2)

    which reads x0 and x1 and writes y once each, as the separate pointwise
    kernel does, and no longer reads y.

    Declines unless the pointwise node (or every node of a fused one, all of
    one iteration) and the reduction, a node of its own, access one buffer as
    contiguous C-order layouts of all their loops (memory_order()): a
    pointwise node that writes or reads the buffer once per element in some
    order of its loops, a reduction that reads it once per element. That is
    what makes the reindex a bijection between their iterations. A pointwise
    node that mutates or aliases a buffer keeps its loops too."""
    device = node1.get_device()
    if not (
        device is not None
        and device.type == "cuda"
        and inductor_config.cuda_backend == "helion"
        and node1.is_reduction() != node2.is_reduction()
    ):
        return 0
    pointwise, reduction = (node2, node1) if node1.is_reduction() else (node1, node2)
    if not isinstance(reduction, SchedulerNode) or reduction._body is None:
        return 0
    if not all(isinstance(sn, SchedulerNode) for sn in pointwise.get_nodes()):
        return 0
    # Only a reduction that depends on the pointwise node (reads its output,
    # directly or through other nodes, whose fusion the scheduler's cycle
    # check then decides) takes it. Two nodes that only read a common input
    # fuse horizontally, which Inductor decides on its own count of their
    # shared data (InductorChoices.can_fuse_horizontal()), 0 here: the
    # reindex would be rolled back.
    if not pointwise.get_operation_names() & reduction.ancestors:
        return 0
    # Only the first kernel of a split takes the pointwise node (Inductor
    # marks it, _split_size, with config.triton.mix_order_reduction on, its
    # default outside fbcode): its chunks give the fused kernel a tile_r loop
    # and the grid of a pointwise kernel. A reduction over its whole rdim in
    # one kernel keeps its producer apart, whatever reads its result: the GELU
    # backward and sums over y of better-benchmark's sum_139a3020e8bf over
    # [2048, 10240] fused into one persistent kernel that loads all of y for
    # each tile_x (in0[:, tile_x]) of both inputs and took 37.0 us, against
    # 25.3 us for the pointwise kernel and 5.0 us for the sums over y that
    # read its output back (GB300).
    if not (
        isinstance(reduction.node, ComputedBuffer)
        and reduction.node._split_size is not None
    ):
        return 0
    # The reindex sticks once the pair passes can_fuse(), which the scheduler
    # asks of every candidate pair before it picks one: a pointwise node that
    # reads another pointwise node's output, not yet fused with it, keeps its
    # loops, which that fusion needs. Reindexed onto a split mean's first
    # kernel, the SiLU of a BatchNorm's output y = silu(bn(x)) (y read by the
    # mean) fused with the split instead of with bn, and bn's fp32 output was
    # stored and read back where y alone, in bf16, had been. Once bn and silu
    # are one node, its inputs are the graph's or reductions' and the reindex
    # takes both, when their loops have one size: with
    # config.loop_ordering_after_fusion off, Inductor fuses pointwise nodes
    # of one numel that keep loops of different sizes, and such a group keeps
    # its kernel.
    for dep in pointwise.unmet_dependencies:
        # A buffer's defining op is the node that wrote it, never a fused group.
        producer = scheduler.name_to_buf[dep.name].defining_op
        if isinstance(producer, SchedulerNode) and not producer.is_reduction():
            return 0
    snodes = cast("list[SchedulerNode]", pointwise.get_nodes())
    if pointwise.has_aliasing_or_mutation() or any(
        sn._sizes != snodes[0]._sizes for sn in snodes
    ):
        return 0
    # A pointwise node that loads under a mask (a cat's inputs, a pad's
    # source: the masked subblocks of its body) keeps its loops. The q, k and
    # v that sum_6d68a671ec4a concatenates and permutes before its sums
    # come from three inputs, each under a mask of the reindexed loops,
    #     tmp0 = 128*tile_y.index + (tile_r.index + 128*tile_z.index) // 197
    #     tmp5 = hl.load(in0, [...], extra_mask=tmp0 < 128)
    # which the CuTe reduction kernel evaluates and loads one element at a
    # time: 23.5 us fused, against 5.6 us for the pointwise kernel, which
    # loads its flat tiles in packets, and 3.0 us for the split's first
    # kernel (GB300). A pad's source in sum_30fd5c612a69 lost 6-19% the
    # same way.
    if any(masked_loads(sn) for sn in pointwise.get_nodes()):
        return 0
    body = reduction._body
    red_vars = [*body.iter_vars, *body.reduce_vars]
    red_ranges = body.var_ranges
    total = sympy_product(red_ranges.values())
    pw_sizes = snodes[0]._sizes
    if pw_sizes[1] or not V.graph.sizevars.statically_known_equals(
        sympy_product(pw_sizes[0]), total
    ):
        return 0
    common = sorted(
        pointwise.read_writes.buffer_names() & reduction.read_writes.buffer_names(),
        key=lambda name: (
            -V.graph.sizevars.optimization_hint(
                V.graph.get_buffer(name).get_numel(), fallback=0
            )
        ),
    )
    plan = None
    for name in common:
        red_indices = body_indices(reduction, name, stores=False)
        if not red_indices or any(i != red_indices[0] for i in red_indices):
            continue
        red_order = memory_order(red_indices[0], red_vars, red_ranges)
        if red_order is None:
            continue
        for sn in snodes:
            pw_indices = body_indices(sn, name, stores=True)
            if not pw_indices or any(i != pw_indices[0] for i in pw_indices):
                continue
            pw_vars = list(sn._body.iter_vars)
            pw_order = memory_order(pw_indices[0], pw_vars, sn._body.var_ranges)
            if pw_order is not None:
                plan = (name, red_order, pw_vars, pw_order)
                break
        if plan is not None:
            break
    if plan is None:
        return 0
    shared, red_order, pw_vars, pw_order = plan
    states = [(sn, sn.snapshot_loop_state()) for sn in snodes]
    group = pointwise.group

    def restore() -> int:
        for sn, state in states:
            sn.restore_loop_state(state)
        if isinstance(pointwise, FusedSchedulerNode):
            pointwise.group = group
            refresh_group_node_dependencies(pointwise)
        return 0

    # 1. The pointwise loops in the shared buffer's memory order (loops of one
    # element first), so that the flat index of the loops is the element's.
    in_memory_order = [
        *(i for i, v in enumerate(pw_vars) if v not in pw_order),
        *(pw_vars.index(v) for v in pw_order),
    ]
    # 2. The flat index cut into the reduction's dims, in memory order, and
    # 3. those dims permuted into the reduction's loop order.
    red_dims = [red_ranges[v] for v in red_order]
    red_loops = [v for v in red_vars if red_ranges[v] != 1]
    to_reduction = [red_order.index(v) for v in red_loops]
    for sn in snodes:
        if in_memory_order != sorted(in_memory_order):
            sn.apply_new_loop_order(in_memory_order)
        sn.apply_loop_reindexing(red_dims)
        if to_reduction != sorted(to_reduction):
            sn.apply_new_loop_order(to_reduction)
    inner_loop = shared_inner_loop(snodes, shared)
    if inner_loop is None or any(
        transposes_onto(sn, shared, inner_loop) for sn in snodes
    ):
        return restore()
    if not inductor_config.loop_ordering_after_fusion:
        # The reduction's dependencies are normalized then, and the
        # reindexed ones are not (apply_loop_reindexing()), which
        # score_fusion_memory() compares exactly; no loop is reordered
        # later (Scheduler._try_reindex_pointwise_for_reduction() does the
        # same).
        for sn in snodes:
            sn.refresh_dependencies(normalize=True, need_clear_tiling_cache=False)
    if isinstance(pointwise, FusedSchedulerNode):
        pointwise.group = snodes[0].group
        refresh_group_node_dependencies(pointwise)
    score = scheduler.score_fusion_memory(node1, node2)
    if score <= 0:
        return restore()
    names = frozenset(pointwise.get_operation_names())
    for sn, state in states:
        # The loops before the first reindex of the node, kept until a
        # reduction takes it or its kernel is emitted
        # (restore_unfused_reindex()).
        _UNFUSED_REINDEX.setdefault(sn, (names, state))
    return score


# A speculative reindex keeps the original loops and the names of the
# operations reindexed together. Neither holds a scheduler node, so an
# unclaimed entry expires with its node and scheduler.
_UNFUSED_REINDEX: weakref.WeakKeyDictionary[
    SchedulerNode, tuple[frozenset[str], tuple[Any, ...]]
] = weakref.WeakKeyDictionary()


def fused_reindex(node: BaseSchedulerNode) -> None:
    """Forget the loops before the reindex of the nodes of `node` when it
    holds a reduction: they fused as reindexed."""
    if node.is_reduction():
        for sn in node.get_nodes():
            if isinstance(sn, SchedulerNode):
                _UNFUSED_REINDEX.pop(sn, None)


def restore_unfused_reindex(node: BaseSchedulerNode) -> None:
    """Restore a rejected producer's loops if its group is still intact.
    A group that fused with other nodes keeps the loops it fused with.
    Once the kernel is emitted, discard all its saved loop states."""
    nodes = [sn for sn in node.get_nodes() if isinstance(sn, SchedulerNode)]
    entries = [_UNFUSED_REINDEX.pop(sn, None) for sn in nodes]
    if node.is_reduction() or not entries or any(e is None for e in entries):
        return
    names = frozenset(node.get_operation_names())
    if any(entry[0] != names for entry in entries if entry is not None):
        return
    for sn, entry in zip(nodes, entries, strict=True):
        assert entry is not None
        sn.restore_loop_state(entry[1])
    if isinstance(node, FusedSchedulerNode):
        refresh_group_node_dependencies(node)


def holds_reduction_prologue(*groups: BaseSchedulerNode) -> bool:
    """Whether `groups` hold a pointwise node one of their reductions reads, a
    producer fused before it (reindex_onto_reduction()): Inductor's
    mix-order codegen emits every pointwise node of a pair's non-contiguous
    node after the pair's reductions, as their epilogue
    (SIMDScheduling._split_mix_order_reduction_epilogue()); the contiguous
    node's run before them."""
    nodes = [sn for group in groups for sn in group.get_nodes()]
    pointwise = OrderedSet(sn.get_name() for sn in nodes if not sn.is_reduction())
    return any(sn.is_reduction() and pointwise & sn.ancestors for sn in nodes)


def orders_partials(node: BaseSchedulerNode) -> bool:
    """Whether the wrapper can put the values of `node`'s reductions over x in
    their places, as the partials of a mix-order pair. PyTorch 2.16 reduces the
    partials itself, and only gives the result the shape of its buffer
    (kernel.in_buffer_order())."""
    return MIX_ORDER_FINISHES or all(
        isinstance(term.node, ComputedBuffer)
        and static_layout(term.node)
        and partial_is_result(term)
        for term in node.get_nodes()
        if isinstance(term, SchedulerNode) and term.is_reduction()
    )


def static_layout(node: IRNode) -> bool:
    """Whether node's sizes are constants, as HelionKernel's tiles need
    (supports_tiling()), and for a buffer or view, its offset and the strides of
    its dims of more than one element, as its indices do (unsupported()'s
    dynamic_index). An operand that is still a Pointwise, a prologue, has no
    layout yet."""
    exprs = [*node.get_size()]
    if (layout := node.maybe_get_layout()) is not None:
        dims = zip(layout.size, layout.stride, strict=True)
        exprs += [stride for size, stride in dims if size != 1]
        exprs.append(layout.offset)
    return all(isinstance(expr, (int, sympy.Integer)) for expr in exprs)


def storage_offset(node: IRNode) -> int:
    """The storage offset, in elements, of the tensor a kernel receives for
    operand `node`: its layout's offset plus that of the graph input or
    constant it is or views, whose buffer Inductor builds at offset 0 (a
    symbolic one by its hint, which Dynamo does not guard on)."""
    hint = V.graph.sizevars.optimization_hint
    offset = hint(node.get_layout().offset)
    while isinstance(node, (MutableBox, BaseView)):
        node = node.data
    if isinstance(node, InputBuffer):
        name = node.get_name()
        if name in V.graph.constants:  # (a real tensor)
            offset += int(V.graph.constants[name].storage_offset())
        else:
            offset += hint(V.graph.graph_input_storage_offsets.get(name, 0))
    return offset


# These pointwise operations can cost more than a separate pass once
# each operand tile is recomputed for many output tiles.
EXPENSIVE_PROLOGUE_OPS = (
    "erf",
    "exp",
    "exp2",
    "log",
    "tanh",
    "sigmoid",
    "sin",
    "cos",
    "sqrt",
    "rsqrt",
)


def dot_operand_reductions(pw: Pointwise) -> set[str | None]:
    """The reductions feeding a computed operand. None denotes a pointwise input."""
    return {
        buf.get_reduction_type()
        for name in pw.get_read_names()
        if isinstance(buf := V.graph.try_get_buffer(name), ComputedBuffer)
    }


def tentative_loop_body(buffer: ComputedBuffer) -> LoopBody:
    """Trace a buffer while its layout and those of its inputs may still change."""
    # In bmm(bmm(a, w), v).sum(-1) the second dot reads the first, whose
    # layout stays flexible until its own consumers are known. Reading its
    # current strides must not freeze them. Trace a copy so the tentative
    # stores do not enter the real buffer's cached LoopBody either.
    with patch.object(FlexibleLayout, "allow_indexing", True):
        _, body, _ = copy.copy(buffer).get_default_sizes_body()
    return body


def padded_operand(pw: Pointwise) -> bool:
    # A pad reads a single tensor. A concatenation can read multiple
    # tensors through masks in one K loop.
    return "masked" in pw.inner_fn_opcount().used_ops and len(pw.get_read_names()) == 1


def fuse_repeated_operand(pw: Pointwise, read: MemoryDep, extent: int) -> bool:
    """Use N for a left operand and M for a right operand.

    At N=1024 and K=4096 on GB300, gelu(a) @ b took 53.25 us
    fused and 67.20 us separate at M=8192, but 21.86 us fused and
    12.92 us separate at M=1024 (sustained). Cheap math can repeat
    farther. Don't charge a cast or gather like a dense map of an
    input of the same dtype.
    """
    if extent == 1:
        return True
    ops = pw.inner_fn_opcount().used_ops
    expensive = any(op in ops for op in EXPENSIVE_PROLOGUE_OPS)
    if expensive and extent > 2048:
        return False
    names = pw.get_read_names()
    if len(names) != 1 or ops == OrderedSet(["load"]):
        return True
    name = next(iter(names))
    if V.graph.get_dtype(name) != pw.get_dtype():
        return True
    if not expensive:
        return extent <= 4096
    if len(read.size) != 3:
        return True
    rows, cols, k = map(int, read.size)
    if extent <= 512:
        # With a long K, computing an expensive prologue in every
        # tile can cost more than a separate pass even over a short
        # output axis. Favor skinny products with many independent
        # rows of A (columns of B). At N=512 and K=4096, GELU fused
        # into A lost at M=256 through 4096 and won at M=8192.
        return k <= 512 or max(rows, cols) >= 16 * extent
    # A wide cooperative GEMM can share the transformed tile across
    # 1024 outputs. It needs full clusters and enough independent
    # output tiles to fill the GPU. At N=1024, GELU on the input won
    # for M=8192 and 16384 and lost for M=256, 1024 and 4096.
    return extent % 1024 == 0 and rows * cols >= 32 * 256 * 1024


def realize_dot_operand(operand: IRNode) -> None:
    """Expose a pointwise operand to fusion, also under a reshape or transpose.

    For gelu(a @ b) @ c this gives the scheduler a chance to attach gelu to
    the first dot, where it runs once per element. Inlined into the second
    dot, it would run once per output column tile.

    A plain view of an input has no computation to expose.
    """
    if not isinstance(operand, TensorBox):
        return
    storage = operand.data
    while isinstance(storage, BaseView):
        storage = storage.data
    if not isinstance(storage, StorageBox) or not isinstance(storage.data, Pointwise):
        return
    storage.realize()


def projected_operand(node: BaseSchedulerNode) -> bool:
    """A pending broadcast can fuse only into its consumer. In any other
    kernel several tiles would write each element. Check the current loop
    size since Inductor can roll back a failed fusion trial."""
    return (
        isinstance(node, SchedulerNode)
        and node in _UNFUSED_REINDEX
        and isinstance(node.node, ComputedBuffer)
        and node.group[1][0] != node.node.get_numel()
    )


def matrix_rows(product: ComputedBuffer) -> bool:
    """A dense matrix or a batch of matrices with padding only between rows."""
    layout = product.get_layout()
    if layout.is_contiguous():
        return True
    *batch, m, n = map(int, product.get_size())
    pitch = product.get_stride()[-2]
    return (
        isinstance(pitch, (int, sympy.Integer))
        and int(pitch) >= n
        and list(product.get_stride())
        == FlexibleLayout.contiguous_strides([*batch, m, int(pitch)])
    )


def reduce_matmul_side_output(
    scheduler: Scheduler,
    pointwise: BaseSchedulerNode,
    reduction: BaseSchedulerNode | OutputNode,
) -> bool:
    """Whether to break a fusion tie in favor of the row reduction.

    For h = a @ b + r, return h, h.float().square().mean(-1), either pair
    shares a full matrix. When the output does not tile by 128, staging r
    in the dot requires smaller tiles or SIMT loads. Keep the plain store
    and load r when computing the row statistics:

        out0[tile_y, tile_x] = acc.to(torch.bfloat16)
        ...
        tmp0 = in0[tile_x, :].to(torch.float32)
        tmp1 = in_out0[tile_x, :].to(torch.float32)
        tmp2 = tmp0 + tmp1
        in_out0[tile_x, :] = tmp2.to(torch.bfloat16)
        tmp3 = tmp2 * tmp2
        tmp4 = torch.sum(tmp3, -1)

    At M=1008, N=1024 with K=2048 this took 7.1 us vs 13.4 us on GB300
    sustained. At M=1152, N=1024 the dot epilogue won (7.1 us vs 7.4).
    A broadcast bias needs no full-matrix load. Leave it with the dot.

    Limit this to implicit bfloat16 arithmetic. As in Inductor, tmp3
    reads the float32 sum, skipping a bfloat16 rounding step. For fp16,
    tmp2 = 65504 + 32 would store inf but square to a finite value.
    Keep explicit cast boundaries and unequal memory scores unchanged.
    """
    if not (
        inductor_config.cuda_backend == "helion"
        and config.backend == "cute"
        and isinstance(pointwise, SchedulerNode)
        and isinstance(pointwise.node, ComputedBuffer)
        and pointwise.node.get_dtype() == torch.bfloat16
        and not pointwise._body.op_counts["to_dtype"]
        and not pointwise.is_reduction()
        and (device := pointwise.get_device()) is not None
        and device.type == "cuda"
        and isinstance(reduction, SchedulerNode)
        and reduction.is_reduction()
        and isinstance(reduction.node, ComputedBuffer)
        and not reduction.is_native_matmul()
        and len(pointwise.read_writes.writes) == 1
        and pointwise.read_writes.writes == reduction.read_writes.reads
    ):
        return False
    rows, width = reduction.group[1]
    if not (
        isinstance(rows, sympy.Integer)
        and isinstance(width, sympy.Integer)
        and min(rows, width) >= 128
        and (rows % 128 or width % 128)
        and MixOrderReduction.is_contiguous_node(reduction)
    ):
        return False
    (write,) = pointwise.read_writes.writes
    (output,) = pointwise.get_outputs()
    if (
        not isinstance(write, MemoryDep)
        or len(output.users) != 2
        or not any(isinstance(user.node, OutputNode) for user in output.users)
    ):
        return False
    dense = {
        read.name
        for read in pointwise.read_writes.reads
        if isinstance(read, MemoryDep) and read.index == write.index
    }
    return len(dense) >= 2 and any(
        dep.name in dense
        and isinstance(
            producer := scheduler.name_to_buf[dep.name].defining_op, SchedulerNode
        )
        and isinstance(producer.node, ComputedBuffer)
        and producer.is_native_matmul()
        and tuple(producer.get_ranges()[0]) == (rows, width)
        for dep in pointwise.unmet_dependencies
    )


def project_dot_prologue(
    scheduler: Scheduler, producer: SchedulerNode, consumer: BaseSchedulerNode
) -> int:
    """Match a private pointwise operand to the dot's broadcast read.

    relu(a) @ b writes an [M, K] temporary at m*K + k. The dot reads
    it at the same address over [M, N, K]. Expressing the producer in
    those coordinates lets Inductor prove the dependency and remove
    the store. The Helion operand still has just two tile axes:

        tmp = torch.relu(in0[tile_y, tile_r].to(torch.float32))
        acc = torch.addmm(acc, tmp.to(torch.bfloat16), b)

    Where a producer reads a prior GEMM, leave it available to fuse with
    that GEMM's epilogue. Never broadcast a pad. With equal volumes
    ordinary fusion can still use it without repeating it.
    """
    if (
        not isinstance(producer.node, ComputedBuffer)
        or not isinstance(producer.node.data, Pointwise)
        # A copy inserted by lowering for TMA alignment has no source op.
        # Inlining it would turn in0[tile_y, tile_r] back into a misaligned
        # read such as in0[tile_y, tile_r.index + 1].
        or (
            producer.node.get_origin_node() is None
            and producer.node.data.inner_fn_opcount().used_ops == OrderedSet(["load"])
        )
        or "dot" in dot_operand_reductions(producer.node.data)
        or producer.has_aliasing_or_mutation()
        or producer.has_side_effects()
        or padded_operand(producer.node.data)
        or len(producer.read_writes.writes) != 1
    ):
        return 0
    write = next(iter(producer.read_writes.writes))
    if not (
        isinstance(write, MemoryDep)
        and write.mode is None
        and scheduler.can_buffer_be_removed_through_fusion(
            write.name, consumer.get_operation_names()
        )
    ):
        return 0
    reads = [r for r in consumer.unmet_dependencies if r.name == write.name]
    if len(reads) != 1 or not isinstance(reads[0], MemoryDep):
        return 0
    if not consumer.is_reduction():
        # [1, 1] @ [1, N] loses its one-trip K reduction. Its scalar read
        # buf[0] also loses every loop axis. Reintroduce one to emit
        # relu(in0[()]) * in1[tile_x] in the product's pointwise kernel.
        extent = consumer.group[1][0]
        aten = torch.ops.aten
        if not (
            isinstance(extent, (int, sympy.Integer))
            and extent > 1
            and write.index == reads[0].index == 0
            and any(
                origin.target in (aten.mm.default, aten.mm.dtype, aten.addmm.default)
                for sn in consumer.get_nodes()
                if isinstance(sn.node, ComputedBuffer)
                and isinstance(sn.node.data, Pointwise)
                and write.name in sn.used_buffer_names()
                for origin in sn.node.get_origins()
            )
        ):
            return 0
        state = producer.snapshot_loop_state()
        producer.apply_loop_reindexing([sympy.S.One])
        producer.expand_dimension_for_pointwise_node(0, int(extent))
        score = scheduler.score_fusion_memory(producer, consumer)
        if score <= 0:
            producer.restore_loop_state(state)
            return 0
        _UNFUSED_REINDEX.setdefault(
            producer, (frozenset(producer.get_operation_names()), state)
        )
        return score
    if not any(
        sn.is_native_matmul() and write.name in sn.used_buffer_names()
        for sn in consumer.get_nodes()
    ):
        return 0
    read = reads[0]
    used = [v for v in read.var_names if v in read.index.free_symbols]
    if (
        not used
        or read.index.free_symbols - set(used)
        or len(read.var_names) - len(used) > 1
    ):
        return 0
    order = memory_order(read.index, used, read.ranges) or used
    body = producer._body
    original = list(body.iter_vars)
    (store,) = body_indices(producer, write.name, stores=True)
    store_order = memory_order(store, original, body.var_ranges)
    if store_order is None:
        return 0
    dims = [read.ranges[v] for v in order]
    if sympy_product(dims) != producer.group[1][0]:
        return 0
    perm = [order.index(v) if v in order else len(order) for v in read.var_names]
    # For A with N=1 (or B with M=1), the dot has no broadcast axis.
    axis = perm.index(len(order)) if len(order) < len(perm) else None
    extent = int(read.size[axis]) if axis is not None else 1
    if not fuse_repeated_operand(producer.node.data, read, extent):
        return 0

    state = producer.snapshot_loop_state()
    # A contiguous [K, N] buffer can be produced in [N, K] loop order.
    # Reindex the flat offset in storage order before splitting into tiles.
    store_perm = [
        *(i for i, v in enumerate(original) if v not in store_order),
        *(original.index(v) for v in store_order),
    ]
    if store_perm != sorted(store_perm):
        producer.apply_new_loop_order(store_perm)
    producer.apply_loop_reindexing([*dims, sympy.S.One] if axis is not None else dims)
    producer.apply_new_loop_order(perm)
    if axis is not None:
        producer.expand_dimension_for_pointwise_node(axis, extent)
    # A transpose followed by flatten(0, 1) packs batch and head
    # into z. A permutation alone writes (z * M + m) * K + k,
    # whereas the dot reads ((z // H * M + m) * H + z % H) * K + k.
    # Recover the producer's coordinates from that exact read offset,
    # including for other inputs such as a per-head scale.
    body = producer._body
    variables: dict[sympy.Expr, Any] = dict(
        zip(read.var_names, body.iter_vars, strict=True)
    )
    target = sympy_subs(read.index, variables)
    flat = body_indices(producer, write.name, stores=True)[0]
    if flat != target:
        indices = decompose_index(target, dims)
        sub = dict(zip((variables[v] for v in order), indices, strict=True))

        def reindex(expr: sympy.Expr) -> sympy.Expr:
            if expr == flat:
                return target
            mapped = V.graph.sizevars.simplify_with_ranges(
                sympy_subs(expr, sub), body.var_ranges
            )
            return cast(
                "sympy.Expr", mapped.replace(lambda part: part.is_Add, join_dimensions)
            )

        producer.apply_indexing_exprs(
            {key: reindex(expr) for key, expr in body.indexing_exprs.items()}
        )
    producer.refresh_dependencies(
        normalize=not inductor_config.loop_ordering_after_fusion,
        need_clear_tiling_cache=True,
    )
    score = scheduler.score_fusion_memory(producer, consumer)
    if score <= 0:
        producer.restore_loop_state(state)
        return 0
    _UNFUSED_REINDEX.setdefault(
        producer, (frozenset(producer.get_operation_names()), state)
    )
    return score


def masked_loads(sn: BaseSchedulerNode) -> int:
    """How many masked subblocks (ops.masked(): a cat's parts, a pad's
    source) the body of pointwise node `sn` has; 0 for any other node."""
    if not (isinstance(sn, SchedulerNode) and sn._body is not None):
        return 0
    return 0 if sn.is_reduction() else len(sn._body.subblocks)


# The comparisons of an Inductor loop body (its op_counts).
COMPARISONS = ("lt", "le", "gt", "ge", "eq", "ne")


def segments_masked_parts(node: BaseSchedulerNode) -> bool:
    """Whether `node` is a pointwise node, or a group of them, with one
    member that loads under a mask (masked_loads()), computing one cat
    whose parts are all it loads under a mask: 2 to RDIM_SEGMENTS_MAX equal
    parts of RDIM_SEGMENT_MIN or more elements along one dim, a masked
    subblock each (Inductor's pointwise_cat()), which the kernel of `node`
    emits as segments of that dim whose loads carry no mask
    (HelionKernel.pointwise_segments()). That kernel cuts an axis at every
    comparison of an index with an integer in any member
    (HelionKernel.note_predicate()), and gets no segments when another
    comparison cuts a second axis, when two cats cut theirs where the cuts
    leave unequal segments, or when the cat is read through a gather. So the
    cat's own masks, a >= and a < per part as pointwise_cat() builds them,
    must be all the members compare, and none may index indirectly: z =
    torch.where(w < 4608, cat, 0) over a W index w fuses as before, in the
    cat's node or beside it. The count is deliberately conservative: a
    comparison of values (a ReLU backward's <=) keeps the veto off as well,
    and its cat fuses as before. A pad, a cat of unequal parts and other
    masked loads keep their masks in a kernel of their own too."""
    members = node.get_nodes()
    if any(sn.is_reduction() for sn in members):
        # A group that holds a reduction is no pointwise kernel: whether its
        # cat fuses into a reduction that loops is masked_into_looped_split()'s
        # call.
        return False
    cats = [sn for sn in members if masked_loads(sn)]
    if len(cats) != 1:
        return False
    (sn,) = cats
    masked = masked_loads(sn)
    bodies = [m._body for m in members if isinstance(m, SchedulerNode)]
    if (
        len(bodies) != len(members)
        or sn.node is None
        or any(body is None or body.indirect_vars for body in bodies)
        or sum(body.op_counts[op] for body in bodies if body for op in COMPARISONS)
        != 2 * masked
    ):
        return False
    origins = [
        origin
        for origin in sn.node.get_origins()
        if origin.target is torch.ops.aten.cat.default
    ]
    if len(origins) != 1:
        return False
    cat = origins[0]
    parts = cast("list[torch.fx.Node]", cat.args[0])
    # A post-grad pass may pass dim as a keyword (normalization_aten_pass).
    dim = cast("int", cat.args[1] if len(cat.args) > 1 else cat.kwargs.get("dim", 0))
    # A symbolic size (a SymInt, which does not hash) is no length: a dynamic
    # cat fails "TypeError: unhashable type: non-nested SymInt" without this,
    # rather than "Unsupported: dynamic_shape".
    sizes = OrderedSet(
        size if isinstance(size := part.meta["val"].shape[dim], int) else None
        for part in parts
    )
    return (
        masked == len(parts)
        and 2 <= len(parts) <= RDIM_SEGMENTS_MAX
        and len(sizes) == 1
        and isinstance(size := next(iter(sizes)), int)
        and size >= RDIM_SEGMENT_MIN
    )


def looped_split_first_kernel(node: BaseSchedulerNode) -> bool:
    """Whether `node` holds the first kernel of a split reduction (Inductor's
    _split_size) whose chunks are longer than UNROLLED_RDIM_MAX values. Such
    a kernel keeps Triton's rule (HelionChoices.should_use_persistent_reduction()),
    under which it loops over chunks that long whatever its reduction hint.
    The rule loops over shorter chunks too for a hint other than INNER (past
    64 values): those first kernels are not held here."""
    return any(
        isinstance(sn, SchedulerNode)
        and isinstance(sn.node, ComputedBuffer)
        and sn.node._split_size is not None
        and V.graph.sizevars.statically_known_gt(
            sympy_product(sn.node.get_reduction_size()), UNROLLED_RDIM_MAX
        )
        for sn in node.get_nodes()
    )


def reads_long_runs(node: BaseSchedulerNode) -> bool:
    """Whether `node` holds reductions whose kernel reads their runs as a
    tile, runs of more than UNROLLED_RDIM_MAX values that it reads in a loop
    or in a block Helion rolls, as a looped split's first kernel reads its
    chunks: HelionKernel.rdim_runs(), asked of the kernel of the nodes of
    `node` (a kernel with an argmax reads the flat rdim). Not a Welford's,
    whose runs HelionKernel.rdim_runs() takes only to unroll them in a
    persistent kernel without masked parts, which loops over no run."""
    if not node.is_reduction() or isinstance(node, FusedMixOrderReductions):
        return False
    if any(
        isinstance(sn, SchedulerNode)
        and cast("ComputedBuffer", sn.node).get_reduction_type() == "welford_reduce"
        for sn in node.get_nodes()
    ):
        return False
    # masked_into_looped_split() asks on a CUDA device with cuda_backend
    # "helion": HelionScheduling, a SIMD backend, whose group is the node's
    # numel and reduction numel.
    scheduling = cast(
        "SIMDScheduling", V.graph.scheduler.get_backend(node.get_device())
    )
    numel, rnumel = cast("tuple[sympy.Expr, sympy.Expr]", node.group[1])
    node_schedule = scheduling.generate_node_schedule(node.get_nodes(), numel, rnumel)
    features = SIMDKernelFeatures(node_schedule, numel, rnumel)
    runs = HelionKernel.rdim_runs(features)
    return runs is not None and runs[1] > UNROLLED_RDIM_MAX


def reduction_beside_parts_kept_whole(
    node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> bool:
    """Whether fusing node1 and node2 puts another reduction into the kernel of
    a BatchNorm over a cat of channels that HelionChoices.parts_stay_persistent()
    kept as one kernel (kept_whole()). The lowering gave up the layout split for
    one persistent block, which HelionScheduling.rolls_factory_rdim() holds only
    while the kernel's sums add 16-bit values (HelionKernel.rdim_sums_exact).
    With the sum of squares of the same cat beside it,

        x = torch.cat([a, b], 1)  # bf16 [4, 64 + 32, 56, 56]
        return F.batch_norm(x, m, v, w, b, True), x.float().square().sum((0, 2, 3))

    the one kernel would add float32 squares too and loop over every part
    behind its mask (for tile_r in hl.tile(12544): ...), the form that took
    25.4 us where the block took 4.27; the sum takes a kernel of its own."""

    def marked(node: BaseSchedulerNode) -> bool:
        return any(
            isinstance(snode, SchedulerNode) and kept_whole(snode)
            for snode in node.get_nodes()
        )

    def other_reduction(node: BaseSchedulerNode) -> bool:
        return any(
            snode.is_reduction()
            and not (isinstance(snode, SchedulerNode) and kept_whole(snode))
            for snode in node.get_nodes()
        )

    return (marked(node1) and other_reduction(node2)) or (
        marked(node2) and other_reduction(node1)
    )


def masked_into_looped_split(
    node1: BaseSchedulerNode, node2: BaseSchedulerNode
) -> bool:
    """Whether fusing node1 and node2 puts the cat of equal parts a pointwise
    node computes under masks (segments_masked_parts()) into a reduction
    kernel that loops over chunks or runs of more than UNROLLED_RDIM_MAX
    values, a split's first kernel (looped_split_first_kernel()) or a
    reduction over runs (reads_long_runs()). The pointwise kernel emits a
    cat's equal parts as segments of their axis, whose loads carry no mask
    and serve every part (HelionScheduling.with_pointwise_segments()); the loop
    evaluates each part's masked loads per element, and each part's own:
    sum_9680481803dd's GLU backward, the cat of two [4, 64, 95696] halves
    computed from three inputs and its sum over N and W, took 100.9 us in one
    kernel over 512 runs of 95696, against 40.3 us for the cat's kernel and
    11.0 us for the split's first kernel reading its output (GB300). A
    persistent first kernel, of chunks of up to UNROLLED_RDIM_MAX, emits the
    parts as segments too: sum_456bcf55ec29's cat of two [4, 1024, 372]
    halves stays in its split's first kernel. A reduction over runs reads
    them the same way: the GLU backward of sum_39ea00f83135, the cat of two
    [4, 256, 5802] halves and its sum over N and W, took 29.1 us with the cat
    in the kernel that reads the 4 runs of 5802 of each channel as a tile,
    where the layout split's first kernel had taken 24.06 us with it. A
    pad's source, or a cat of unequal parts, keeps its masked loads in a
    kernel of its own as well, and fuses: the loop then saves the pass that
    reads its output back. (A looped kernel's segment loops,
    HelionKernel.pointwise_segments(), take no rdim that an index divides or
    that the kernel reads as runs, as the chunks and runs above are; the
    veto does not ask for them.)"""
    # HelionChoices handles every compile once helion.inductor is imported:
    # stock Inductor keeps its fusion.
    device = node1.get_device()
    if not (
        device is not None
        and device.type == "cuda"
        and inductor_config.cuda_backend == "helion"
    ):
        return False
    return any(
        segments_masked_parts(pointwise)
        and (looped_split_first_kernel(reduction) or reads_long_runs(reduction))
        for pointwise, reduction in ((node1, node2), (node2, node1))
    )


# The aten reductions of a post-grad graph (reads_reduction()).
REDUCTIONS_OF_GRAPH = OrderedSet(
    [
        *RUN_REDUCTIONS,
        torch.ops.aten.var,
        torch.ops.aten.var_mean,
        torch.ops.aten.std,
        torch.ops.aten.std_mean,
        torch.ops.aten.max,
        torch.ops.aten.min,
        torch.ops.aten.argmax,
        torch.ops.aten.argmin,
        torch.ops.aten.logsumexp,
        torch.ops.prims.var,
    ]
)
# The FX nodes reads_reduction() looks through before it gives up (and
# answers yes).
READS_REDUCTION_NODES = 64


def reads_reduction(node: torch.fx.Node) -> bool:
    """Whether FX node `node` computes on the result of a reduction: one
    among the nodes its inputs are computed from, followed through up to
    READS_REDUCTION_NODES nodes (a graph that has more counts as one that
    does)."""
    seen: OrderedSet[torch.fx.Node] = OrderedSet()
    stack = list(node.all_input_nodes)
    while stack:
        current = stack.pop()
        if current in seen or current.op != "call_function":
            continue
        if len(seen) >= READS_REDUCTION_NODES:
            # Past the cap, as 80 ops (x * 1.0001 + 0.5, 40 times) before
            # x.sum((0, 2)) of [4, 1024, 512]: counted as reading one, the
            # sum takes the layout split's two kernels, where the walk to its
            # end would find none and read the runs as a tile in one kernel.
            return True
        seen.add(current)
        target = current.target
        if (
            isinstance(target, torch._ops.OpOverload)
            and target.overloadpacket in REDUCTIONS_OF_GRAPH
        ):
            return True
        stack.extend(current.all_input_nodes)
    return False


# The FX users normalized_by() follows from a reduction before it gives up
# (and answers no): the normalization reads the statistics a few nodes after
# them (getitem, a broadcast, rsqrt(var + eps)).
NORMALIZED_BY_NODES = 16
# The most nodes normalize_region() takes in. One BatchNorm backward's
# region (its two sums, a ReLU mask, the mean's subtraction, the scales and
# dx) holds about 30; a whole-model graph adds what g is computed from (a
# ResNet's residual stream, about 3 nodes a block above it) and, where the
# input gradients of several BatchNorms are added (a pre-activation ResNet's
# identity adds), their backwards as well.
REGION_NODES = 4096
# The FX node meta key under which normalize_region() keeps a sum's region,
# which each sum of the region shares.
NORMALIZE_REGION = "helion_normalize_region"


# The dtype conversions input_sources() looks through: a bf16 BatchNorm's
# var_mean reads x converted to float32, and its normalization reads x itself,
# sub(arg0_1, getitem_1), whose promotion converts it.
CONVERSIONS = OrderedSet(
    [torch.ops.prims.convert_element_type.default, torch.ops.aten._to_copy.default]
)


def input_sources(node: torch.fx.Node) -> list[torch.fx.Node]:
    """FX node `node`'s input, then the value each conversion converts."""
    sources = node.all_input_nodes[:1]
    while sources and sources[-1].target in CONVERSIONS and sources[-1].all_input_nodes:
        sources.append(sources[-1].all_input_nodes[0])
    return sources


def normalized_by(node: torch.fx.Node) -> bool:
    """Whether the input of FX node `node`, a var_mean, is read again by a
    node that reads `node`'s outputs too, among the first NORMALIZED_BY_NODES
    nodes computed from them: the normalization of a BatchNorm or LayerNorm,
    (x - mean) * rsqrt(var + eps), which reads the rdim again after its
    statistics and makes their kernel persistent under the CuTe backend
    (PERSISTENT_WELFORD_RDIM, rereads_rdim()). The input counts before its
    dtype conversions as well (input_sources()). The graph's output, which
    may return the input beside its statistics, computes nothing from them."""
    sources = input_sources(node)
    computed: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = list(node.users)
    while queue and len(computed) < NORMALIZED_BY_NODES:
        current = queue.pop(0)
        if current in computed or current.op == "output":
            continue
        computed.add(current)
        queue.extend(current.users)
    return any(
        user is not node and user in computed
        for source in sources
        for user in source.users
    )


def gradient_sum_of_normalize(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is a sum over dims that its result normalizes
    again: a node of the input's size, among the first NORMALIZED_BY_NODES
    computed from the sum (breadth first, the graph's output left out),
    combines it with a value computed within a few pointwise steps
    (operand_sweep()) from a value of that size the sum adds up, as the
    input gradient of a BatchNorm or LayerNorm in training does with its two
    sums, sum(g) and sum(g * (x - mean)):

        dx = (g - sum(g) / n - (x - mean) * sum(g * (x - mean)) * rstd**2 / n) * w * rstd

    Its one kernel reads g and x again after the sums, as a BatchNorm's
    normalize reads x again after its statistics (normalized_by())."""
    numels = sum_numels(node) if is_sum(node) else None
    if numels is None:
        return False
    numel = numels[0]
    operands = operand_sweep(node.all_input_nodes[0], OrderedSet())
    full_operands = OrderedSet(n for n in operands if full_size(n, numel))
    computed: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = list(node.users)
    while queue and len(computed) < NORMALIZED_BY_NODES:
        current = queue.pop(0)
        if current in computed or current.op == "output":
            continue
        computed.add(current)
        queue.extend(current.users)
    for current in computed:
        if not full_size(current, numel):
            continue
        others = [n for n in current.all_input_nodes if n not in computed]
        if any(operand_sweep(other, computed) & full_operands for other in others):
            return True
    return False


def full_size(node: torch.fx.Node, numel: int) -> bool:
    """Whether FX node `node` is a tensor of `numel` elements, its size
    static (a symbolic one would take a guard to compare)."""
    value = node.meta.get("val")
    return (
        isinstance(value, torch.Tensor)
        and isinstance(value.numel(), int)
        and value.numel() == numel
    )


def gradient_sums_stay_whole(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is a sum of a BatchNorm's input gradient (or a
    sibling sum reducing the same pre-conversion tensor over the same dims)
    that keeps its one kernel on 16-bit values: its region
    (normalize_region()) reads 16-bit values (sums_16bit_reads()), and one of
    the region's sums of as many values into as many outputs as `node` is a
    gradient sum of a normalize (gradient_sum_of_normalize()). Every such sum
    of the region, the region being the same from each of its sums, answers
    alike: the backward's sums and their sibling sums keep one kernel or take
    the layout split together."""
    key = sum_numels(node) if is_sum(node) else None
    if key is None:
        return False
    region = normalize_region(node)
    if region is None or not sums_16bit_reads(node, region):
        return False
    if key not in region.normalizes:
        region.normalizes[key] = any(
            gradient_sum_of_normalize(other)
            for other in region.nodes
            if is_sum(other) and sum_numels(other) == key
        )
    return region.normalizes[key]


def is_sum(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is an aten.sum of a tensor."""
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.overloadpacket is torch.ops.aten.sum
        and bool(node.all_input_nodes)
    )


def sum_numels(node: torch.fx.Node) -> tuple[int, int] | None:
    """The numels of FX node `node`'s input and of its result, or None
    unless both are static."""
    value, result = node.all_input_nodes[0].meta.get("val"), node.meta.get("val")
    if isinstance(value, torch.Tensor) and isinstance(result, torch.Tensor):
        numels = value.numel(), result.numel()
        if all(isinstance(numel, int) for numel in numels):
            return numels
    return None


def in_region(node: torch.fx.Node) -> bool:
    """Whether FX node `node` can join a region (normalize_region()): a
    pointwise op or one of NORMALIZE_VIEW_OPS, which a kernel computes from
    what it reads, or a sum."""
    target = node.target
    return node.op == "call_function" and (
        target in NORMALIZE_VIEW_OPS
        or (
            isinstance(target, torch._ops.OpOverload)
            and (
                torch.Tag.pointwise in target.tags
                or target.overloadpacket is torch.ops.aten.sum
            )
        )
    )


@dataclasses.dataclass
class NormalizeRegion:
    """A region of sums (normalize_region()) and what it reads."""

    nodes: OrderedSet[torch.fx.Node]
    # Whether a cat or a pad is among the tensors it reads.
    masked_parts: bool
    # The dtypes of the floating tensors of static size it reads, by numel.
    read_dtypes: dict[int, OrderedSet[torch.dtype]]
    # gradient_sums_stay_whole()'s answers, by sum_numels().
    normalizes: dict[tuple[int, int], bool]


def sum_reduced_dims(node: torch.fx.Node) -> frozenset[int] | None:
    """The canonical non-negative dims FX node `node`, an aten.sum, reduces,
    or None unless its input tensor rank and reduced dims are static ints."""
    assert callable(node.target)
    normalized = normalize_function(
        node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True
    )
    if normalized is None:
        return None
    inp = normalized.kwargs.get("input")
    if not isinstance(inp, torch.fx.Node) or not isinstance(
        value := inp.meta.get("val"), torch.Tensor
    ):
        return None
    ndim = value.ndim
    dims = normalized.kwargs.get("dim")
    if isinstance(dims, int):
        dims = [dims]
    if dims is None:
        return frozenset(range(ndim))
    if not isinstance(dims, (list, tuple)):
        return None
    if not dims:
        return frozenset(range(ndim))
    if ndim == 0 or not all(isinstance(d, int) for d in dims):
        return None
    return frozenset(d % ndim for d in dims)


def reduces_matrix_axis(
    node: torch.fx.Node, axes: Sequence[tuple[int, int]], *, batched: bool = False
) -> bool:
    """Can a reduction use one full matrix axis after views?

    For [P, N, M/P] reduced over (0, 2), collapse the two reduced
    sizes into M only if their strides form one run with step N.
    The span alone cannot distinguish gaps from repeated reads.
    """
    dims = sum_reduced_dims(node)
    value = node.all_input_nodes[0].meta.get("val")
    if (
        not dims
        or not isinstance(value, torch.Tensor)
        or not all(isinstance(v, int) for v in (*value.shape, *value.stride()))
    ):
        return False
    expected = sorted(pair for pair in axes if pair[0] != 1)
    layout = list(zip(value.shape, value.stride(), strict=True))
    kept = []
    batch: list[int] = []
    if batched:
        # [2, 8, M, N] holds the 16 matrices of a product over [16, M, N].
        numel, step = axes[0]
        batch = [i for i, (size, stride) in enumerate(layout) if stride >= step]
        if (
            dims.intersection(batch)
            or contiguous_run(value, batch, stride=step) != numel * step
        ):
            return False
        kept.append(axes[0])
    elif sorted(pair for pair in layout if pair[0] != 1) == expected:
        return True
    step = 0
    extent = 1
    for i, (size, stride) in enumerate(layout):
        if size == 1 or i in batch:
            continue
        if i in dims:
            extent *= size
            step = stride
        else:
            kept.append((size, stride))
    if not step or contiguous_run(value, list(dims), stride=step) != extent * step:
        return False
    kept.append((extent, step))
    return sorted(kept) == expected


def same_sum_axes(node: torch.fx.Node, matrix: torch.fx.Node) -> bool:
    value = matrix.meta.get("val")
    return (
        isinstance(value, torch.Tensor)
        and all(isinstance(v, int) for v in (*value.shape, *value.stride()))
        and reduces_matrix_axis(
            node, list(zip(value.shape, value.stride(), strict=True))
        )
    )


def sibling_sums(node: torch.fx.Node) -> list[torch.fx.Node]:
    """Other aten.sum nodes reducing the same pre-conversion tensor
    (input_sources()[-1]) over the same dims (sum_reduced_dims()): e.g. a
    bfloat16 sum of a ReLU backward's output alongside a BatchNorm backward's
    float32 sum of that same output. Walking forward only through CONVERSIONS
    keeps the relation symmetric — two sums match iff they share
    (input_sources()[-1], sum_reduced_dims()) — without pulling in unrelated
    users such as a ResNet residual add."""
    dims = sum_reduced_dims(node)
    sources = input_sources(node)
    if dims is None or not sources:
        return []
    source = sources[-1]
    seen: OrderedSet[torch.fx.Node] = OrderedSet()
    pending = [source]
    siblings: list[torch.fx.Node] = []
    while pending:
        current = pending.pop()
        if current in seen:
            continue
        seen.add(current)
        for user in current.users:
            if user.target in CONVERSIONS:
                pending.append(user)
            elif (
                user is not node
                and is_sum(user)
                and input_sources(user)[-1] is source
                and sum_reduced_dims(user) == dims
            ):
                siblings.append(user)
    return siblings


def normalize_region(node: torch.fx.Node) -> NormalizeRegion | None:
    """The region of FX node `node`, a sum, or None past REGION_NODES nodes:
    the nodes that can join it (in_region()) reached from `node` through
    their operands, through the users of the nodes computed from a sum, and
    through sibling sums reducing the same pre-conversion tensor over the same
    dims (sibling_sums()). It holds the sums, what they add up and is computed
    from (g and x of a BatchNorm backward, and what g is computed from), and
    what is computed from them (dx, which combines a backward's two sums); a
    user of g that computes nothing from a sum, such as a ResNet's shortcut
    add, stays out. Graph inputs and the outputs of other ops (a convolution's,
    a getitem's, a cat's) are what it reads.

    The region is the same from each of its sums: a path between two sums
    runs through nodes computed from a sum (and backwards through their
    operands) or between sibling sums sharing (input_sources()[-1],
    sum_reduced_dims()), both symmetric, so each sum reaches the other. The
    region is kept in each sum's meta (NORMALIZE_REGION), and a region past
    the cap is past it from each of its sums."""
    if NORMALIZE_REGION in node.meta:
        return node.meta[NORMALIZE_REGION]
    found: OrderedSet[torch.fx.Node] = OrderedSet()
    computed: OrderedSet[torch.fx.Node] = OrderedSet()
    queue: list[tuple[torch.fx.Node, bool]] = [(node, True)]
    complete = True
    while queue:
        current, from_sum = queue.pop()
        if not in_region(current):
            continue
        if current not in found:
            if len(found) == REGION_NODES:
                complete = False
                break
            found.add(current)
            queue.extend((operand, False) for operand in current.all_input_nodes)
        if (from_sum or is_sum(current)) and current not in computed:
            # Computed from a sum: what it computes joins the region too, as do
            # sibling sums over the same pre-conversion tensor and dims.
            computed.add(current)
            queue.extend((user, True) for user in current.users)
            if is_sum(current):
                queue.extend((sibling, True) for sibling in sibling_sums(current))
    region = None
    if complete:
        reads = OrderedSet(
            operand
            for current in found
            for operand in current.all_input_nodes
            if operand not in found
        )
        read_dtypes: dict[int, OrderedSet[torch.dtype]] = {}
        for read in reads:
            value = read.meta.get("val")
            if isinstance(value, torch.Tensor) and value.is_floating_point():
                numel = value.numel()
                # A read of symbolic size is no full-size read of a static sum.
                if isinstance(numel, int):
                    read_dtypes.setdefault(numel, OrderedSet()).add(value.dtype)
        region = NormalizeRegion(
            found,
            any(read.target in MASKED_PART_OPS for read in reads),
            read_dtypes,
            {},
        )
    for current in found:
        if is_sum(current):
            current.meta[NORMALIZE_REGION] = region
    return region


def sums_16bit_reads(
    node: torch.fx.Node, region: NormalizeRegion | None = None
) -> bool:
    """Whether the full-size tensors that `region`, FX node `node`'s
    (normalize_region()) if None, reads are float16 or bfloat16, none of
    them a cat or a pad: the tensors of the input size of `node`, a sum,
    that the region reads, g and x of a BatchNorm's input gradient, the same
    for both of its sums. Its one kernel sums them in float32 as accurately
    as stock Inductor's kernel does; float64 values keep the layout split (a
    float64 BatchNorm backward over [32, 512, 16, 16] had dx's "offset"
    error at 1.96 float64 spacings as one kernel, against stock's 0.31 and
    the split's 0.34; H100, sweep_variants.py), and float32 values keep it
    too, where the sweep found the one kernel as accurate as the split but
    not everywhere as stock. A cat or a pad among the reads (a BatchNorm
    over DenseNet's cat of channels) is read behind its masks, in every
    part, where the layout split reads each part's runs as views
    (parts_stay_persistent())."""
    if region is None:
        region = normalize_region(node)
    numels = sum_numels(node)
    if region is None or region.masked_parts or numels is None:
        return False
    dtypes = region.read_dtypes.get(numels[0], OrderedSet())
    return bool(dtypes) and all(
        dtype in (torch.float16, torch.bfloat16) for dtype in dtypes
    )


def operand_sweep(
    start: torch.fx.Node, stop: OrderedSet[torch.fx.Node]
) -> OrderedSet[torch.fx.Node]:
    """`start` and the values it is computed from by pointwise ops, views and
    conversions (computed_in_kernel()), breadth first through at most
    NORMALIZED_BY_NODES nodes, not entering `stop`: what one sweep of a
    kernel over `start`'s elements reads or computes."""
    found: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = [start]
    while queue and len(found) < NORMALIZED_BY_NODES:
        current = queue.pop(0)
        if current in found or current in stop:
            continue
        found.add(current)
        if computed_in_kernel(current):
            queue.extend(current.all_input_nodes)
    return found


# The view ops a BatchNorm's normalize reads its statistics through (the
# [1, C, 1, 1] statistics squeezed for the running statistics and unsqueezed
# for the normalize), which rdim_operand_bytes() walks past as it does past
# pointwise ops.
NORMALIZE_VIEW_OPS = OrderedSet(
    [
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.expand.default,
    ]
)
# The most nodes rdim_operand_bytes() walks from a var_mean's outputs, and the
# most reads_back_to() reads back from each operand to see whether the operand
# comes from those outputs through another kernel.
RDIM_OPERAND_NODES = 4 * NORMALIZED_BY_NODES


def computed_in_kernel(node: torch.fx.Node) -> bool:
    """Whether a kernel computes FX node `node` from what it reads, rather
    than reading it as some kernel stored it: a pointwise op, a getitem or
    one of NORMALIZE_VIEW_OPS, against a graph input or the output of a
    convolution, a matmul, a reduction or a copy_."""
    target = node.target
    return node.op == "call_function" and (
        target is operator.getitem
        or target in NORMALIZE_VIEW_OPS
        or (
            isinstance(target, torch._ops.OpOverload)
            and torch.Tag.pointwise in target.tags
        )
    )


def reads_back_to(
    operand: torch.fx.Node, node: torch.fx.Node, ends: OrderedSet[torch.fx.Node]
) -> bool:
    """Whether FX node `operand` is computed from a node of `ends`, nodes
    computed from FX node `node`: a breadth-first walk of its inputs that
    leaves out the nodes before `node` in the graph, which nothing computed
    from `node` can precede (a graph input, a block's residual computed
    before its BatchNorm). Past RDIM_OPERAND_NODES nodes after `node` it
    answers yes, so rdim_operand_bytes() counts no operand it could not
    clear."""
    seen: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = [operand]
    while queue:
        current = queue.pop(0)
        if current in ends:
            return True
        if current in seen or current < node:
            continue
        if len(seen) == RDIM_OPERAND_NODES:
            return True
        seen.add(current)
        queue.extend(current.all_input_nodes)
    return False


def rdim_operand_bytes(node: torch.fx.Node) -> int:
    """The bytes of an element of each tensor that the one kernel of FX node
    `node`, a var_mean whose statistics normalize its input, reads along its
    rdim: the input as stored (input_sources()) and every other operand of
    the input's size that the pointwise ops and views computed from the
    statistics read (getitem, the normalize, a ResNet block's residual added
    after it, the ReLU), each tensor once. These are the buffers whose
    packets one trip over the flat rdim keeps (one_trip_runs()). The walk
    stays in that kernel: it stops at a node with an operand computed from
    the kernel's values through another kernel (reads_back_to(): the next
    block's residual add, whose other operand a convolution and its
    BatchNorm compute from this block's output, or a squeeze-and-excitation
    product, whose scale a mean over the output computes), after
    RDIM_OPERAND_NODES nodes, and at every node a kernel does not compute
    from what it reads (computed_in_kernel(): a copy_ into a running
    statistic, a convolution)."""
    source = input_sources(node)[-1]
    value = source.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return 0
    computed: OrderedSet[torch.fx.Node] = OrderedSet([node])
    operands: OrderedSet[torch.fx.Node] = OrderedSet([source])
    queue = list(node.users)
    while queue and len(computed) < RDIM_OPERAND_NODES:
        current = queue.pop(0)
        if current in computed or not computed_in_kernel(current):
            continue
        others = [
            operand for operand in current.all_input_nodes if operand not in computed
        ]
        if any(reads_back_to(operand, node, computed) for operand in others):
            continue
        computed.add(current)
        queue.extend(current.users)
        for operand in others:
            other = operand.meta.get("val")
            if not isinstance(other, torch.Tensor) or other.numel() != value.numel():
                continue
            # A conversion of a stored tensor (a graph input, a convolution's
            # output) reads that tensor in its own dtype; a conversion of a
            # value a kernel computes (another BatchNorm's output, added as a
            # downsampling block's residual) counts in the converted dtype.
            if operand.target in CONVERSIONS and operand.all_input_nodes:
                stored = input_sources(operand)[-1]
                if not computed_in_kernel(stored):
                    operand = stored
            operands.add(operand)
    return sum(
        cast("torch.Tensor", operand.meta["val"]).dtype.itemsize
        for operand in operands
        if isinstance(operand.meta.get("val"), torch.Tensor)
    )


def fills_the_sms(
    node: torch.fx.Node,
    runs: int,
    reduction_numel: int,
    numel: int,
    device: torch.device,
    one_trip: bool = True,
) -> bool:
    """Whether the one kernel of FX node `node`, a var_mean (or, without
    `one_trip`, a BatchNorm backward's sum or sibling sum,
    gradient_sums_stay_whole()) over
    `numel` channels of `runs` runs and `reduction_numel` values whose
    statistics normalize its input, keeps the SMs of `device` busy. Its persistent
    kernel (an rdim of up to PERSISTENT_WELFORD_RDIM) puts each channel on
    one CTA and unrolls up to UNROLL_RUNS_MAX runs into one block; where one
    trip over the rdim cannot hold its packets either (next_power_of_2(
    reduction_numel) times rdim_operand_bytes() past ONE_TRIP_PACKET_BYTES,
    one_trip_runs()), that block holds the whole channel in registers and its
    CTA runs alone on its SM, so the channels need to be at least
    PERSISTENT_CHANNELS_PER_SM per SM. A loop over the rdim (also with
    config.triton.persistent_reductions off), more runs read flat, or a
    channel one trip holds keep the SMs busy as they are. The sums of a
    BatchNorm backward and any sibling sum read different operands (g, and g
    and x), which would weigh one trip differently for each: without `one_trip`
    the channel count alone decides, the same for all of them, so their kernel
    stays one."""
    if (
        runs > UNROLL_RUNS_MAX
        or reduction_numel > PERSISTENT_WELFORD_RDIM
        or not inductor_config.triton.persistent_reductions
    ):
        return True
    if (
        one_trip
        and next_power_of_2(reduction_numel) * rdim_operand_bytes(node)
        <= ONE_TRIP_PACKET_BYTES
    ):
        return True
    sms = DeviceProperties.create(device).multi_processor_count
    return numel >= PERSISTENT_CHANNELS_PER_SM * sms


# The ops whose output is masked parts (ops.masked()): a cat's, a pad's.
MASKED_PART_OPS = OrderedSet(
    [torch.ops.aten.cat.default, torch.ops.aten.constant_pad_nd.default]
)


def reads_masked_parts(node: torch.fx.Node) -> bool:
    """Whether the input of FX node `node`, before its dtype conversions
    (input_sources()), is a cat or a pad: a BatchNorm over a cat of channels,
    whose kernel reads masked parts, which HelionKernel.rdim_runs() does not
    unroll (masked_parts())."""
    sources = input_sources(node)
    return bool(sources) and sources[-1].target in MASKED_PART_OPS


def cat_of_kept_dim(node: torch.fx.Node) -> bool:
    """Whether the input of FX node `node`, a var_mean, before its dtype
    conversions (input_sources()), is a cat along a dim the var_mean keeps:
    a BatchNorm over a cat of channels (DenseNet's), whose masked parts cut
    its kernel's pointwise axis, where a cat along a reduced dim would cut
    the rdim."""
    sources = input_sources(node)
    if not sources or sources[-1].target is not torch.ops.aten.cat.default:
        return False
    cat = sources[-1]
    value = cat.meta.get("val")
    dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
    if not isinstance(value, torch.Tensor) or not isinstance(dims, (list, tuple)):
        return False
    rank = value.dim()
    cat_dim = cat.args[1] if len(cat.args) > 1 else cat.kwargs.get("dim", 0)
    reduced = [dim for dim in dims if isinstance(dim, int)]
    if not isinstance(cat_dim, int) or len(reduced) != len(dims):
        return False
    return cat_dim % rank not in {dim % rank for dim in reduced}


def late_rdim_reads(node: torch.fx.Node) -> int:
    """How many tensors of the size of FX node `node`'s input, a var_mean's,
    the first NORMALIZED_BY_NODES nodes of that size computed from its
    statistics read beside them and that input: the residual a BatchNorm's
    output adds, relu(batch_norm(x)) + r, which its one kernel would read
    along the rdim only after its reductions (HelionScheduling.late_reads()).
    The statistics' own nodes, their running copies and the per-channel
    weight and bias, are smaller; they are walked through but not counted
    (a BatchNorm in training reaches r's add 20 nodes after its var_mean,
    the 7th of its input's size)."""
    sources = input_sources(node)
    value = sources[0].meta.get("val") if sources else None
    if not isinstance(value, torch.Tensor):
        return 0
    numel = value.numel()

    def full(current: torch.fx.Node) -> bool:
        other = current.meta.get("val")
        return isinstance(other, torch.Tensor) and other.numel() == numel

    seen: OrderedSet[torch.fx.Node] = OrderedSet()
    computed: OrderedSet[torch.fx.Node] = OrderedSet()
    queue = list(node.users)
    while (
        queue
        and len(computed) < NORMALIZED_BY_NODES
        and len(seen) < 4 * NORMALIZED_BY_NODES
    ):
        current = queue.pop(0)
        if current in seen or current.op == "output":
            continue
        seen.add(current)
        if full(current):
            computed.add(current)
        queue.extend(current.users)
    reads: OrderedSet[torch.fx.Node] = OrderedSet(
        arg
        for current in computed
        for arg in current.all_input_nodes
        if arg is not node and arg not in seen and arg not in sources and full(arg)
    )
    return len(reads)


def batch_norm_over_parts(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is a BatchNorm's var_mean in training (its
    statistics normalize its input, normalized_by()) over a cat along a dim
    it keeps (cat_of_kept_dim()): DenseNet's BatchNorm over a cat of
    channels."""
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.overloadpacket in WELFORD_RUN_REDUCTIONS
        and normalized_by(node)
        and cat_of_kept_dim(node)
    )


def batch_norm_in_training(node: torch.fx.Node) -> bool:
    """Whether FX node `node` is a BatchNorm's var_mean in training: a
    var_mean whose statistics normalize its input (normalized_by()), not over
    a cat or a pad (reads_masked_parts()). HelionChoices.reads_runs() and
    HelionChoices.batch_norm_stays_whole() keep such a reduction's one kernel
    where the layout split would pay."""
    return (
        isinstance(node.target, torch._ops.OpOverload)
        and node.target.overloadpacket in WELFORD_RUN_REDUCTIONS
        and normalized_by(node)
        and not reads_masked_parts(node)
    )


# Scalar instructions per element of an operand transform. Count from
# the first vector load to the last shared store, including conversions
# and out-of-line math, divided by the number of elements. For example,
#     tmp = torch.exp2(w[tile_x, tile_r].float()).bfloat16()
#     acc = torch.addmm(acc, a[tile_y, tile_r], tmp.T)
# costs about six instructions per element. Charge one for ordinary
# arithmetic. The loop's bookkeeping and addressing are not arithmetic.
_OPERAND_INSTRUCTIONS = {
    "load": 0,
    "store": 0,
    "output": 0,
    "constant": 0,
    "index_expr": 0,
    "indirect_indexing": 0,
    "masked": 0,
    "to_dtype": 0,
    "exp2": 6,
    "rsqrt": 6,
    "sigmoid": 6,
    "truediv": 6,
    "exp": 8,
    "reciprocal": 9,
    "tanh": 13,
    "erf": 14,
    "cosh": 17,
    "atan": 20,
    "asin": 24,
    "expm1": 25,
    "log": 27,
    "log10": 28,
    "sinh": 28,
    "log1p": 29,
    "log2": 29,
    "acos": 30,
    "atanh": 36,
    "sqrt": 41,
    "acosh": 42,
    "asinh": 42,
    "erfc": 48,
    "fmod": 65,
    "remainder": 68,
    "pow": 79,
    "sin": 82,
    "cos": 85,
    "tan": 85,
    "atan2": 157,
}


class HelionChoices(InductorChoices):
    """Inductor's heuristics, with the changes the methods below make for
    cuda_backend "helion". The first: the matmuls a Helion kernel emits are
    lowered to dot reductions. relu(a @ b + c) is then one Helion kernel:

        helion_fused_add_mm_relu_0(arg0_1, arg1_1, arg2_1, buf1)

    instead of cuBLAS and a Helion epilogue:

        extern_kernels.mm(arg0_1, arg1_1, out=buf0)
        helion_fused_add_relu_0(reinterpret_tensor(buf1, ...), arg2_1, ...)
    """

    def use_native_matmul(self, mat1: IRNode, mat2: IRNode) -> bool:
        """With cuda_backend "helion", lower mat1 @ mat2 to a dot when a Helion
        kernel emits it; otherwise decide as InductorChoices does.

        A dot that HelionScheduling cannot emit fails the compile, so this
        declines what is known at lowering time not to become a Helion kernel,
        which keeps its extern kernel: e.g. relu(a @ b) with a dynamic dim of a,
        or relu(h[:, -1] @ b) with a dynamic dim 1 of h, whose size s is in the
        stride (64*s) and offset (64*s - 64) of h[:, -1]. What only scheduling
        shows still fails: an operand with an indirect load that needs a bounds
        check, as in a[i] @ b with an i of unknown range, or a fused epilogue
        that Helion does not emit, as in a @ b + torch.tensor(2.0) with the
        scalar on the CPU.

        CuTe exposes computed operands to the scheduler for fusion."""
        device = mat1.get_device_or_error()
        if not (device.type == "cuda" and inductor_config.cuda_backend == "helion"):
            return super().use_native_matmul(mat1, mat2)
        native = (
            native_matmul_enabled()
            and python_wrapper()
            and mat1.get_dtype() in MATMUL_DTYPES
            and static_layout(mat1)
            and static_layout(mat2)
            # The CuTe path restores the matrix axes Inductor drops for a
            # single row or column (dot_layouts), including a decode GEMV.
            and min(int(n) for n in (*mat1.get_size()[-2:], mat2.get_size()[-1]))
            >= (1 if config.backend == "cute" else 2)
        )
        if native and config.backend == "cute":
            # Expose competing placements to fusion (realize_dot_operand).
            # A pad is computed by its own kernel, and the dot reads its buffer
            # as tiles. For a @ b with b [512, 197951] column-major, whose N
            # pad_mm pads to 197952:
            #     # helion_fused_mm_0: the pad
            #     for tile_y, tile_x in hl.tile([512, 197952]):
            #         ...
            #         out0[tile_y, tile_x] = tmp12.to(torch.bfloat16)
            #     # helion_fused_mm_1: the matmul
            #         tmp1 = in1[tile_r, tile_x]
            #         acc = torch.addmm(acc, tmp0, tmp1)
            # Inlined in the dot, each [tile_r, tile_x] tile of the pad is
            # recomputed for every tile_y, by a masked flat load of b:
            #     tmp6 = hl.load(in1, [tile_r.index.reshape([tile_r, 1]) + 512*(tile_x.index)], extra_mask=tmp5).to(torch.float32)
            #     tmp8 = torch.where(tmp5, tmp6, tmp7)
            #     ...
            #     acc = torch.addmm(acc, tmp0, tmp14)
            # which CuTe runs on its SIMT dot: 50.5 ms against 1.0 ms for both
            # kernels (256 x 197951 x 512 on a B200, default configs). Triton
            # keeps the pad in the dot, where it costs the mask arithmetic of
            # loads the dot makes anyway: 125 us, against 486 us for both
            # kernels, whose pad reads and writes all of b.
            for operand in (mat1, mat2):
                realize_dot_operand(operand)
        return native

    @staticmethod
    def _plan(
        mat1: IRNode, mat2: IRNode | None = None, operands: Sequence[int] = ()
    ) -> MatmulPlan:
        """The backend's plan for mat1 @ mat2 (torch.bmm at rank 3). Without mat2
        it reads mat1's dtype and device only; with it, the sizes, which
        static_layout() proved constant, and the strides and storage offsets of
        `operands` (0: mat1, 1: mat2), whose layouts the caller has."""
        backend = _backend()
        if backend is None:
            return MatmulPlan()
        sizes: dict[str, Any] = {}
        if mat2 is not None:
            *batch, m, k = (int(size) for size in mat1.get_size())
            n = int(mat2.get_size()[-1])
            # Static layout permits symbolic strides on singleton dimensions.
            # GEMV and outer products need none of the dense-GEMM rewrites.
            if 1 in (m, n, k):
                return MatmulPlan()
            sizes.update(
                rank=2 + len(batch),
                batch=batch[0] if batch else None,
                m=m,
                n=n,
                k=k,
            )
            for operand in operands:
                mat = (mat1, mat2)[operand]
                # BaseView.get_layout() returns its source layout. After
                # exposing a pointwise operand, e.g. (x * scale).flatten(0, 1),
                # that can have four strides for a three-axis bmm. Only a
                # ReinterpretView carries strides for the view itself.
                view = mat.data if isinstance(mat, TensorBox) else mat
                if isinstance(view, BaseView) and not isinstance(view, ReinterpretView):
                    return MatmulPlan()
                # A prologue on a graph input can disappear into the dot.
                # Its tentative strides are no basis for transposing
                # gelu(a) @ b into b.T @ gelu(a).T. A buffer computed by
                # an earlier dot's epilogue will be stored either way.
                # A direct pad also keeps its plan, since the scheduler
                # never broadcasts it across the other operand's axis.
                if (
                    isinstance(mat.get_layout(), FlexibleLayout)
                    and isinstance(
                        buf := V.graph.try_get_buffer(mat.get_name()), ComputedBuffer
                    )
                    and isinstance(buf.data, Pointwise)
                    and not padded_operand(buf.data)
                    and "dot" not in dot_operand_reductions(buf.data)
                ):
                    return MatmulPlan()
                name = "ab"[operand]
                strides = tuple(int(stride) for stride in mat.get_layout().stride)
                sizes[f"{name}_strides"] = strides
                sizes[f"{name}_offset"] = storage_offset(mat)
        facts = _facts(mat1.get_dtype(), mat1.get_device_or_error(), **sizes)
        return backend.inductor_matmul_plan(facts)

    def transpose_matmul(self, mat1: IRNode, mat2: IRNode) -> bool:
        """Whether helion.inductor lowers mat1 @ mat2 as its transposed product
        (lowering/mm.py, MatmulPlan.transpose). Asks use_native_matmul() first,
        which may realize a computed operand. Inert outside cuda_backend "helion",
        as are the other matmul questions below."""
        if not (
            mat1.get_device_or_error().type == "cuda"
            and inductor_config.cuda_backend == "helion"
            and self._plan(mat1).may_transpose
            and self.use_native_matmul(mat1, mat2)
        ):
            return False
        if mat1.maybe_get_layout() is None or mat2.maybe_get_layout() is None:
            return False
        return self._plan(mat1, mat2, (0, 1)).transpose

    def transpose_bmm(self, mat1: IRNode, mat2: IRNode) -> bool:
        """Whether helion.inductor lowers torch.bmm(mat1, mat2) as its transposed
        product (lowering/mm.py, MatmulPlan.transpose)."""
        if not self._rewritable(mat1, mat2):
            return False
        if mat1.maybe_get_layout() is None or mat2.maybe_get_layout() is None:
            return False
        if int(mat1.get_size()[0]) == 1:
            # (one matrix is no batch, and static_layout() leaves its stride open)
            return False
        return self._plan(mat1, mat2, (0, 1)).transpose

    def copy_matmul_b(self, mat1: IRNode, mat2: IRNode) -> bool:
        """Whether helion.inductor lowers mat1 @ mat2 over a K-major copy of mat2
        (lowering/mm.py, MatmulPlan.copy_b_k_major)."""
        if not self._rewritable(mat1, mat2):
            return False
        if mat1.maybe_get_layout() is None or mat2.maybe_get_layout() is None:
            return False
        return self._plan(mat1, mat2, (0, 1)).copy_b_k_major

    @staticmethod
    def may_rewrite(mat1: IRNode) -> bool:
        """Whether the backend may copy, stage or pad the operands of a matmul of
        mat1, or transpose it as a bmm (MatmulPlan.may_rewrite). Reads no layout
        and realizes nothing, so lowering/mm.py asks it before it reads a zero
        pad's FX nodes."""
        return (
            mat1.get_device_or_error().type == "cuda"
            and inductor_config.cuda_backend == "helion"
            and HelionChoices._plan(mat1).may_rewrite
        )

    def _rewritable(self, mat1: IRNode, mat2: IRNode) -> bool:
        """may_rewrite(), then use_native_matmul(), which may realize a
        computed operand."""
        return self.may_rewrite(mat1) and self.use_native_matmul(mat1, mat2)

    def stage_matmul_operand(
        self, mat1: IRNode, mat2: IRNode, operand: int
    ) -> int | None:
        """The row stride of an aligned copy of operand `operand` of mat1 @ mat2
        (0: mat1, 1: mat2) that helion.inductor writes ahead of the product, or
        None to read the operand as it is (lowering/mm.py, MatmulPlan.stage)."""
        if not self._rewritable(mat1, mat2):
            return None
        if (mat1, mat2)[operand].maybe_get_layout() is None:
            # a Pointwise not yet realized, whose strides are Inductor's to pick
            return None
        return self._plan(mat1, mat2, (operand,)).stage[operand]

    def pad_matmul_output(
        self, mat1: IRNode, mat2: IRNode, operand: int, *, exact: bool
    ) -> bool:
        """Whether helion.inductor computes mat1 @ mat2, the product of the source
        of pad_mm's zero pad of mat1's M (operand 0) or mat2's N (operand 1),
        into a padded output instead (lowering/mm.py, MatmulPlan.pad_output),
        for a product it lowers as written. With `exact`, something can read
        past the slices, so the pad holds eager's values, a reduction over the
        other operand: declined where that operand is larger than the source,
        which the pad kernel would copy."""
        if not self._rewritable(mat1, mat2):
            return False
        source, other = (mat1, mat2)[operand], (mat1, mat2)[1 - operand]
        if source.maybe_get_layout() is None:
            return False
        if exact and int(other.get_numel()) > int(source.get_numel()):
            return False
        return (
            self._plan(mat1, mat2, (operand,)).pad_output[operand]
            and self.stage_matmul_operand(mat1, mat2, 1 - operand) is None
            and not self.transpose_matmul(mat1, mat2)
            and not self.copy_matmul_b(mat1, mat2)
        )

    @staticmethod
    def should_use_persistent_reduction(
        features: SIMDKernelFeatures, cooperative_reduction: bool
    ) -> bool:
        """Whether a reduction kernel reads each row as one block, as
        HelionKernel.should_use_persistent_reduction() asks. With cuda_backend
        "helion" the answer is yes for a kernel of sums, maxes and the like,
        whatever the rdim's length or stride: the kernel writes the rdim as one
        block and leaves the choice between reading it whole and a loop over
        chunks of it to Config.reduction_loops, which the autotuner picks.
        x.sum(-1) of a [8192, 262144] x:

            for tile_x in hl.tile(8192):
                tmp0 = in0[tile_x, :]
                tmp1 = torch.sum(tmp0, -1)

        where the loop Triton's rule asks for (an inner reduction of up to 1024
        elements, another of up to 64) fixes the loop, its chunk and the
        reduction of each chunk in the generated code:

            for tile_x in hl.tile(8192):
                acc = hl.zeros([tile_x], dtype=torch.float32)
                for tile_r in hl.tile(262144):
                    tmp0 = in0[tile_x, tile_r]
                    acc = acc + torch.sum(tmp0, -1)

        A kernel with a matmul keeps Triton's rule, which loops over K, unless the
        backend's plan keeps its K loop or reads K whole (dot_keeps_k_loop(),
        dot_reads_k_whole()); so does a kernel with a Welford or online-softmax
        reduction: its loop reads each
        rdim once, combining as it goes, where an rdim written as one block
        computes the mean before the variance (and the max before the sum of
        exps), so a loop over the rdim reads it twice. The first kernel of every
        split reduction keeps Triton's rule too (Inductor marks it, _split_size,
        only with config.triton.mix_order_reduction on, its default outside
        fbcode): its chunks loop, the form measured, as the chunks of 125 of
        x.sum(0) over [100000, 96] do (reduction_split_factor(),
        test_split_reduction_loops); a chunk past UNROLLED_RDIM_MAX that no
        input's full rdim names loops anyway
        (HelionScheduling.create_kernel_choices()). With the CuTe backend, an
        online-softmax rdim of up to PERSISTENT_SOFTMAX_RDIM is one block all the
        same, unless it is odd, longer than UNPACKED_SOFTMAX_RDIM and only
        reduced. So is a Welford rdim of up to PERSISTENT_WELFORD_RDIM in a
        kernel that reads each rdim again after it (rereads_rdim()). The
        autotuner can keep it in registers across those passes. Both kernels of
        a matmul's column Welford split (matmul_welford_stage()) also use
        one block. Otherwise a kernel that only reduces the rdim keeps the
        loop, which reads it once. With the Metal backend, a kernel of sums,
        maxes and the like over an rdim one threadgroup reads in one pass is
        one block where it reads the rdim again after the reduction
        (rereads_one_pass_rdim()). Other
        devices and backends keep Triton's rule, and
        config.triton.persistent_reductions off still asks for loops. The kernel
        keeps an rdim it cannot write as one block in a loop, whatever this says:
        a short rdim (factory_names_rdim()) of a tile's runs or a
        welford_reduce (HelionKernel.should_use_persistent_reduction()), or one that
        no input's full rdim names, and so does an rdim past UNROLLED_RDIM_MAX
        that no input's full rdim names (HelionScheduling.create_kernel_choices()),
        unless Helion can roll its factory dim
        (HelionScheduling.rolls_factory_rdim())."""
        if dot_keeps_k_loop(features):
            return False
        devices = {
            device.type
            for node in features.scheduler_nodes()
            if (device := node.get_device()) is not None
        }
        if (
            devices == {"cuda"}
            and inductor_config.cuda_backend == "helion"
            and inductor_config.triton.persistent_reductions
            and not cooperative_reduction
        ):
            looped = LOOPED_REDUCTIONS
            if config.backend == "cute":
                for reduction_type, longest in (
                    ("online_softmax_reduce", PERSISTENT_SOFTMAX_RDIM),
                    ("welford_reduce", PERSISTENT_WELFORD_RDIM),
                ):
                    if V.graph.sizevars.statically_known_leq(
                        features.reduction_numel, longest
                    ) and (
                        rereads_rdim(features, reduction_type)
                        or (
                            reduction_type == "online_softmax_reduce"
                            and holds_softmax_row(features.reduction_numel)
                            and not (
                                V.graph.sizevars.statically_known_leq(
                                    features.reduction_numel, CTA_THREADS
                                )
                                and combines_softmax_chunks(features)
                            )
                        )
                    ):
                        looped = looped - OrderedSet([reduction_type])
            if not any(
                isinstance(node.node, ComputedBuffer)
                and (
                    node.node._split_size is not None
                    or (
                        node.node.get_reduction_type() in looped
                        and not (
                            config.backend == "cute"
                            and matmul_welford_stage(node.node, features)
                        )
                    )
                )
                for node in features.scheduler_nodes()
            ):
                return True
        if (
            devices == {"mps"}
            and config.backend == "metal"
            and inductor_config.cuda_backend == "helion"
            and inductor_config.triton.persistent_reductions
            and not cooperative_reduction
            and rereads_one_pass_rdim(features)
        ):
            return True
        return InductorChoices.should_use_persistent_reduction(
            features, cooperative_reduction
        ) or dot_reads_k_whole(features)

    @staticmethod
    def align_dot_reader(
        producer: BaseSchedulerNode, reader: BaseSchedulerNode, shared: int
    ) -> int:
        """Undo a view that split a dot dimension into adjacent loops.
        A sum of y.view(M, N // 32, 32) over the last two dimensions
        should read the same tile as y.sum(1). A sum over just 32 must
        keep the group dimension. A later trial can already credit the
        shared bytes. Still check a split pointwise view in the dot's
        coordinates before using that score.
        """
        group, reader = reader, HelionChoices.leading_reduction(reader)
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or not isinstance(reader, SchedulerNode)
            or not isinstance(reader.node, ComputedBuffer)
            or (shared and len(reader.get_ranges()[0]) <= 2)
            or reader.has_aliasing_or_mutation()
        ):
            return shared
        if isinstance(group, FusedSchedulerNode):
            # Align the reduction of [sum, div]. Its readers of one value
            # per row keep their loops in the fold.
            score = HelionChoices.align_dot_reader(producer, reader, shared)
            refresh_group_node_dependencies(group)
            return score
        dot = producer.get_nodes()[0]
        if (
            not is_native_matmul(dot)
            or not (producer.get_buffer_names() & reader.read_writes.buffer_names())
            or len(dot.get_ranges()[0]) not in (2, 3)
        ):
            return shared
        sizes = dot.get_ranges()[0]
        iters, reductions = reader.get_ranges()
        if sympy_product([*iters, *reductions]) != sympy_product(sizes):
            return shared
        if (
            len(sizes) == 3
            and len(iters) == len(reductions) == 1
            and tuple(reductions) == (sizes[2],)
            and HelionChoices.matmul_reduction([*producer.get_nodes(), reader])
        ):
            # y.flatten(0, 1).amax(-1) keeps the same matrix columns
            # as y.amax(-1). Match their read to y[z, i, j] so that
            # Inductor ranks the full-tile read above the max's users.
            state = reader.snapshot_loop_state()
            reader._before_loop_state_mutation()
            reader.apply_loop_reindexing(sizes[:2])
            score = dot.scheduler.score_fusion_memory(producer, reader)
            if score and HelionChoices.matmul_reduction(
                [*producer.get_nodes(), reader]
            ):
                return score
            reader.restore_loop_state(state)
            return shared
        if (
            len(sizes) == 2
            and isinstance(reader.node.data, Pointwise)
            and len(iters) > 2
        ):
            # For h = (a @ b).view(m, groups, -1) + r, rewriting h as
            # [m, n] leaves its statistics reading [m, groups, n // groups].
            # Keep the matching indices when the reduction should take h.
            if any(
                reduce_matmul_side_output(dot.scheduler, reader, user.node)
                for output in reader.get_outputs()
                for user in output.users
            ):
                return 0
            state = reader.snapshot_loop_state()
            reader.apply_loop_reindexing(sizes)
            # Reindexing a bias shared by groups of 128 columns would
            # emit bias[tile_x.index // 128] in the dot. Keep computed
            # indices outside the tcgen05 epilogue.
            #
            # The reader takes the product or a value that the dot's kernel
            # made from it. For a stored y = x @ w + b, relu(y) reads tmp3:
            #     tmp3 = tmp2 + acc
            #     tmp4 = torch.relu(tmp3)
            #     out0[tile_y, tile_x] = tmp3
            #     out1[tile_y, tile_x] = tmp4
            # Its loads never match the store of acc. Comparing with that
            # one alone leaves relu in a second kernel that loads y again:
            #     tmp0 = in0[tile_x]
            #     tmp1 = torch.relu(tmp0)
            #     out0[tile_x] = tmp1
            # A reader of s = relu(c), stored beside x @ w + s, takes nothing
            # from the product. It keeps its own loop.
            if any(
                sn.read_writes.writes <= reader.read_writes.reads
                for sn in producer.get_nodes()
                if sn is dot or dot.get_name() in sn.ancestors
            ) and HelionChoices.full_row_pointwise(reader._body, unit_stride=True):
                score = dot.scheduler.score_fusion_memory(producer, reader)
                if score:
                    _UNFUSED_REINDEX.setdefault(
                        reader, (frozenset(reader.get_operation_names()), state)
                    )
                    return score
        elif (
            reader.node.get_reduction_type() in MATRIX_FOLDS
            and (len(iters) > 1 or len(reductions) > 1)
            and (
                (len(sizes) == 2 and sympy_product(iters) in sizes)
                or (
                    len(sizes) == 3
                    and sympy_product(iters)
                    in (sympy_product(sizes[:2]), sympy_product(sizes[::2]))
                    and (
                        len(iters) > 2
                        or HelionChoices.matmul_reduction(
                            [*producer.get_nodes(), reader]
                        )
                    )
                )
            )
        ):
            state = reader.snapshot_loop_state()
            # merge_loops normally runs after fusion. During a trial
            # tell Inductor to restore [N // 32, 32] if a later check
            # rejects the fused [N] read.
            reader._before_loop_state_mutation()
            reader.merge_loops()
            # An unflatten followed by a two-axis sum can also collapse
            # the two free dimensions. Re-expose B and M for y[b,m,r].
            # A product of [2, 8, M, K] and [2, 8, K, N] has B = 16.
            kept = sizes[:2]
            if sympy_product(iters) != sympy_product(kept):
                kept = sizes[::2]
            if len(sizes) == 3 and tuple(reader.get_ranges()[0]) != tuple(kept):
                reader.apply_loop_reindexing(kept)
            else:
                reader.refresh_dependencies(
                    normalize=False, need_clear_tiling_cache=True
                )
            if len(reader.get_ranges()[1]) == 1:
                score = dot.scheduler.score_fusion_memory(
                    producer, reader
                ) or HelionChoices.align_matmul_reduction(producer, reader)
                if score and HelionChoices.matmul_reduction(
                    [*producer.get_nodes(), reader]
                ):
                    return score
        else:
            return shared
        reader.restore_loop_state(state)
        return 0

    @staticmethod
    def leading_reduction(node: BaseSchedulerNode) -> BaseSchedulerNode:
        """The sum of a group [sum, div] that also reads its result, or `node`."""
        row, *readers = node.get_nodes()
        if (
            type(node) is FusedSchedulerNode
            and row.is_reduction()
            and all(HelionChoices.takes_reader(row, sn) for sn in readers)
        ):
            return row
        return node

    @staticmethod
    def align_matmul_reduction(
        producer: BaseSchedulerNode, reader: BaseSchedulerNode
    ) -> int:
        """Give Inductor's loop matcher the reduction's read as the desired
        order. For (a @ b).sum(0), the dot writes N*i+j while the sum reads
        i+N*r. Reorder the dot's iteration loops together with any pointwise
        epilogue. Inductor normally skips two reductions here, but the dot
        reduces K, independent of both M and N.
        """
        row = HelionChoices.leading_reduction(reader)
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or not isinstance(row, SchedulerNode)
            or not isinstance(row.node, ComputedBuffer)
            or row.node.get_reduction_type() not in MATRIX_FOLDS
            or len(row.read_writes.reads) != 1
        ):
            return 0
        rows = reader.get_nodes()
        parts = producer.get_nodes()
        if (
            not isinstance(producer, (SchedulerNode, FusedSchedulerNode))
            or not isinstance(parts[0], SchedulerNode)
            or not isinstance(parts[0].node, ComputedBuffer)
            or not parts[0].is_native_matmul()
            or any(
                not isinstance(sn, SchedulerNode)
                or not isinstance(sn.node, ComputedBuffer)
                for sn in parts[1:]
            )
        ):
            return 0
        dot = parts[0]
        if len(dot.get_ranges()[0]) == 3:
            if not HelionChoices.matmul_reduction([*parts, *rows]):
                return 0
            # Keep the dot and a returned pointwise tile in the same
            # order. Existing sums use a different iteration rank.
            targets: list[SchedulerNode | FusedSchedulerNode] = [dot]
            if len(parts) > 1 and not parts[1].is_reduction():
                point = cast("SchedulerNode", parts[1])
                if point.get_ranges()[0] != dot.get_ranges()[0]:
                    return 0
                targets.append(point)
        elif any(sn.is_reduction() for sn in parts[1:]):
            return 0
        else:
            targets = [producer]
        (read,) = row.read_writes.reads
        if not isinstance(read, MemoryDep):
            return 0
        for write in producer.read_writes.writes:
            if (
                isinstance(write, MemoryDep)
                and write.name == read.name
                and write != read
                and all(
                    target.reorder_loops_by_dep_pair(write, read) for target in targets
                )
            ):
                if targets[0] is not producer and isinstance(
                    producer, FusedSchedulerNode
                ):
                    refresh_group_node_dependencies(producer)
                if HelionChoices.matmul_reduction([*parts, *rows]):
                    return producer.scheduler.score_fusion_memory(producer, reader)
                break
        return 0

    @staticmethod
    def align_row_statistics(
        producer: BaseSchedulerNode, reader: BaseSchedulerNode
    ) -> int:
        """Merge the loops of a softmax over the rows of a [B, S, N] view.

        A linear layer over [B, S, K] writes the B*S rows buf0[N*d0 + d1].
        Its online statistics read buf0[S*N*d0 + N*d1 + d2]. Without merging
        the first two loops they seem to share no data with the dot.
        """
        nodes = cast("Sequence[SchedulerNode]", reader.get_nodes())
        dot = producer.get_nodes()[0]
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or not is_native_matmul(dot)
            or not isinstance(reader, FusedSchedulerNode)
            or not all(isinstance(sn, SchedulerNode) for sn in nodes)
            or not isinstance(nodes[0].node, ComputedBuffer)
            or nodes[0].node.get_reduction_type() != "online_softmax_reduce"
            or len(nodes[0].get_ranges()[0]) < 2
        ):
            return 0
        states = [sn.snapshot_loop_state() for sn in nodes]
        for sn in nodes:
            sn._before_loop_state_mutation()
            sn.merge_loops()
            sn.refresh_dependencies(normalize=False, need_clear_tiling_cache=True)
        refresh_group_node_dependencies(reader)
        if HelionChoices.matmul_row_pair([*producer.get_nodes(), *nodes]) and (
            score := dot.scheduler.score_fusion_memory(producer, reader)
        ):
            return score
        for sn, state in zip(nodes, states, strict=True):
            sn.restore_loop_state(state)
        refresh_group_node_dependencies(reader)
        return 0

    @staticmethod
    def reduces_matrix_rows(dot: SchedulerNode) -> bool:
        assert isinstance(dot.node, ComputedBuffer)
        rows_on_x = any(rows for rows, _ in dot_layouts(dot))
        return rows_on_x != dot.node.get_layout().is_transposed()

    @staticmethod
    def takes_reader(row: BaseSchedulerNode, reader: BaseSchedulerNode) -> bool:
        """Can the loop that finishes a reduction also compute `reader`?
        For (a @ b).mean(0) the last kernel holds one sum per column:

            for tile_x in hl.tile(2048):
                tmp0 = in0[:, tile_x]
                tmp1 = torch.sum(tmp0, -2)
                tmp2 = 8192.0
                tmp3 = tmp1 / tmp2
                out0[tile_x] = tmp3.to(torch.bfloat16)

        Every pointwise node with one value per sum fits there, however it
        computes that value. y / y.sum(0) needs a second pass over y.
        """
        return (
            isinstance(reader, SchedulerNode)
            and isinstance(reader.node, ComputedBuffer)
            and isinstance(reader.node.data, Pointwise)
            and reader.group[1] == (row.group[1][0], 1)
        )

    @staticmethod
    def rereads_matrix(
        row: BaseSchedulerNode, tile: Sequence[BaseSchedulerNode]
    ) -> bool:
        """Does a later node need both the reduced values and the matrix?
        One loop over the rows of y can compute y / y.sum(-1, keepdim=True).
        Reducing y inside the dot would leave the division on its own."""
        return any(
            # A weak use only orders a later write to one of the operands.
            not user.is_weak
            and isinstance(user.node, BaseSchedulerNode)
            and row.get_name() in user.node.ancestors
            for sn in tile
            for output in sn.get_outputs()
            for user in output.users
        )

    @staticmethod
    def separated_readers(row: BaseSchedulerNode) -> int:
        """The kernels that a reduction inside the dot adds. z - y.mean(-1,
        keepdim=True) can run in the loop of a separate mean over y. Without
        that loop it has a launch of its own. The partials' fold replaces
        the last stage of a split reduction, which has no such readers."""
        numel, rnumel = cast("tuple[sympy.Expr, sympy.Expr]", row.group[1])
        device = row.get_device()
        assert device is not None
        inner = MixOrderReduction.is_contiguous_node(row)
        if (
            InductorChoices().reduction_split_factor(
                device, int(rnumel), int(numel), inner
            )
            > 1
        ):
            return 0
        seen: OrderedSet[BaseSchedulerNode] = OrderedSet()
        pending: list[BaseSchedulerNode] = [row]
        while pending:
            for output in pending.pop().get_outputs():
                for user in output.users:
                    sn = user.node
                    if user.is_weak or not isinstance(sn, SchedulerNode) or sn in seen:
                        continue
                    seen.add(sn)
                    if HelionChoices.takes_reader(row, sn):
                        pending.append(sn)
                    elif sn.group[1] in (
                        (numel, sympy.S.One),
                        (numel, rnumel),
                        (sympy_product((numel, rnumel)), sympy.S.One),
                    ):
                        return 1
        return 0

    @staticmethod
    def matrix_sum_plan(
        dot: SchedulerNode, row: SchedulerNode, has_epilogue: bool
    ) -> Literal["row", "partials"] | None:
        assert isinstance(dot.node, ComputedBuffer)
        (m, n), (k,) = dot.get_ranges()
        return matmul_sum_plan(
            dot.node,
            int(m),
            int(n),
            int(k),
            columns=HelionChoices.reduces_matrix_rows(dot),
            stored=has_epilogue or dot.node.get_name() in V.graph.get_output_names(),
            launches=-HelionChoices.separated_readers(row),
        )

    @staticmethod
    def full_row_pointwise(body: LoopBody, *, unit_stride: bool = False) -> bool:
        # z = (a @ b) + arange(M)[:, None] needs tile_y.index,
        # which has no loop in a full row. Index-based epilogues
        # also lose the tensor-core path. Allow ordinary views,
        # including a broadcast bias, but no computed indices.
        if body.memory_usage[MemoryUsageType.INDEX_EXPR]:
            return False
        for index in body.indexing_exprs.values():
            rest = sympy.expand(index)
            for axis in body.iter_vars:
                stride = rest.coeff(axis)
                if not isinstance(stride, sympy.Integer) or stride < 0:
                    return False
                rest -= axis * stride
            if not isinstance(rest, sympy.Integer) or rest < 0:
                return False
            # A vector view like bias[::2] would become
            # reinterpret_tensor(bias, (N,), (2,), 0). The tcgen05
            # auxiliary load needs one contiguous axis or a scalar.
            if (
                unit_stride
                and index.free_symbols
                and not any(index.coeff(axis) == 1 for axis in body.iter_vars)
            ):
                return False
        return True

    @staticmethod
    def defer_online_softmax_split(n: int, m: int) -> bool:
        """Leave the online softmax of a few long rows to their matmul.

        Inductor splits a reduction with fewer than two results per SM. For
        the logsumexp of a [256, 128256] product it stores all scores,
        reduces [256, 3, 42752] chunks of them and folds the results:

            for tile_x in hl.tile(768):
                tmp0 = in0[tile_x, :].to(torch.float32)

        The tiles of the dot are chunks, too. Once the reduction is in one
        piece, matmul_row_pair() can let the dot write their statistics:

            ws0[tile_y, tile_x.id] = tmp4
            ws1[tile_y, tile_x.id] = tmp8

        The maximum that selects the score of a target needs the same answer.
        """
        aten, prims = torch.ops.aten, torch.ops.prims
        node = V.graph.current_node
        if node is None:
            return False
        scores = node.args[0]
        if node.target == aten.amax.default:
            assert isinstance(scores, torch.fx.Node)
            if scores.target != aten.where.self:
                return False
            scores = scores.args[1]
        elif node.target != prims.prepare_softmax_online.default:
            return False

        def in_place(node: torch.fx.Node) -> bool:
            return node.target == prims.convert_element_type.default or (
                isinstance(node.target, torch._ops.OpOverload) and is_view(node.target)
            )

        while isinstance(scores, torch.fx.Node) and in_place(scores):
            scores = scores.args[0]
        if (
            not isinstance(scores, torch.fx.Node)
            or scores.target != aten.mm.default
            or scores.meta["val"].shape != (m, n)
        ):
            return False
        # The scheduler accepts one more maximum over the row, and readers
        # of one score per row if the product is returned.
        returned = gathered = False
        statistics = selections = 0
        pending = list(scores.users)
        while pending:
            user = pending.pop()
            value = user.meta.get("val")
            if user.op == "output":
                returned = True
            elif user.target == prims.prepare_softmax_online.default:
                statistics += 1
            elif in_place(user):
                pending.extend(user.users)
            elif isinstance(value, torch.Tensor) and value.numel() < m * n:
                if user.target == aten.amax.default:
                    selections += 1
                elif user.target in (aten.gather.default, aten.index.Tensor):
                    gathered = True
                else:
                    return False
            elif (
                isinstance(user.target, torch._ops.OpOverload)
                and torch.Tag.pointwise in user.target.tags
                and len(user.users) == 1
                and next(iter(user.users)).op != "output"
            ):
                pending.extend(user.users)
            else:
                return False
        if statistics != 1 or selections > 1 or (gathered and not returned):
            return False
        value = V.graph.env.get(cast("torch.fx.Node", node.args[0]))
        while isinstance(value, (MutableBox, BaseView)):
            value = value.data
        if isinstance(value, Pointwise):
            dots = [
                buffer
                for name in value.get_read_names()
                if isinstance(buffer := V.graph.try_get_buffer(name), ComputedBuffer)
                and scores in buffer.get_origins()
            ]
            value = dots[0] if len(dots) == 1 else None
        if (
            not isinstance(value, ComputedBuffer)
            or not isinstance(value.data, Reduction)
            or value.data.reduction_type != "dot"
            or value.get_dtype() not in (torch.float16, torch.bfloat16)
        ):
            return False
        (k,) = value.data.reduction_ranges
        return (
            isinstance(k, sympy.Integer)
            and HelionChoices.row_statistics_pay(
                value, m, n, int(k), pitch=n if returned else 0, selects=selections == 1
            )
            and HelionChoices.matrix_operands(value, tentative_loop_body(value))
        )

    @staticmethod
    def defer_matmul_reduction_split(r: int, free: int, device: torch.device) -> bool:
        # Splitting (a @ b).sum(0) at lowering can give the scheduler
        # a [2, N] sum over 128 rows followed by a second sum. Keep the
        # reduction visible if the dot can produce the partials itself.
        node = V.graph.current_node
        if node is None or node.target not in MATRIX_REDUCTIONS:
            return False
        source = node.args[0]
        if not isinstance(source, torch.fx.Node):
            return False
        if V.graph.env.get(source) is None and source.target in (
            torch.ops.aten._to_copy.default,
            torch.ops.prims.convert_element_type.default,
        ):
            source = source.args[0]
        if not isinstance(source, torch.fx.Node):
            return False
        product = V.graph.env.get(source)
        # A transposed native matmul exposes its output via a view.
        while isinstance(product, (MutableBox, BaseView)):
            product = product.data
        # An inline expression becomes part of the reduction loader.
        # A multiply there cannot be dropped by a direct sum of the dot.
        source_buffer = product
        promotion = None
        if isinstance(product, Pointwise):
            ops = product.inner_fn_opcount()
            if (
                product.get_dtype() != torch.float32
                or ops.num_ops > 2
                or set(ops.used_ops) - {"load", "to_dtype"}
            ):
                return False
            promotion = product.origin_node
        # The loader may promote a materialized value. The scheduler
        # accepts at most one materialized epilogue before the sum.
        for _ in range(2 if promotion is not None else 1):
            pw = product.data if isinstance(product, ComputedBuffer) else product
            if not isinstance(pw, Pointwise):
                break
            reads = pw.get_read_names()
            producers = [
                buf
                for name in reads
                if isinstance(buf := V.graph.try_get_buffer(name), ComputedBuffer)
                and buf.get_numel() == pw.get_numel()
            ]
            if len(producers) != 1:
                return False
            if isinstance(product, ComputedBuffer):
                # A returned epilogue z = y.float() + bias cannot use
                # the dot's partials for z.sum(0) when y is 16-bit.
                # Check the buffer's origins, since a transposed dot
                # returns a view and has no single origin_node.
                # Follow the inlined pointwise chain up to its store.
                # For instance, the only user of y may be
                # y.T, which can have two readers of its own. A reshape
                # can also change which axes the sum would reduce.
                origins = producers[0].get_origins()
                epilogue = pw.origin_node
                if (
                    epilogue is None
                    or (len(reads) > 1 and pw.get_dtype() != producers[0].get_dtype())
                    or "masked" in pw.inner_fn_opcount().used_ops
                ):
                    return False
                if epilogue not in origins:
                    if len(origins) != 1:
                        return False
                    (origin,) = origins
                    while origin is not epilogue:
                        uses = [u for u in origin.users if u.op != "output"]
                        if len(uses) != 1:
                            return False
                        (origin,) = uses
                        target = origin.target
                        if not isinstance(target, torch._ops.OpOverload) or is_view(
                            target
                        ):
                            return False
            product = producers[0]
        if (
            not isinstance(product, ComputedBuffer)
            or not isinstance(product.data, Reduction)
            or product.data.reduction_type != "dot"
            or product.get_dtype() not in (torch.float16, torch.bfloat16)
            or len(product.data.reduction_ranges) != 1
        ):
            return False
        (k,) = product.data.reduction_ranges
        result = node.meta.get("val")
        if isinstance(result, tuple):
            # The indices of torch.max(y, 0) need another pass over y.
            if any(user.args[1] != 0 for user in node.users if user.op != "output"):
                return False
            result = result[0]
        if (
            not isinstance(k, sympy.Integer)
            or not isinstance(result, torch.Tensor)
            or result.dtype not in (product.get_dtype(), torch.float32)
            or not all(isinstance(size, int) for size in result.shape)
        ):
            return False
        if HelionChoices.shares_larger_operand(product):
            return False
        sizes = product.get_size()
        if len(sizes) == 3 and all(isinstance(d, sympy.Integer) for d in sizes):
            # Unlike a 2-D epilogue, a batched sum must load the dot
            # directly, optionally promoting it to its compute dtype.
            if source_buffer is not product and not (
                isinstance(source_buffer, Pointwise)
                and source_buffer.get_read_names() == {product.get_name()}
            ):
                return False
            b, m, n = map(int, sizes)
            body = tentative_loop_body(product)
            return (
                (free, r) in ((b * m, n), (b * n, m))
                and b > 1
                and HelionChoices.only_matmul_sum(node, source, promotion, batched=True)
                and matmul_sum_plan(product, m, n, int(k), batch=b) is not None
                and HelionChoices.matrix_operands(product, body)
                and reduces_matrix_axis(
                    node, [(b, m * n), (m, n), (n, 1)], batched=True
                )
            )
        if (
            math.prod(result.shape) != free
            or (promotion is not None and len(promotion.users) != 1)
            or not HelionChoices.only_matmul_sum(node, source, promotion)
        ):
            return False
        # A column sum can transpose the product for a full accumulator,
        # but partials must keep [M, N]. A view of the input can swap
        # the two axes, so use the stride of the actual reduction.
        dims = sum_reduced_dims(node)
        value = node.all_input_nodes[0].meta.get("val")
        if not dims or not isinstance(value, torch.Tensor):
            return False
        columns = all(value.stride(d) != 1 for d in dims)
        if (
            matmul_sum_plan(
                product,
                free,
                r,
                int(k),
                columns=columns,
                stored=isinstance(source_buffer, ComputedBuffer)
                and source_buffer is not product
                or any(user.op == "output" for user in source.users),
            )
            is None
        ):
            return False
        # An expanded operand or an offset slice can also rule out the
        # fusion. Check the same dense reads before and after scheduling.
        # Do not cache the store index on the original buffer before
        # layout selection. The final store may be transposed.
        body = tentative_loop_body(product)
        return HelionChoices.matrix_operands(product, body)

    @staticmethod
    def shares_larger_operand(product: ComputedBuffer) -> bool:
        """Will the scheduler rather join this product with x @ b than with
        its own sum? One K loop for x @ a and x @ b saves a read of x. The
        sums then read both products back and need their usual split."""
        size = int(sympy_product(product.get_size()))
        for node in product.get_origins():
            if node.target not in MATMULS:
                continue
            for operand in node.all_input_nodes[-2:]:
                value = operand.meta.get("val")
                if (
                    isinstance(value, torch.Tensor)
                    and isinstance(numel := value.numel(), int)
                    and numel >= size
                    and any(
                        user is not node and user.target in MATMULS
                        for user in operand.users
                    )
                ):
                    return True
        return False

    @staticmethod
    def only_matmul_sum(
        node: torch.fx.Node,
        matrix: torch.fx.Node,
        promotion: torch.fx.Node | None,
        *,
        batched: bool = False,
    ) -> bool:
        """Keep the split for y.relu(), y.float().sum(0). A lone sum
        kernel reading y[:, tile_x] would have to reduce all rows at once
        when the scheduler declines the fusion. Start at the realized y to
        see both users and follow views to distinguish y.T from y.T.relu().
        """

        def view(n: torch.fx.Node) -> bool:
            target = n.target
            return (
                isinstance(target, torch._ops.OpOverload)
                and not target._schema.is_mutable
                and is_view(target)
            )

        def step(reduction: torch.fx.Node) -> int | None:
            dims = sum_reduced_dims(reduction)
            tensor = reduction.all_input_nodes[0].meta.get("val")
            if not dims or not isinstance(tensor, torch.Tensor):
                return None
            if not all(isinstance(tensor.stride(i), int) for i in dims):
                return None
            return min(tensor.stride(i) for i in dims)

        while matrix is promotion or view(matrix):
            if len(matrix.all_input_nodes) != 1:
                return False
            matrix = matrix.all_input_nodes[0]

        seen: OrderedSet[torch.fx.Node] = OrderedSet()
        pending = [(u, False) for u in matrix.users]
        while pending:
            user, converted = pending.pop()
            if user.op == "output":
                # y.float().flatten(0, 1) still returns the cast.
                if converted:
                    return False
                continue
            if user in seen:
                continue
            seen.add(user)
            if user is node:
                continue
            if batched:
                # Batched products can supply several independent sums.
                # A competing epilogue such as y.relu() can instead take
                # the dot, leaving y.sum(2) to run on its own.
                if user.target in MATRIX_REDUCTIONS:
                    # Two consumers of the same axis cannot both
                    # own the partial buffer. Compare strides through
                    # views: y.sum(2) competes with y.mT.amax(1).
                    own, other = step(node), step(user)
                    if not own or not other or own == other:
                        return False
                    continue
                if user.target in (
                    torch.ops.aten._to_copy.default,
                    torch.ops.prims.convert_element_type.default,
                ):
                    result = user.meta.get("val")
                    if (
                        not isinstance(result, torch.Tensor)
                        or result.dtype != torch.float32
                    ):
                        return False
                    pending.extend((u, True) for u in user.users)
                    continue
            if user is not promotion and not view(user):
                return False
            pending.extend((u, converted) for u in user.users)
        return node in seen and (batched or same_sum_axes(node, matrix))

    @staticmethod
    def matrix_operands(
        dot: ComputedBuffer,
        body: LoopBody,
        *,
        transpose: bool = False,
    ) -> bool:
        batched = len(body.iter_vars) == 3
        # The dot needs contiguous, non-overlapping rows to use tensor cores.
        # An expanded operand or a cast in the dot
        # can turn it into a scalar reduction. Check both input alignment
        # and the actual access: a[:, 1:] can start off the TMA boundary
        # even when a itself is aligned.
        # Each load can be promoted once. A chain such as
        # a.to(torch.int8).bfloat16() also ends at the dot dtype, but
        # bakes scalar conversions into the K loop.
        ops = body.op_counts
        if (
            ops["load"] != 2
            or ops["to_dtype"] > ops["load"]
            or ops.keys()
            - {
                "load",
                "to_dtype",
                "dot",
                "reduction",
                "store_reduction",
                "output",
            }
        ):
            return False
        product = cast("Reduction", dot.data)
        alignment = (
            16 // product.src_dtype.itemsize
            if product.src_dtype in (torch.bfloat16, torch.float16)
            else None
        )
        (r,) = body.reduce_vars
        for read in body.memory_usage[MemoryUsageType.LOAD]:
            index = body.indexing_exprs[read.index_name]
            axes = [v for v in body.iter_vars if index.has(v)]
            step = None
            if batched:
                batch = body.iter_vars[0]
                step = index.coeff(batch)
                if (
                    len(axes) != 2
                    or axes[0] != batch
                    or not isinstance(step, sympy.Integer)
                    or step % 8 != 0
                    or step < body.var_ranges[axes[1]] * body.var_ranges[r]
                ):
                    return False
                index = index - batch * step
                axes = axes[1:]
            if (
                read.buffer_name is None
                or read.buffer_name in V.graph.unaligned_buffers
                or V.graph.get_dtype(read.buffer_name) != product.src_dtype
                or len(axes) != 1
                or (
                    order := memory_order(
                        index,
                        [*axes, r],
                        body.var_ranges,
                        row_alignment=alignment,
                        batch_stride=step,
                    )
                )
                is None
                # In b.T[tile_x, tile_r] @ a.T[tile_r, :], the slice of
                # a.T must be K-contiguous for a full-width MMA.
                or (transpose and axes[0] == body.iter_vars[-1] and order[-1] != r)
            ):
                return False
        return True

    @staticmethod
    def direct_matmul_reduction(row: SchedulerNode) -> bool:
        assert isinstance(row.node, ComputedBuffer) and isinstance(
            row.node.data, Reduction
        )
        # Do not silently drop operations in a reduction's loader.
        ops = row._body.op_counts
        return not (
            ops.keys() - {"load", "to_dtype", "reduction", "store_reduction", "output"}
            or ops["load"] != 1
            or ops["to_dtype"] > int(row.node.data.src_dtype == torch.float32)
        )

    @staticmethod
    def batched_reduction_axis(
        dot: SchedulerNode, row: BaseSchedulerNode, source: SchedulerNode
    ) -> str | None:
        """The complete matrix axis read by a sum, in storage order.

        For contiguous [B,M,N], both rows and columns of a square matrix
        have the same size. Check the actual address of the reduction
        variable. The batch axis must stay outside both sums.
        """
        if (
            not isinstance(dot.node, ComputedBuffer)
            or len(dot.node.get_size()) != 3
            or not isinstance(row, SchedulerNode)
            or not isinstance(row.node, ComputedBuffer)
            or not isinstance(row.node.data, Reduction)
            or row.node.data.reduction_type not in MATRIX_FOLDS
            or row.node.get_dtype() not in (dot.node.get_dtype(), torch.float32)
            or row.has_aliasing_or_mutation()
            or not row.node.get_layout().is_contiguous()
            or not HelionChoices.direct_matmul_reduction(row)
        ):
            return None
        (name,) = source.get_buffer_names()
        reads = body_indices(row, name, stores=False)
        body = row._body
        if len(reads) != 1 or not body.reduce_vars:
            return None
        free, dims = list(body.iter_vars), list(body.reduce_vars)
        b, m, n = dot.node.get_size()
        order = memory_order(reads[0], [*free, *dims], body.var_ranges)
        if source is dot and not dot.node.get_layout().is_contiguous():
            # A sum reading h[b, m, n] must skip exactly the producer's
            # row padding. A strided view with a different pitch is not
            # a sum of the same matrix.
            order = memory_order(reads[0], [*free, *dims], body.var_ranges, padded=True)
            if (
                not order
                or len(order) < 2
                or body.var_ranges[order[-1]] != n
                or reads[0].coeff(order[-2]) != dot.node.get_stride()[-2]
            ):
                return None
        if not order:
            return None
        sizes = [body.var_ranges[i] for i in free]
        r = sympy_product(body.var_ranges[i] for i in dims)
        # Inductor may merge B and M, or split one reduced logical axis
        # across several adjacent loops after a view.
        if (
            order == [*free, *dims]
            and sizes in ([b, m], [sympy_product((b, m))])
            and r == n
        ):
            return "x"
        if (
            len(free) == 2
            and order == [free[0], *dims, free[1]]
            and sizes == [b, n]
            and r == m
        ):
            return "y"
        return None

    @staticmethod
    def batched_matmul_reduction(
        dot: SchedulerNode,
        rows: Sequence[BaseSchedulerNode],
        readers: Sequence[BaseSchedulerNode] = (),
    ) -> bool:
        assert isinstance(dot.node, ComputedBuffer)
        sizes = dot.node.get_size()
        (iters, k) = dot.get_ranges()
        if (
            len(sizes) != 3
            or len(k) != 1
            or not all(isinstance(n, sympy.Integer) for n in (*sizes, *k))
            or (list(iters) != sizes and [iters[0], iters[2], iters[1]] != sizes)
            or not matrix_rows(dot.node)
            or int(sizes[0]) <= 1
            or matmul_sum_plan(
                dot.node,
                int(sizes[1]),
                int(sizes[2]),
                int(k[0]),
                batch=int(sizes[0]),
                launches=-max(
                    HelionChoices.separated_readers(row)
                    for row in rows
                    if row.is_reduction()
                ),
            )
            is None
            or not HelionChoices.matrix_operands(dot.node, dot._body)
        ):
            return False
        source = dot
        if not rows[0].is_reduction():
            point, *suffix = rows
            if (
                not isinstance(point, SchedulerNode)
                or not isinstance(point.node, ComputedBuffer)
                or point.node.get_size()
                not in (sizes, [sympy_product(sizes[:2]), sizes[2]])
                or not point.node.get_layout().is_contiguous()
                or point.node.get_dtype() != torch.float32
                or point.node.get_name() not in V.graph.get_output_names()
                or not HelionChoices.full_row_pointwise(point._body, unit_stride=True)
                or body_indices(point, dot.node.get_name(), stores=False)
                != body_indices(point, point.node.get_name(), stores=True)
                or not dot.scheduler.can_buffer_be_removed_through_fusion(
                    dot.node.get_name(), OrderedSet([dot.get_name(), point.get_name()])
                )
            ):
                return False
            source, rows = point, suffix
        axes = [HelionChoices.batched_reduction_axis(dot, row, source) for row in rows]
        return (
            None not in axes
            and len(set(axes)) == len(axes)
            and not any(
                HelionChoices.rereads_matrix(row, list(OrderedSet([dot, source])))
                for row in rows
            )
            # The sums over M and over N finish in two kernels.
            and all(
                [
                    HelionChoices.takes_reader(row, reader)
                    for row in rows
                    if row.get_name() in reader.ancestors
                ]
                == [True]
                for reader in readers
            )
        )

    @staticmethod
    def matmul_row_pair(nodes: Sequence[BaseSchedulerNode]) -> bool:
        """Tile-local online statistics and an optional row maximum.
        Any logsumexp guards stay on the combined statistics in the fold.
        """
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or len(nodes) < 3
            or not is_native_matmul(dot := nodes[0])
        ):
            return False
        nodes, readers = split_readers(nodes)
        if len(nodes) not in (3, 4):
            return False
        product = dot.node
        assert isinstance(product, ComputedBuffer)
        sizes, reduction = dot.get_ranges()
        outside = [
            user.node
            for output in dot.get_outputs()
            for user in output.users
            if not isinstance(user.node, OutputNode)
            and user.node not in nodes
            and user.node not in readers
        ]
        if (
            len(sizes) != 2
            or len(reduction) != 1
            or not all(isinstance(d, sympy.Integer) for d in (*sizes, *reduction))
            or product.get_dtype() not in (torch.float16, torch.bfloat16)
            or any(sn.has_aliasing_or_mutation() for sn in nodes)
            # An outside reader such as softmax normalization would
            # still need a full pass over the stored logits. The mean of
            # a cross entropy reads one logit per row.
            or not all(
                isinstance(sn, SchedulerNode)
                and all(isinstance(d, sympy.Integer) for d in sn.group[1])
                # pyrefly: ignore [bad-argument-type, unsupported-operation]
                and sympy_product(sn.group[1]) < sympy_product(sizes)
                for sn in outside
            )
            # A private 1031-column product keeps rows of 1032 elements.
            # The statistics read its tile, never the padding.
            or not (product.get_layout().is_transposed() or matrix_rows(product))
        ):
            return False
        m, n = sizes
        high, total = nodes[1:3]
        for i, sn in enumerate((high, total)):
            if not (
                isinstance(sn, SchedulerNode)
                and isinstance(sn.node, ComputedBuffer)
                and isinstance(sn.node.data, MultiOutputReduction)
                and sn.node.data.output_index == i
                and sn.node.get_reduction_type() == "online_softmax_reduce"
                and sn.node.get_dtype() == torch.float32
                and tuple(map(tuple, sn.get_ranges())) == ((m,), (n,))
                and sn.read_writes.reads == dot.read_writes.writes
                and HelionChoices.direct_matmul_reduction(sn)
            ):
                return False
        outputs = high.read_writes.writes | total.read_writes.writes
        extra_max = len(nodes) == 4
        if extra_max:
            extra = nodes[3]
            if not (
                isinstance(extra, SchedulerNode)
                and isinstance(extra.node, ComputedBuffer)
                and extra.node.get_reduction_type() == "max"
                and extra.node.get_dtype() == torch.float32
                and tuple(map(tuple, extra.get_ranges())) == ((m,), (n,))
                and dot.read_writes.writes <= extra.read_writes.reads
                and isinstance(extra.node.data, Reduction)
                and sympy_product(cast("Sequence[sympy.Expr]", extra.node.data.ranges))
                == m
                and tuple(extra.node.data.reduction_ranges) == (n,)
                and body_indices(extra, product.get_name(), stores=False)
                == body_indices(
                    cast("SchedulerNode", high), product.get_name(), stores=False
                )
                and all(
                    dep.name == product.get_name()
                    or (
                        isinstance(dep, MemoryDep)
                        and tuple(dep.size) == (m,)
                        and dep.index == dep.var_names[0]
                        and dep.name
                        not in high.get_buffer_names() | total.get_buffer_names()
                    )
                    for dep in extra.read_writes.reads
                )
            ):
                return False
            outputs = outputs | extra.read_writes.writes
        statistics = {out.name for out in outputs}
        if not all(
            HelionChoices.takes_reader(high, reader)
            and all(
                dep in outputs or dep.name not in statistics
                for dep in reader.read_writes.reads
            )
            # Only a returned product is in memory when the fold runs.
            and (
                product.get_name() in V.graph.get_output_names()
                or product.get_name() not in reader.read_writes.buffer_names()
            )
            for reader in readers
        ):
            return False
        if not HelionChoices.matrix_operands(product, dot._body):
            return False
        stored = outside or product.get_name() in V.graph.get_output_names()
        return HelionChoices.row_statistics_pay(
            product,
            int(m),
            int(n),
            int(reduction[0]),
            pitch=max(map(int, product.get_stride())) if stored else 0,
            selects=extra_max,
        )

    @staticmethod
    def softmax_epilogue_pays(
        m: int,
        n: int,
        k: int,
        dtype: torch.dtype,
        device: torch.device,
        *,
        kernels: int,
        saved_launches: int = 1,
    ) -> bool:
        """Should the epilogue of a matmul compute the online softmax
        statistics of its rows, and the maximum that selects a target, for
        `kernels` small kernels to fold, instead of a kernel that reads them?

        Both compute the same terms. A kernel of their own does so while it
        loads the rows: SOFTMAX_ROW_OPS per element, or the time to read them
        if that is longer. The epilogue runs SOFTMAX_EPILOGUE_OPS per element
        at its share of the rate after each tile's K loop. The next tile's K
        loop hides that work where it is longer, except after the last wave.
        GB300, BF16, quick search, kernel us:

            M x N x K           product   fused    softmax   fold, mark
            3072 x 4352 x 320     10.0     16.1      6.0       2.1
            8192 x 4096 x 768     29.0     35.0     12.6       2.3
            2048 x 8192 x 2048    39.2     39.5      8.1       2.8

        The first loses 3.4 us whole, the other two win 0.9 and 1.8.
        """
        tile = matmul_tile(m, n, k, dtype, device)
        if tile is None or tile.rates is None:
            return False
        rates = tile.rates
        elements = tile.batch * m * n
        product = elements * k / rates.mma
        epilogue = (
            SOFTMAX_EPILOGUE_OPS * elements / (rates.scalar * SOFTMAX_EPILOGUE_SHARE)
        )
        exposed = max(epilogue - product, 0.0) + epilogue / max(tile.waves, 1.0)
        separate = max(
            elements * tile.itemsize / rates.bandwidth,
            SOFTMAX_ROW_OPS * elements / rates.scalar,
        )
        return separate + saved_launches * rates.launch > (
            exposed + kernels * rates.launch
        )

    @staticmethod
    def row_statistics_pay(
        product: ComputedBuffer, m: int, n: int, k: int, *, pitch: int, selects: bool
    ) -> bool:
        """Should each tile of a dot write its online statistics, and the
        maximum of one more expression if `selects`, for a fold to combine?
        The dot also stores the scores, with rows `pitch` apart, unless it is 0.
        """
        dtype, device = product.get_dtype(), product.get_device_or_error()
        if pitch % (16 // dtype.itemsize):
            # A tile of returned rows of 50257 logits leaves through shared
            # memory, if the kernel writes nothing else. Beside ws0 and ws1
            # every thread stores single logits: 860 instead of 196 us.
            return False
        # Stored scores keep the matrix store in both plans.
        # Compare the saved reread with writing and folding ws0 and ws1
        # (and ws2 for a third maximum). Private scores can also save
        # the matrix store and retain their existing fusion estimate.
        tile = matmul_tile(
            m,
            n,
            k,
            dtype,
            device,
            reduction_dtypes=(torch.float32,) * (2 + int(selects)) if pitch else (),
        )
        if tile is None:
            return False
        split = InductorChoices.reduction_split_factor(
            HelionChoices(), device, n, m, inner_reduction=True
        )
        return reduction_fusion_pays(
            tile,
            bytes_per_tile_row=tile.partial_bytes,
            ops=7 if selects else 4,  # compare, select and reduce an extra value
            launches=int(split > 1),
        )

    @staticmethod
    def matmul_reduction(nodes: Sequence[BaseSchedulerNode]) -> bool:
        """A reduction over a 2-D product or its pointwise epilogue, including
        both outputs of an existing online softmax reduction, and the readers
        of the reduced values (takes_reader()).
        A batched product can instead feed two matrix sums. In that case
        another consumer, such as a batch sum, can keep the product live.
        """
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or len(nodes) < 2
        ):
            return False
        if HelionChoices.matmul_row_pair(nodes):
            return True
        (dot, *epilogues, row), readers = split_readers(nodes)
        if not is_native_matmul(dot):
            return False
        matrices = OrderedSet(
            name
            for sn in (dot, *(sn for sn in epilogues if not sn.is_reduction()))
            for name in sn.get_buffer_names()
        )
        rows = [sn for sn in (*epilogues, row) if sn.is_reduction()]
        if not all(
            any(HelionChoices.takes_reader(sn, reader) for sn in rows)
            and not matrices & reader.read_writes.buffer_names()
            for reader in readers
        ):
            return False
        # The readers of h = addmm(bias, a, b) take h as the product.
        source, siblings = dot, epilogues
        if epilogues and rounded_dot(epilogues[0]) is dot:
            source, siblings = cast("SchedulerNode", epilogues[0]), epilogues[1:]
            if not dot.read_writes.writes <= source.read_writes.reads:
                return False
        (value,) = source.get_buffer_names()
        product = cast("ComputedBuffer", dot.node)
        dtype = cast("ComputedBuffer", source.node).get_dtype()
        if (
            not isinstance(row, SchedulerNode)
            or not isinstance(row.node, ComputedBuffer)
            or not isinstance(row.node.data, Reduction)
            or row.node.data.reduction_type not in MATRIX_FOLDS
            or dtype not in (torch.bfloat16, torch.float16)
            or row.node.get_dtype() not in (dtype, torch.float32)
            or any(sn.has_aliasing_or_mutation() for sn in (dot, *epilogues, row))
        ):
            return False
        if len(dot.get_ranges()[0]) == 3:
            return HelionChoices.batched_matmul_reduction(
                dot, [*epilogues, row], readers
            )
        if len(siblings) > 1:
            return False
        rows_on_x = any(rows for rows, _ in dot_layouts(dot))
        sizes, reduction = dot.get_ranges()
        if (
            len(sizes) != 2
            or len(reduction) != 1
            or not all(isinstance(d, sympy.Integer) for d in (*sizes, *reduction))
            or product.get_size() != list(sizes[::-1] if rows_on_x else sizes)
        ):
            return False
        m, n = sizes
        plan = HelionChoices.matrix_sum_plan(dot, row, bool(epilogues))
        if plan is None:
            return False
        persistent = plan == "row"
        names = OrderedSet(sn.get_name() for sn in (dot, *epilogues, row))
        stored = [
            name
            for name in matrices
            if not dot.scheduler.can_buffer_be_removed_through_fusion(name, names)
        ]
        # Beside the reduction of a whole row, CuTe stores one matrix from
        # the dot's tile. This kernel would run on scalar threads:
        #     out0[tile_x, :] = acc.to(torch.bfloat16)
        #     out1[tile_x, :] = torch.relu(acc).to(torch.bfloat16)
        #     out2[tile_x] = torch.sum(acc, -1)
        # Sum in a second one.
        if persistent and len(stored) > 1:
            return False
        # For (a @ b).sum(0), the row of a @ b runs on x after
        # align_matmul_reduction(). Lowering may have already expressed
        # the product as b.T @ a.T with a transposed output layout.
        layout = product.get_layout()
        if not (layout.is_transposed() or matrix_rows(product)):
            return False
        columns = HelionChoices.reduces_matrix_rows(dot)
        chained = bool(
            siblings and siblings[0].read_writes.writes == row.read_writes.reads
        )
        if columns and siblings and not chained:
            return False
        if not HelionChoices.matrix_operands(
            product, dot._body, transpose=columns and persistent
        ):
            return False
        if (
            tuple(map(tuple, row.get_ranges())) != ((m,), (n,))
            or row.node.get_numel() != m
            or not row.node.get_layout().is_contiguous()
            or (not chained and row.read_writes.reads != source.read_writes.writes)
            or (
                value not in V.graph.get_output_names()
                and not dot.scheduler.can_buffer_be_removed_through_fusion(
                    value, OrderedSet(sn.get_name() for sn in (dot, *epilogues, row))
                )
            )
        ):
            return False
        if not HelionChoices.direct_matmul_reduction(row):
            return False
        return all(
            isinstance(sn, SchedulerNode)
            and isinstance(sn.node, ComputedBuffer)
            and isinstance(sn.node.data, Pointwise)
            # A pad or cat may split the axis into separate loops whose
            # tile_x.id each start at 0, overwriting the same partials.
            and not masked_loads(sn)
            and (not persistent or HelionChoices.full_row_pointwise(sn._body))
            # tcgen05 cannot stage whole rows of FP64. The matmul in
            #     out0[tile_x, :] = acc.to(torch.bfloat16).double()
            #     out1[tile_x] = torch.sum(tmp3, -1)
            # would run on scalar threads.
            and (not persistent or sn.node.get_dtype().itemsize <= 4)
            and tuple(sn.get_ranges()[0]) == tuple(sizes)
            and (
                sn is source
                or sn.read_writes.reads == source.read_writes.writes
                or (
                    chained
                    and source.read_writes.writes <= sn.read_writes.reads
                    and sn.node.get_dtype() == dtype
                )
            )
            for sn in epilogues
        ) and not HelionChoices.rereads_matrix(row, [dot, *epilogues])

    @staticmethod
    def column_readers(
        producer: BaseSchedulerNode,
        consumer: BaseSchedulerNode,
    ) -> bool:
        """Can the entire consumer read groups of columns in one accumulator?"""
        if not (
            is_native_matmul(producer)
            and isinstance(consumer, FusedSchedulerNode)
            and isinstance(producer.node, ComputedBuffer)
            and (device := producer.get_device()) is not None
            and device.type == "cuda"
            and len(producer._body.iter_vars) == 2
            and len(producer._body.reduce_vars) == 1
            and inductor_config.triton.codegen_upcast_to_fp32
        ):
            return False
        members = [producer, *consumer.get_nodes()]
        if any(
            not isinstance(sn, SchedulerNode)
            or not isinstance(sn.node, ComputedBuffer)
            or sn.has_aliasing_or_mutation()
            for sn in members
        ):
            return False
        nodes = cast("list[SchedulerNode]", members)
        d = group_width(nodes)
        if d is None:
            return False
        dot = nodes[0]
        dims = (*dot.get_ranges()[0], *dot.get_ranges()[1])
        if not all(isinstance(x, sympy.Integer) for x in dims):
            return False
        m, n, k = map(int, dims)
        if not contiguous_product(dot, n, k) or not HelionChoices.matrix_operands(
            producer.node, dot._body
        ):
            return False
        rows = [sn for sn in nodes[1:] if sn.is_reduction()]
        if not all(
            dot.get_buffer_names() & row.read_writes.buffer_names() for row in rows
        ):
            return False

        if not private_buffers(nodes, nodes[:-1]):
            return False
        lanes = column_lanes(nodes)
        if not lanes or d % lanes:
            return False

        # The scheduler knows addresses and lifetimes. The backend knows
        # which computations can execute in the matrix store loop.
        ops = frozenset(op for node in nodes[1:] for op in node._body.op_counts) - {
            "load",
            "store",
            "output",
            "reduction",
            "store_reduction",
            "index_expr",
            "masked",
        }
        buffers = {sn: cast("ComputedBuffer", sn.node) for sn in nodes[1:]}
        reductions = tuple(buffers[sn].get_reduction_type() for sn in rows)
        if lanes > 1 and any(kind not in REDUCTION_COMBINE_FN for kind in reductions):
            return False
        aux_sizes = local_column_reads(nodes, m, n, d, lanes)
        if aux_sizes is None:
            return False
        dtypes = {buf.get_dtype() for buf in buffers.values()}
        for sn in nodes[1:]:
            body = sn._body
            for block in (body.root_block, *body.subblocks.values()):
                for op in block.graph.nodes:
                    # local_column_reads proves index_expr is a literal in
                    # each lane. Its comparisons use Python integers,
                    # e.g. 0 < 1, with no int64 register fragment.
                    if op.target not in ("index_expr", "constant"):
                        dtypes.update(
                            arg for arg in op.args if isinstance(arg, torch.dtype)
                        )
            dtypes.update(
                V.graph.get_dtype(read.buffer_name)
                for read in body.memory_usage[MemoryUsageType.LOAD]
                if read.buffer_name is not None
            )
        backend = _backend()
        rates = matmul_rates(producer.node.get_dtype(), device)
        if backend is None or rates is None:
            return False
        instructions = column_work(nodes, m, n, d, lanes, _OPERAND_INSTRUCTIONS)
        facts = _facts(
            producer.node.get_dtype(),
            device,
            buffers[nodes[-1]].get_dtype(),
            m=m,
            n=d,
            k=k,
            batch=n // d,
            rank=3,
            group_width=d,
            epilogue_ops=ops,
            epilogue_dtypes=frozenset(dtypes),
            reductions=reductions,
            reduction_dtypes=tuple(
                accumulator_dtype(buffers[sn].get_dtype()) for sn in rows
            ),
            column_lanes=lanes,
            epilogue_macs=instructions * rates.mma / rates.scalar,
            column_aux_sizes=aux_sizes,
            shared_memory=torch.cuda.get_device_properties(
                device
            ).shared_memory_per_block_optin,
        )
        plan = backend.inductor_matmul_plan(facts)
        tile = plan.tile
        if tile is None or tile.programs * tile.ctas < tile.sm_count:
            return False
        # Splitting writes and rereads the product and launches a
        # separate reduction.
        return plan.column_group_macs / rates.mma <= rates.split_seconds(
            m * n * tile.itemsize
        )

    @staticmethod
    def matmul_mixed_sums(
        producer: BaseSchedulerNode, pair: FusedMixOrderReductions
    ) -> list[SchedulerNode] | None:
        """Keep Inductor's ordinary mixed reduction unless a native matrix
        tile can replace all its reads of a private intermediate. The two
        directions of the sums are already known. Keep a split sum's last
        stage with its partials so neither temporary escapes the group.
        """
        if (
            type(producer) not in (FusedSchedulerNode, SchedulerNode)
            or not python_wrapper()
        ):
            return None
        dot, *epilogue = producer.get_nodes()
        if (
            not is_native_matmul(dot)
            or not isinstance(dot.node, ComputedBuffer)
            or dot.node.get_dtype() not in (torch.bfloat16, torch.float16)
            or len(epilogue) > 1
            or dot.has_aliasing_or_mutation()
            or not HelionChoices.matrix_operands(dot.node, dot._body)
        ):
            return None
        sizes, red = dot.get_ranges()
        if (
            len(sizes) != 2
            or len(red) != 1
            or not all(isinstance(d, sympy.Integer) for d in (*sizes, *red))
        ):
            return None
        m, n = map(int, sizes)
        if not reduction_fusion_pays(
            matmul_tile(
                m, n, int(red[0]), dot.node.get_dtype(), dot.node.get_device_or_error()
            ),
            ops=2,
            reads=2,
        ):
            return None
        matrix = dot.node.get_name()
        rows, cols = pair.node1.get_nodes(), pair.node2.get_nodes()
        users = [*epilogue, *rows, *cols]
        if any(u.node not in users for u in dot.get_outputs()[0].users):
            return None
        outputs = V.graph.get_output_names()
        folds = []
        for reader in users:
            if (
                not isinstance(reader, SchedulerNode)
                or not isinstance(reader.node, ComputedBuffer)
                or reader.has_aliasing_or_mutation()
                or reader.node.get_dtype() != torch.float32
                or reader.node.get_reduction_type()
                != (None if reader in epilogue else "sum")
                or matrix not in reader.read_writes.buffer_names()
                or reader._body.op_counts["to_dtype"] > 1
                or reader._body.op_counts.keys()
                - {
                    "load",
                    "store",
                    "reduction",
                    "store_reduction",
                    "output",
                    "constant",
                    "to_dtype",
                    "add",
                    "sub",
                    "mul",
                    "neg",
                }
            ):
                return None
            split = reader.node._split_size
            if split:
                if reader not in cols:
                    return None
                uses = reader.get_outputs()[0].users
                if len(uses) != 1 or not isinstance(
                    last := uses[0].node, SchedulerNode
                ):
                    return None
                if (
                    not isinstance(last.node, ComputedBuffer)
                    or last.node.get_reduction_type() != "sum"
                    or last.node.get_name() not in outputs
                    or last.node.get_dtype() != torch.float32
                    or last.has_aliasing_or_mutation()
                    or len(last.read_writes.reads) != 1
                ):
                    return None
                folds.append(last)
            elif reader.node.get_name() not in outputs:
                return None

            # A contiguous read indexes N*i+j. A column partial reduces
            # rows i=group*split+r while j is a free index.
            for dep in reader.read_writes.reads:
                if not isinstance(dep, MemoryDep):
                    return None
                v = dep.var_names
                if reader not in cols and dep.size == (m, n):
                    i, j = v
                elif reader in cols and dep.size == (n, m):
                    j, i = v
                elif (
                    reader in cols
                    and len(v) == 3
                    and dep.size[1] == n
                    and sympy.Mul(dep.size[0], dep.size[2]) == m
                ):
                    i = sympy.Add(sympy.Mul(v[0], dep.size[2]), v[2])
                    j = v[1]
                else:
                    return None
                offset = sympy.expand(sympy.Add(sympy.Mul(sympy.Integer(n), i), j))
                if dep.name == matrix:
                    if dep.index != offset:
                        return None
                # With no matrix store, CuTe emits the reductions
                # straight from the accumulator. A load in a sink like
                # ((y + x) * 3).sum(1) needs the matrix-store epilogue.
                elif (
                    not epilogue
                    or dep.name in V.graph.unaligned_buffers
                    or V.graph.get_dtype(dep.name) != torch.float32
                    or dep.index not in (i, j, offset)
                ):
                    return None
        return folds

    @staticmethod
    def mix_order_reductions(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Whether, with cuda_backend "helion" before PyTorch 2.17,
        helion.inductor fuses node1 and node2 itself: they reduce one [x, r]
        array along both dims, over r at each x and over x at each r, which
        HelionScheduling fuses into one kernel that reads the array once
        (codegen_mix_order_reduction()). RMSNorm's backward reads grad and x
        in its reduction over r, sum(grad * w * x, -1), and in its weight's
        gradient, sum(grad * x * rstd, 0), over x: unfused, the second reads
        them again. Inductor's check (MixOrderReduction.can_fuse()), which
        before PyTorch 2.17 it applies to its Triton kernels only: sibling
        reductions that read a common buffer in full, one over a contiguous
        r of up to 16384, the
        other a sum or product in a float dtype, over enough data that the
        second read would not come from L2 (5 * 2**20 elements, with an x of
        4096 or more), with config.triton.mix_order_reduction on. Helion's
        conditions (takes_mix_order_pair()): an rdim a factory names
        (factory_names_rdim()) and a split of x that divides it
        (mix_order_split()). Neither node may already be in a mix-order
        kernel, nor may the node that is not contiguous
        (FusedMixOrderReductions' node2) hold a producer of its reductions
        (holds_reduction_prologue()). can_fuse() checks the latter condition
        again when extending a pair. helion.inductor takes such a pair in
        can_fuse(), can_fuse_horizontal(), score_fusion() and HelionScheduling's
        can_fuse_horizontal() and fuse(). From PyTorch 2.17 on, Inductor's
        own fusion hooks take it, as they take Triton's (SIMDScheduling's
        can_fuse(), InductorChoices' can_fuse_horizontal() and score_fusion(),
        Scheduler.score_fusion_memory(), BaseScheduling.fuse()): its check
        reads a feature that HelionScheduling declares and ends by asking the
        scheduling for Helion's conditions (can_fuse_mix_order()), and this is
        False."""
        if MIX_ORDER_REDUCTION is not None:
            return False
        if not HelionChoices.mix_order_candidates(node1, node2):
            return False
        # Inductor's check before that, whose gate on the Triton backend
        # (_is_gpu_triton_backend()) is all that keeps it from Helion's
        # kernels.
        with inductor_config.patch(cuda_backend="triton"):
            if not MixOrderReduction.can_fuse(node1, node2):
                return False
        return HelionChoices.takes_mix_order_pair(node1, node2)

    @staticmethod
    def mix_order_candidates(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Whether node1 and node2 are reductions of Helion's CUDA backend,
        neither already in a mix-order kernel: what mix_order_reductions()
        asks before Inductor's check, and from PyTorch 2.17 on what
        can_fuse_mix_order() asks at the end of it."""
        device = node1.get_device()
        return (
            node1.is_reduction()
            and node2.is_reduction()
            and device is not None
            and device.type == "cuda"
            and inductor_config.cuda_backend == "helion"
            and not any(
                isinstance(node.scheduler.get_fused_node(n), FusedMixOrderReductions)
                for node in (node1, node2)
                for n in node.get_nodes()
            )
        )

    @staticmethod
    def takes_mix_order_pair(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Helion's conditions on a pair of candidates
        (mix_order_candidates()) that passes Inductor's check, as
        mix_order_reductions() lists them."""
        device = node1.get_device()
        assert device is not None
        contiguous = node1 if MixOrderReduction.is_contiguous_node(node1) else node2
        other = node2 if contiguous is node1 else node1
        if holds_reduction_prologue(other):
            return False
        xnumel, rnumel = MixOrderReduction.get_numel_rnumel(contiguous)
        return (
            isinstance(xnumel, sympy.Integer)
            and isinstance(rnumel, sympy.Integer)
            and factory_names_rdim(int(rnumel))
            and mix_order_split(int(xnumel), device) is not None
            and orders_partials(other)
        )

    @staticmethod
    def selects_in_matmul(
        nodes: Sequence[BaseSchedulerNode],
        selection: SchedulerNode,
        reads: Mapping[BaseSchedulerNode, Sequence[tuple[str, bool]]],
    ) -> bool:
        """Whether the product's kernel can rank its rows for all of `nodes`.

        For v, i = softmax((x @ w.T).float(), -1).topk(2) the kernel never
        stores the product. It computes on the winners in registers:

            tmp2 = acc.to(torch.bfloat16)
            tmp3 = tmp2.to(torch.float32)
            ...  # softmax of tmp3
            tmp10, tmp11 = torch.topk(tmp9, 2, -1, largest=True)
            out0[tile_x, :] = tmp10 / torch.sum(tmp10, -1)[:, None]

        Its epilogue has one register tile per row, so a second matrix
        store or a column statistic needs a kernel of its own. `reads`
        gives the buffers of each node and whether it loads whole rows.
        """
        dot = nodes[0]
        backend = _backend()
        assert is_native_matmul(dot) and isinstance(dot.node, ComputedBuffer)
        assert isinstance(selection.node, ComputedBuffer)
        *batch, ranks = map(int, selection.node.get_size())
        rows = math.prod(batch)
        sizes, reduction = dot.get_ranges()
        width = int(selection.get_ranges()[1][0])
        dtype = dot.node.get_dtype()
        if (
            backend is None
            or list(sizes) != [rows, width]
            or not HelionChoices.matrix_operands(dot.node, dot._body)
            or HelionChoices.reduces_matrix_rows(dot)
            or not factory_names_rdim(width)
            or not backend.supports_row_topk(
                dtype,
                width,
                ranks,
                largest=selection.node.get_reduction_type() in TOPK_REDUCTIONS[:2],
                matmul=True,
            )
        ):
            return False
        assert isinstance(dot.node.data, Reduction)
        # torch.topk(acc, 4, -1) has no scalar fallback, so ask how the
        # kernel would read in0 and in1.
        product = (
            rows,
            width,
            int(reduction[0]),
            dot.node.data.src_dtype,
            dot.node.get_device_or_error(),
        )
        layouts = operand_layouts(dot._body, dot.node.data.src_dtype)
        tile = matmul_tile(*product, **layouts)
        if not tile or not tile.partial_rows or not tile.ranks_rows:
            return False
        # The host copies a large in0 with 60 values per row into aligned
        # rows, but not if the epilogue reads it as well:
        #     tmp3 = in0[tile_x, :].to(torch.float32)
        # Without the copy this kernel does not compile.
        operands = {dep.name for dep in dot.read_writes.reads}
        if (
            any(
                whole and name in operands
                for loads in reads.values()
                for name, whole in loads
            )
            and not _matmul_plan(*product, **layouts).direct_loads
        ):
            return False
        names = OrderedSet(n.get_name() for n in nodes)
        writers = {
            name: cast("SchedulerNode", n)
            for n in nodes
            for name in n.get_buffer_names()
        }

        def stored(sn: SchedulerNode) -> bool:
            return not all(
                sn.scheduler.can_buffer_be_removed_through_fusion(name, names)
                for name in sn.get_buffer_names()
            )

        # Buffers that hold one value per rank or per row, and matrices
        # that read a finished row statistic such as the softmax.
        ranked: set[str] = set()
        statistics: set[str] = set()
        normalized: set[str] = set()
        matrices = int(stored(dot))
        for sn in map(writers.__getitem__, writers):
            assert isinstance(sn.node, ComputedBuffer)
            kind = sn.node.get_reduction_type()
            if sn is dot or kind in TOPK_REDUCTIONS:
                if sn is not dot:
                    ranked.update(sn.get_buffer_names())
                continue
            ops = frozenset(sn._body.op_counts) - {
                "load",
                "store",
                "output",
                "reduction",
                "store_reduction",
            }
            inputs = {name for name, _ in reads[sn]}
            per_row = (
                not sn.is_reduction() and sympy_product(sn.get_ranges()[0]) == rows
            )
            if (
                inputs <= ranked
                and sn.node.get_dtype() in (torch.int32, torch.int64)
                and ops <= {"to_dtype"}
            ):
                # out1[tile_x, :] = tmp11.to(torch.int32)  # the columns
                continue
            if not backend.supports_matmul_side_output(
                products=1,
                full_tiles=True,
                scalars=frozenset(),
                ops=ops,
                dtypes=epilogue_dtypes([sn]),
                per_row=per_row or bool(inputs & ranked),
            ):
                return False
            if inputs & ranked:
                # The other operands of v / s[:, None] hold one value per
                # row. A matrix has no entry for a rank, even if k == n.
                if any(whole and name not in ranked for name, whole in reads[sn]):
                    return False
                ranked.update(sn.get_buffer_names())
            elif sn.is_reduction():
                # (acc - mean[:, None]).square().sum(-1) needs the finished
                # mean, which a selection has no second scan for.
                if (statistics | normalized) & inputs or (
                    stored(sn) and not tile.full_width
                ):
                    return False
                statistics.update(sn.get_buffer_names())
            elif per_row:
                if not statistics & inputs or (stored(sn) and not tile.full_width):
                    return False
                statistics.update(sn.get_buffer_names())
            else:
                matrices += stored(sn)
                if (statistics | normalized) & inputs:
                    normalized.update(sn.get_buffer_names())
        if matrices > 1:
            return False

        # Follow the selection to the values that rank its row. Both the
        # softmax of a row and a widening keep the order of the product.
        reader = selection
        narrow = False
        while True:
            whole = [name for name, whole in reads[reader] if whole]
            scores = {name for name, _ in reads[reader]} & statistics
            counts = reader._body.op_counts
            if scores and (
                any(
                    not isinstance(value := writers[name].node, ComputedBuffer)
                    or value.get_reduction_type() != "online_softmax_reduce"
                    for name in scores
                )
                or len(scores) != 2
                or len(whole) != 1
                or counts["sub"] != 1
                or counts["exp"] != 1
                or counts["mul"] + counts["truediv"] != 1
                or counts.keys()
                - {
                    "load",
                    "store",
                    "output",
                    "to_dtype",
                    "sub",
                    "exp",
                    "reciprocal",
                    "mul",
                    "truediv",
                    "reduction",
                    "store_reduction",
                }
            ):
                return False
            if len(whole) != 1:
                break
            (name,) = whole
            writer = writers.get(name, dot)
            computed = set() if writer is dot else {name for name, _ in reads[writer]}
            narrow = V.graph.get_dtype(name) in HALF_DTYPES
            if writer is dot or (narrow and not computed & statistics):
                break
            narrow = False
            reader = writer

        # A second kernel compares the values in the dtype of the program, on
        # four warps per SM or more. It reads the product, after a store that
        # a returned one needs anyway.
        sources = [name for name, whole in reads[selection] if whole]
        short = all(V.graph.get_dtype(name) in HALF_DTYPES for name in sources)
        return selection_fusion_pays(
            tile,
            ops=backend.row_topk_ops(
                torch.bfloat16 if narrow else torch.float32, 1, width, ranks
            ),
            ops_apart=backend.row_topk_ops(
                torch.bfloat16 if short else torch.float32,
                rows,
                width,
                ranks,
                threads=128 * tile.sm_count,
            ),
            bytes_apart=(1 + (not stored(dot))) * rows * width * dtype.itemsize,
        )

    @staticmethod
    def whole_rows(
        nodes: Sequence[BaseSchedulerNode], selection: SchedulerNode
    ) -> bool:
        # Each consumer must see exactly the location in the row that its
        # producer wrote. The same tile_x can cover a whole row before and
        # after topk even though the two colons have different extents.
        assert isinstance(selection.node, ComputedBuffer)
        *batch, ranks = selection.node.get_size()
        rows = sympy_product(batch)
        (width,) = selection.get_ranges()[1]
        descending = selection.node.get_reduction_type() in TOPK_REDUCTIONS[:2]
        y, x = sympy.symbols("row col", integer=True, nonnegative=True)
        staged = is_native_matmul(nodes[0])
        reads: dict[BaseSchedulerNode, list[tuple[str, bool]]] = {}
        ranked: set[str] = set()
        for sn in nodes:
            if (
                not isinstance(sn, SchedulerNode)
                or not isinstance(sn.node, ComputedBuffer)
                or sn.has_aliasing_or_mutation()
            ):
                return False
            if is_native_matmul(sn):
                if sn is not nodes[0]:
                    return False
                continue
            sizes, reduction = sn.get_ranges()
            kind = sn.node.get_reduction_type()
            if kind in TOPK_REDUCTIONS:
                if (
                    sn.get_ranges() != selection.get_ranges()
                    or (kind in TOPK_REDUCTIONS[:2]) != descending
                    or sn._body.indexing_exprs != selection._body.indexing_exprs
                    or sn._body.memory_usage[MemoryUsageType.LOAD]
                    != selection._body.memory_usage[MemoryUsageType.LOAD]
                ):
                    return False
                z = sn._body.indexing_from_args([[y, sympy.Integer(0)], [x]])
                reads[sn] = [
                    (cast("str", load.buffer_name), z[load.index_name].has(x))
                    for load in sn._body.memory_usage[MemoryUsageType.LOAD]
                ]
                ranked.update(sn.get_buffer_names())
                continue
            if (
                kind not in (None, "online_softmax_reduce", "sum", "max", "min")
                or sn._body.subblocks
                or sn._body.memory_usage[MemoryUsageType.INDEX_EXPR]
            ):
                return False
            w = int(sympy_product(sizes)) // int(rows)
            if len(sizes) > 1 and tuple(sizes) != (rows, w):
                # The renormalization of a [B, T, K] input still loops over
                # [B, T, k]. Inductor merges the rows only after fusion, and
                # restores the loops itself if it rejects this pair.
                sn._before_loop_state_mutation()
                sn.merge_loops()
                sizes, reduction = sn.get_ranges()
            if (
                w not in (1, ranks, width)
                or tuple(sizes) not in ((int(rows) * w,), (rows, w))
                or (
                    reduction
                    and (w != 1 or tuple(reduction) not in ((width,), (ranks,)))
                )
            ):
                return False
            axes = [y] if w == 1 else [y, x] if len(sizes) == 2 else [w * y + x]
            cols = reduction[0] if reduction else w
            idx = sn._body.indexing_from_args([axes, [x] if reduction else []])
            # s[:, None].expand_as(x).sum(-1) needs an explicit broadcast.
            # Reducing s directly would have no tile_x to reduce.
            if reduction and y * cols + x not in idx.values():
                return False
            # The product's epilogue also loads a bias, tmp3 = in2[:].
            local = (y, y * cols + x, x) if staged else (y, y * cols + x)
            if any(a not in local for a in idx.values()):
                return False
            reads[sn] = [
                (cast("str", load.buffer_name), idx[load.index_name].has(x))
                for load in sn._body.memory_usage[MemoryUsageType.LOAD]
            ]
            # For v, i = x.topk(6) and v * m, where m is [M, 6], this rejects:
            #     tmp1, tmp2 = torch.topk(tmp0, 6, -1, largest=True)
            #     tmp4 = tmp1 * in1[tile_x, :]
            # RuntimeError: The size of tensor a (6) must match the size of
            # tensor b (u2) at non-singleton dimension 1. Helion traces the
            # colon as 8 columns, the next power of two.
            columns = {name for name, column in reads[sn] if column}
            if columns & ranked:
                if columns - ranked and int(ranks).bit_count() != 1:
                    return False
                ranked.update(sn.get_buffer_names())
        return not staged or HelionChoices.selects_in_matmul(nodes, selection, reads)

    @staticmethod
    def can_fuse(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        shared_data_score: int,
    ) -> bool:
        """InductorChoices.can_fuse(), which declines nodes that share no data
        by its count: a mix-order pair that helion.inductor fuses itself
        (mix_order_reductions(), before PyTorch 2.17) reads a common buffer
        along different dims, which the count misses. It counts for the pair
        the elements of its array, as Inductor counts the pairs it fuses. A
        pointwise node and a reduction that access a buffer in different
        orders share no data either until the pointwise node is reindexed onto
        the reduction's loops (reindex_onto_reduction()). A pointwise node
        computing a cat of equal parts stays out of a reduction kernel that
        loops over long chunks or runs (masked_into_looped_split()), and a
        reduction stays out of a BatchNorm over a cat kept as one kernel
        (reduction_beside_parts_kept_whole()). A mix-order pair's
        non-contiguous side takes no extension that would schedule a
        pointwise producer after its reduction (holds_reduction_prologue()). A dot
        may take a private operand broadcast over one output axis
        (project_dot_prologue).
        A projected producer may only fuse into its consumer. A batched
        reduction can take a second axis. The kernel that finishes a
        reduction, a fold or the dot over full rows, also computes what
        reads the result (takes_reader()). A matrix product
        accepts a direct int64 row atomic. Other indirect stores stay
        outside its group."""
        if selection := rank_node(nodes := [*node1.get_nodes(), *node2.get_nodes()]):
            if not HelionChoices.whole_rows(nodes, selection):
                return False
            # topk reads N*row+column for every output rank. Collapse
            # that broadcast before comparing with the contiguous writer.
            for sn in node2.get_nodes():
                if rank_node([sn]) and len(sn.read_writes.reads) == 1:
                    (read,) = sn.read_writes.reads
                    for write in node1.read_writes.writes:
                        if (
                            isinstance(read, MemoryDep)
                            and isinstance(write, MemoryDep)
                            and read.name == write.name
                            and read != write
                            # Drop only the unused rank. Sorting axes by
                            # stride would turn topk((x+1).T) into topk(x+1).
                            and len(read.var_names) == 3
                            and not read.index.has(read.var_names[1])
                            and dataclasses.replace(
                                read, var_names=read.var_names[::2], size=read.size[::2]
                            ).normalize()
                            == write.normalize()
                        ):
                            sn.set_read_writes(
                                dataclasses.replace(
                                    sn.read_writes, reads=OrderedSet([write])
                                )
                            )
                            if isinstance(node2, FusedSchedulerNode):
                                refresh_group_node_dependencies(node2)
            return InductorChoices.can_fuse(
                scheduler,
                node1,
                node2,
                shared_data_score or scheduler.score_fusion_memory(node1, node2),
            )
        if config.backend == "cute" and any(
            isinstance(group, FusedSchedulerNode)
            and HelionChoices.matmul_reduction(group.get_nodes())
            and (group is node2 or not HelionChoices.matmul_reduction(nodes))
            for group in (node1, node2)
        ):
            return False
        if (
            config.backend == "cute"
            and inductor_config.cuda_backend == "helion"
            and (device := node1.get_device()) is not None
            and device.type == "cuda"
        ):
            if projected_operand(node2):
                return False
            if projected_operand(node1):
                if not scheduler.can_buffer_be_removed_through_fusion(
                    next(iter(node1.get_buffer_names())), node2.get_operation_names()
                ):
                    return False
            elif (
                isinstance(node1, SchedulerNode)
                and not node1.is_reduction()
                and (
                    (node2.is_reduction() and node2.is_native_matmul())
                    or (
                        not node2.is_reduction()
                        and node1.group[1][0] == 1
                        and isinstance(node2, (SchedulerNode, FusedSchedulerNode))
                    )
                )
            ):
                shared_data_score = (
                    project_dot_prologue(scheduler, node1, node2) or shared_data_score
                )
        if masked_into_looped_split(node1, node2) or (
            reduction_beside_parts_kept_whole(node1, node2)
        ):
            return False
        # FusedMixOrderReductions also asks can_fuse() about extending
        # either side of an existing pair. Apply takes_mix_order_pair()'s
        # checks to the combined non-contiguous side then too.
        # Otherwise, adding y = x * x and y.sum(0) to x.sum(1), x.sum(0)
        # makes the wrapper read y before its allocation (UnboundLocalError):
        #     helion_fused_sum_0(..., reinterpret_tensor(buf3, ...), ...)
        #     buf3 = empty_strided_cuda(...)
        #     helion_fused_mul_1(..., reinterpret_tensor(buf3, ...))
        if (
            inductor_config.cuda_backend == "helion"
            and node1.is_reduction()
            and (device := node1.get_device()) is not None
            and device.type == "cuda"
            and isinstance(
                pair := scheduler.get_fused_node(node1), FusedMixOrderReductions
            )
            and node1 is pair.node2
            and (holds_reduction_prologue(node1, node2) or not orders_partials(node2))
        ):
            return False
        if HelionChoices.mix_order_reductions(node1, node2):
            shared_data_score = max(
                shared_data_score, MixOrderReduction.get_fusion_score(node1, node2)
            )
        else:
            shared_data_score = HelionChoices.align_dot_reader(
                node1, node2, shared_data_score
            ) or reindex_onto_reduction(scheduler, node1, node2)
            # y.sum(1) * g and y.sum(2) * g already share g.
            shared_data_score = (
                HelionChoices.align_matmul_reduction(node1, node2)
                or HelionChoices.align_row_statistics(node1, node2)
                or shared_data_score
            )
        return InductorChoices.can_fuse(scheduler, node1, node2, shared_data_score)

    @staticmethod
    def can_fuse_horizontal(
        scheduler: Scheduler,
        node1: BaseSchedulerNode,
        node2: BaseSchedulerNode,
        shared_data_score: int,
    ) -> bool:
        """InductorChoices.can_fuse_horizontal(), and a mix-order pair that
        helion.inductor fuses itself (mix_order_reductions(), before PyTorch
        2.17) whatever the data it shares, as Inductor takes the pairs it
        fuses."""
        return HelionChoices.mix_order_reductions(
            node1, node2
        ) or InductorChoices.can_fuse_horizontal(
            scheduler, node1, node2, shared_data_score
        )

    @staticmethod
    def score_fusion(
        scheduler: Scheduler, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> Sortable:
        """InductorChoices.score_fusion(), which ranks a mix-order pair that
        helion.inductor fuses itself (mix_order_reductions(), before PyTorch
        2.17) by the elements of its array, as Inductor ranks the pairs it
        fuses (MixOrderReduction.get_fusion_score()), with the template and
        node-type scores Inductor gives them. Its buffer-overlap score stays
        the one InductorChoices computed, where Inductor's
        score_fusion_memory() gives such a pair 0: it only breaks ties of the
        memory score. When a matrix has both a pointwise reader and a
        terminal sum or maximum, prefer the dot and pointwise pair on a
        tie so both readers can use the dot tile. For a returned matmul
        epilogue read by a row reduction, break ties with the proximity
        score only (reduce_matmul_side_output()). Two products that share an
        operand come after a larger product's own reduction."""
        # InductorChoices.score_fusion() returns a FusionScore, typed Sortable.
        score = cast(
            "FusionScore", InductorChoices.score_fusion(scheduler, node1, node2)
        )
        # For y = a @ b, return y.sum(-1), y.relu(), a tie by memory
        # can put the two readers together first. Attach the pointwise
        # to the dot first so its tile can also supply the partial sums.
        if (
            inductor_config.cuda_backend == "helion"
            and config.backend == "cute"
            and isinstance(node1, SchedulerNode)
            and isinstance(node1.node, ComputedBuffer)
            and node1.is_native_matmul()
            and not node2.is_reduction()
        ):
            if any(
                isinstance(user.node, SchedulerNode)
                and HelionChoices.matmul_reduction([node1, node2, user.node])
                for output in node1.get_outputs()
                for user in output.users
            ):
                return dataclasses.replace(score, node_type_score=1)
            # For y*2, y.sum(0), y.sum(1), let the sums pair first.
            # On a remaining tie, prefer the matrix store with the dot:
            # if y*2 joins the sums, the mixed group closes to the dot
            # and emits out0[tile_y, tile_x] = acc.to(...) before rereading it.
            # Without y.sum(0), the kernel of y.sum(1) rereads y in any case,
            # and computes y*2 as well.
            if (
                node1.get_buffer_names() & node2.read_writes.buffer_names()
                and any(
                    isinstance(user.node, SchedulerNode)
                    and user.node.is_reduction()
                    and not is_native_matmul(user.node)
                    and not MixOrderReduction.is_contiguous_node(user.node)
                    for output in node1.get_outputs()
                    for user in output.users
                )
                and all(
                    isinstance(user.node, OutputNode)
                    for output in node2.get_outputs()
                    for user in output.users
                )
            ):
                return dataclasses.replace(score, proximity_score=0)
        if is_native_matmul(node1.get_nodes()[0]) and is_native_matmul(
            node2.get_nodes()[0]
        ):
            # x @ a and x @ b can share a read of x. Reducing each product
            # in its own tiles saves a write and a read of the product.
            # Inductor ranks the pair of a dot and its reduction last,
            # since they reduce different axes. Compare the sizes instead.
            for group in (node1, node2):
                for output in group.get_outputs():
                    for user in output.users:
                        if (
                            isinstance(row := user.node, SchedulerNode)
                            and row.is_reduction()
                            and HelionChoices.matmul_reduction(
                                [*group.get_nodes(), row]
                            )
                            and scheduler.score_fusion_memory(group, row)
                            > score.memory_score
                        ):
                            return dataclasses.replace(score, node_type_score=-2)
        if HelionChoices.mix_order_reductions(node1, node2):
            return dataclasses.replace(
                score,
                template_score=1
                + (node1.is_template() == inductor_config.epilogue_fusion_first),
                node_type_score=1,
                memory_score=MixOrderReduction.get_fusion_score(node1, node2),
            )
        if reduce_matmul_side_output(scheduler, node1, node2):
            # Rank adjacent to the consumer, keeping Inductor's node-type,
            # memory and buffer-overlap preferences ahead of this tie break.
            return dataclasses.replace(score, proximity_score=0)
        return score

    def reduction_split_factor(
        self,
        device: torch.device,
        reduction_numel_hint: int,
        numel_hint: int,
        inner_reduction: bool,
    ) -> int:
        """Inductor's number of chunks for a split reduction, moved to the
        nearest number, within a factor of 2, that divides the rdim: the first
        kernel then reads whole chunks, with no mask past the end of the rdim.
        var_mean over N, H and W of a channels-last [128, 144, 56, 56], an rdim
        of 401408, in Inductor's 591 chunks of 680 (472 past the end):

            for tile_y, tile_x in hl.tile([591, 144]):
                for tile_r in hl.tile(680):
                    tmp3 = hl.load(in0, [tile_x.index.reshape([tile_x, 1])
                        + 144*(((tile_r.index + 680*tile_y.index.reshape(
                        [tile_y, 1, 1])) % 401408))], extra_mask=tmp2...)

        and in 512 chunks of 784, a tile of a view of in0 with no mask:

            for tile_y, tile_x in hl.tile([512, 144]):
                for tile_r in hl.tile(784):
                    tmp0 = in0[tile_y, tile_r, tile_x]"""
        split = super().reduction_split_factor(
            device, reduction_numel_hint, numel_hint, inner_reduction
        )
        if device.type != "cuda" or inductor_config.cuda_backend != "helion":
            return split
        if (
            split > 1
            and config.backend == "cute"
            and (
                HelionChoices.defer_matmul_reduction_split(
                    reduction_numel_hint, numel_hint, device
                )
                or HelionChoices.defer_online_softmax_split(
                    reduction_numel_hint, numel_hint
                )
            )
        ):
            return 1
        node = V.graph.current_node
        # Inductor asks again for both stages. The first writes
        # [*ranges, split], exactly the elements the fold reduces.
        # Splitting either again would introduce another fold.
        if (
            node is not None
            and (fold := node.meta.get(MATMUL_WELFORD)) is not None
            and (
                (numel_hint, reduction_numel_hint) == fold
                or numel_hint == math.prod(fold)
            )
        ):
            return 1
        layout = HelionChoices.layout_split(reduction_numel_hint, numel_hint, split)
        if layout is not None and (
            split > 1
            or (
                HelionChoices.layout_split_pays(reduction_numel_hint, numel_hint)
                and not HelionChoices.reads_runs(
                    layout, reduction_numel_hint, numel_hint, device
                )
                and not HelionChoices.batch_norm_stays_whole(
                    layout, reduction_numel_hint, numel_hint, device, inner_reduction
                )
            )
        ):
            # The split's first kernel reduces runs or row groups of the input.
            # Stock Inductor reduces the whole rdim or its own chunks. Where it
            # is persistent, its Welford takes the loop's scaled mean where the
            # sum of a run overflows (HelionKernel.welford()). layout_split()
            # read the node. The mark is that kernel's shape, its numel and
            # rdim (HelionKernel.first_kernel_of_layout_split()).
            node.meta[SPLIT_LAYOUT] = (
                numel_hint * layout,
                reduction_numel_hint // layout,
            )
            return layout
        if split <= 1 or reduction_numel_hint % split == 0:
            return split
        divisors = [
            d
            for d in sympy.divisors(reduction_numel_hint)
            if max(2, split // 2) <= d <= 2 * split
        ]
        return min(divisors, key=lambda d: abs(d - split), default=split)

    @staticmethod
    def layout_split_pays(reduction_numel: int, numel: int) -> bool:
        """Whether a reduction Inductor would not split reads enough values
        for the layout split's second kernel to pay: MIN_LAYOUT_SPLIT_VALUES
        or more. Under the CuTe backend, whose unsplit kernel loads an NCHW
        flat tile's lanes as packets and reduces each output in one CTA,
        WIDE_LAYOUT_SPLIT_VALUES or more, or MIN_LAYOUT_SPLIT_VALUES or more
        over rdims longer than MAX_UNSPLIT_RDIM; the evidence for that bound
        (WIDE_LAYOUT_SPLIT_VALUES) is the CuTe backend's alone."""
        values = reduction_numel * numel
        if config.backend != "cute":
            return values >= MIN_LAYOUT_SPLIT_VALUES
        return values >= WIDE_LAYOUT_SPLIT_VALUES or (
            values >= MIN_LAYOUT_SPLIT_VALUES and reduction_numel > MAX_UNSPLIT_RDIM
        )

    @staticmethod
    def batch_norm_stays_whole(
        runs: int,
        reduction_numel: int,
        numel: int,
        device: torch.device,
        inner_reduction: bool,
    ) -> bool:
        """Whether the reduction V.graph.current_node lowers, which Inductor
        would not split and whose layout split would pay (layout_split_pays()),
        is a BatchNorm in training that keeps its one kernel under the CuTe
        backend: fewer than WHOLE_BATCH_NORM_VALUES values over at most
        WHOLE_BATCH_NORM_OUTPUTS outputs (whole_batch_norm_fits()), and,
        over a plain input (batch_norm_in_training()), where that kernel keeps
        the SMs busy over its `runs` runs (fills_the_sms()), over a cat of
        channels (batch_norm_over_parts()) where that kernel is persistent
        (parts_stay_persistent()). A sum of a BatchNorm's input gradient
        over 16-bit values (gradient_sums_stay_whole()) keeps it on the same
        values and outputs bounds where its channels keep the SMs busy
        (fills_the_sms() without one trip, the same for all sums in the
        region)."""
        if not HelionChoices.whole_batch_norm_fits(reduction_numel, numel):
            return False
        node = V.graph.current_node
        if node is not None and batch_norm_over_parts(node):
            whole = HelionChoices.parts_stay_persistent(
                node, reduction_numel, inner_reduction
            )
            # HelionScheduling.rolls_factory_rdim() holds the rdim as the one
            # block judged here (HelionKernel.parts_kept_whole()); a lowering
            # that judges otherwise clears the mark.
            node.meta[PARTS_KEPT_WHOLE] = whole
            return whole
        if node is None:
            return False
        if batch_norm_in_training(node):
            return fills_the_sms(node, runs, reduction_numel, numel, device)
        return gradient_sums_stay_whole(node) and fills_the_sms(
            node, runs, reduction_numel, numel, device, one_trip=False
        )

    @staticmethod
    def parts_stay_persistent(
        node: torch.fx.Node, reduction_numel: int, inner_reduction: bool
    ) -> bool:
        """Whether the one kernel of FX node `node`, a BatchNorm over a cat of
        channels (batch_norm_over_parts()), reads its rdim of `reduction_numel`
        values as one persistent block, the form stock Inductor's persistent
        kernel takes (each part loaded behind its channel range, flat over the
        rdim): stock compiles it persistent (STOCK_PERSISTENT_RDIM), the
        backend holds that masked rdim in one block
        (Backend.prefers_persistent_padded_reduction()), and the cat's values
        sum exactly within a binade in any order (binade_sums_exact(): bf16 and
        fp16). DenseNet's BatchNorm over a cat of 64 + 32 bf16 channels of 4
        images of 56 x 56 (rdim 12544): its layout split's three kernels ran
        7.12 us, the one persistent kernel 3.66 us (GB300, cold full searches).
        Past either bound the one kernel would loop over the rdim with every
        part behind its mask, and the layout split, which reads each part's
        runs as views, pays: 128 images of 16 x 16 (rdim 32768) keep their
        split. A float32 cat keeps it too: the CuTe backend sums a thread's
        lanes of the block in one chain where stock's Triton kernel sums in a
        tree (KNOWN_GAPS.md's cute-persistent-lane-sums-chain), and the float32
        cat of the shape above, one block, had a constant channel's output
        1006 float32 spacings off at its searched config (stock's 245), where
        the layout split's partial sums keep it exact."""
        value = input_sources(node)[-1].meta.get("val")
        stock = STOCK_PERSISTENT_RDIM["inner" if inner_reduction else "other"]
        return (
            isinstance(value, torch.Tensor)
            and binade_sums_exact(value.dtype, reduction_numel)
            and reduction_numel <= stock
            # A tensor its output adds, read only after the reductions, would
            # make the backend keep its default for the block, a loop over
            # every part behind its mask (late_rdim_reads()); the layout split
            # reads each part's runs as views.
            and not late_rdim_reads(node)
            and get_backend(config.backend).prefers_persistent_padded_reduction(
                reduction_numel, masked=True
            )
        )

    @staticmethod
    def whole_batch_norm_fits(reduction_numel: int, numel: int) -> bool:
        """The sizes at which a BatchNorm in training keeps its one kernel
        under the CuTe backend (batch_norm_stays_whole()): fewer than
        WHOLE_BATCH_NORM_VALUES values over at most WHOLE_BATCH_NORM_OUTPUTS
        outputs."""
        return (
            config.backend == "cute"
            and reduction_numel * numel < WHOLE_BATCH_NORM_VALUES
            and numel <= WHOLE_BATCH_NORM_OUTPUTS
        )

    @staticmethod
    def reads_runs(
        runs: int, reduction_numel: int, numel: int, device: torch.device
    ) -> bool:
        """Whether the reduction V.graph.current_node lowers, over `runs` runs
        of its input (layout_split()), is one HelionKernel reads as a tile of
        its runs (HelionKernel.rdim_runs()): a sum, mean, prod, amax, amin or
        any over at most REDUCTION_RUNS_MAX runs. Where Inductor would not split
        such a reduction and the layout split would pay (layout_split_pays()),
        it keeps its one kernel rather than take the layout split: the sum over
        N and W of a [4, 1024, 364] bf16 tensor beside its masked copy (Demucs's
        sum_a05c10ed018a, whose 1.5M values over rdims of 1456
        layout_split_pays() now leaves unsplit under the CuTe backend before
        this is asked) read the runs side by side in one kernel of 2.30 us on a
        GB300, where the split's two kernels took 1.82 and 1.09 us and a launch.
        Under the CuTe backend, not one whose input reads another reduction (the
        sum of (x - x.mean(...)) ** 2, a variance): HelionKernel.rdim_runs()
        leaves such a kernel to the flat rdim there, and the layout split, where
        it pays, reads its runs as views. Also under the CuTe backend, a
        var_mean over at most UNROLL_RUNS_MAX runs whose statistics normalize
        its input (normalized_by()), a BatchNorm in training, and not over a
        cat or a pad (reads_masked_parts()), where its kernel keeps the SMs
        busy (fills_the_sms()): its persistent kernel reads each run as a
        load of its own (unroll_runs()), or its flat rdim where the
        runs are whole packets that one trip keeps (flat_packet_runs()), as
        for an NCHW [16, 128, 28, 28] bf16 with its running statistics
        (better-benchmark's var_mean_0c1c9fc832f4_f584d38d), which ran faster
        than the layout split's three kernels (GB300). The layout split pays
        for a var_mean that only reduces, whose loop over the rdim
        HelionKernel.rdim_runs() reads flat, and for one over a cat or a pad,
        whose runs it does not unroll (masked_parts())."""
        # layout_split() took the node's op, an aten reduction.
        node = cast("torch.fx.Node", V.graph.current_node)
        target = cast("torch._ops.OpOverload", node.target)
        if target.overloadpacket in WELFORD_RUN_REDUCTIONS:
            return (
                config.backend == "cute"
                and runs <= UNROLL_RUNS_MAX
                and reduction_numel <= PERSISTENT_WELFORD_RDIM
                and not reads_reduction(node)
                and batch_norm_in_training(node)
                and fills_the_sms(node, runs, reduction_numel, numel, device)
            )
        return (
            runs <= REDUCTION_RUNS_MAX
            and target.overloadpacket in RUN_REDUCTIONS
            and not (config.backend == "cute" and reads_reduction(node))
        )

    @staticmethod
    def layout_split(reduction_numel: int, numel: int, split: int) -> int | None:
        """The split of the reduction V.graph.current_node lowers. A CuTe
        column Welford that Inductor splits may reduce whole groups of a
        matmul's rows (matmul_welford_parts()). Otherwise each chunk is
        one contiguous run of the input (contiguous_run()): sum, var_mean
        and the like over N, H and W of an NCHW [32, 256, 56, 56] in 32
        chunks of H * W. Inductor's split then reduces each run of 3136 values
        first, a tile of a view of the input, and the 32 partials of each
        channel after, with its own
        math (create_multilayer(), split Welford), where its split of the flat
        reduction index runs its chunks across N. The first kernel reads the
        runs as the 8192 rdims of a view (N and C, whose strides join):

            for tile_r in hl.tile(3136):
                tmp0 = in0[tile_x, tile_r].to(torch.float32)

        rather than in0[3136*tile_x + 802816*(tile_r.index // 3136) + ...],
        whose division and remainder keep the loads from being vectors. The
        split is asked of whether Inductor would split (one kernel reduces
        over N and H * W apart only as a tile of their runs,
        HelionKernel.rdim_runs(); reduction_split_factor() takes the split
        where Inductor would not only where layout_split_pays(), and not
        where the kernel reads the runs as that tile, reads_runs(), nor for a
        BatchNorm in training that keeps its one kernel,
        batch_norm_stays_whole()), but not of the second reduction, over the
        partials, nor of another reduction than the node's own: None then,
        and when the layout is not static. For the contiguous run split,
        the run must be at least MIN_SPLIT_RUN and shorter than the rdim.

        Where Inductor's `split` asks for more chunks than there are runs,
        each run is cut into equal pieces (split_runs()): the first kernel
        then has about Inductor's parallelism, and each chunk is still one
        contiguous piece of a run, a tile of a view. The sum over N and W of
        [4, 128, 23212], whose 4 runs per channel Inductor would split in 7,
        is split in 8 chunks of 11606: 1024 rdims for the first kernel where
        512 rdims of 23212 left the 152 SMs of a GB300 half idle."""
        node = V.graph.current_node
        if node is None or node.op != "call_function" or isinstance(node.target, str):
            return None
        normalized = normalize_function(
            node.target, node.args, node.kwargs, normalize_to_only_use_kwargs=True
        )
        if normalized is None:
            return None
        x, dims = normalized.kwargs.get("input"), normalized.kwargs.get("dim")
        if isinstance(dims, int):
            dims = [dims]
        if (
            not isinstance(x, torch.fx.Node)
            or not isinstance(value := x.meta.get("val"), torch.Tensor)
            or not isinstance(dims, (list, tuple))
            or not dims
            or not all(isinstance(n, int) for n in (*value.shape, *value.stride()))
        ):
            return None
        rnumel = math.prod(value.shape[d % value.dim()] for d in set(dims))
        if rnumel != reduction_numel or value.numel() != rnumel * numel:
            return None
        if (
            split > 1
            and config.backend == "cute"
            and inductor_config.triton.persistent_reductions
            and node.target
            in (torch.ops.aten.var_mean.correction, torch.ops.aten.var.correction)
        ):
            parts = matmul_welford_parts(x, value, dims, rnumel, numel, split)
            if parts is not None:
                node.meta[MATMUL_WELFORD] = (numel, parts)
                return parts
        run = contiguous_run(value, dims)
        if not MIN_SPLIT_RUN <= run < rnumel:
            return None
        return HelionChoices.split_runs(rnumel // run, run, split)

    @staticmethod
    def split_runs(runs: int, run: int, split: int) -> int:
        """The number of chunks of a layout split of `runs` contiguous runs
        of `run` values each, where Inductor's split asks for `split` chunks:
        the runs as they are when there are as many, else each run cut into
        k equal pieces (k a divisor of the run that leaves MIN_SPLIT_RUN
        values or more per piece), so that no chunk crosses a run and the
        first kernel reads the chunks as a tile of a view. Of the counts of
        chunks that gives:

        - the nearest to `split` within a factor of 2 of it, the window
          reduction_split_factor() also moves Inductor's split within to
          divide an rdim: x.mean((0, 2, 3)) of an NCHW [8, 32, 256, 256],
          8 runs of 65536 per channel, takes Inductor's 16 chunks as 2 per
          run (26 us on a B200, quick autotune, where one chunk per run took
          53 us); 4 runs of 23212 = 4 * 7 * 829 at a split of 64 take 56
          chunks of 1658, not 112. The nearest can lie below `split` and,
          before sm100, leave chunks that Inductor splits again (4 runs of
          20000 at a split of 10 take 8 chunks of 10000, past its 8192
          threshold for their 64 outputs), as reduction_split_factor()'s
          pieces did before this rule;
        - where the run's divisors skip that window, the fewest that reach
          `split`, up to MAX_SPLIT_RUNS_OVERSHOOT times it: the sum over N
          and W of a bf16 [4, 8, 371372] (better-benchmark's
          sum_a200e61c94a5), 4 runs of 371372 = 4 * 227 * 409 per channel at
          Inductor's split of 76, takes 908 chunks of 1636, two kernels with
          no division (4.8 us for the first on a GB300). The most below the
          window, 16 chunks of 92843, leave chunks Inductor splits again, in
          5 of 18569 under a tail mask, read through // and % of a flat view,
          with a third kernel (13.0 us for the first);
        - else the most up to twice `split`: 3 runs of 3165152 = 2**5 * 98911
          at a split of 203 take 96 chunks, not 296733 of 32 values, whose
          partials the second kernel would read 296733 per output."""
        if runs >= split:
            return runs
        counts = [runs * k for k in sympy.divisors(run) if run // k >= MIN_SPLIT_RUN]
        near = [c for c in counts if split <= 2 * c <= 4 * split]
        if near:
            return min(near, key=lambda c: abs(c - split))
        above = [c for c in counts if split <= c <= MAX_SPLIT_RUNS_OVERSHOOT * split]
        if above:
            return min(above)
        return max(c for c in counts if c <= 2 * split)

    def uuid(self) -> None:
        # The FX graph cache key already holds what these choices read:
        # Inductor's config (cuda_backend, triton.*), helion.inductor.config
        # (which helion.inductor registers with Inductor; its _source_hash covers
        # the backends' matmul rules), the device, by its name in the system
        # info, and torch.backends.cuda.matmul.fp32_precision (Inductor's own
        # cuda_matmul_settings).
        return None


class FuseMatmulReductions(CustomSchedulerPass):
    """Fuse a dot with the group that reduces and rereads its columns.

    Inductor closes that pair to further fusion before asking can_fuse().
    A split column sum also has its last stage outside the pair:

        y.sum(1), y.sum(0)  ->  [dot], [rows, column partials], [columns]
    """

    def uuid(self) -> str:
        # The source hash of helion.inductor.config is in the same cache key.
        return type(self).__qualname__

    def __call__(self, nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        if inductor_config.cuda_backend != "helion" or config.backend != "cute":
            return nodes
        result: list[BaseSchedulerNode] = []
        remaining = iter(enumerate(nodes, 1))
        for after, node in remaining:
            fused = self.fuse(result[-1], node, nodes, after) if result else None
            if fused is None:
                result.append(node)
                continue
            result[-1], taken = fused
            for _ in range(taken):
                next(remaining)
        return result

    @staticmethod
    def fuse(
        producer: BaseSchedulerNode,
        reader: BaseSchedulerNode,
        schedule: Sequence[BaseSchedulerNode],
        after: int,
    ) -> tuple[FusedSchedulerNode, int] | None:
        """The fused group and how many nodes after `reader` it takes."""
        if isinstance(reader, FusedMixOrderReductions):
            ends = HelionChoices.matmul_mixed_sums(producer, reader)
            if ends is None:
                return None
        # A final pointwise read such as y.gather(1, idx) prevents
        # ordinary vertical fusion with y. Once y is an output, the
        # fold can read it after the dot kernel has finished writing it.
        elif HelionChoices.column_readers(producer, reader) or (
            is_native_matmul(producer)
            and HelionChoices.matmul_row_pair([producer, *reader.get_nodes()])
        ):
            ends = []
        else:
            return None
        scheduler = producer.scheduler
        if set(schedule[after : after + len(ends)]) != set(ends) or any(
            scheduler._fusion_blocked_by_placement(producer, n) for n in [reader, *ends]
        ):
            return None
        nodes = [*producer.get_nodes(), *reader.get_nodes(), *ends]
        # Update placement as Scheduler.fuse_two_nodes does. Pairwise
        # fusion would first reindex a group of a different width.
        group = FusedSchedulerNode(scheduler, nodes)
        scheduler.name_to_fused_node.update({n.get_name(): group for n in nodes})
        scheduler.node_to_stream[group] = scheduler.get_node_stream(producer)
        scheduler.node_to_mempool[group] = scheduler.node_to_mempool.get(producer)
        return group, len(ends)
