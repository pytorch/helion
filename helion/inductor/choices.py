from __future__ import annotations

import copy
import dataclasses
import functools
import itertools
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeGuard
from typing import cast
from unittest.mock import patch
import weakref

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor.choices import FusionScore
from torch._inductor.choices import InductorChoices
from torch._inductor.choices import Sortable
from torch._inductor.codegen.common import DataTypePropagation
from torch._inductor.codegen.common import OptimizationContext
from torch._inductor.codegen.simd_kernel_features import DisableReduction
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.dependencies import MemoryDep
from torch._inductor.dependencies import StarDep
from torch._inductor.dependencies import WeakDep
from torch._inductor.ir import BaseView
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import FlexibleLayout
from torch._inductor.ir import InputBuffer
from torch._inductor.ir import MutableBox
from torch._inductor.ir import MutationLayoutSHOULDREMOVE
from torch._inductor.ir import PermuteView
from torch._inductor.ir import Pointwise
from torch._inductor.ir import Reduction
from torch._inductor.ir import ReinterpretView
from torch._inductor.ir import StorageBox
from torch._inductor.ir import TensorBox
from torch._inductor.ir import View
from torch._inductor.ir import get_align_for_dtype
from torch._inductor.ir import is_contiguous_storage_and_layout
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.ops_handler import MockHandler
from torch._inductor.ops_handler import OpCounterCSE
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
from torch.fx.passes.reinplace import _is_view_op
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import Identity
from torch.utils._sympy.functions import ModularIndexing

from .._compiler.backend import Backend
from .._compiler.backend_registry import get_backend
from .._compiler.inductor_lowering_extra import host_number_read_in
from .._compiler.inductor_matmul import WHOLE_K_MAX
from .._compiler.inductor_matmul import MatmulFacts
from .._compiler.inductor_matmul import MatmulPlan
from .._compiler.inductor_matmul import MatmulRates
from .._compiler.inductor_matmul import MatmulTile
from .._compiler.inductor_matmul import OperandTransform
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
from .codegen.kernel import binade_sums_exact
from .codegen.kernel import kept_whole
from .codegen.kernel import matmul_welford_stage
from .codegen.kernel import partial_is_result
from .codegen.tiling import REDUCTION_RUNS_MAX
from .codegen.tiling import UNROLLED_RDIM_MAX
from .support import HALF_DTYPES
from .support import MATMUL_DTYPES
from .support import MIX_ORDER_FINISHES
from .support import MIX_ORDER_REDUCTION
from .support import SUMMED_MATMULS
from .support import dot_layouts
from .support import factory_names_rdim
from .support import is_native_matmul
from .support import mix_order_split
from .support import native_matmul_enabled
from .support import python_wrapper
from .support import rounded_dot
from .support import unrounded_product

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from torch._inductor.codegen.simd import SIMDScheduling
    from torch._inductor.dependencies import Dep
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

# The longest rdim of an online-softmax reduction that the CuTe backend reads as
# one block all the same, in a kernel that reads each rdim again after it
# (rereads_rdim()): its max, its sum of exps and the rest each pass over an rdim
# the autotuner can keep in registers (cute_reduction_reloads), or in a
# cluster's, where the loop reads it twice. Rdims of 262144 (a softmax over
# [8192, 262144] bf16) are the longest measured faster so.
PERSISTENT_SOFTMAX_RDIM = 2**18
# The same for a Welford reduction, as a LayerNorm's var_mean before the pass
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
    """Whether a kernel with a reduction of ``reduction_type`` (an online
    softmax or a Welford reduction) reads each rdim again after it: another
    reduction over the rdim or a value of each element of it that depends on
    the reduction's results, as the output of softmax(x, -1) or the sum of it,
    or a LayerNorm's normalized values. Its loop then reads the rdim twice,
    where one block reads it once; a kernel that only reduces the rdim, as
    cross-entropy's max and log-sum-exp, reads it once either way, and one
    block of 262144 lanes is slower than the loop for them. So does one that
    also writes a value of each element the reduction's results do not reach,
    as the logits y = x * 2 that a cross-entropy of y returns beside its loss:
    the loop writes it in the pass that reduces the rdim."""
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


# Keep the ordinary split for small matrices. On GB300, grouping
# 256 rows at a time took 7.71 vs 6.71 us for a [4096, 512] output.
# At [8192, 1024] it took 11.01 vs 11.25 us and at [4096, 2048]
# it took 9.70 vs 10.33 us (BF16, quick tuning).
MIN_MATMUL_WELFORD_ROWS = 4096
MIN_MATMUL_WELFORD_COLUMNS = 128
MIN_MATMUL_WELFORD_VALUES = 2**22
# Aim for 256 independent row groups without cutting below 256 rows
# for parallelism alone. On [65536, 256], 256 rows per group took
# 21.06 us end to end, 1024 took 26.15 us. On [25088, 384], 256
# rows took 11.46 us and 128 took 12.67 us. Use a smaller group to
# fit a whole number of groups, as for 6272 rows (49 groups of 128).
MATMUL_WELFORD_TARGET = 256
MAX_MATMUL_WELFORD_RDIM = 1024


def matmul_welford_parts(
    x: torch.fx.Node, value: torch.Tensor, dims: Sequence[int], rows: int, columns: int
) -> int | None:
    """Split a tall matmul's column statistics into two persistent reductions.

    For [65536, 256] the first reads in0[tile_y, :, tile_x] over 256
    rows and the second in0[:, tile_x] over 256 partials. Inductor's
    recursive split takes three kernels over 128, 128 and 4 rows.
    """
    if (
        rows < MIN_MATMUL_WELFORD_ROWS
        or columns < MIN_MATMUL_WELFORD_COLUMNS
        or rows * columns < MIN_MATMUL_WELFORD_VALUES
        or value.dtype != torch.float32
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
    # A constant column must sum exactly. Otherwise subtracting its
    # rounded mean can give a nonzero (even infinite) variance.
    target = max(MATMUL_WELFORD_TARGET, rows // MATMUL_WELFORD_TARGET)
    for group in (MAX_MATMUL_WELFORD_RDIM, 512, 256, 128):
        if group <= target and rows % group == 0:
            parts = rows // group
            if parts <= MAX_MATMUL_WELFORD_RDIM and binade_sums_exact(
                product.dtype, group
            ):
                return parts
            return None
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
        capability=divmod(props.cc, 10) if isinstance(props.cc, int) else None,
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


# FX meta key on a product whose operands lost the copies of pad_mm.
UNPADDED = "helion_unpadded_matmul"
# FX meta key on the leading rows or columns of a padded copy, and on an addmm
# whose lowering multiplies the whole copies and slices the product.
PADDED_PRODUCT = "helion_padded_product"


# FX meta key on a product lowered as its transpose. It names the pointwise
# operands that keep their own kernels (HelionChoices.transpose_matmul()).
STORED_OPERANDS = "helion_stored_operands"


# FX meta key on a product that leaves an epilogue with another input to the next
# kernel, so that its K loop can compute the operands named there
# (place_transforms()).
PLAIN_OUTPUT = "helion_plain_output"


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
    return _matmul_plan(m, n, k, dtype, device, batch=batch, **layout).tile


def epilogue_dtypes(nodes: Sequence[SchedulerNode]) -> frozenset[torch.dtype]:
    dtypes = {cast("ComputedBuffer", sn.node).get_dtype() for sn in nodes}
    for sn in nodes:
        body = sn._body
        for block in (body.root_block, *body.subblocks.values()):
            for op in block.graph.nodes:
                # local_columns proves index_expr is a literal in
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


def integer_ops(body: LoopBody) -> set[tuple[str, torch.dtype, float | None]]:
    """The ops on integers, for Backend.supports_matmul_side_output(). In

        return x // 7, a @ w.T + x.float()

    a kernel of both on tensor cores would have no config that compiles."""
    DataTypePropagation.propagate_loopbody(body)
    found = set()
    for block in (body.root_block, *body.subblocks.values()):
        for node in block.graph.nodes:
            context = node.meta.get(OptimizationContext.key)
            dtype = None if context is None else context.dtype
            if dtype is None or dtype.is_floating_point:
                continue
            last = node.args[-1] if node.args else None
            constant = None
            if isinstance(last, torch.fx.Node) and last.target == "constant":
                constant = cast("float", last.args[1])
            found.add((node.target, dtype, constant))
    return found


def scalar_ops(body: LoopBody) -> set[str]:
    """The ops on scalar tensors alone, and torch.where() with such a condition,
    for Backend.supports_matmul_side_output(), as "sign" in

        return x + torch.sign(s), a @ w.T + x

    The register epilogue of tensor cores takes the sign of a fragment only. It
    also computes torch.pow(s, x), whose exponent is one."""
    varying: set[torch.fx.Node] = set()
    scalars: set[torch.fx.Node] = set()
    found = set()
    for node in body.root_block.graph.nodes:
        inputs = node.all_input_nodes
        if node.target == "get_index":
            varies = bool(body.indexing_exprs[node.args[0]].free_symbols)
        else:
            varies = node.op == "call_module" or not varying.isdisjoint(inputs)
        if varies:
            varying.add(node)
        elif node.target == "load" or not scalars.isdisjoint(inputs):
            scalars.add(node)
        if node.op == "call_method" and (
            node in scalars or (node.target == "where" and node.args[1] in scalars)
        ):
            found.add(node.target)
    return found


def split_matmul_stores(
    nodes: Sequence[BaseSchedulerNode],
    producer: BaseSchedulerNode,
    reader: BaseSchedulerNode,
) -> bool:
    """Check support and price the pointwise stores surviving dot fusion."""
    dots = [n for n in nodes if is_native_matmul(n)]
    if not dots:
        return False
    products = OrderedSet(n.get_name() for n in dots)
    names = OrderedSet(n.get_name() for n in nodes)
    numel = dots[0].group[1][0]
    size = cast("ComputedBuffer", dots[0].node).get_size()
    stores = []
    side_outputs = []
    vector_results = set()
    for n in nodes:
        if (
            not isinstance(n, SchedulerNode)
            or not isinstance(n.node, ComputedBuffer)
            or n.group[1] != (numel, 1)
            or n.is_reduction()
            or all(
                n.scheduler.can_buffer_be_removed_through_fusion(name, names)
                for name in n.get_buffer_names()
            )
        ):
            continue
        stores.append(n)
        # For v = x + b followed by return v.relu(), v + a @ w,
        # relu may only read v. After fusion it also needs b[tile_x].
        chain = [
            sn
            for sn in nodes
            if isinstance(sn, SchedulerNode)
            and sn not in dots
            and (sn is n or sn.get_name() in n.ancestors)
        ]
        reads = [
            dep
            for sn in chain
            for dep in sn.read_writes.reads
            if isinstance(dep, MemoryDep)
        ]
        if not products & n.ancestors:
            side_outputs.append((chain, reads))
        elif len(size) == 3 and any(
            dep.get_numel() not in (1, size[-1], numel) for dep in reads
        ):
            vector_results.add(n.node.get_dtype())
    backend = get_backend(config.backend)
    # Without tcgen05 the loops of the warp MMA can compute any other store.
    staged = not all(map(backend.supports_batched_vectors, vector_results))
    for chain, reads in [] if staged else side_outputs:
        tiles = [dep for dep in reads if not dep.is_scalar()]
        if not backend.supports_matmul_side_output(
            products=len(dots),
            full_tiles=bool(tiles)
            and all(HelionChoices.full_row_pointwise(sn._body) for sn in chain)
            and all(dep.get_numel() == numel for dep in tiles),
            scalars=frozenset(
                V.graph.get_dtype(dep.name) for dep in reads if dep.is_scalar()
            ),
            ops=frozenset(op for sn in chain for op in sn._body.op_counts)
            - {"load", "store", "output"},
            dtypes=epilogue_dtypes(chain),
            integer_ops=frozenset().union(*(integer_ops(sn._body) for sn in chain)),
            scalar_ops=frozenset().union(*(scalar_ops(sn._body) for sn in chain)),
        ):
            return True
    # Reductions have different loops.
    moved = reader.get_nodes()
    if (
        len(dots) != 1
        or dots[0] not in producer.get_nodes()
        or any(n.is_reduction() for n in producer.get_nodes() if n is not dots[0])
        or not isinstance(numel, (int, sympy.Integer))
        or any(
            not isinstance(n, SchedulerNode)
            or n.group[1] != (numel, 1)
            or not _reads_rows(n, staged=staged)
            for n in moved
        )
    ):
        return False
    # Only out0[tile_y, tile_x] = gelu(acc + b), without acc + b itself.
    single = len(stores) == 1 and all(
        dots[0].scheduler.can_buffer_be_removed_through_fusion(name, names)
        for name in dots[0].get_buffer_names()
    )
    return separate_epilogue_wins(
        dots[0],
        producer,
        cast("Sequence[SchedulerNode]", moved),
        OrderedSet(stores),
        names,
        joining_products(dots[0], FusedSchedulerNode.fuse(producer, reader)),
        single=single,
        staged=staged,
    )


def loops_over_store(reader: object, store: SchedulerNode) -> TypeGuard[SchedulerNode]:
    """Whether a reader of an [M, N] store could be fused with it.

    Inductor sums the 278 rows of dy.sum(0) in chunks of 70, over the loops

        for tile_z, tile_y, tile_x in hl.tile([2, 2, 3072]):
            tmp0 = in0[tile_z, tile_y, :, tile_x]

    of 280 rows. A copy into padded rows has other loops, too. And for
    h.flip(-1) the loops of h do not hold the element that out0[y, x] needs:

        for tile_y, tile_x in hl.tile([65, 644]):
            tmp0 = in0[tile_y, 643 - tile_x.index]
    """
    if (
        not isinstance(reader, SchedulerNode)
        or is_native_matmul(reader)
        or math.prod(reader.group[1]) != store.group[1][0]
    ):
        return False
    # h.sum(0) reads the elements of h in another order of the loops.
    writes = {
        dep.name: dep.normalize_with_stride_order()
        for dep in store.read_writes.writes
        if isinstance(dep, MemoryDep)
    }
    return all(
        isinstance(dep, MemoryDep)
        and dep.normalize_with_stride_order() == writes[dep.name]
        for dep in reader.read_writes.reads
        if dep.name in writes
    )


def joining_products(dot: SchedulerNode, group: BaseSchedulerNode) -> OrderedSet[str]:
    """The other products that this group of a dot and its epilogue would take.

    For a @ w + b @ u + x Inductor first asks about b @ u and the sum. The sum
    then reads a @ w, but not if both products share one loop:

        for tile_r in hl.tile(64):
            acc = torch.addmm(acc, in0[tile_y, tile_r], in1[tile_r, tile_x])
            acc1 = torch.addmm(acc1, in2[tile_y, tile_r], in3[tile_r, tile_x])
        tmp4 = acc + acc1 + in4[tile_y, tile_x].to(torch.float32)

    HelionChoices.can_fuse() asks more, also split_matmul_stores(), which calls
    this. A product that it rejects leaves a load that the price does not have.
    """
    scheduler = dot.scheduler
    scheduling = scheduler.get_backend(dot.get_device())
    epilogue = group.get_operation_names() - dot.get_operation_names()
    joining = OrderedSet[str]()
    peers: list[BaseSchedulerNode] = []
    for dep in group.read_writes.reads:
        buf = scheduler.name_to_buf.get(dep.name)
        if (
            buf is None
            or (product := buf.defining_op) is dot
            or not is_native_matmul(product)
            # y - y.mean(0) reads the stored y. So does the dot of y + y @ u.
            or not scheduler.can_buffer_be_removed_through_fusion(dep.name, epilogue)
        ):
            continue
        peer = scheduler.get_fused_node(product)
        # The kernel of b @ u can already hold b @ v.
        if peer not in peers:
            if (
                # Two products of the same shape can still have different loops.
                # One can run as (w @ x.T).T, with rows and columns swapped.
                not scheduler.can_fuse_vertical(peer, group)
                or not scheduling.can_fuse_vertical(peer, group)
                or split_products(peer, group)
            ):
                continue
            peers.append(peer)
            group = FusedSchedulerNode.fuse(peer, group)
        joining.add(dep.name)
    return joining


class _StoreOps(OpCounterCSE):
    """Name common subexpressions across the stores, once per store."""

    def __init__(self) -> None:
        super().__init__(MockHandler())
        self.work: dict[str, int] = {}

    def _default(
        self, name: str, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> object:
        value = super()._default(name, args, kwargs)
        if isinstance(value, str):
            self.work[value] = _OPERAND_INSTRUCTIONS.get(name, 1)
        return value


def _reads_rows(store: SchedulerNode, *, staged: bool = False) -> bool:
    """Can a separate kernel compute the store from whole rows?

    The threads of a warp MMA (``staged``) load every input of the epilogue.
    Other accesses than x[y, :] then cost both kernels the same.
    """
    body = store._body
    # pow(0) can leave a dead sin(load(...)) in the body. Replaying it
    # would charge both a load and a sine that codegen drops.
    if (
        not isinstance(store.node, ComputedBuffer)
        or store.is_reduction()
        or body.subblocks
        or len(store.read_writes.writes) != 1
        or not (staged or HelionChoices.full_row_pointwise(body))
        or any(
            not op.users and op.op != "output" and op.target != "store"
            for op in body.root_block.graph.nodes
        )
    ):
        return False
    # x[:, :n] from [m, 2*n] still has n neighbors in every row. A transposed
    # read would leave in0[tile_y, tile_x] with strided reads across lanes.
    layout = store.node.get_layout()
    for dep in store.read_writes.reads_and_writes():
        # addmm(b, x, w, out=y) overwrites y and only waits for its readers.
        if isinstance(dep, WeakDep) or (
            isinstance(layout, MutationLayoutSHOULDREMOVE)
            and isinstance(dep, StarDep)
            and dep.name == layout.get_buffer().get_name()
        ):
            continue
        if not isinstance(dep, MemoryDep) or dep.is_indirect():
            return False
        rows = dep.normalize()
        if (
            not staged
            and rows.var_names
            and rows.index.coeff(rows.var_names[-1]) not in (0, 1)
        ):
            return False
    return True


def epilogue_loss(
    dot: SchedulerNode,
    tile: MatmulTile,
    matrices: Sequence[MemoryDep],
    rates: MatmulRates,
) -> tuple[float, float] | None:
    """Time that the dot loses to one store that reads these matrices, on its
    grid and to their loads, or None if it keeps the tiles of the plain dot.

    out0[tile_y, tile_x] = f(acc) costs the dot nothing. Three things can go
    wrong for f(acc, g). The best grid may swap the operands or clip rows where
    g cannot be staged. The loads of g on clipped tiles are masked, which stalls
    the math between them, e.g. of gelu_backward(acc, g). And without aligned
    rows every thread loads one g[y, x] at a time.
    """
    ranges = dot.get_ranges()[0]
    if len(ranges) != 2:
        return None
    # A dot of 100 x 2048 outputs runs as (w.T @ x.T).T. The 32 threads of a
    # warp then load neighbors in g: 3.2 us, against 4.3 us in two kernels.
    swapped = cast("ComputedBuffer", dot.node).get_stride()[-1] != 1
    grid = loads = 0.0
    masked = False
    for dep in matrices:
        # An FP32 matrix beside a BF16 product has no plan.
        aux = tile
        plan = residual_plan(dot, int(ranges[0]), int(ranges[1]), dep)
        if plan is not None and plan.tile is not None:
            # With neither b nor g in aligned rows, a plain store does not
            # make the dot faster.
            if plan.plain_store_macs is None and not plan.direct_loads:
                return None
            aux = plan.tile
            masked |= not aux.aux_epilogue
            # The estimate compares grids of CTA pairs.
            if aux.ctas > 1:
                grid = max(grid, (plan.plain_grid_macs or 0) / rates.mma)
        if not aux.aux_load and not swapped:
            elements = int(cast("sympy.Expr", dot.group[1][0]))
            loads += elements * rates.scalar_cycles / rates.scalar
    return (grid, loads) if masked or grid or loads else None


def separate_epilogue_wins(
    dot: SchedulerNode,
    producer: BaseSchedulerNode,
    moved: Sequence[SchedulerNode],
    stores: OrderedSet[SchedulerNode],
    names: OrderedSet[str],
    joining: OrderedSet[str],
    *,
    single: bool,
    staged: bool,
) -> bool:
    """Is it faster to store the dot and compute these nodes in one kernel?

    Every store of an epilogue has its own loop over the tile. For
    y = x @ w + b, stored as gelu(y) and gelu_backward(g, y), CuTe emits

        for i in cutlass.range(subtiles):
            cute.copy(t2r, tmem[i], acc)
            h[...] = ...tanh(...acc + b...)
        for i in cutlass.range(subtiles):
            cute.copy(t2r, tmem[i], acc)
            dy[...] = ...g...tanh(...acc + b...)

    on the few warps of the CTAs that hold a tile of the dot. A separate
    kernel writes y and reads it back, but spreads over the GPU, reads each
    input once and shares the tanh:

        for tile_x in hl.tile(3145728):
            tmp0 = in0[tile_x].to(torch.float32)
            ...
            out0[tile_x] = tmp15.to(torch.bfloat16)
            out1[tile_x] = tmp29.to(torch.bfloat16)
    """
    product = dot.node
    assert isinstance(product, ComputedBuffer) and isinstance(product.data, Reduction)
    plan = next(_dot_plans([dot]), MatmulPlan())
    tile = plan.tile
    rates = matmul_rates(product.data.src_dtype, product.get_device_or_error())
    if tile is None or tile.epilogue_shares is None or rates is None:
        return False
    numel = int(cast("sympy.Expr", dot.group[1][0]))
    kept = producer.get_buffer_names()
    inner = OrderedSet(name for n in moved for name in n.get_buffer_names())
    ops = _StoreOps()

    def work(bodies: Sequence[LoopBody]) -> dict[str, int]:
        ops.work = {}
        with V.set_ops_handler(ops):
            for body in bodies:
                body(body.iter_vars, allow_same_symbol_in_index=True)
        return ops.work

    def loads_of(nodes: Sequence[SchedulerNode]) -> OrderedSet[MemoryDep]:
        reads = [dep for sn in nodes for dep in sn.read_writes.reads]
        return OrderedSet(dep for dep in reads if isinstance(dep, MemoryDep))

    def element_bytes(dep: Dep) -> float:
        # A row vector is read once, not once per output.
        size = V.graph.get_dtype(dep.name).itemsize
        return size * int(dep.get_numel()) / numel

    # Bytes and instructions per element of the epilogue. Each of its loops
    # evaluates acc + b again, with its loads. A single one has replaced the
    # store of acc + b.
    epilogue_bytes = 0.0
    instructions = 0
    matrices: list[MemoryDep] = []
    earlier = () if single else producer.get_nodes()
    for store in stores:
        if store not in moved:
            continue
        chain = [
            sn
            for sn in (*earlier, *moved)
            if isinstance(sn, SchedulerNode)
            and sn is not dot
            and (sn is store or sn.get_name() in store.ancestors)
        ]
        instructions += sum(work([sn._body for sn in chain]).values())
        epilogue_bytes += sum(map(element_bytes, store.read_writes.writes))
        for dep in loads_of(chain):
            if dep.name not in kept and dep.name not in inner | joining:
                epilogue_bytes += element_bytes(dep)
                if int(dep.get_numel()) == numel:
                    matrices.append(dep)
    # Bytes per element of the separate kernel, and of the results that only
    # this kernel reads. It keeps h = silu(y) of h, y * h in a register.
    kernel_bytes = stored_bytes = 0.0
    for dep in loads_of(moved):
        if dep.name not in inner:
            kernel_bytes += element_bytes(dep)
            if dep.name in joining or (
                dep.name in kept
                and dot.scheduler.can_buffer_be_removed_through_fusion(dep.name, names)
            ):
                stored_bytes += element_bytes(dep)
    for store in stores:
        if store in moved:
            kernel_bytes += sum(map(element_bytes, store.read_writes.writes))
    shared = work([sn._body for sn in moved])
    transfer = epilogue_bytes / rates.bandwidth
    work_seconds = instructions / rates.scalar
    tile = dataclasses.replace(tile, batch=numel // (tile.m * tile.n))
    # Without staged rows every thread loads one g[y, x] at a time, and a warp
    # 32 rows of a column. These are neighbors in memory if the kernel swaps the
    # operands of the product, (w.T @ x.T).T.
    one_by_one = numel * rates.scalar_cycles / rates.scalar
    scattered = product.get_stride()[-1] == 1
    loads = len(matrices) * one_by_one if staged or scattered else 0.0
    if staged:
        # The warp MMA waits for its own loads in every step of K, too.
        grid = tile.batch, tile.m, tile.n
        slower = staged_dot_seconds(plan, rates, grid, tile.k, rates.staged_cycles)
        dense = matmul_seconds(tile, rates, (tile.bm, tile.bn)) + rates.pipeline
        epilogue = slower - dense + loads + numel * (transfer + work_seconds)
    elif single:
        lost = epilogue_loss(dot, tile, matrices, rates)
        if lost is None:
            return False
        grid, loads = lost
        assert tile.epilogue_shares is not None
        work_seconds /= tile.epilogue_shares.loaded
        epilogue = grid + loads + numel * (transfer + work_seconds)
    elif (
        matrices
        and tile.aux_epilogue
        and any(inner & {dep.name for dep in sn.read_writes.reads} for sn in moved)
    ):
        # The dot can stage r of h = acc + r and leave h to the readers of h.
        return False
    else:
        if tile.aux_load:
            loads = 0.0
        epilogue = tile.epilogue_seconds(
            rates, transfer=transfer, work=work_seconds, matrix=bool(matrices)
        )
        if scattered and not joining:
            # TMA cannot store rows of 677 bf16 values. Threads store them, and
            # pack the elements of a dot with one result only. The loop of
            # several products runs on register MMA, whose threads do that.
            align = plan.row_alignment * product.data.src_dtype.itemsize
            for store in (dot, *stores):
                node = cast("ComputedBuffer", store.node)
                pitch = tile.n
                if len(node.get_size()) > 1:
                    pitch = max(map(int, node.get_stride()[-2:]))
                if pitch * node.get_dtype().itemsize % align and not all(
                    dot.scheduler.can_buffer_be_removed_through_fusion(name, names)
                    for name in store.get_buffer_names()
                ):
                    loads += one_by_one
        epilogue += loads
    launch = rates.launch
    if (staged or loads) and any(
        loops_over_store(user.node, store) and user.node.get_name() not in names
        for store in stores
        for out in store.get_outputs()
        for user in out.users
    ):
        # Another kernel loops over the store. It can compute it instead.
        launch = 0.0
    # The products that would have joined keep their kernels.
    scheduler = dot.scheduler
    peers = {
        scheduler.name_to_fused_node[scheduler.name_to_buf[name].defining_op_name()]
        for name in joining
    }
    launch += len(peers) * rates.launch
    separate = stored_bytes / rates.bandwidth + max(
        kernel_bytes / rates.bandwidth, sum(shared.values()) / rates.scalar
    )
    return epilogue > launch + numel * separate


def _product_epilogue(
    dot: SchedulerNode, dots: Sequence[SchedulerNode]
) -> tuple[set[SchedulerNode], bool]:
    """The stores of a product's kernel, and whether it reads another tensor."""
    # Follow relu(a @ g) to the store of relu(a @ g) * (a @ u).
    # In a backward graph the two accumulators can meet again in
    # another output. Count the stores, not the intermediate values.
    #
    # softmax(a @ g) * (a @ u) needs a sum over complete rows of a @ g.
    # No tile of the dots has that sum. They store both products, and
    # the multiply reads them back in the kernel that normalizes.
    #
    # A copy of a @ g to heads of 77 tokens stays out of the dot's kernel,
    # which then stores the plain matrix (unsupported_dot_view).
    #
    # So does add_kernel(a @ g, b @ g), where the program calls a
    # @helion.kernel. The dots' kernel stores both products for it:
    #     out0[tile_y, tile_x] = acc.to(torch.bfloat16)
    #     out1[tile_y, tile_x] = acc1.to(torch.bfloat16)
    numel = dot.group[1][0]
    products = OrderedSet(n.get_name() for n in dots)
    reductions = OrderedSet(
        sn.get_name()
        for node in dot.scheduler.nodes
        for sn in node.get_nodes()
        if sn.is_reduction() and not is_native_matmul(sn) and products & sn.ancestors
    )
    pending = [dot]
    seen: set[SchedulerNode] = set()
    outputs: set[SchedulerNode] = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        for buf in node.get_outputs():
            for user in buf.users:
                use = user.node
                if (
                    isinstance(use, SchedulerNode)
                    and isinstance(use.node, ComputedBuffer)
                    and not use.is_reduction()
                    and use.group[1] == (numel, 1)
                    and not reductions & use.ancestors
                    and not unsupported_dot_view([*seen, use])
                ):
                    pending.append(use)
                else:
                    outputs.add(node)
    # The bias in (acc + b0[tile_x]).to(torch.bfloat16) is no product.
    computed = {name for node in (*seen, *dots) for name in node.get_buffer_names()}
    loads = any(
        read.name not in computed
        for node in seen
        if not is_native_matmul(node)
        for read in node.read_writes.reads
    )
    return outputs, loads


def _direct_product_inputs(dot: SchedulerNode, alignment: int, tf32: bool) -> bool:
    # A dot with a constant operand has no second matrix load:
    #     acc = torch.addmm(acc, ones.expand(tile_y, tile_r), w)
    #     acc1 = torch.addmm(acc1, x, w)
    # Neither shared-input MMA matcher accepts the pair, so the
    # second dot would also accumulate scalar products.
    # A standalone GEMM can stage an unaligned input. The joint MMA
    # needs direct transfers: use the actual pitch of each read, so
    # x[:, :k] may still qualify when the slice ends in a partial row.
    if dot._body.op_counts["load"] < 2:
        return False
    if alignment == 1:
        return True
    for read in dot.read_writes.reads:
        if not isinstance(read, MemoryDep):
            continue
        if tf32:
            # Tensor maps for the FP32 DAG cannot fall back to
            # thread copies when x[:, 1:] moves the first word.
            if read.name in V.graph.unaligned_buffers:
                return False
            base = 0
            if read.name not in V.graph.graph_inputs:
                buf = V.graph.try_get_buffer(read.name)
                if buf is None or buf.maybe_get_layout() is None:
                    return False
                base = storage_offset(buf)
            offset = read.index.as_coeff_Add()[0]
            if not isinstance(offset, sympy.Integer):
                return False
            if (base + int(offset)) % alignment != 0:
                return False
        for var in read.var_names:
            step = read.index.coeff(var)
            if step != 1 and step % alignment != 0:
                return False
    return True


def _common_product_load(members: list[SchedulerNode]) -> MemoryDep | None:
    # A shared bias belongs to the epilogue, not these reads.
    for read in members[0].read_writes.reads:
        if isinstance(read, MemoryDep) and all(
            read in dot.read_writes.reads for dot in members[1:]
        ):
            return read
    return None


def _product_inputs(dots: Sequence[SchedulerNode]) -> tuple[int, int]:
    """How many matrices the products read on their left and on their right."""
    sides: tuple[set[Any], set[Any]] = set(), set()
    for dot in dots:
        ((rows_on_x, _),) = dot_layouts(dot)
        for read in dot.read_writes.reads:
            if isinstance(read, MemoryDep) and len(read.var_names) > 1:
                right = not read.index.has(read.var_names[int(rows_on_x)])
                sides[right].add(read)
    return max(1, len(sides[0])), max(1, len(sides[1]))


def _product_strides(dep: MemoryDep, y: int, x: int) -> tuple[int, int]:
    i, j = dep.var_names[y], dep.var_names[x]
    a, b = dep.index.coeff(i), dep.index.coeff(j)
    if (
        isinstance(a, sympy.Integer)
        and isinstance(b, sympy.Integer)
        and all(term in (i, j, 1) for term in dep.index.as_coefficients_dict())
    ):
        return int(a), int(b)
    return 0, 0


def _product_output(
    store: SchedulerNode, shared: MemoryDep, row: int, m: int, n: int
) -> tuple[int, int, int]:
    assert isinstance(store.node, ComputedBuffer)
    size = store.node.get_dtype().itemsize
    for write in store.read_writes.writes:
        if not isinstance(write, MemoryDep):
            continue
        if len(write.var_names) == 1:
            expanded = write.normalize_with_ranges(
                shared.var_names[:2], shared.size[:2]
            )
            if expanded is None:
                return 0, 0, size
            write = expanded
        if len(write.var_names) == 2:
            a, b = _product_strides(write, row, 1 - row)
            # stack([a @ w, b @ w], -1) writes two matrix views
            # at [y * (2 * N) + 2 * x] with offsets 0 and 1.
            # A per-member store can use both strides directly.
            if a > 0 and b > 0:
                return a, b, size
        # out[b, y, h, d] = acc[b * M + y, h * D + d] is
        # still a flat store. Permuting y and h breaks it.
        elif write.normalize().is_contiguous() and all(
            not isinstance(r, MemoryDep) or r.index == write.index
            for r in store.read_writes.reads
        ):
            return (1, m, size) if row else (n, 1, size)
    return 0, 0, size


def _product_cast_sources(
    nodes: Sequence[BaseSchedulerNode], prologue: tuple[int, int]
) -> dict[str, torch.dtype]:
    # With x @ w.to(x.dtype).T the dot names the converted buffer.
    # Once fused, tmp = w[tile_r, tile_x].to(x.dtype) loads w itself.
    # Follow a cast only if it preserves the matrix address.
    return {
        write.name: V.graph.get_dtype(read.name)
        for part in nodes
        if isinstance(part, SchedulerNode)
        and part.group[1] == prologue
        and part._body.op_counts.keys() <= {"load", "to_dtype", "store", "output"}
        for write in part.read_writes.writes
        for read in part.read_writes.reads
        if isinstance(write, MemoryDep)
        and isinstance(read, MemoryDep)
        and write.index == read.index
    }


def computed_operands(
    parts: Sequence[BaseSchedulerNode], prologue: tuple[int, int]
) -> tuple[OperandTransform, ...]:
    """The operands that the K loops of a group compute, e.g. relu(x). Their loops
    are those of the dot, [M, N, K]."""
    found = []
    for node in (node for part in parts for node in part.get_nodes()):
        if (
            not isinstance(node, SchedulerNode)
            or node.group[1] != prologue
            or node.is_reduction()
        ):
            continue
        body = cast("LoopBody", node._body)
        for write in node.read_writes.writes:
            (store,) = body_indices(node, write.name, stores=True)
            axes = [v for v in body.iter_vars if store.has(v)]
            if len(axes) == 2:
                found.append(operand_transform(body, axes))
    return tuple(found)


def one_loop_tile(
    dots: Sequence[SchedulerNode],
    transforms: tuple[OperandTransform, ...],
    output_dtypes: frozenset[torch.dtype] = frozenset(),
    *,
    shared_rhs: bool = False,
) -> MatmulTile | None:
    """The plan of one K loop for these products, which computes these operands."""
    first = dots[0].node
    assert isinstance(first, ComputedBuffer) and isinstance(first.data, Reduction)
    dtype = first.data.src_dtype
    (k,) = map(int, first.get_reduction_size())
    *_, m, n = map(int, first.get_size())
    return _matmul_plan(
        m,
        n,
        k,
        dtype,
        first.get_device_or_error(),
        products_per_loop=(len(dots),),
        shared_rhs=shared_rhs,
        a_strides=(k, 1),
        b_strides=(1, k),
        member_strides=((k, 1) if shared_rhs else (1, k),) * len(dots),
        output_strides=(((n, 1, dtype.itemsize),),) * len(dots),
        transforms=transforms,
        output_dtypes=output_dtypes,
    ).tile


def group_tile(
    dots: Sequence[SchedulerNode], parts: Sequence[BaseSchedulerNode]
) -> MatmulTile | None:
    """The plan of one K loop for these products, with the operands that ``parts``
    compute and the dtypes that they store."""
    first = dots[0].node
    assert isinstance(first, ComputedBuffer)
    shape = *first.get_size(), *first.get_reduction_size()
    prologue = math.prod(map(int, shape)), 1
    return one_loop_tile(
        dots,
        computed_operands(parts, prologue),
        frozenset(
            node.node.get_dtype()
            for part in parts
            for node in part.get_nodes()
            if isinstance(node.node, ComputedBuffer) and node.group[1] != prologue
        ),
    )


def _product_operands(dot: SchedulerNode) -> tuple[str | None, str | None]:
    """The names of the matrices that a product reads on its left and right."""
    sides: list[str | None] = [None, None]
    ((rows_on_x, _),) = dot_layouts(dot)
    for read in dot.read_writes.reads:
        if isinstance(read, MemoryDep) and len(read.var_names) > 1:
            row = read.var_names[int(rows_on_x)]
            sides[not read.index.has(row)] = read.name
    return sides[0], sides[1]


def _operand_sources(name: str | None) -> set[str]:
    """An operand and the matrices from which it is computed, e.g. x for
    buf0 = x.to(torch.bfloat16)."""
    if name is None:
        return set()
    buffer = V.graph.try_get_buffer(name)
    if not isinstance(buffer, ComputedBuffer) or not isinstance(buffer.data, Pointwise):
        return {name}
    size = V.graph.get_numel(name)
    reads = buffer.data.get_read_names()
    return {name, *(read for read in reads if V.graph.get_numel(read) == size)}


# The operations of the products that read a matrix on their left and right, and of
# those that a pointwise operation reads.
_RELATED_PRODUCTS: weakref.WeakKeyDictionary[
    Scheduler, dict[str, tuple[list[str], list[str], list[str]]]
] = weakref.WeakKeyDictionary()


def _related_products(
    scheduler: Scheduler,
) -> dict[str, tuple[list[str], list[str], list[str]]]:
    index = _RELATED_PRODUCTS.get(scheduler)
    if index is None:
        index = _RELATED_PRODUCTS[scheduler] = {}
        for group in scheduler.nodes:
            for node in filter(is_native_matmul, group.get_nodes()):
                for relation, names in enumerate(_relations(node)):
                    for name in names:
                        relations = index.setdefault(name, ([], [], []))
                        relations[relation].append(node.get_name())
    return index


def _relations(dot: SchedulerNode) -> tuple[set[str], set[str], set[str]]:
    """The matrices of a product on its left and right, with those from which they
    are computed, and the pointwise operations that read it."""
    left, right = map(_operand_sources, _product_operands(dot))
    readers = {
        user.node.get_name()
        for output in dot.get_outputs()
        for user in output.users
        if isinstance(user.node, SchedulerNode) and not user.node.is_reduction()
    }
    return left, right, readers


def sibling_products(dot: SchedulerNode) -> tuple[list[SchedulerNode], bool]:
    """The products that one loop could compute with this one. They read the same
    matrix on one side, e.g. x in F.linear(x, q), F.linear(x, k) and F.linear(x, v),
    or are added up, as in x0 @ w0 + x1 @ w1. Also whether they share the right side."""
    assert isinstance(dot.node, ComputedBuffer)
    index = _related_products(dot.scheduler)
    found = []
    for relation, names in enumerate(_relations(dot)):
        products = [dot]
        related = (index[name][relation] for name in sorted(names))
        for name in dict.fromkeys(itertools.chain.from_iterable(related)):
            node = dot.scheduler.name_to_node[name]
            if (
                node is not dot
                and isinstance(node, SchedulerNode)
                and node.group == dot.group
                and isinstance(node.node, ComputedBuffer)
                and node.node.get_size() == dot.node.get_size()
                and not any(
                    node.ancestors & other.get_operation_names()
                    or other.ancestors & node.get_operation_names()
                    for other in products
                )
            ):
                products.append(node)
        found.append(products)
    most = max(found, key=len)
    return most, most is found[1]


def shared_loop_computes_operands(
    dot: SchedulerNode, rates: MatmulRates, *, collective: bool = False
) -> bool:
    """Should the products that share a matrix or a sum with ``dot`` compute their
    operands in one loop, e.g. F.linear(x, w.to(torch.bfloat16)) for three FP32 w?

        for tile_r in hl.tile(384):
            tmp0 = in0[tile_y, tile_r]
            tmp1 = in1[tile_r, tile_x].to(torch.bfloat16)
            acc = torch.addmm(acc, tmp0, tmp1)
            tmp2 = in2[tile_r, tile_x].to(torch.bfloat16)
            acc1 = torch.addmm(acc1, tmp0, tmp2)

    This runs on register MMA, and tcgen05 needs a kernel for each cast first. A
    large product is worth that, but three casts cost more than three small ones
    gain. So do the two of F.linear(x.to(torch.bfloat16), w.to(torch.bfloat16)).
    ``collective``: a loop that computes one operand of this dot has a warp MMA."""
    dots, shared_rhs = sibling_products(dot)
    first = dots[0].node
    assert isinstance(first, ComputedBuffer)
    # A dot of one row or column has no loop over it.
    if len(first.get_size()) != 2 or min(map(int, first.get_size())) == 1:
        return False
    plain = one_loop_tile(dots, (), shared_rhs=shared_rhs)
    if plain is None or plain.loop_tile is None:
        return False
    groups = {dot.scheduler.name_to_fused_node[node.get_name()] for node in dots}
    computed: list[tuple[LoopTransform, OperandTransform]] = []
    launches = set()
    converts_inputs = True
    # The matrices that the loop reads on either side, and their element sizes.
    reads: tuple[dict[str, int], dict[str, int]] = {}, {}
    for node in dots:
        for right, name in enumerate(_product_operands(node)):
            if name is None or any(name == t.name for t, _ in computed):
                continue
            sources = {name}
            transform = scheduled_transform(name, groups, plain, left=not right)
            if transform is not None:
                if any(_product_operands(peer) == (name, name) for peer in dots):
                    # y @ y of y = x.to(torch.bfloat16) reads the rows and the
                    # columns of x. The loop would cast both.
                    return False
                computed.append((transform, _computed_operand(node, name, plain.k)))
                sources = _operand_sources(name) - {name} or sources
                converts_inputs &= not transform.instructions and all(
                    source in V.graph.graph_inputs for source in sources
                )
                # Each x.to(bf16) of the three products is a buffer of its own,
                # and one kernel writes them all.
                launches.add((right, frozenset(sources)))
            for source in sources:
                reads[right][source] = V.graph.get_dtype(source).itemsize
    if not computed:
        return False
    # Register MMA takes a product of its own if the loop converts both operands, or
    # if K = 288 is no multiple of 64. place_transforms() weighs math such as
    # F.silu(t) @ w.to(bf16).T. If another kernel computes the FP32 x, it can take
    # the cast of x, and scalar threads would run a dot that converts w alone.
    if len(dots) == 1 and not (converts_inputs and (len(computed) == 2 or collective)):
        return False
    wide = one_loop_tile(dots, tuple(o for _, o in computed), shared_rhs=shared_rhs)
    if wide is None or not wide.register_tiles or not wide.register_covers:
        return False
    count = len(dots)
    # Three x.to(torch.bfloat16) of the same x are one load.
    inputs = len(reads[0]), len(reads[1])
    kept, (bm, bn) = register_loop_seconds(
        wide,
        rates,
        count,
        inputs,
        read_bytes=(sum(reads[0].values()), sum(reads[1].values())),
    )
    if plain.register_loop:
        stored, _ = register_loop_seconds(plain, rates, count, inputs)
    else:
        stored = tcgen05_loop_seconds(plain, rates, count, shared_rhs=shared_rhs)
    stored -= (len(computed) - len(launches)) * rates.launch
    for transform, _ in computed:
        tiles = -(-plain.n // bn) if transform.left else -(-plain.m // bm)
        kept += repeated_operand_seconds(
            transform.body,
            rates,
            once=transform.once,
            tiled=transform.once * tiles,
            itemsize=plain.itemsize,
        )
        stored += round_trip_seconds(rates, transform.once * plain.itemsize)
    return kept <= stored


def _computed_operand(dot: SchedulerNode, name: str, k: int) -> OperandTransform:
    """What the loops [M, N, K] of a dot read to compute this operand."""
    node = dot.scheduler.name_to_buf[name].defining_op
    assert isinstance(node, SchedulerNode)
    state = node.snapshot_loop_state()
    elements = int(V.graph.get_numel(name))
    columns = False
    if node.group[1][0] == elements:
        # Its own loops, e.g. [B, S, K] for the x.to(bf16) that a dot reads at
        # K * d0 + d2, or [K, N] for w in x @ w.
        (read,) = [r for r in dot.read_writes.reads if r.name == name]
        columns = (
            isinstance(read, MemoryDep)
            and read.index.coeff(read.var_names[-1]) != sympy.S.One
        )
        dims = [k, elements // k] if columns else [elements // k, k]
        node.apply_loop_reindexing(list(map(sympy.Integer, dims)))
    body = cast("LoopBody", node._body)
    (store,) = body_indices(node, name, stores=True)
    axes = [v for v in body.iter_vars if store.has(v)]
    computed = operand_transform(body, axes[::-1] if columns else axes)
    node.restore_loop_state(state)
    return computed


def group_loop_seconds(
    tile: MatmulTile,
    rates: MatmulRates,
    dots: list[SchedulerNode],
    group: BaseSchedulerNode,
) -> float:
    """Time of the K loop of a group of products, without its launch."""
    count, inputs, parts = len(dots), _product_inputs(dots), group.get_nodes()
    if count == 1 and not tile.scalar_prologue:
        # Without a search, a product that computes its operand keeps its
        # default. In 16 bits that is mostly tcgen05 if K has whole tiles, 64
        # divides N, and 64 divides M or M is at most 32. Otherwise it is scalar
        # threads.
        whole_k = tile.itemsize == 2 and tile.collective_prologue is None
        whole = whole_k and tile.n % 64 == 0 and (tile.m % 64 == 0 or tile.m <= 32)
        searched = config.autotune_effort != "none"
        prologue = tile.m * tile.n * tile.k, 1
        if searched or whole or not computed_operands(parts, prologue):
            return tcgen05_loop_seconds(tile, rates, 1)
        return thread_loop_seconds(tile, rates, inputs)
    own = group_tile(dots, parts)
    if own is None or not own.register_covers:
        return thread_loop_seconds(tile, rates, inputs)
    return register_loop_seconds(own, rates, count, inputs)[0]


def leaves_register_mma(operand: BaseSchedulerNode, group: BaseSchedulerNode) -> bool:
    """Is it better to store tanh(y) than to compute it in the loop of several
    products that share register MMA, e.g. x @ w.T and tanh(y) @ w.T under TF32?
    Scalar threads would then run them all."""
    dots = [node for node in group.get_nodes() if is_native_matmul(node)]
    if len(dots) < 2 or not projected_operand(operand):
        return False
    first = dots[0].node
    assert isinstance(first, ComputedBuffer) and isinstance(first.data, Reduction)
    if len(first.get_size()) != 2:
        return False
    rates = matmul_rates(first.data.src_dtype, first.get_device_or_error())
    plain = group_tile(dots, group.get_nodes())
    wide = group_tile(dots, [operand, *group.get_nodes()])
    if (
        rates is None
        or plain is None
        or wide is None
        or wide.loop_tile is None
        or not plain.register_covers
        or wide.register_covers
    ):
        return False
    inputs = _product_inputs(dots)
    stored, _ = register_loop_seconds(plain, rates, len(dots), inputs)
    elements = sum(
        math.prod(map(int, out.node.get_size())) for out in operand.get_outputs()
    )
    stored += round_trip_seconds(rates, elements * wide.itemsize)
    return thread_loop_seconds(wide, rates, inputs) > stored


def widens_shared_product(
    product: BaseSchedulerNode, reader: BaseSchedulerNode
) -> bool:
    """x @ w.T and (x @ v.T).double() can share a loop on register MMA, which
    stores no FP64. The conversion then takes a kernel of its own."""
    if not any(
        node.node.get_dtype() == torch.float64
        for node in reader.get_nodes()
        if isinstance(node.node, ComputedBuffer)
    ):
        return False
    for dot in filter(is_native_matmul, product.get_nodes()):
        first = dot.node
        assert isinstance(first, ComputedBuffer) and isinstance(first.data, Reduction)
        rates = matmul_rates(first.data.src_dtype, first.get_device_or_error())
        dots, shared_rhs = sibling_products(dot)
        if rates is None or len(dots) < 2 or len(first.get_size()) != 2:
            continue
        loop = one_loop_tile(dots, (), shared_rhs=shared_rhs)
        if (loop is not None and loop.register_loop) or shared_loop_computes_operands(
            dot, rates
        ):
            return True
    return False


def split_products(left: BaseSchedulerNode, right: BaseSchedulerNode) -> bool:
    """Price one extra intermediate and launch against losing the tiled dots."""
    lhs = [n for n in left.get_nodes() if is_native_matmul(n)]
    if not lhs:
        return False
    rhs = [n for n in right.get_nodes() if is_native_matmul(n)]
    if not rhs:
        return False
    dots = lhs + rhs
    first = dots[0].node
    assert isinstance(first, ComputedBuffer) and isinstance(first.data, Reduction)
    dtype = first.data.src_dtype
    device = first.get_device_or_error()
    group = dots[0].group
    for dot in dots[1:]:
        assert isinstance(dot.node, ComputedBuffer) and isinstance(
            dot.node.data, Reduction
        )
        if (
            dot.group != group
            or dot.node.data.src_dtype != dtype
            or dot.node.get_size() != first.get_size()
        ):
            return False

    (k,) = map(int, first.get_reduction_size())
    *batch, m, n = map(int, first.get_size())
    batches = math.prod(batch)
    numel, rnumel = cast("tuple[sympy.Expr, sympy.Expr]", group[1])
    nodes = [*left.get_nodes(), *right.get_nodes()]
    prologue = (batches * m * n * k, 1)
    if any(node.group[1] not in (group[1], prologue, (numel, 1)) for node in nodes):
        return False

    scheduling = cast("SIMDScheduling", V.graph.scheduler.get_backend(device))

    def products_per_loop(parts: list[BaseSchedulerNode]) -> tuple[int, ...]:
        # Let the scheduler account for shared operand producers and
        # epilogues. Three dots may run as one loop with acc and another
        # with acc1 and acc2, not three independent loops.
        counts = [0]
        for node in scheduling.generate_node_schedule(parts, numel, rnumel):
            if node is DisableReduction:
                counts.append(0)
            elif is_native_matmul(node):
                counts[-1] += 1
        return tuple(c for c in counts if c)

    def crosses_boundary(outputs: Sequence[set[SchedulerNode]]) -> bool:
        # Only a reader of both sides causes an intermediate transfer.
        # An existing gate on one side stays fused.
        return not set.union(*outputs[: len(lhs)]).isdisjoint(
            set.union(*outputs[len(lhs) :])
        )

    def plan(counts: tuple[int, ...], **layout: Any) -> MatmulPlan:  # noqa: ANN401
        return _matmul_plan(
            m, n, k, dtype, device, batch=batches, products_per_loop=counts, **layout
        )

    counts = products_per_loop(nodes)
    shared = _common_product_load(dots)
    sides: tuple[tuple[int, int] | None, ...] = ()
    shared_rhs: bool | None = None
    common_stride = 0, 0
    spill = False
    input_strides: tuple[tuple[int, int], ...] = ()
    if counts == (len(dots),) and shared is not None and len(shared.var_names) == 3:
        # Lowering can write a transposed product. Its rows then run
        # on x and its right operand reads y and the reduction axis.
        ((rows_on_x, _),) = dot_layouts(dots[0])
        row = int(rows_on_x)
        shared_rhs = shared.index.has(shared.var_names[1 - row])

        # In x @ w and y @ w, x and y must allow the same tile load.
        # In x @ w and x @ w.T the two member strides can differ.
        axes, ranges = shared.var_names, shared.size

        def operand(read: MemoryDep, rhs: bool) -> tuple[int, int]:
            # Normalization may fold K into the contiguous axis of
            # just one read, e.g. w[n * K + k] becomes w[nk].
            if len(read.var_names) != 3:
                expanded = read.normalize_with_ranges(axes, ranges)
                if expanded is None:
                    return 0, 0
                read = expanded
            return (
                _product_strides(read, 2, 1 - row)
                if rhs
                else _product_strides(read, row, 2)
            )

        member_reads = tuple(
            read
            for dot in dots
            for read in dot.read_writes.reads
            if isinstance(read, MemoryDep) and read != shared
        )
        members = tuple(operand(read, not shared_rhs) for read in member_reads)
        common_stride = operand(shared, shared_rhs)
        input_strides = (common_stride, *members)
        # Do not pass an unknown subscript as a broadcast layout.
        # For a[k // d, m, k % d] the linear coefficient of k can
        # vanish even though each column reads a different value.
        indexed = common_stride == (0, 0) or (0, 0) in members

        def output(store: SchedulerNode) -> tuple[int, int, int]:
            return _product_output(store, shared, row, m, n)

        outputs, epilogue_loads = zip(
            *(_product_epilogue(dot, dots) for dot in dots), strict=True
        )
        cast_sources = _product_cast_sources(nodes, prologue)
        spill = crosses_boundary(outputs)

        def group_plan(section: slice, plain: bool) -> MatmulPlan:
            groups = outputs[section]
            # silu(acc) * acc1 is a derived store even when the third
            # projection writes its own independent result.
            common_stores = {
                store
                for store in set.union(*groups)
                if sum(store in group for group in groups) > 1
            }
            # A combined epilogue still needs one contiguous dimension.
            rows = tuple(
                sorted(
                    (b if shared_rhs else a) * size if 1 in (a, b) else 0
                    for a, b, size in map(output, common_stores)
                )
            )
            strides = members[section]
            first_stride = strides[0] if strides else None
            return plan(
                (len(groups),),
                shared_rhs=shared_rhs,
                combined_rows=rows,
                plain_products=plain,
                epilogue_load=any(epilogue_loads[section]),
                output_strides=tuple(
                    tuple(sorted(map(output, group - common_stores)))
                    for group in groups
                ),
                member_strides=strides,
                member_dtypes=tuple(
                    cast_sources.get(read.name, dtype) for read in member_reads[section]
                ),
                indexed_operand=indexed,
                a_strides=None
                if indexed
                else (first_stride if shared_rhs else common_stride),
                b_strides=None
                if indexed
                else (common_stride if shared_rhs else first_stride),
            )

        joint = group_plan(slice(None), len(nodes) == len(dots))
        if (
            joint.tile is not None
            and joint.tile.loop_tile is not None
            and not joint.shared_k_loop
        ):
            # Declining keeps the existing group and its own output
            # tile, e.g. silu(acc) * acc1 alongside a third product.
            dense = (joint.tile.bm, joint.tile.bn)

            def side_tile(
                side: BaseSchedulerNode, section: slice
            ) -> tuple[int, int] | None:
                size = len(dots[section])
                if size == 1:
                    return dense
                sub = group_plan(section, len(side.get_nodes()) == size).tile
                return sub.loop_tile if sub else None

            sides = (
                side_tile(left, slice(None, len(lhs))),
                side_tile(right, slice(len(lhs), None)),
            )
    else:
        joint = plan(counts)

    tile = joint.tile
    # A flattened dependency g[nk] has unit stride. Its recovered
    # g[n * K + k] may still have an unaligned matrix pitch.
    alignment = joint.row_alignment if shared is not None else 1
    missing_operand = tile is not None and (
        not all(_direct_product_inputs(dot, alignment, _tf32(dtype)) for dot in dots)
        or any(
            step != 1 and step % alignment != 0
            for strides in input_strides
            for step in strides
        )
    )
    rates = matmul_rates(dtype, device)
    if batches == 1 and rates is not None:
        wide = group_tile(dots, nodes)
        if wide is not None and wide.loop_tile is not None and not wide.register_covers:
            # A loop of several products computes tanh(x) in its loads only on
            # register MMA. That rewrites no TF32 tile and no partial tile of
            # K = 1000, and stores no FP64. Scalar threads would run
            #     acc = torch.addmm(acc, torch.tanh(tmp0), tmp3)
            #     acc1 = torch.addmm(acc1, torch.abs(tmp0), tmp4)
            # where a product of its own takes tcgen05.
            across = crosses_boundary([_product_epilogue(dot, dots)[0] for dot in dots])
            apart = rates.split_seconds(m * n * dtype.itemsize if across else 0)
            for members, part in ((lhs, left), (rhs, right)):
                apart += group_loop_seconds(wide, rates, members, part)
            return thread_loop_seconds(wide, rates, _product_inputs(dots)) > apart
        if shared_loop_computes_operands(dots[0], rates):
            return False
    serial = bool(joint.scalar_issues and shared is None and len(counts) > 1)

    def matrix_inputs(dot: SchedulerNode, *, copied: bool = False) -> bool:
        assert isinstance(dot.node, ComputedBuffer)
        return HelionChoices.matrix_operands(
            dot.node,
            dot._body,
            copied=copied,
            tma_columns=copied and tile is not None and tile.tma_columns,
        )

    if serial and not all(map(matrix_inputs, dots)):
        return False
    if (
        tile is not None
        and tile.tma_columns
        and not any(matrix_inputs(dot, copied=True) for dot in dots)
    ):
        # A tile of 8 columns takes 4 only through TMA, which needs 16 bytes
        # between the rows of w. Without them, each of two kernels for
        # x0 @ w0 + x1 @ w1 would run
        #     acc = acc + in0[y, r] * in1[r, x]
        # and one loop over K computes both sums.
        return False
    if serial or (
        (not joint.shared_k_loop or missing_operand)
        and any(count > 1 for count in counts)
    ):
        # With independent matrix stores a fallback MMA can load
        # x[y, r], w[r, col] and v[r, col] with threads. Compare its
        # tile to the two existing groups even for unaligned rows.
        # Keep checking that each update actually reads two matrices.
        thread_loads = (
            missing_operand
            and not spill
            and not _tf32(dtype)
            and all(_direct_product_inputs(dot, 1, False) for dot in dots)
        )
        if (
            (not missing_operand or thread_loads)
            and tile is not None
            and shared_rhs is not None
            and tile.loop_tile is not None
            and sides
        ):
            return splitting_products_pays(
                dataclasses.replace(tile, rates=rates),
                separated=sides,
                elements=batches * m * n if spill else 0,
                shared=(tile.loop_tile, shared_rhs, len(lhs), len(rhs)),
                thread_loads=thread_loads,
            )
        if missing_operand and shared_rhs is not None and rates is not None:
            # With x.T[:, 1:], threads load each element in any kernel:
            #     acc = acc + x[y, r] * w[r, col]
            #     acc1 = acc1 + x[y, r] * v[r, col]
            # A separate dot would copy x and w to shared memory first,
            # so its matrix instructions save just the multiply-adds.
            peer = plan(
                (1,), **{"b_strides" if shared_rhs else "a_strides": common_stride}
            )
            saved = len(dots) * batches * m * n * k / rates.scalar
            if not peer.scalar_peer:
                # TMA can load the other operand of a dot alone. The threads
                # of one loop load both, which still takes less than a launch
                # for few outputs: 2.2 us for x @ w + x @ v with 4 x 1000
                # outputs and K = 203, and 7.0 us in two kernels.
                saved *= rates.load_slots
            if saved <= rates.split_seconds(
                batches * m * n * dtype.itemsize if spill else 0
            ):
                return False
        if (
            dtype == torch.float32
            and not _tf32(dtype)
            and config.autotune_effort == "none"
        ):
            # Only a search blocks a lone product in registers. By default it
            # updates scalars too, and reads x again:
            #     acc = torch.addmm(acc, in0[tile_y, tile_r], in1[tile_r, tile_x])
            # F.silu(x @ g.T) * (x @ u.T) with x[512, 256] and g[768, 256] then
            # takes 400 us in two kernels and 222 in one. (a @ g) * (x @ u) *
            # (x @ w) has two loops, of one and of two products.
            return False
        if joint.scalar_issues and rates is not None:
            issues = joint.scalar_issues
            launches = len(dots) - 1
            if serial:
                # A rejected fusion preserves both groups. Only
                # standalone products recover register blocking.
                issues -= sum(
                    plan(products_per_loop(list(side.get_nodes()))).scalar_issues
                    for side, group_dots in ((left, lhs), (right, rhs))
                    if len(group_dots) > 1
                )
                launches = 1
                spill = crosses_boundary(
                    [_product_epilogue(dot, dots)[0] for dot in dots]
                )
            extra = m * n * dtype.itemsize if spill else 0
            split = launches * rates.split_seconds(extra)
            if issues * m * n * k / rates.scalar <= split:
                return False
        # SIMT can read padded rows too. Keep persistent dots together:
        # torch.mm(a, g) has no K loop to share with another update.
        return not HelionChoices.should_use_persistent_reduction(
            SIMDKernelFeatures([*dots], numel, rnumel), cooperative_reduction=False
        )

    # A lone dot keeps its tcgen05 pipeline when a warp has to copy the rows of
    # x[:, 1:] into it.
    readable = [dot for dot in dots if matrix_inputs(dot, copied=True)]
    if tile is None or shared is not None or not readable:
        return False
    if len(readable) < len(dots):
        # No warp can copy w[:, ::2] into a matrix. One loop for it and for
        # another product then runs without MMAs:
        #     acc = acc + in0[y, r] * in1[r, x]
        #     acc1 = acc1 + in2[y, r] * in3[r, x]  # in3 has a stride of 2
        tile = dataclasses.replace(tile, loop_tile=None, register_tiles=())
    if counts == (len(dots),) and tile.register_tiles and rates is not None:
        # In y = x + pos; F.linear(y, q), F.linear(y, k), F.linear(x, v) the
        # last product reads another matrix. No tcgen05 producer takes such a
        # loop, but one warp runs its register MMAs in turn:
        #     acc1 = torch.addmm(acc1, tmp2, in3[tile_r, tile_x])
        #     acc2 = torch.addmm(acc2, in0[tile_y, tile_r], in4[tile_r, tile_x])
        def seconds(members: list[SchedulerNode]) -> float:
            count = len(members)
            if count == 1:
                return tcgen05_loop_seconds(tile, rates, count)
            inputs = _product_inputs(members)
            together, _ = register_loop_seconds(tile, rates, count, inputs)
            common = _common_product_load(members)
            if common is None:
                return together
            shared_rhs = inputs[0] > 1
            stored = tcgen05_loop_seconds(tile, rates, count, shared_rhs=shared_rhs)
            buffer = V.graph.scheduler.name_to_buf.get(common.name)
            producer = None if buffer is None else buffer.defining_op
            if producer is not None and not producer.is_reduction():
                # Q and K read y = x + pos. tcgen05 needs y in memory, and
                # fuse_repeated_operand() weighs the same two times.
                once = (n if shared_rhs else m) * k
                stored += round_trip_seconds(rates, once * dtype.itemsize)
            return min(together, stored)

        spill = crosses_boundary([_product_epilogue(dot, dots)[0] for dot in dots])
        saved = seconds(dots) - seconds(lhs) - seconds(rhs)
        extra = batches * m * n * dtype.itemsize if spill else 0
        return saved > rates.split_seconds(extra)

    def separated(
        side: BaseSchedulerNode, members: list[SchedulerNode]
    ) -> tuple[tuple[int, int] | None, ...]:
        if not all(dot in readable for dot in members):
            shape = None
        elif len(members) == 1 or _common_product_load(members) is not None:
            shape = (tile.bm, tile.bn)
        else:
            sub = plan(products_per_loop(list(side.get_nodes()))).tile
            # Keep the loop plan of an existing group, including scalar dots.
            assert sub is not None
            shape = sub.loop_tile
        return (shape,) * len(members)

    return splitting_products_pays(
        dataclasses.replace(tile, rates=rates),
        separated=separated(left, lhs) + separated(right, rhs),
        elements=batches * m * n,
    )


def matmul_seconds(
    tile: MatmulTile,
    rates: MatmulRates,
    shape: tuple[int, int] | None,
    *,
    shared_rhs: bool | None = None,
    products: int = 1,
) -> float:
    m, n, k = tile.m, tile.n, tile.k
    macs = products * tile.batch * m * n * k
    if shape is None:
        # A lower bound: one scalar FMA per multiply-add.
        return macs / rates.scalar
    bm, bn = shape
    # A[tile_y, tile_r] is read once per N tile, B[tile_r, tile_x]
    # once per M tile. Give both implementations peak MMA throughput.
    a, b = tile.input_spans
    if shared_rhs is not None:
        # x @ g, x @ u issues one load of x[tile_y, tile_r] for both
        # addmm updates. Charge its read traffic once per output tile.
        if shared_rhs:
            a *= products
        else:
            b *= products
    reads = tile.batch * k * (a * m * -(-n // bn) + b * n * -(-m // bm))
    return max(macs / rates.mma, reads * tile.itemsize / rates.bandwidth)


def register_loop_seconds(
    tile: MatmulTile,
    rates: MatmulRates,
    products: int,
    inputs: tuple[int, int],
    *,
    read_bytes: tuple[int, int] | None = None,
) -> tuple[float, tuple[int, int]]:
    """Time of one K loop that runs several products on register MMA, without
    its launch, and the best tile. ``inputs`` counts the matrices it reads on
    the left and on the right, (1, 2) here:

        for tile_y, tile_x in hl.tile([300, 256]):
            for tile_r in hl.tile(256):
                acc = torch.addmm(acc, tmp0, tmp1)
                acc1 = torch.addmm(acc1, tmp0, tmp2)

    For every 16 columns of K (8 under TF32), a warp waits for its loads and then
    issues the 16 x 8 MMAs of its part of each sum. Its threads store the sums at
    the end.
    A wide tile reads less and leaves SMs idle. Take the fastest one, as the
    search does. ``read_bytes`` are those of an element of all matrices on either
    side, where the loop converts them, e.g. in0[tile_r, tile_x].to(torch.bfloat16)
    of an FP32 in0. A warp then waits longer for its loads.
    """
    narrow = inputs[0] * tile.itemsize, inputs[1] * tile.itemsize
    lefts, rights = read_bytes or narrow
    load_cycles = rates.load_cycles * max(1.0, (lefts + rights) / sum(narrow))

    def seconds(shape: tuple[int, int]) -> float:
        bm, bn = shape
        rows, columns = -(-tile.m // bm), -(-tile.n // bn)
        waves = -(-tile.batch * rows * columns // tile.sm_count)
        # Eight warps share the 16 x 8 fragments of one sum.
        fragments = -(-bm * bn // (16 * 8 * 8))
        cycles = load_cycles + rates.mma_cycles * products * fragments
        reads = lefts * tile.m * columns + rights * tile.n * rows
        return max(
            rates.cycles(waves * tile.mma_steps * cycles, tile.sm_count),
            tile.batch * tile.k * reads / rates.bandwidth,
        )

    tiles = tile.register_tiles
    if not tiles:
        # The plan of a TF32 loop without transforms has its largest square only.
        assert tile.loop_tile is not None
        tiles = (tile.loop_tile,)
    best = min(tiles, key=seconds)
    outputs = products * tile.batch * tile.m * tile.n * tile.itemsize
    return rates.mma_start + seconds(best) + outputs / rates.thread_stores, best


def thread_loop_seconds(
    tile: MatmulTile, rates: MatmulRates, inputs: tuple[int, int]
) -> float:
    """Time of a K loop without MMAs, without its launch. Each thread computes one
    element of every product and waits for its loads at each step. ``inputs``
    counts the matrices on the left and on the right, (1, 2) here:

        for tile_r in hl.tile(1000):
            tmp2 = (in0[tile_y, tile_r] + in1[tile_y, tile_r]).to(torch.bfloat16)
            acc = torch.addmm(acc, tmp2, in2[tile_r, tile_x])
            acc1 = torch.addmm(acc1, tmp2, in3[tile_r, tile_x])
    """
    lefts, rights = inputs
    # An SM holds 2048 threads.
    waves = -(-tile.batch * tile.m * tile.n // (2048 * tile.sm_count))
    waits = waves * tile.k * rates.thread_cycles * (lefts + rights)
    # Neighbors find some of their loads in the L1 cache. As much as 2 x 2 tiles
    # would share fits 300 x 256 outputs, for K = 256 and 1000.
    reads = lefts * tile.m * -(-tile.n // 2) + rights * tile.n * -(-tile.m // 2)
    return max(
        rates.cycles(waits, tile.sm_count),
        tile.batch * tile.k * reads * tile.itemsize / rates.bandwidth,
    )


def tcgen05_loop_seconds(
    tile: MatmulTile, rates: MatmulRates, products: int, *, shared_rhs: bool = False
) -> float:
    """Time of a K loop of one or more products on tcgen05, without its launch."""
    steps = products * tile.mma_steps
    # The plan's bn covers N with the least padding, e.g. 64 for 2049 columns.
    # The search also tries square tiles, which read a less often.
    square = tile.bm, max(tile.bm, tile.bn)
    outputs = products * tile.batch * tile.m * tile.n * tile.itemsize
    stores = rates.thread_stores if tile.threads_store else rates.tma_stores
    return (
        rates.mma_start
        + max(
            rates.cycles(steps * rates.pipeline_cycles, tile.sm_count),
            matmul_seconds(
                tile, rates, square, shared_rhs=shared_rhs, products=products
            ),
        )
        + outputs / stores
    )


def splitting_products_pays(
    tile: MatmulTile,
    *,
    separated: tuple[tuple[int, int] | None, ...],
    elements: int,
    shared: tuple[tuple[int, int], bool, int, int] | None = None,
    thread_loads: bool = False,
) -> bool:
    if tile.rates is None:
        return False
    rates = tile.rates
    # silu(a @ g) * (b @ u) with two loops can keep both accumulators
    # in registers. Two kernels write and reread one intermediate matrix.
    # addmm(cat([l, r]), a, b) recovers just one tiled product and
    # writes and rereads the bias, which can be a broadcast vector.
    if shared is None:

        def seconds(block: tuple[int, int] | None) -> float:
            cost = matmul_seconds(tile, rates, block)
            # A lone product considers packing a bias. Standalone products
            # keep the dense tile, wider in M than a shared-grid collective.
            if len(separated) == 1 or block == (tile.bm, tile.bn):
                return cost
            # A scalar update reads both operands for every output:
            #     acc += a[y, r].float() * b[r, x].float()
            # A 1x1 tile prices the issued loads without reuse.
            scalar = max(
                matmul_seconds(tile, rates, None), matmul_seconds(tile, rates, (1, 1))
            )
            if block is None:
                return scalar
            # Each collective stages its own inputs before the next K loop.
            # Even the finest grid may leave SMs idle throughout both copies.
            # Charge only those idle slots, at the smallest tile. The scalar
            # schedule remains available on very small grids.
            side = tile.warp_side
            programs = tile.batch * (-(-tile.m // side)) * (-(-tile.n // side))
            idle = max(0, tile.sm_count - programs)
            reads = idle * side * tile.k * sum(tile.input_spans)
            return min(scalar, cost + reads * tile.itemsize / rates.bandwidth)

        together = seconds(tile.loop_tile)
        saved = sum(together - seconds(block) for block in separated)
    else:
        shape, shared_rhs, lhs, rhs = shared

        def loop(block: tuple[int, int] | None, count: int) -> float:
            cost = matmul_seconds(
                tile, rates, block, shared_rhs=shared_rhs, products=count
            )
            if block is None:
                return cost
            if tile.register_loop and not thread_loads:
                # Another kernel for x @ w1 takes 2 us to start, but runs K
                # through tcgen05. For 1000 x 256 outputs one loop of x @ w0
                # and x @ w1 is faster at K = 1024, two kernels at K = 4096.
                if block != tile.loop_tile:
                    return tcgen05_loop_seconds(
                        tile, rates, count, shared_rhs=shared_rhs
                    )
                inputs = (count, 1) if shared_rhs else (1, count)
                return register_loop_seconds(tile, rates, count, inputs)[0]
            wave = (
                tile.sm_count * block[0] * block[1] * tile.k / (tile.ctas * rates.mma)
            )
            if count > 1:
                if not tile.k_splits:
                    # With thread copies the grouped kernel uses one
                    # CTA per DAG tile, even if a standalone dense
                    # product could issue paired-CTA instructions.
                    return max(count * wave * tile.ctas, cost) if thread_loads else cost
                # A region cannot split K. A smaller register tile
                # may cover more SMs, at the cost of rereading inputs.
                side = tile.warp_side
                warp = (min(tile.m, side), min(tile.n, side))
                warp_cost = matmul_seconds(
                    tile, rates, warp, shared_rhs=shared_rhs, products=count
                )
                warp_wave = tile.sm_count * warp[0] * warp[1] * tile.k / rates.mma
                return min(max(count * wave, cost), max(count * warp_wave, warp_cost))
            # The last CTA reads every complete workspace slab,
            # including its own (render_split_k_exchange).
            best = max(wave, cost)
            for split in tile.k_splits:
                traffic = (
                    2
                    * split
                    * (-(-tile.m // tile.bm))
                    * (-(-tile.n // tile.bn))
                    * tile.bm
                    * tile.bn
                    * tile.itemsize
                )
                best = min(best, max(wave / split, cost) + traffic / rates.bandwidth)
            return best

        saved = (
            loop(shape, lhs + rhs) - loop(separated[0], lhs) - loop(separated[1], rhs)
        )
    return saved > rates.split_seconds(elements * tile.itemsize)


def _dot_plans(nodes: Sequence[object]) -> Iterator[MatmulPlan]:
    """The backend's plan for each dot of a kernel on a GPU, with cuda_backend
    "helion"."""
    backend = _backend()
    if backend is None or inductor_config.cuda_backend != "helion":
        return
    for node in nodes:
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


def unsupported_dot_coordinates(nodes: Sequence[BaseSchedulerNode]) -> bool:
    """Does a pointwise reader need coordinates the dot cannot supply as values?"""
    for dot in nodes:
        if not is_native_matmul(dot):
            continue
        for node in nodes:
            if (
                not isinstance(node, SchedulerNode)
                or node.is_reduction()
                or dot.get_name() not in node.ancestors
                or node.group[1] != (dot.group[1][0], 1)
            ):
                continue
            body = node._body
            if any(
                body.indexing_exprs[ref.index_name].free_symbols.intersection(
                    body.iter_vars
                )
                for ref in body.memory_usage[MemoryUsageType.INDEX_EXPR]
            ):
                # In addmm(cat([u, v]), a, b) the bias selects a part
                # of the column loop. Each part writes (bias + acc).half().
                # Test consumers of that rounded result, not the operation
                # completing the product itself.
                # A cast after mm(..., out_dtype=torch.float32) can also
                # round a product. It comes from a separate operation.
                # With no common origin, keep the coordinate check.
                if rounded_dot(node) is dot:
                    assert isinstance(node.node, ComputedBuffer)
                    assert isinstance(dot.node, ComputedBuffer)
                    if node.node.get_origin_node() in dot.node.get_origins():
                        continue
                if any(not plan.epilogue_coordinates for plan in _dot_plans([dot])):
                    return True
                break
    return False


def dot_keeps_k_loop(features: SIMDKernelFeatures) -> bool:
    """Whether a kernel's dot keeps its loop over K however short K is
    (MatmulPlan.keep_k_loop): K in one block is written as one torch.mm /
    torch.bmm, or hl.dot for an fp32 product, which a backend may run on
    another path."""
    return any(plan.keep_k_loop for plan in _dot_plans(features.node_schedule))


def dot_reads_k_whole(features: SIMDKernelFeatures) -> bool:
    """Whether a kernel's dot reads K as one block where Inductor's rule would
    loop over it (MatmulPlan.whole_k)."""
    return inductor_config.triton.persistent_reductions and any(
        plan.whole_k for plan in _dot_plans(features.node_schedule)
    )


def memory_order(
    index: sympy.Expr,
    variables: Sequence[sympy.Symbol],
    ranges: dict[Any, Any],
    *,
    padded: bool = False,
    row_alignment: int | None = None,
) -> list[sympy.Symbol] | None:
    """`variables` (those of more than one element) in the order of their
    strides in `index`, outermost first, when `index` lays them out in C order
    and contiguous, each element once at an offset of 0: 100352*y + c + 64*r
    over y of 1024, c of 64 and r of 1568 is [y, r, c]. None for any other
    index: a stride that leaves gaps or overlaps, a // or %, an offset.
    With padded=True, allow gaps between rows, still without overlaps.
    With row_alignment, accept an aligned pitch for partial packets.
    E.g. 520*y + r permits 509 BF16 values of r."""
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
            if not padded and (
                row_alignment is None
                or len(order) != 2
                or strides[v] % row_alignment != 0
                or step % row_alignment == 0
            ):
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
    #
    # The node that rounds an addmm keeps the loops of its dot for the same
    # reason. With the loops of the sum in torch.addmm(bias, a, b).sum(0), it
    # left the dot to store the fp32 product,
    #     out0[tile_y, tile_x] = acc
    # which the sum's kernel read to add the bias and round.
    for dep in pointwise.unmet_dependencies:
        # A buffer's defining op is the node that wrote it, never a fused group.
        producer = scheduler.name_to_buf[dep.name].defining_op
        if isinstance(producer, SchedulerNode) and (
            not producer.is_reduction()
            or any(rounded_dot(sn) is producer for sn in pointwise.get_nodes())
        ):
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


def dot_operand_reductions(pw: Pointwise) -> set[str | None]:
    """The reductions feeding a computed operand. None denotes a pointwise
    input. An addmm counts as its dot."""
    return {
        (unrounded_product(buf) or buf).get_reduction_type()
        for name in pw.get_read_names()
        if isinstance(buf := V.graph.try_get_buffer(name), ComputedBuffer)
    }


def exact_bias_fills(pw: Pointwise) -> bool:
    """Can the bias enter the FP32 epilogue without rounding a fill?"""
    if pw.dtype not in HALF_DTYPES:
        return True

    # A cat piece from full() or where() is a constant. Left padding
    # supplies masked's other instead. Packing rounds both before beta:
    # 3 * half(1.0004) gives 3.0, half(3 * 1.0004) gives 3.001953125.
    exact = True

    def check(value: object) -> None:
        nonlocal exact
        if not isinstance(value, (int, float)) or (
            value and host_number_read_in(value, pw.dtype) != value
        ):
            exact = False

    class BiasFills(MockHandler):
        def constant(self, value: float, dtype: torch.dtype) -> str:
            if dtype.is_floating_point:
                check(value)
            return super().constant(value, dtype)

        @staticmethod
        def masked(mask: object, body: Callable[[], object], other: object) -> str:
            check(other)
            return MockHandler.masked(mask, body, other)

    with (
        patch.object(FlexibleLayout, "allow_indexing", True),
        V.set_ops_handler(BiasFills()),
    ):
        pw.inner_fn(*pw.inner_fn_args())
    return exact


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


def has_epilogue(dot: ComputedBuffer) -> bool:
    """Whether a pointwise op reads the dot, e.g. relu(a @ b)."""
    return not plain_output(dot) and any(
        isinstance(user.node, SchedulerNode) and not user.node.is_reduction()
        for user in V.graph.scheduler.name_to_buf[dot.get_name()].users
    )


def epilogue_reads_another_input(dot: ComputedBuffer) -> bool:
    """Look through pointwise uses that can join a dot's output loop.

    Returning h in h = relu(a @ b); return h, h + r gives the relu its
    own buffer, but the kernel can still read r and write both outputs.
    """
    pending = [V.graph.scheduler.name_to_buf[dot.get_name()]]
    while pending:
        for user in pending.pop().users:
            node = user.node
            if not isinstance(node, SchedulerNode) or node.is_reduction():
                continue
            if len(node.read_writes.reads) > 1:
                return True
            pending.extend(node.get_outputs())
    return False


def operand_row_pitch(
    body: LoopBody, read: MemoryDep, dtype: torch.dtype, *, left: bool
) -> int | None:
    """Pitch of a transformed operand's inputs, where all read the same rows."""
    stores = body.memory_usage[MemoryUsageType.STORE]
    loads = body.memory_usage[MemoryUsageType.LOAD]
    if (
        len(body.iter_vars) != 2
        or len(read.var_names) != 3
        or len(stores) != 1
        or not loads
    ):
        return None
    row, r = body.iter_vars
    y, x, k = read.var_names
    store = body.indexing_exprs[stores[0].index_name]
    if store.xreplace({row: y if left else x, r: k}) != read.index:
        return None
    # buf[y, k] = transform(a[y, k]) may store contiguous rows even
    # when a has padding. Price the load from a, not the store to buf.
    index = body.indexing_exprs[loads[0].index_name]
    pitch = index.coeff(row)
    if not isinstance(pitch, sympy.Integer) or index != row * pitch + r:
        return None
    if any(
        body.indexing_exprs[load.index_name] != index
        or load.buffer_name is None
        or V.graph.get_dtype(load.buffer_name) != dtype
        for load in loads
    ):
        return None
    return int(pitch)


def indirect_depends_on(body: LoopBody, index: sympy.Expr, axis: sympy.Symbol) -> bool:
    """Trace an indirect index through nested lookups and masked subblocks."""
    # For w[z, r, x] * scale[e[z], x] the first load uses r, but
    # set_indirect0 receives e[z]. Walk only the graph that defines
    # the subscript of scale, following any further lookups.
    setters = {f"set_{var}": var for var in body.indirect_vars}
    sources = {
        setters[node.target]: node
        for node in body.get_nodes()
        if node.target in setters
    }
    pending = [node for var, node in sources.items() if index.has(var)]
    seen = OrderedSet[torch.fx.Node]()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        if node.target == "get_index":
            expr = body.indexing_exprs[cast("str", node.args[0])]
            if expr.has(axis):
                return True
            pending.extend(n for var, n in sources.items() if expr.has(var))
        elif node.target in body.subblocks:
            pending.append(body.subblocks[node.target].graph.output_node())
        pending.extend(node.all_input_nodes)
    return False


def fuse_repeated_operand(
    pw: Pointwise,
    read: MemoryDep,
    axis: int | None,
    body: LoopBody,
    dot: ComputedBuffer,
    projected: LoopBody,
    consumer: BaseSchedulerNode,
) -> bool:
    """Compare repeated work across the grid with one intermediate and launch."""
    if axis is None:
        return True
    if any(read.name in n.meta.get(STORED_OPERANDS, ()) for n in dot.get_origins()):
        return False
    # A [1, K] @ [K, N] dot drops M from its loops. The left operand
    # reads buf[k] over [N, K], so axis zero still repeats it across N.
    # Use the original dot axes, not the rank of the simplified read.
    shape = (*dot.get_size(), *dot.get_reduction_size())
    live = [i for i, dim in enumerate(shape) if dim != 1]
    extents = tuple(shape[i] for i in live)
    # The scheduler may reorder a transposed dot's [M, N, K] loops
    # to [N, M, K]. Match the broadcast in the original operand:
    #     buf[x, r] repeats across y, even if the scheduler calls
    #     the same read buf[d0, d2] with d0 indexing columns.
    deps = dot.get_read_writes().reads
    repeated = [
        (i, dep)
        for dep in deps
        if isinstance(dep, MemoryDep)
        and dep.name == read.name
        and tuple(dep.size) == extents
        for i, var in zip(live, dep.var_names, strict=True)
        if not dep.index.has(var)
    ]
    rank = len(shape)
    if len(repeated) != 1:
        return True
    repeat, operand = repeated[0]
    if rank not in (3, 4) or repeat not in (rank - 3, rank - 2):
        return True
    m, n, k = map(int, shape[-3:])
    batch = int(shape[0]) if rank == 4 else 1
    device = pw.get_device()
    if device is None:
        return True
    left = repeat == rank - 2
    # (a * b) @ w reads w directly in the transformed K loop:
    #     tmp4 = in2[tile_r, tile_x]
    #     acc = torch.addmm(acc, tmp3, tmp4)
    # At an unaligned base or row pitch, this load can block a
    # TensorMap. Ask about the view the dot actually reads.
    layout: dict[str, Any] = {}
    for dep in deps:
        if not isinstance(dep, MemoryDep) or dep.name == read.name:
            continue
        peer = V.graph.try_get_buffer(dep.name)
        if peer is None or peer.maybe_get_layout() is None:
            continue
        offset, index = dep.index.as_coeff_Add()
        # Use the operand's axis order, including a zero batch
        # stride when the weight is shared across the batch.
        if tuple(dep.size) != extents:
            continue
        peer_axes = [i for i in live if i != (rank - 3 if left else rank - 2)]
        if len(peer_axes) != (3 if batch > 1 else 2):
            continue
        axes = [dep.var_names[live.index(i)] for i in peer_axes]
        strides = [index.coeff(v) for v in axes]
        if all(isinstance(s, sympy.Integer) for s in [*strides, offset]) and (
            index == sum(s * v for s, v in zip(strides, axes, strict=True))
        ):
            side = "b" if left else "a"
            if left:
                strides[-2:] = strides[-2:][::-1]
            layout[f"{side}_strides"] = tuple(map(int, strides))
            # For FP16 w at offset 7, w[1:] looks aligned. Inductor either
            # aligns w with copy_if_misaligned, leaving the slice one element
            # off, or allows the base alignment to vary between calls.
            if dep.name not in V.graph.unaligned_buffers:
                base = 0 if dep.name in V.graph.graph_inputs else storage_offset(peer)
                layout[f"{side}_offset"] = base + int(offset)
    # Project into the dot before testing the load. Flattening a
    # transposed operand can change in0[h, y, d] into
    #     in0[D*y + S*D*(r // D) + r % D]
    # even when the producer has no arithmetic at all.
    operand_axes = [v for i, v in enumerate(projected.iter_vars) if i != axis]
    # In a @ w[idx], tmp0 = in0[tile_r] makes in1[tmp0, tile_x]
    # indirect along K. A bias in2[tile_x] also omits r, but is direct.
    # Leave in1[tmp0, tile_r] eligible for a whole-row copy. Its
    # index selects the row while the K loop still walks the row.
    # In bmm the batch precedes the free axis and K. Distinguish
    # w[z, idx[r], x] from a broadcast scale[e[z], x]. Keep the
    # existing matrix estimate for any per-column indirect load.
    indirect_k = (
        len(operand_axes) == rank - 1
        and bool(projected.indirect_vars)
        and any(
            index.has(operand_axes[-2])
            and not index.has(operand_axes[-1])
            and index.has(*projected.indirect_vars)
            and (rank == 3 or indirect_depends_on(projected, index, operand_axes[-1]))
            for index in projected.get_read_exprs()
        )
    )
    # A positive offset can become part of a view, e.g. x[:, 8:]
    # loads in0[tile_y, tile_r] with a base eight elements into x.
    indexed = indirect_k or (
        rank == 3
        and len(operand_axes) == 2
        and any(
            all(index.has(v) for v in operand_axes)
            and memory_order(index, operand_axes, projected.var_ranges, padded=True)
            is None
            for load in projected.memory_usage[MemoryUsageType.LOAD]
            for _, index in [projected.indexing_exprs[load.index_name].as_coeff_Add()]
        )
    )
    aux = not plain_output(dot) and epilogue_reads_another_input(dot)
    matrices = operand_matrices(projected, operand_axes)
    ask = functools.partial(
        _matmul_plan,
        m,
        n,
        k,
        pw.get_dtype(),
        device,
        batch=batch,
        indexed_operand=indexed,
        epilogue=has_epilogue(dot),
        prologue_by_k=reads_k_together(projected, operand_axes[-2:]),
        **layout,
    )
    plan = ask(prologue_left=left, prologue_inputs=tuple(matrices), epilogue_load=aux)
    if (
        projected.indirect_vars
        and plan.may_rewrite
        and not plan.keep_k_loop
        and k <= WHOLE_K_MAX
    ):
        # A dot that reads K whole runs on the warp MMA with
        #     tmp0 = in0[tile_y, :]
        # but not with tmp0 = in0[tmp1, :] of an index tmp1 = in3[tile_y].
        return False
    tile = plan.tile
    # The producer writes buf[y, r] in the layout this dot reads.
    side = "a" if left else "b"
    axes = (rank - 3, rank - 1) if left else (rank - 1, rank - 2)
    stored_layout: dict[str, Any] = {}
    if rank == 3 and all(i in live for i in axes):
        names = [operand.var_names[live.index(i)] for i in axes]
        steps = [operand.index.coeff(v) for v in names]
        if all(isinstance(step, sympy.Integer) for step in steps) and (
            operand.index == sum(s * v for s, v in zip(steps, names, strict=True))
        ):
            stored_layout = {
                f"{side}_strides": tuple(map(int, steps)),
                f"{side}_offset": 0,
            }
    # Splitting (x * s) @ w cannot fix an odd pitch in w unless the
    # plain dot can stage it. Otherwise price x[y, r] * s[y] per output.
    rates = matmul_rates(pw.get_dtype(), device)
    once = batch * (m if left else n) * k
    # y = x + r; y @ w.T, y @ v.T computes y once per tile for both products:
    #     tmp2 = (tmp0 + tmp1).to(torch.bfloat16)
    #     acc = torch.addmm(acc, tmp2, tmp3)
    #     acc1 = torch.addmm(acc1, tmp2, tmp4)
    products = sum(
        is_native_matmul(user.node)
        for user in V.graph.scheduler.name_to_buf[read.name].users
    )

    def loop_tile(count: int) -> MatmulTile | None:
        return _matmul_plan(
            m,
            n,
            k,
            pw.get_dtype(),
            device,
            products_per_loop=(count,),
            shared_rhs=not left,
            a_strides=(k, 1),
            b_strides=(1, k),
            member_strides=((1, k) if left else (k, 1),) * count,
            output_strides=(((n, 1, pw.get_dtype().itemsize),),) * count,
            plain_products=not aux,
            epilogue_load=aux,
            transforms=(operand_transform(projected, operand_axes),),
        ).tile

    if rank == 3 and rates is not None and matrices:
        node = V.graph.scheduler.name_to_buf[dot.get_name()].defining_op
        assert isinstance(node, SchedulerNode)
        collective = tile is not None and tile.collective_prologue is not None
        if shared_loop_computes_operands(node, rates, collective=collective):
            return True
    members = sum(map(is_native_matmul, consumer.get_nodes()))
    if products == 1 and members > 1 and rank == 3 and rates is not None:
        loop = loop_tile(members)
        if loop is not None and loop.register_loop and not loop.register_covers:
            # x @ w.T and y @ w.T already share a loop on register MMA. With
            # torch.tanh(y) in it, scalar threads would run both products.
            inputs = (members, 1) if left else (1, members)
            stored, _ = register_loop_seconds(loop, rates, members, inputs)
            stored += round_trip_seconds(rates, once * loop.itemsize)
            return thread_loop_seconds(loop, rates, inputs) <= stored
    if products > 1 and rank == 3 and rates is not None:
        # F.linear(x, v) beside F.linear(y, q) and F.linear(y, k), y = x + pos,
        # reads nothing that they read once y is stored. In their loop it is
        #     acc2 = torch.addmm(acc2, tmp0, tmp5)
        # and otherwise a kernel of its own.
        inputs = {
            load.buffer_name for load in projected.memory_usage[MemoryUsageType.LOAD]
        }
        beside = sum(
            any(
                isinstance(dep, MemoryDep)
                and dep.name in inputs
                and tuple(dep.size) == extents
                and not dep.index.has(dep.var_names[live.index(repeat)])
                for dep in node.read_writes.reads
            )
            for group in V.graph.scheduler.nodes
            for node in group.get_nodes()
            if is_native_matmul(node)
        )

        loop, wide = loop_tile(products), loop_tile(products + beside)
        if loop is not None and loop.loop_tile is not None and wide is not None:
            # Only register MMA takes the sum in the loads. Its tiles are
            # small, and storing y costs a launch. But for 2048 x 1024
            # outputs a loop on tcgen05 gains more than that.
            count, lefts = products + beside, 1 + (beside > 0)
            if loop.register_loop:
                shared = (1, products) if left else (products, 1)
                stored, _ = register_loop_seconds(loop, rates, products, shared)
            else:
                stored = tcgen05_loop_seconds(
                    loop, rates, products, shared_rhs=not left
                )
            if beside:
                stored += rates.launch + tcgen05_loop_seconds(
                    loop, rates, beside, shared_rhs=not left
                )
            stored += round_trip_seconds(rates, once * loop.itemsize)
            if not wide.register_covers:
                # Scalar threads take K = 1000 or in0[tmp0, tile_r] instead. They
                # still win for K = 24, where a loop is shorter than a launch.
                # A pad of 418 rows to 424 or a cat makes a loop of each part,
                #     for tile_y, tile_x in hl.tile([418, 64]):
                #     for tile_y, tile_x in hl.tile([6, 64]):
                # whose threads store the operand too. That took 33.7 us, and
                # 10.7 with the operand stored first.
                inputs = (lefts, count) if left else (count, lefts)
                alone = thread_loop_seconds(wide, rates, inputs)
                return not body.subblocks and alone <= stored
            kept, (bm, bn) = register_loop_seconds(
                wide, rates, count, (lefts, count) if left else (count, lefts)
            )
            tiles = -(-n // bn) if left else -(-m // bm)
            kept += repeated_operand_seconds(
                body, rates, once=once, tiled=once * tiles, itemsize=loop.itemsize
            )
            return kept <= stored
    if tile is None or (rank == 3 and not tile.operand_prologue and plan.scalar_peer):
        if device.type != "cuda" or _backend() is None:
            return True
        # Even without the representative tile, a warp MMA may reuse
        # transform(a[y, r]) across the columns of one fragment.
        # Otherwise acc += transform(a[y, r]) * b[r, x] repeats it
        # for every output, including every batch.
        width = 1
        if (
            rank == 3
            and layout
            and all(
                name == read.name
                or not isinstance(V.graph.try_get_buffer(name), ComputedBuffer)
                for name in dot.get_read_names()
            )
        ):
            pitch = operand_row_pitch(body, operand, pw.get_dtype(), left=left)
            if pitch is not None:
                layout["a_strides" if left else "b_strides"] = (
                    (pitch, 1) if left else (1, pitch)
                )
                plan = _matmul_plan(m, n, k, pw.get_dtype(), device, **layout)
            # A collective can share x[r, y] * scale[y, r] across
            # columns even when the two inputs have different pitches.
            width = plan.operand_block[1 if left else 0]
        kind = None
        if rates is not None and matrices:
            kind = _matmul_plan(
                m, n, k, pw.get_dtype(), device, batch=batch, **(layout | stored_layout)
            ).transformed_dot
        if rates is not None and kind is not None:
            if kind == "staged":
                # A warp MMA can take x[y, r] * s[y, r] from two tiles staged
                # side by side. It cannot rewrite one fp32 tile, as relu(x) needs.
                paired = len(matrices) > 1
                cycles = rates.paired_cycles if paired else rates.staged_cycles
                slower = staged_dot_seconds(plan, rates, (batch, m, n), k, cycles)
                slower -= rates.pipeline
            elif kind == "waits":
                waits = rates.convert_cycles * emitted_casts(body)
                if projected.indirect_vars:
                    waits += rates.indirect_cycles
                # A kernel of its own costs another launch next to a loop
                # that fills the device.
                slower = rates.cycles(k * waits, plan.sm_count) - rates.launch
            else:
                slots = rates.load_slots if kind == "loads" else rates.register_slots
                slower = slots * batch * m * n * k / rates.scalar
            if slower > rates.split_seconds(once * pw.get_dtype().itemsize):
                return False
        extra_loads = 0
        if rates is not None and kind == "waits":
            extra_loads = -rates.hidden_slots * batch * m * n * k
        if tile is not None:
            # A plain dot still issues per-thread loads into shared
            # memory, once per tile. In the scalar loop
            #     acc += (x[y, r] * s[y]) * w[r, col]
            # both matrix loads repeat for every output instead.
            tiled_loads = m * -(-n // tile.bn) + n * -(-m // tile.bm)
            extra_loads = batch * k * (2 * m * n - tiled_loads)
        return inline_operand(
            body,
            rates,
            once=once,
            tiled=batch * m * n * k // width,
            itemsize=pw.get_dtype().itemsize,
            extra_loads=extra_loads,
        )
    if (
        rates is not None
        and tile.operand_prologue
        and products == 1
        and not indexed
        # Where its other operand cannot use TMA, the plain dot runs on a
        # warp MMA too. Storing the transform buys nothing if it also does.
        and not (plan.scalar_peer and tile.collective_prologue is not None)
    ):
        if any(read.name in n.meta.get(PLAIN_OUTPUT, ()) for n in dot.get_origins()):
            # The next kernel adds the bias so that this transform can stay.
            return transform_loss(plan, rates) <= 0
        buffer = cast("ComputedBuffer", V.graph.get_buffer(read.name))
        mine = LoopTransform.of(buffer, tile, left=left)
        name = next((name for name in dot.get_read_names() if name != read.name), "")
        peer = scheduled_transform(name, [consumer], tile, left=not left)

        def over_dot(transform: LoopTransform) -> LoopTransform:
            # The steps of the dot over buf1[tile_r, tile_x] are the strides of buf1.
            strides = list(V.graph.get_buffer(transform.name).get_stride())
            steps = [
                dep.index.coeff(dep.var_names[live.index(i)])
                for dep in deps
                if isinstance(dep, MemoryDep)
                and dep.name == transform.name
                and tuple(dep.size) == extents
                for i in (rank - 3 if transform.left else rank - 2, rank - 1)
                if i in live
            ]
            return transform.over([strides.index(s) for s in steps if s in strides])

        mine = over_dot(mine)
        peer = peer and over_dot(peer)
        operands = (mine, peer) if left else (peer, mine)
        if transforms_lose_tiles(ask, rates, operands, aux):
            leave = None
            if aux:
                product_bytes = batch * m * n * dot.get_dtype().itemsize
                leave = rates.split_seconds(product_bytes)
                node = V.graph.scheduler.name_to_buf[dot.get_name()].defining_op
                assert node is not None
                if loads_beside(node, consumer.get_nodes()):
                    # The kernel adds the bias already:
                    #     out0[tile_y, tile_x] = acc + in2[tile_x]
                    # With relu(w) in it too, scalar threads run the K loop.
                    leave = math.inf
            placed = place_transforms(ask, rates, operands, leave)
            if placed is None or not placed.inline[0 if left else 1]:
                return False
            if not placed.epilogue:
                for origin in dot.get_origins():
                    origin.meta[PLAIN_OUTPUT] = frozenset({read.name})
            return True
        if peer is not None and rank == 3:
            return cheapest_inline(operands, tile, rates, aux=aux)[0 if left else 1]
    if not tile.operand_prologue:
        return False
    dense_loads = plan.direct_loads
    copies = 1
    if indirect_k:
        # Splitting only buys a dense dot if the peer is ready or can
        # be staged. For buf[r, x] the stored pitch may already include
        # padding. Otherwise allow a copy along an aligned K dimension.
        aligned = all(
            stride == 1 or stride % plan.row_alignment == 0
            for v in operand.var_names
            for stride in [operand.index.coeff(v)]
        )
        dense_loads = (
            plan.direct_loads or plan.stage[1 if left else 0] is not None
        ) and (aligned or k % plan.row_alignment == 0)
        if dense_loads and not aligned:
            # buf[r, x] needs another read, write and launch to stage it.
            copies += 1
    elif indexed and stored_layout:
        # a[:, ::2] keeps thread loads in the dot. Its stored rows are dense,
        # and the plain dot can copy large rows of an odd pitch itself.
        plain = _matmul_plan(
            m, n, k, pw.get_dtype(), device, **(layout | stored_layout)
        )
        dense_loads = plain.tile_loads
        copies += not plain.direct_loads
    hidden = 0.0
    if tile.narrow_prologue is not None and rates is not None:
        # Each narrow tile reads A and transforms it again.
        bm, bn = tile.narrow_prologue
        hidden = matmul_seconds(tile, rates, (tile.bm, tile.bn))
        tile = dataclasses.replace(
            tile, bm=bm, bn=bn, ctas=1, a_rows=bm, a_columns=bn, a_ctas=1
        )
        hidden -= matmul_seconds(tile, rates, (bm, bn))
    loses_tiles = tile.collective_prologue is not None or tile.scalar_prologue
    # Each output loads w[idx[r], x] itself.
    alone = indexed and rank == 3 and plan.operand_block == (1, 1)
    if (
        rates is not None
        and indexed
        and (tile.collective_prologue is not None or dense_loads or alone)
    ):
        fused_tile = tile
        if indirect_k and dense_loads and tile.collective_prologue is not None:
            # The collective still shares the peer across the tile. But
            # for w[z, idx[r], x] one thread owns a packet of columns:
            #     w[z, row, tid * width + lane].load()
            # Neighbors are a packet apart. A left gather instead
            # scatters a[z, y, idx[r + lane]] within each packet.
            # Estimate both spans by the aligned row unit.
            a, b = tile.input_spans
            width = plan.row_alignment
            fused_tile = dataclasses.replace(
                tile, input_spans=(width, b) if left else (a, width)
            )
            block = tile.collective_prologue
        elif indirect_k and dense_loads:
            # Charge fragment reuse only for the indexed operand.
            # A scalar bmm reads w[z, idx[r], x] per output. A plain
            # matrix with an extra epilogue input can still use warp
            # fragments even when the scalar prologue is priced.
            bm, bn = (
                (1, 1) if rank == 4 and tile.scalar_prologue else plan.operand_block
            )
            block = (tile.bm, bn) if left else (bm, tile.bn)
        else:
            block = tile.collective_prologue or plan.operand_block
            if tile.scalar_prologue:
                block = None
        fused = matmul_seconds(fused_tile, rates, block)
        dense = matmul_seconds(tile, rates, (tile.bm, tile.bn))
        if alone:
            # Its thread waits for the loads at every step of K.
            fused = max(fused, rates.cycles(k * rates.scalar_cycles, tile.sm_count))
            dense += rates.pipeline
        if not projected.indirect_vars:
            # For a[:, ::2] each warp waits for its loads at every step of K,
            # however few outputs there are.
            waits = staged_dot_seconds(
                plan, rates, (batch, m, n), k, rates.staged_cycles
            )
            fused = max(fused, waits)
            dense += rates.pipeline
        transfer = 2 * once * tile.itemsize / rates.bandwidth
        if fused - dense > copies * (transfer + rates.launch):
            return False
    # An extra read after the dot can use the resources for sharing
    # transformed A across neighboring column tiles. For example,
    #     out0[y, x] = acc.to(torch.bfloat16) + residual[y, x]
    # keeps the ordinary N tile. So does a second transform in the loop. In
    # gelu(a) @ gelu(b).T the few rows of b are cheaper to store, and the dot
    # then loads them like an input.
    shared = True
    if left and tile.a_columns > tile.bn:
        shared = not aux and all(
            name == read.name or leaves_loop(name, consumer, tile, rates)
            for name in dot.get_read_names()
        )
    tiled = tile.operand_elements(left=left, shared=shared)
    if indexed and dense_loads:
        # Smaller fragments can only reduce sharing. Keep the wave
        # cost for an underfilled grid, e.g. decoding B[r // 2, x]
        # for fewer rows than one tile.
        tiled = max(tiled, batch * m * n * k // plan.operand_block[1 if left else 0])
    if rates is not None and rank == 3 and not loses_tiles:
        # In one pass over N, gelu(a[y, r]) runs once per element in the dot as
        # well. Its own warps run it beside the loads and the MMA. A grid too
        # small for the device makes it take longer, but only past those. Two
        # dense tiles at most share a transformed A.
        columns = min(tile.a_columns, 2 * tile.bn) if shared else tile.bn
        if (n <= columns) if left else (m <= tile.bm):
            hidden += matmul_seconds(tile, rates, (tile.bm, columns))
        if not indexed and tile.itemsize == 2:
            hidden -= wide_reads_seconds(
                tile,
                rates,
                left=left,
                once=once,
                itemsize=sum(dtype.itemsize for dtype in matrices),
            )
    return inline_operand(
        body,
        rates,
        once=once,
        tiled=tiled,
        itemsize=tile.itemsize,
        copies=copies,
        hidden=hidden,
    )


def plain_output(dot: ComputedBuffer) -> bool:
    """Whether the dot leaves its epilogue to the next kernel."""
    return any(PLAIN_OUTPUT in origin.meta for origin in dot.get_origins())


def loads_beside(dot: BaseSchedulerNode, nodes: Sequence[BaseSchedulerNode]) -> bool:
    """Does a kernel of these nodes load another input after the dot?"""
    names = {name for sn in nodes for name in sn.get_buffer_names()}
    return any(
        dep.name not in names
        for sn in nodes
        if not is_native_matmul(sn) and sn.get_name() not in dot.ancestors
        for dep in sn.read_writes.reads
    )


def loads_into_plain_output(nodes: Sequence[BaseSchedulerNode]) -> bool:
    """Would this kernel load another input after a dot that leaves it to the
    next kernel?

    Lowering marks the dot of F.linear(x, w.bfloat16(), b) before it knows the
    rows of x. No tile takes the cast beside x[:, 1:], so w is stored after all:

        helion_fused__to_copy_0(w, buf0)
        helion_fused_addmm_1(x, buf0, b, buf1)

    The dot can add b then. The mark would leave b to a third kernel.
    """
    for dot in nodes:
        if not (
            is_native_matmul(dot) and plain_output(cast("ComputedBuffer", dot.node))
        ):
            continue
        scheduler = dot.scheduler
        kernel = scheduler.get_fused_node(dot)
        if loads_beside(dot, kernel.get_nodes()) or not loads_beside(dot, nodes):
            continue
        origins = cast("ComputedBuffer", dot.node).get_origins()
        operands = [
            scheduler.get_fused_node(
                cast("BaseSchedulerNode", scheduler.name_to_buf[name].defining_op)
            )
            for origin in origins
            for name in origin.meta.get(PLAIN_OUTPUT, ())
            if name in scheduler.name_to_buf
        ]
        # An operand that joined another kernel stays there. Inductor drops a pair
        # that can_fuse() takes if it closes a cycle, or if benchmark_fusion times
        # it slower. The mark would then leave both w and b to other kernels.
        if any(
            operand is kernel
            or (
                isinstance(operand, SchedulerNode)
                and not inductor_config.benchmark_fusion
                and scheduler.can_fuse(operand, kernel)
                and not scheduler.will_fusion_create_cycle(operand, kernel)
            )
            for operand in operands
        ):
            return True
        for origin in origins:
            origin.meta.pop(PLAIN_OUTPUT, None)
    return False


@dataclasses.dataclass(frozen=True)
class LoopTransform:
    """A pointwise operand that the K loop of its dot could compute."""

    name: str

    body: LoopBody
    left: bool
    # Its elements, and seconds of a kernel that writes them for the dot.
    once: int
    stored: float
    # Do the matrices that it reads store K together?
    by_k: bool = True
    # What it loads in the K loop, if the dot reads it as a plain matrix.
    reads: OperandTransform | None = None

    @staticmethod
    def of(buffer: ComputedBuffer, tile: MatmulTile, *, left: bool) -> LoopTransform:
        once = tile.batch * (tile.m if left else tile.n) * tile.k
        rates = matmul_rates(buffer.get_dtype(), buffer.get_device_or_error())
        stored = math.inf
        if rates is not None:
            stored = round_trip_seconds(rates, once * tile.itemsize)
        body = tentative_loop_body(buffer)
        return LoopTransform(buffer.get_name(), body, left, once, stored)

    @property
    def inputs(self) -> tuple[torch.dtype, ...]:
        return tuple(operand_matrices(self.body, list(self.body.iter_vars)))

    def over(self, dims: Sequence[int]) -> LoopTransform:
        """The transform with its rows or columns and K on these dims of its buffer."""
        axes = [self.body.iter_vars[dim] for dim in dims]
        # A dim of one element has no loop, e.g. the rows of x[1, K].
        if len(axes) != 2 or not all(isinstance(axis, sympy.Symbol) for axis in axes):
            return self
        return dataclasses.replace(
            self,
            by_k=reads_k_together(self.body, axes),
            reads=operand_transform(self.body, axes),
        )

    @property
    def instructions(self) -> int:
        """Those of an element, without its conversions."""
        return operand_instructions(self.body)

    @property
    def itemsize(self) -> int:
        """Bytes that the K loop reads for an element of the operand."""
        return sum(dtype.itemsize for dtype in self.inputs)

    def repeated(
        self, tile: MatmulTile, rates: MatmulRates, *, shared: bool = True
    ) -> float:
        """Seconds of the work that the K loop repeats for other tiles."""
        tiled = tile.operand_elements(left=self.left, shared=shared)
        return repeated_operand_seconds(
            self.body, rates, once=self.once, tiled=tiled, itemsize=tile.itemsize
        ) + wide_reads_seconds(
            tile, rates, left=self.left, once=self.once, itemsize=self.itemsize
        )


@dataclasses.dataclass(frozen=True)
class Placement:
    """What the kernel of a dot computes besides the dot."""

    inline: tuple[bool, bool]
    epilogue: bool


def transform_facts(
    left: LoopTransform | None, right: LoopTransform | None
) -> dict[str, Any]:
    """MatmulFacts of a K loop that computes these operands."""
    first = left or right
    facts: dict[str, Any] = {
        "prologue_left": left is not None,
        "prologue_inputs": () if first is None else first.inputs,
        "prologue_by_k": all(op.by_k for op in (left, right) if op is not None),
    }
    if left and right:
        facts["peer_inputs"] = right.inputs
        if left.reads and right.reads:
            facts["products_per_loop"] = (1,)
            facts["transforms"] = left.reads, right.reads
    return facts


def cheapest_inline(
    operands: tuple[LoopTransform | None, LoopTransform | None],
    tile: MatmulTile,
    rates: MatmulRates,
    *,
    aux: bool,
) -> tuple[bool, bool]:
    """Which of two transforms a dot computes in its loads, if it keeps its tiles.

    Two column tiles can share gelu(a[y, r]), but not beside a transform of b or an
    epilogue that loads another input (``aux``). So in gelu(a) @ b.bfloat16().T,
    with a [8192, 2048] and an fp32 b [1024, 2048], the cast that the loop repeats
    at little cost still pushes gelu out. It is cheaper to store the cast.
    """
    left, right = operands
    assert left is not None and right is not None

    def seconds(inline: tuple[bool, bool]) -> float:
        shared = not aux and not inline[1]
        return (
            left.repeated(tile, rates, shared=shared) if inline[0] else left.stored
        ) + (right.repeated(tile, rates) if inline[1] else right.stored)

    return min(
        ((True, True), (True, False), (False, True), (False, False)), key=seconds
    )


def transforms_lose_tiles(
    ask: Callable[..., MatmulPlan],
    rates: MatmulRates,
    operands: tuple[LoopTransform | None, LoopTransform | None],
    epilogue: bool,
) -> bool:
    """Whether a dot loses its dense tiles to any of these transforms."""
    left, right = operands
    return any(
        plan.tile is not None and transform_loss(plan, rates, pair) > 0
        for pair in ((left, right), (left, None), (None, right))
        if pair != (None, None)
        for plan in [ask(**transform_facts(*pair), epilogue_load=epilogue)]
    )


def place_transforms(
    ask: Callable[..., MatmulPlan],
    rates: MatmulRates,
    operands: tuple[LoopTransform | None, LoopTransform | None],
    epilogue: float | None,
) -> Placement | None:
    """Choose between the transforms of both operands and an epilogue that loads
    another input. None stores each transformed operand.

    F.linear(F.silu(t), w, b) in BF16 autocast, with fp32 w and b, has all three:

        for tile_y, tile_x in hl.tile([2, 6912]):
            for tile_r in hl.tile(1152):
                tmp5 = (tmp0 / (torch.exp(-tmp0) + 1.0)).to(torch.bfloat16)
                tmp6 = in1[tile_r, tile_x].to(torch.bfloat16)
                acc = torch.addmm(acc, tmp5, tmp6)
            out0[tile_y, tile_x] = (in2[tile_x] + acc).to(torch.bfloat16)

    The tensor cores run it over whole tiles of 64 rows and 64 columns. Two rows
    leave room for only one of the three. More of them would leave
    dot_acc = dot_acc + dot_product_0 in each thread. A stored operand or product
    costs a launch, a write and a read, so silu(t) and the bias go to other
    kernels. ``epilogue`` is that time for the product, or None if the epilogue
    loads nothing.
    """
    best = None
    lowest = sum(operand.stored for operand in operands if operand is not None)
    for a, b, kept in itertools.product((True, False), repeat=3):
        left = operands[0] if a else None
        right = operands[1] if b else None
        if (a and not left) or (b and not right) or not (a or b):
            continue
        if epilogue is None and not kept:
            continue
        facts = transform_facts(left, right)
        if epilogue is not None:
            facts.update(epilogue=kept, epilogue_load=kept)
        plan = ask(**facts)
        if plan.tile is None or not plan.tile.operand_prologue:
            continue
        seconds = transform_loss(plan, rates, (left, right))
        for operand, inline in zip(operands, (a, b), strict=True):
            if operand is not None:
                repeated = operand.repeated(plan.tile, rates)
                seconds += repeated if inline else operand.stored
        if not kept:
            seconds += cast("float", epilogue)
        if seconds < lowest:
            lowest, best = seconds, Placement((a, b), kept)
    return best


def scheduled_transform(
    name: str, consumers: Iterable[BaseSchedulerNode], tile: MatmulTile, *, left: bool
) -> LoopTransform | None:
    """An operand of dots, if one kernel of them computes it or still may."""
    buffer = V.graph.try_get_buffer(name)
    if not isinstance(buffer, ComputedBuffer) or not isinstance(buffer.data, Pointwise):
        return None
    transform = LoopTransform.of(buffer, tile, left=left)
    if any(name in consumer.get_buffer_names() for consumer in consumers):
        return dataclasses.replace(transform, stored=math.inf)
    operations, *others = [consumer.get_operation_names() for consumer in consumers]
    if (
        padded_operand(buffer.data)
        or "dot" in dot_operand_reductions(buffer.data)
        or not V.graph.scheduler.can_buffer_be_removed_through_fusion(
            name, operations.union(*others)
        )
    ):
        return None
    return transform


def wide_reads_seconds(
    tile: MatmulTile, rates: MatmulRates, *, left: bool, once: int, itemsize: int
) -> float:
    """Seconds that a transform adds to a dot by reading more than it writes.

    With an fp32 x and a bf16 y, z the K loops of

        x.bfloat16() @ w.T      tmp1 = in0[tile_y, tile_r].to(torch.bfloat16)
        (y + z) @ w.T           tmp2 = in0[tile_y, tile_r] + in1[tile_y, tile_r]

    read four bytes per element of a, again for every 256 columns, and that of
    buf0 @ w.T two. A small product waits for the SM that reads a whole tile, a
    large one for the reads of all tiles.
    """
    wider = itemsize - tile.itemsize
    if wider <= 0 or tile.scalar_prologue or tile.collective_prologue is not None:
        return 0.0
    edge = min(tile.m, tile.bm) if left else min(tile.n, tile.bn)
    one = edge * tile.k * wider * tile.sm_count / rates.sm_share
    tiles = -(-tile.n // tile.bn) if left else -(-tile.m // tile.bm)
    again = (tiles - 1) * once * wider / rates.cached
    return rates.wide_start + max(one, again) / rates.bandwidth


def leaves_loop(
    name: str, consumer: BaseSchedulerNode, tile: MatmulTile, rates: MatmulRates | None
) -> bool:
    """Whether a dot reads its right operand from memory in the end."""
    if not isinstance(V.graph.try_get_buffer(name), ComputedBuffer):
        return True
    if rates is None:
        return False
    transform = scheduled_transform(name, [consumer], tile, left=False)
    return transform is None or transform.repeated(tile, rates) > transform.stored


def transform_loss(
    plan: MatmulPlan, rates: MatmulRates, inline: tuple[LoopTransform | None, ...] = ()
) -> float:
    """Seconds a dot loses if a transform in its loads leaves it no dense tile."""
    tile = plan.tile
    assert tile is not None
    grid = tile.batch, tile.m, tile.n
    operands = [operand for operand in inline if operand is not None]
    # Any kernel for these operands takes this long to read them once.
    reads = sum(op.once * op.itemsize for op in operands) / rates.bandwidth
    if tile.collective_prologue is not None:
        fused = max(
            reads,
            matmul_seconds(tile, rates, tile.collective_prologue),
            staged_dot_seconds(plan, rates, grid, tile.k, rates.staged_cycles),
        )
        if tile.register_tiles and tile.register_covers:
            # A warp can also convert both operands in registers:
            #     cute.gemm(warp_mma, acc_frag, a_frag, b_frag, acc_frag)
            # Its threads load an FP32 operand no faster than they store one. The
            # [6912, 1152] weight of an adaLN layer took 9 to 11 us.
            a, b = operands
            read_bytes = a.itemsize, b.itemsize
            registers, (bm, bn) = register_loop_seconds(
                tile, rates, 1, (1, 1), read_bytes=read_bytes
            )
            converted = sum(
                op.once * op.itemsize * -(-size // step)
                for op, size, step in ((a, tile.n, bn), (b, tile.m, bm))
                if op.itemsize > tile.itemsize
            )
            loads = rates.mma_start + converted / rates.thread_stores
            fused = min(fused, max(registers, loads))
    elif tile.scalar_prologue:
        fused = rates.cycles(tile.k * rates.scalar_cycles, tile.sm_count)
    else:
        return 0.0
    if plan.scalar_peer:
        dense = staged_dot_seconds(plan, rates, grid, tile.k, rates.staged_cycles)
    else:
        dense = max(reads, matmul_seconds(tile, rates, (tile.bm, tile.bn)))
        dense += rates.pipeline
    return fused - dense


def operand_matrices(body: LoopBody, axes: list[sympy.Symbol]) -> list[torch.dtype]:
    """The dtype of each matrix a transform reads, e.g. of x and y but not of the
    row factors s in (x[y, r] + y[y, r]) * s[y]."""
    matrices: dict[tuple[str, sympy.Expr], torch.dtype] = {}
    for load in body.memory_usage[MemoryUsageType.LOAD]:
        index = body.indexing_exprs[load.index_name]
        if load.buffer_name is not None and all(
            index.has(axis) or indirect_depends_on(body, index, axis)
            for axis in axes[-2:]
        ):
            dtype = V.graph.get_dtype(load.buffer_name)
            matrices[load.buffer_name, index] = dtype
    return list(matrices.values())


def reads_k_together(body: LoopBody, axes: list[sympy.Symbol]) -> bool:
    """Whether every matrix that a transform reads stores its rows of K
    together: w[tile_x, tile_r] for a w of [N, K]. ``axes`` ends with K."""
    if len(axes) < 2:
        # x[1, K] @ w.T has no loop over M, and reads x[tile_r].
        return True
    for load in body.memory_usage[MemoryUsageType.LOAD]:
        index = body.indexing_exprs[load.index_name]
        _, index = index.as_independent(*axes, as_Add=True)
        if index.has(axes[0]) and index.has(axes[1]):
            order = memory_order(index, axes, body.var_ranges, padded=True)
            if order is None or order[-1] != axes[1]:
                return False
    return True


def operand_transform(body: LoopBody, axes: list[sympy.Symbol]) -> OperandTransform:
    """What a transform reads in the K loop of a dot. ``axes`` ends with K."""

    def strides(index: sympy.Expr) -> tuple[int, int] | None:
        steps = [index.coeff(axis) for axis in axes[-2:]]
        # pyrefly: ignore [unsupported-operation]
        rest = index - sum(s * v for s, v in zip(steps, axes[-2:], strict=True))
        if rest.free_symbols or not all(step.is_Integer for step in steps):
            return None
        row, column = map(int, steps)
        return row, column

    loads = tuple(
        (
            V.graph.get_dtype(load.buffer_name),
            strides(body.indexing_exprs[load.index_name]),
        )
        for load in body.memory_usage[MemoryUsageType.LOAD]
        if load.buffer_name is not None
    )
    return OperandTransform(loads, masks=transform_masks(body, axes))


def transform_masks(body: LoopBody, axes: list[sympy.Symbol]) -> bool:
    """Does a transform compute a mask from positions, as a pad, a cat or x.tril(),
    or from two matrices, as torch.where(x > y, x, y)?"""

    def reads(value: Any) -> set[str]:  # noqa: ANN401
        if not isinstance(value, torch.fx.Node):
            return set()
        if value.target == "index_expr":
            return {"positions"}
        if value.target == "load":
            entry = cast("torch.fx.Node", value.args[2])
            index = body.indexing_exprs[cast("str", entry.args[0])]
            matrix = all(index.has(axis) for axis in axes[-2:])
            return {"matrices"} if matrix else set()
        return set().union(*map(reads, value.all_input_nodes))

    for node in body.get_nodes():
        if node.target in COMPARISONS:
            left, right = map(reads, node.args[1:3])
            if "positions" in left | right or "matrices" in left & right:
                return True
    return bool(body.subblocks)


def emitted_casts(body: LoopBody) -> int:
    """The casts that a kernel emits for ``body``. Inductor rounds x.half() twice
    to the same dtype, which leaves one ``tmp0.to(torch.float16)``."""
    casts = [node for node in body.get_nodes() if node.target == "to_dtype"]
    return sum(
        cast.args[1] not in casts or cast.args[2] != cast.args[1].args[2]
        for cast in casts
    )


def staged_dot_seconds(
    plan: MatmulPlan,
    rates: MatmulRates,
    grid: tuple[int, int, int],
    k: int,
    cycles: int,
) -> float:
    """A warp MMA over 64x64 tiles, where each warp stages both operands and waits
    for them before cute.gemm(collective_mma, acc, a_smem, b_smem, acc).

    ``grid`` is batch, M and N. 84 rows take two tiles, as 128 do. 16 columns take
    a quarter of one: four CTAs of 64x16 share an SM."""
    batch, *shape = grid
    edges = (min(64, next_power_of_2(size)) for size in shape)
    m, n = (-(-size // edge) * edge for size, edge in zip(shape, edges, strict=True))
    waves = max(1.0, batch * m * n / (64 * 64 * plan.sm_count))
    return rates.cycles(waves * k * cycles, plan.sm_count)


def inline_operand(
    body: LoopBody,
    rates: MatmulRates | None,
    *,
    once: int,
    tiled: float,
    itemsize: int,
    extra_loads: int = 0,
    copies: int = 1,
    hidden: float = 0.0,
) -> bool:
    if rates is None:
        return True
    extra = repeated_operand_seconds(
        body,
        rates,
        once=once,
        tiled=tiled,
        itemsize=itemsize,
        extra_loads=extra_loads,
    )
    return inline_repeated_work(
        rates, once=once, itemsize=itemsize, extra=extra - hidden, copies=copies
    )


def operand_instructions(body: LoopBody) -> int:
    return sum(
        _OPERAND_INSTRUCTIONS.get(op, 1) * count for op, count in body.op_counts.items()
    )


def repeated_operand_seconds(
    body: LoopBody,
    rates: MatmulRates,
    *,
    once: int,
    tiled: float,
    itemsize: int,
    extra_loads: int = 0,
) -> float:
    """Seconds that a transform adds to the K loop of a dot, less those that a
    kernel of its own takes beyond the round trip of its result."""
    instructions: float = operand_instructions(body)
    # The table includes conversions around math. A standalone packed
    # conversion like a[tile_y, tile_r].bfloat16() converts two lanes.
    if not instructions and "to_dtype" in body.op_counts:
        instructions = 0.5
    # The separate kernel computes the same transform once. Its BF16
    # output is written and read back, e.g. buf[tile_x] = gelu(a[tile_x])
    # then acc = torch.addmm(acc, buf[tile_y, tile_r], w[tile_r, tile_x]).
    # Staging the stored result into aligned rows adds another round
    # trip and launch. The kernel computes gelu while it loads a and stores
    # buf, so it takes the longer of the two. round_trip_seconds() counts
    # one load and the store. A second input, as in gelu_backward(g, a),
    # is one more load that both kernels need.
    read = sum(d.itemsize for d in operand_matrices(body, list(body.iter_vars)))
    kernel = max(
        once * instructions / rates.scalar, once * (read + itemsize) / rates.bandwidth
    )
    saved = max(0.0, kernel - 2 * once * itemsize / rates.bandwidth)
    # Charge the first pass as far as the loop repeats it. On GB300 gelu(a) @ w
    # took these times, with gelu in the dot and in a kernel of its own:
    #     a             w             passes  dot      kernel
    #     [4096, 2048]  [2048, 1024]     2.4  23.2 us  20.9 us
    #     [8192, 2048]  [2048, 1024]     1.2  29.0 us  36.5 us
    again = tiled - once
    first = min(once, again) * instructions / rates.scalar
    return (again * instructions + extra_loads) / rates.scalar + max(0.0, first - saved)


def inline_repeated_work(
    rates: MatmulRates, *, once: int, itemsize: int, extra: float, copies: int = 1
) -> bool:
    return extra <= copies * round_trip_seconds(rates, once * itemsize)


def round_trip_seconds(rates: MatmulRates, nbytes: int) -> float:
    """Write an intermediate, read it back and launch its kernel."""
    return 2 * nbytes / rates.bandwidth + rates.launch


def reads_quantized(operand: IRNode) -> bool:
    """Whether a pointwise operand is computed from a matrix of int8 or fp8."""
    pointwise = _pointwise_storage(operand) if isinstance(operand, TensorBox) else None
    if pointwise is None:
        return False
    body = pointwise_body(pointwise[1])
    return any(dtype.itemsize == 1 for dtype in operand_matrices(body, body.iter_vars))


def pointwise_body(pw: Pointwise) -> LoopBody:
    layout = FlexibleLayout(
        device=pw.get_device_or_error(),
        dtype=pw.get_dtype(),
        size=cast("list[sympy.Expr]", pw.get_size()),
    )
    return tentative_loop_body(ComputedBuffer(name="x", layout=layout, data=pw))


def realize_repeated_vector(vector: IRNode, repeats: int) -> None:
    """Store x of a sum over K if computing it for each output takes longer.

    F.gelu(x) @ w.T with x [1, 4096] and w [6144, 4096] has 25 million products.
    One kernel for both would compute gelu for each of them:

        for tile_x in hl.tile(6144):
            tmp0 = in0[:].to(torch.float32)
            tmp9 = in1[tile_x, :].to(torch.float32)
            ...
            tmp5 = torch.erf(tmp4)
            ...
            tmp10 = tmp8 * tmp9
            tmp11 = torch.sum(tmp10, -1)
    """
    if not isinstance(vector, TensorBox):
        return
    pointwise = _pointwise_storage(vector)
    if pointwise is None:
        return
    storage, pw = pointwise
    once = int(pw.get_numel())
    if not inline_operand(
        pointwise_body(pw),
        matmul_rates(pw.get_dtype(), pw.get_device_or_error()),
        once=once,
        tiled=once * repeats,
        itemsize=pw.get_dtype().itemsize,
    ):
        storage.realize()


def _pointwise_storage(operand: TensorBox) -> tuple[StorageBox, Pointwise] | None:
    storage = operand.data
    while isinstance(storage, BaseView):
        storage = storage.data
    if not isinstance(storage, StorageBox) or not isinstance(storage.data, Pointwise):
        return None
    return storage, storage.data


def realize_dot_operand(operand: IRNode) -> tuple[StorageBox, Pointwise] | None:
    """Expose a pointwise operand to fusion, also under a reshape or transpose.

    For gelu(a @ b) @ c this gives the scheduler a chance to attach gelu to
    the first dot, where it runs once per element. Inlined into the second
    dot, it would run once per output column tile.

    A plain view of an input has no computation to expose.
    """
    if not isinstance(operand, TensorBox):
        return None
    pointwise = _pointwise_storage(operand)
    if pointwise is not None:
        pointwise[0].realize()
    return pointwise


def arrange_dot_operand(
    operand: TensorBox,
    storage: StorageBox,
    pw: Pointwise,
    *,
    plan: MatmulPlan,
    left: bool,
) -> None:
    """Choose the order and pitch of a realized pointwise operand, in case the
    scheduler gives it a kernel of its own."""
    # A reshape can fold several source axes into K. Let the producer
    # write the view's logical order so the unfused dot can actually
    # read buf0[tile_y, tile_r]. Following the source's transposed
    # strides would leave the same gather even after materialization.
    if (
        plan.tile is not None
        and plan.direct_loads
        and type(operand.data) is View
        and len(operand.get_size()) == 2
        and isinstance(storage.get_layout(), FlexibleLayout)
        and isinstance(storage.data, ComputedBuffer)
    ):
        # Try Inductor's normal fill order first. If it already
        # gives a matrix, preserve its pitch, e.g. [B, S, K] flattened
        # into [B*S, K] with padding between rows.
        trial = copy.copy(storage.data)
        trial.decide_layout()
        y, x = sympy.symbols("row col", integer=True, nonnegative=True)
        ranges = dict(zip((y, x), operand.get_size(), strict=True))
        indices: Sequence[sympy.Expr] = [y, x]
        view: IRNode = operand.data
        while isinstance(view, BaseView):
            if isinstance(view, ReinterpretView):
                return
            indices = view.make_reindexer()(indices)
            view = view.data
        index = V.graph.sizevars.simplify_with_ranges(
            trial.make_indexer()(indices), ranges
        )
        if memory_order(index, [y, x], ranges, padded=True) is not None:
            return
        storage.freeze_layout_with_stride_order(
            list(reversed(range(len(storage.get_size()))))
        )
        return
    # A pointwise kernel can write its intermediate with aligned rows.
    # For gelu(x) @ w.T with x [336, 451], the product then sees
    #     buf0 = empty_strided_cuda((336, 451), (456, 1), torch.bfloat16)
    #     tmp0 = in0[tile_y, tile_r]
    # instead of staging each element of a 902-byte row separately.
    # Reshaping padded storage could turn the load into a gather. Only
    # a matrix or its permutation reads the same rows.
    if not (
        plan.row_alignment > 1
        and (
            plan.tile_loads
            if plan.tile is None
            else plan.direct_loads or plan.stage[1 if left else 0] is not None
        )
        and isinstance(operand.data, (StorageBox, PermuteView))
        and (operand.data is storage or operand.data.data is storage)
        and isinstance(storage.get_layout(), FlexibleLayout)
        and pw.get_read_names().issubset(V.graph.graph_inputs)
    ):
        return
    if len(pw.get_size()) < 2 or int(pw.get_size()[-1]) % plan.row_alignment == 0:
        return
    buffer = V.graph.try_get_buffer(storage.get_name())
    if not isinstance(buffer, ComputedBuffer):
        return
    origin = buffer.get_origin_node()
    if origin is None or origin.meta.get("dislike_padding"):
        return
    # If the peer loads directly, align the row and batch strides
    # without another copy, even when we expect fusion. For example,
    #     buf[z * 10240 + r * 319 + x]
    # leaves gaps between batches that prevent projection onto the
    # dot (memory_order). Aligned rows keep the projection possible
    # and help a separate dot even if there was no gap. Check every
    # outer stride: transpose(0, 1) can leave (319, 2560, 1).
    # Keep the usual decision for K-major weights: a batch gap
    # can still block fusion there, but changing order adds a transpose.
    if plan.direct_loads and len(pw.get_size()) > 2:
        trial = copy.copy(buffer)
        trial.decide_layout()
        strides = trial.get_stride()
        if strides[-1] == 1 and any(
            int(step) % plan.row_alignment for step in strides[:-1]
        ):
            align_matrix_rows(storage, plan.row_alignment)
            return
    # If the producer disappears, a copy of the opposite operand on
    # its own cannot enable paired TMA.
    if plan.tile is None or storing_seconds(buffer, plan.tile, left=left) < 0:
        align_matrix_rows(storage, plan.row_alignment)


def unpadded_product() -> bool:
    """Whether remove_matmul_padding dropped the copies of the dot being lowered."""
    node = V.graph.current_node
    return node is not None and bool(node.meta.get(UNPADDED))


def prologue_buffer(operand: IRNode) -> ComputedBuffer | None:
    """The pointwise buffer behind a dot operand that the scheduler can still
    move into the K loop."""
    # An earlier dot's epilogue is stored either way. The scheduler never
    # broadcasts a direct pad across the other operand's axis.
    if not isinstance(operand.maybe_get_layout(), FlexibleLayout):
        return None
    buffer = V.graph.try_get_buffer(operand.get_name())
    if (
        isinstance(buffer, ComputedBuffer)
        and isinstance(buffer.data, Pointwise)
        and not padded_operand(buffer.data)
        and "dot" not in dot_operand_reductions(buffer.data)
    ):
        return buffer
    return None


def only_read_by_product(buffer: ComputedBuffer) -> bool:
    """Whether the dot being lowered alone reads a buffer, through any views."""
    # Training returns w.bfloat16().T to the backward graph. The conversion
    # has one user there, and its transpose has two.
    node = buffer.get_origin_node()
    while node is not None and node is not V.graph.current_node:
        if len(node.users) != 1:
            return False
        (node,) = node.users
    return node is not None


def pending_strides(operand: IRNode) -> tuple[int, ...] | None:
    """The strides of a pointwise operand in a kernel of its own, once
    align_matrix_rows() has padded its rows."""
    buffer = prologue_buffer(operand)
    view = operand.data if isinstance(operand, TensorBox) else operand
    if buffer is None or not (
        isinstance(view, StorageBox)
        or (isinstance(view, PermuteView) and isinstance(view.data, StorageBox))
    ):
        return None
    trial = copy.copy(buffer)
    trial.decide_layout()
    strides = trial.get_stride()
    alignment = 16 // buffer.get_dtype().itemsize
    if strides[-1] == 1 and any(int(stride) % alignment for stride in strides[:-1]):
        strides = aligned_strides(trial, alignment) or strides
    if isinstance(view, PermuteView):
        strides = [strides[int(dim)] for dim in view.dims]
    return tuple(int(stride) for stride in strides)


def buffer_dims(operand: IRNode) -> list[int]:
    """The dims of the buffer behind a plain or permuted operand, in its order."""
    view = operand.data if isinstance(operand, TensorBox) else operand
    if isinstance(view, PermuteView):
        return [int(dim) for dim in view.dims]
    return list(range(len(view.get_size()))) if isinstance(view, StorageBox) else []


def storing_seconds(buffer: ComputedBuffer, tile: MatmulTile, *, left: bool) -> float:
    """Before lowering a dot, price the kernel of its pointwise operand less
    the work it saves in the K loop. If this is negative, the scheduler will
    store the operand."""
    rates = matmul_rates(buffer.get_dtype(), buffer.get_device_or_error())
    if rates is None:
        return math.inf
    transform = LoopTransform.of(buffer, tile, left=left)
    return transform.stored - transform.repeated(tile, rates)


def regroups_rows(node: torch.fx.Node, view: torch.fx.Node) -> bool:
    """Does the view only regroup whole rows of node, for any row pitch?

    F.linear of a [8, 512, 768] input computes [4096, 30522] and views it
    as [8, 512, 30522]. Rows 30528 apart stay rows 30528 apart:

        buf1 = empty_strided_cuda((4096, 30522), (30528, 1), torch.bfloat16)
        reinterpret_tensor(buf1, (8, 512, 30522), (15630336, 30528, 1), 0)

    Without padding the matmul stores rows of 61044 bytes, which no TMA
    store takes.
    """
    aten = torch.ops.aten
    rows, regrouped = node.meta.get("val"), view.meta.get("val")
    return (
        view.target
        in (aten.view.default, aten.reshape.default, aten._unsafe_view.default)
        and isinstance(rows, torch.Tensor)
        and isinstance(regrouped, torch.Tensor)
        and rows.dim() >= 1
        and regrouped.dim() >= 1
        and regrouped.shape[-1] == rows.shape[-1]
    )


def is_returned(node: torch.fx.Node) -> bool:
    """Is the node, or a view of it, an output of the graph?"""
    return any(
        user.op == "output" or (_is_view_op(user.target) and is_returned(user))
        for user in node.users
    )


def aligned_strides(matrix: IRNode, alignment: int) -> list[int] | None:
    """The strides of a matrix whose row pitch is a multiple of ``alignment``.

    Rows of 483 BF16 values get a pitch of 488. Inductor pads rows of more
    than 1024 values to 128 bytes itself:

        buf0 = empty_strided_cuda((2048, 50257), (50304, 1), torch.bfloat16)

    Keep that pitch. With 50264, every other row starts inside an L2 sector,
    and the store of each tile writes only parts of the sectors at its edges.
    None if the matrix needs no other pitch.
    """
    rows = list(map(int, matrix.get_size()))
    if len(rows) < 2 or rows[-1] % alignment == 0 or min(rows) <= 1:
        return None
    if (
        inductor_config.comprehensive_padding
        and rows[-1] > inductor_config.padding_stride_threshold
    ):
        alignment = max(alignment, get_align_for_dtype(matrix.get_dtype()))
    rows[-1] = -(-rows[-1] // alignment) * alignment
    return list(map(int, FlexibleLayout.contiguous_strides(rows)))


def align_matrix_rows(matrix: IRNode, alignment: int) -> None:
    """Choose a row pitch for an internal matrix, retaining its logical size."""
    if isinstance(matrix.maybe_get_layout(), FlexibleLayout) and (
        strides := aligned_strides(matrix, alignment)
    ):
        matrix.freeze_layout_with_exact_strides(strides)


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


def residual_plan(
    dot: SchedulerNode, rows: int, width: int, aux: MemoryDep, *, lone: bool = False
) -> MatmulPlan | None:
    """Plan a dense product and matrix input in the scheduler's axes."""
    ranges, reduction = dot.get_ranges()
    if (
        tuple(ranges) != (rows, width)
        or len(reduction) != 1
        or not isinstance(k := reduction[0], sympy.Integer)
    ):
        return None
    backend = _backend()
    if not (
        backend is not None
        and isinstance(dot.node, ComputedBuffer)
        and isinstance(dot.node.data, Reduction)
        and dot.node.data.src_dtype in (torch.bfloat16, torch.float16)
        and HelionChoices.matrix_operands(dot.node, dot._body)
        and len(dot.read_writes.reads) == 2
    ):
        return None
    # Prove the operand pitches in the loop body. A normalized
    # dependency can collapse b[x, r] to b[flat_index] after fusion.
    # A graph input may also have a nonzero storage offset.
    a = b = None
    body = dot._body
    if len(body.iter_vars) != 2:
        return None
    y, x = body.iter_vars
    (r,) = body.reduce_vars
    for load in body.memory_usage[MemoryUsageType.LOAD]:
        assert load.buffer_name is not None
        index = body.indexing_exprs[load.index_name]
        index = sympy.expand(index.replace(Identity, lambda arg: arg))
        axes = [v for v in (y, x, r) if index.has(v)]
        order = memory_order(
            index,
            axes,
            body.var_ranges,
            row_alignment=16 // dot.node.data.src_dtype.itemsize,
        )
        offset = storage_offset(V.graph.get_buffer(load.buffer_name))
        if order == [y, r]:
            a = ((int(index.coeff(y)), 1), offset)
        elif order == [x, r]:
            b = ((1, int(index.coeff(x))), offset)
        elif order == [r, x]:
            b = ((int(index.coeff(r)), 1), offset)
    if a is None or b is None:
        return None
    dtype = dot.node.data.src_dtype
    if V.graph.get_dtype(aux.name) != dtype:
        return None
    # Merge contiguous axes of e.g. r.view(rows, groups, -1)
    # without changing their order.
    # A packed matrix is often flattened to c0. A padded view
    # remains a row-strided load, e.g. 1025*c0 + c1 + 8.
    aux = aux.normalize()
    if tuple(aux.size) == (rows * width,):
        stride = sympy.Integer(width)
        offset = aux.index - sympy.sympify(aux.var_names[0])
    elif tuple(aux.size) == (rows, width):
        row, col = aux.var_names
        stride = aux.index.coeff(row)
        offset = aux.index - stride * row - col
    else:
        return None
    if not (
        isinstance(stride, sympy.Integer)
        and stride >= width
        and isinstance(offset, sympy.Integer)
    ):
        return None
    return backend.inductor_matmul_plan(
        _facts(
            dtype,
            dot.node.get_device_or_error(),
            m=rows,
            n=width,
            k=int(k),
            a_strides=a[0],
            b_strides=b[0],
            a_offset=a[1],
            b_offset=b[1],
            aux_stride=int(stride),
            aux_offset=storage_offset(V.graph.get_buffer(aux.name)) + int(offset),
            column_major_aux=lone
            and any(rows_on_x for rows_on_x, _ in dot_layouts(dot)),
        )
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


def prefer_plain_matmul(
    dot: SchedulerNode,
    rows: int,
    width: int,
    device: torch.device,
    *,
    producer: BaseSchedulerNode,
    residual: MemoryDep,
    pointwise: SchedulerNode,
    reduction: SchedulerNode,
) -> bool:
    """A full matrix load can block the swap of the operands.

    Ask about the plain store. For example, with the residual in the
    row kernel, the backend can instead write (b.T @ a.T).T:

        out0[tile_y, tile_x] = acc.to(torch.bfloat16)
        ...
        tmp2 = in0[tile_x, :].to(torch.float32) + in_out0[tile_x, :].to(torch.float32)
        in_out0[tile_x, :] = tmp2.to(torch.bfloat16)
    """
    partials = HelionChoices.matmul_reduction(
        [*OrderedSet([dot, producer]), pointwise, reduction]
    )
    # A column-major ring stages just one residual add and one store.
    # (a @ b + r) * 2 has the same two reads but a second epilogue step.
    plan = residual_plan(
        dot,
        rows,
        width,
        residual,
        lone=(
            producer is dot
            and not partials
            and pointwise._body.op_counts
            == {"load": 2, "add": 1, "store": 1, "output": 1}
            and len(dot.get_outputs()[0].users) == 1
            and len(pointwise.get_outputs()[0].users) == 2
        ),
    )
    if plan is None:
        return False
    if producer is not dot:
        # A paired swap requires a contiguous row vector. Outside
        # that model a matrix load need not prevent an operand swap.
        if plan.plain_store_macs is None:
            return False
        extra = [
            d
            for d in producer.read_writes.reads
            if d.name not in dot.get_buffer_names()
        ]
        if not (
            len(extra) == 1
            and isinstance(extra[0], MemoryDep)
            and tuple(extra[0].size) == (rows, width)
            and extra[0].index == extra[0].var_names[-1]
        ):
            return False
    if partials and HelionChoices.full_reduction_width(width):
        # A full row in the accumulator removes the second launch.
        return False
    # Keep backend swaps outside the pair model, including warp MMA.
    if plan.plain_store_macs is None or plan.tile is None:
        return plan.transpose
    return not staged_residual_wins(
        plan, V.graph.get_dtype(residual.name), device, partials=partials
    )


def staged_residual_wins(
    plan: MatmulPlan,
    dtype: torch.dtype,
    device: torch.device,
    *,
    partials: bool = False,
) -> bool:
    """Compare extra grid work with the transfers that staging avoids.

    Reading r in the row kernel needs a second store. In a multi-input
    dot, transposing instead exposes the load of r.T after the MMA.
    """
    tile = plan.tile
    if tile is None or plan.plain_store_macs is None:
        return False
    # Without even producer staging, r needs SIMT reads throughout.
    if not tile.aux_load:
        return False
    rates = matmul_rates(dtype, device)
    if rates is None:
        return True
    elements = tile.m * tile.n
    transfer = elements * tile.itemsize / rates.bandwidth
    saved = transfer
    cost = plan.plain_store_macs / rates.mma
    if not tile.aux_epilogue:
        # An edge CTA still transfers live bytes of r. Charge the
        # idle SM slots of the last wave against all active CTAs.
        active = tile.programs * tile.ctas
        idle = tile.waves * tile.sm_count - active
        cost += transfer * idle / active
    if partials:
        # The plain dot stores a @ b for the row kernel to read back.
        # Count both transfers when r can stream through the epilogue.
        # Otherwise the producer must supply r before that store, so
        # charge one exposed read against the saving.
        if tile.aux_epilogue:
            saved += transfer
        # Both paths reduce h once. The dot also reduces padded slots
        # and leaves SMs idle on the tail wave. The fold replaces the
        # row launch but adds a write and read of each fp32 partial:
        #     ws[tile_y, tile_x.id] = torch.sum(tmp5, -1)
        #     tmp0 = in0[tile_x, :]  # partials for the fold
        slots = tile.waves * tile.sm_count * tile.bm * tile.bn // tile.ctas
        cost += (slots - elements) / rates.scalar
        parts = tile.m * -(-tile.n // tile.bn)
        cost += 2 * parts * torch.float32.itemsize / rates.bandwidth
    return cost <= saved


def reduce_matmul_side_output(
    scheduler: Scheduler,
    pointwise: BaseSchedulerNode,
    reduction: BaseSchedulerNode | OutputNode,
) -> bool:
    """Whether to break a fusion tie in favor of the row reduction.

    For h = a @ b + r, return h, h.float().square().mean(-1), either pair
    shares a full matrix. If the dot needs a plain store to use the
    planned tile, load r when computing the row statistics:

        out0[tile_y, tile_x] = acc.to(torch.bfloat16)
        ...
        tmp0 = in0[tile_x, :].to(torch.float32)
        tmp1 = in_out0[tile_x, :].to(torch.float32)
        tmp2 = tmp0 + tmp1
        in_out0[tile_x, :] = tmp2.to(torch.bfloat16)
        tmp3 = tmp2 * tmp2
        tmp4 = torch.sum(tmp3, -1)

    A broadcast bias needs no full-matrix load. Leave it with the dot.

    Limit this to implicit bfloat16 arithmetic. As in Inductor, tmp3
    reads the float32 sum, skipping a bfloat16 rounding step. For fp16,
    tmp2 = 65504 + 32 would store inf but square to a finite value.
    Keep explicit cast boundaries and unequal memory scores unchanged.
    """
    if not (
        inductor_config.cuda_backend == "helion"
        and isinstance(pointwise, SchedulerNode)
        and isinstance(pointwise.node, ComputedBuffer)
        and pointwise.node.get_dtype() == torch.bfloat16
        and not pointwise._body.op_counts["to_dtype"]
        and not pointwise.is_reduction()
        and not pointwise.has_aliasing_or_mutation()
        and not masked_loads(pointwise)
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
        and rows > 0
        and width > 0
        and MixOrderReduction.is_contiguous_node(reduction)
    ):
        return False
    (write,) = pointwise.read_writes.writes
    (output,) = pointwise.get_outputs()
    if not isinstance(write, MemoryDep) or not any(
        isinstance(user.node, OutputNode) for user in output.users
    ):
        return False
    # In y = h * rsqrt(mean(h * h)), both the multiply and the
    # reduction can read tmp2 above. A reader of h[:, ::2] or h.T
    # would need a separate load of the rounded store.
    for user in output.users:
        reader = user.node
        if isinstance(reader, OutputNode):
            continue
        if (
            not isinstance(reader, SchedulerNode)
            or not isinstance(reader.node, ComputedBuffer)
            or reader.is_native_matmul()
            or reader.has_aliasing_or_mutation()
            or reader.group not in (pointwise.group, reduction.group)
            or [d for d in reader.read_writes.reads if d.name == write.name] != [write]
        ):
            return False

    for dep in pointwise.unmet_dependencies:
        if not isinstance(dep, MemoryDep) or dep not in pointwise.read_writes.reads:
            continue
        producer = scheduler.name_to_buf[dep.name].defining_op
        assert producer is not None
        dot = rounded_dot(producer) or producer
        if not is_native_matmul(dot):
            continue
        # The product may have padding between rows. A packed write
        # can normalize to one dimension. Reading the product as it
        # was written still gives the same logical element:
        #     tmp0 = in0[tile_x, :]  # stride (padded_width, 1)
        #     tmp1 = in1[tile_x, :]  # stride (width, 1)
        #     out0[tile_x, :] = (tmp0 + tmp1).to(torch.bfloat16)
        if dep.index != write.index and not (
            isinstance(producer, SchedulerNode)
            and isinstance(producer.node, ComputedBuffer)
            and dep in producer.read_writes.writes
            and dep.size == (rows, width)
            and (
                write.size == (rows, width)
                or (write.size == (rows * width,) and write.index == write.var_names[0])
            )
            and matrix_rows(producer.node)
        ):
            continue
        # h = dot + r + s can share the row kernel when either
        # matrix alone makes a plain dot store preferable:
        #     tmp2 = in0[tile_x, :] + in1[tile_x, :]
        #     tmp3 = tmp2 + in2[tile_x, :]
        for residual in pointwise.read_writes.reads:
            if (
                isinstance(residual, MemoryDep)
                and residual.name != dep.name
                and residual.index == write.index
                and prefer_plain_matmul(
                    dot,
                    int(rows),
                    int(width),
                    device,
                    producer=producer,
                    residual=residual,
                    pointwise=pointwise,
                    reduction=reduction,
                )
            ):
                return True
    return False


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
    dot = next(
        (
            sn.node
            for sn in consumer.get_nodes()
            if isinstance(sn.node, ComputedBuffer)
            and is_native_matmul(sn)
            and write.name in sn.used_buffer_names()
        ),
        None,
    )
    if dot is None:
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
    padded = store_order is None
    if store_order is None:
        # A row-aligned tensor still maps stores to loads exactly:
        #     out0[y, r] -> in0[y, r]  (both 456 * y + r).
        # A reshape of padded rows cannot be decomposed by logical size.
        store_order = memory_order(store, original, body.var_ranges, padded=True)
        read_order = memory_order(read.index, used, read.ranges, padded=True)
        if store_order is None or read_order is None:
            return 0
        order = read_order
    dims = [read.ranges[v] for v in order]
    if sympy_product(dims) != producer.group[1][0]:
        return 0
    perm = [order.index(v) if v in order else len(order) for v in read.var_names]
    # For A with N=1 (or B with M=1), the dot has no broadcast axis.
    axis = perm.index(len(order)) if len(order) < len(perm) else None
    original_body = body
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
        producer.expand_dimension_for_pointwise_node(axis, int(read.size[axis]))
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
        if padded:
            producer.restore_loop_state(state)
            return 0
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
    if not fuse_repeated_operand(
        producer.node.data, read, axis, original_body, dot, producer._body, consumer
    ):
        producer.restore_loop_state(state)
        return 0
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


def _index_value(expr: sympy.Basic, loops: dict[object, Any]) -> Any:  # noqa: ANN401
    """An index of a view (sums, products, a // b and a // b % c) on tensors
    of loop coordinates."""
    if isinstance(expr, sympy.Integer):
        return int(expr)
    if isinstance(expr, sympy.Symbol):
        return loops[expr]
    args = [_index_value(arg, loops) for arg in expr.args]
    if expr.is_Add:
        return sum(args)
    if expr.is_Mul:
        return math.prod(args)
    assert isinstance(expr, (FloorDiv, ModularIndexing))
    quotient = args[0] // args[1]
    return quotient if isinstance(expr, FloorDiv) else quotient % args[2]


def _is_static_view(dep: MemoryDep) -> bool:
    return (
        all(isinstance(size, (int, sympy.Integer)) for size in dep.size)
        and dep.index.free_symbols <= {*dep.var_names}
        and all(
            isinstance(function, (FloorDiv, ModularIndexing))
            for function in dep.index.atoms(sympy.Function)
        )
    )


def _affine_strides(dep: MemoryDep) -> list[int] | None:
    strides = [dep.index.coeff(var) for var in dep.var_names]
    rest = dep.index - sum(  # pyrefly: ignore [unsupported-operation]
        stride * var for stride, var in zip(strides, dep.var_names, strict=True)
    )
    if rest != 0 or not all(stride.is_Integer and stride > 0 for stride in strides):
        return None
    return [int(stride) for stride in strides]


@functools.lru_cache(maxsize=1024)
def _writes_from_tile(
    backend: str,
    facts: MatmulFacts,
    rows_on_x: bool,
    dtype: torch.dtype,
    product: MemoryDep,
    path: tuple[tuple[MemoryDep, MemoryDep], ...],
) -> bool:
    """Can the backend store acc[y, x] where the nodes of path, each a read
    of its producer and a write, put that element of the product?"""
    m, n = facts.m, facts.n
    assert m is not None and n is not None

    def element(dep: MemoryDep, flat: torch.Tensor) -> torch.Tensor:
        loops = torch.unravel_index(flat, tuple(map(int, dep.size)))
        return _index_value(dep.index, dict(zip(dep.var_names, loops, strict=True)))

    def iteration(read: MemoryDep, at: torch.Tensor) -> torch.Tensor:
        # The loops [20, 1500, 64] of a copy read 64 * h + 1280 * s + d.
        # Element 1400 is their iteration (h, s, d) = (1, 1, 56).
        strides = _affine_strides(read)
        assert strides is not None
        flat = torch.zeros_like(at)
        for axis in sorted(range(len(strides)), key=strides.__getitem__, reverse=True):
            inner = math.prod(map(int, read.size[axis + 1 :]))
            flat = flat + at // strides[axis] * inner
            at = at % strides[axis]
        return flat

    def addresses(*tile: torch.Tensor) -> torch.Tensor:
        # The dot's loops walk its rows, or its columns where lowering
        # wrote a @ b as (b.T @ a.T).T.
        y, x = tile[-2][:, None], tile[-1]
        flat = x * m + y if rows_on_x else y * n + x
        if len(tile) == 3:
            flat = flat + tile[0][:, None, None] * (m * n)
        at = element(product, flat)
        for read, write in path:
            at = element(write, iteration(read, at))
        return at

    return get_backend(backend).supports_matmul_store(facts, addresses, dtype)


def unsupported_dot_view(nodes: Sequence[BaseSchedulerNode]) -> bool:
    """Would fusing a view or permute of a product take its tile store?

    A copy q = (x @ w).view(b, s, h, d).transpose(1, 2).contiguous() shares
    all its data with the product. Fused, the kernel stores

        out0[d * (y % s) + s * d * (x // d) + n * s * (y // s) + x % d] = acc

    CuTe writes it from a tile only if whole store boxes fit in the runs of s
    rows and d columns. For s = 77 none does. The kernel then computes acc
    with thread loops. Keep out0[tile_y, tile_x] = acc and copy it in a
    second kernel, as for a bias that the tile store cannot add there.
    """
    dots = [node for node in nodes if is_native_matmul(node)]
    if not dots:
        return False
    names = OrderedSet(node.get_name() for node in nodes)
    products = OrderedSet(node.get_name() for node in dots)
    writers = {name: node for node in nodes for name in node.get_buffer_names()}

    def path_from_dot(
        node: SchedulerNode,
    ) -> tuple[SchedulerNode, MemoryDep, list[tuple[MemoryDep, MemoryDep]]] | None:
        (write, *others) = node.read_writes.writes
        if others or not isinstance(write, MemoryDep) or not _is_static_view(write):
            return None
        if is_native_matmul(node):
            return node, write, []
        for read in node.read_writes.reads:
            producer = writers.get(read.name)
            if (
                isinstance(read, MemoryDep)
                and isinstance(producer, SchedulerNode)
                # A reduction is no copy: y == y.amax() reads one element of
                # the maximum at every element of the product.
                and (
                    is_native_matmul(producer)
                    or (not producer.is_reduction() and products & producer.ancestors)
                )
                and _is_static_view(read)
                and _affine_strides(read) is not None
                and (source := path_from_dot(producer)) is not None
            ):
                dot, product, path = source
                return dot, product, [*path, (read, write)]
        return None

    for node in nodes:
        if (
            not isinstance(node, SchedulerNode)
            or not isinstance(node.node, ComputedBuffer)
            or node.is_reduction()
            or node.group[1] != (dots[0].group[1][0], 1)
            or not products & node.ancestors
            or all(
                node.scheduler.can_buffer_be_removed_through_fusion(name, names)
                for name in node.get_buffer_names()
            )
            or (source := path_from_dot(node)) is None
        ):
            continue
        dot, product, path = source
        sizes, depth = dot.get_ranges()
        if len(sizes) < 2 or not all(
            isinstance(size, (int, sympy.Integer)) for size in (*sizes, *depth)
        ):
            continue
        ((rows_on_x, _),) = dot_layouts(dot)
        *batch, m, n = map(int, sizes)
        if rows_on_x:
            m, n = n, m
        loads = {
            read.name
            for sn in nodes
            if isinstance(sn, SchedulerNode)
            and not is_native_matmul(sn)
            and (sn is node or sn.get_name() in node.ancestors)
            for read in sn.read_writes.reads
        }
        assert isinstance(dot.node, ComputedBuffer)
        assert isinstance(dot.node.data, Reduction)
        facts = _facts(
            dot.node.data.src_dtype,
            dot.node.get_device_or_error(),
            dot.node.data.dtype,
            rank=3 if batch else 2,
            batch=math.prod(batch) if batch else None,
            m=m,
            n=n,
            k=int(sympy_product(depth)),
            products_per_loop=(len(dots),),
            epilogue_load=not loads <= writers.keys(),
        )
        # The answer does not depend on the names of the buffers.
        if not _writes_from_tile(
            config.backend,
            facts,
            rows_on_x,
            node.node.get_dtype(),
            dataclasses.replace(product, name=""),
            tuple(
                (
                    dataclasses.replace(read, name=""),
                    dataclasses.replace(write, name=""),
                )
                for read, write in path
            ),
        ):
            return True
    return False


def unsupported_stores_beside_dot(nodes: Sequence[BaseSchedulerNode]) -> bool:
    """Would fusing a store of other elements take the tile of a product?

    y = x @ w and y[:, None] * g[:, None] of [128, K, 512] have as many elements
    as the loops of the product. Inductor fuses the two:

        for tile_y, tile_x in hl.tile([128, 512]):
            for tile_r in hl.tile(512):
                acc = torch.addmm(acc, tmp0, tmp1)
            out0[tile_y, tile_x] = acc.to(torch.bfloat16)
            for tile_r in hl.tile(512):
                out1[tile_y, tile_r, tile_x] = ...

    CuTe stores out0 from the tile of its tcgen05 pipeline, which runs the
    rest of the body once per thread. No configuration can write out1 there.
    """
    dots = [node for node in nodes if is_native_matmul(node)]
    if not dots:
        return False
    numel, k = cast("tuple[sympy.Expr, sympy.Expr]", dots[0].group[1])
    names = OrderedSet(node.get_name() for node in nodes)
    products = OrderedSet(node.get_name() for node in dots)
    operands = {name for dot in dots for name in dot.ancestors}
    tile = beside = epilogue = False
    for node in nodes:
        if not isinstance(node, SchedulerNode) or node.get_name() in operands:
            continue
        stored = not all(
            node.scheduler.can_buffer_be_removed_through_fusion(name, names)
            for name in node.get_buffer_names()
        )
        of_product = bool(products & node.ancestors)
        if is_native_matmul(node):
            tile |= stored
        elif node.group[1] == (numel, 1):
            epilogue = True
            tile |= stored and of_product
        # pyrefly: ignore [unsupported-operation]
        elif node.group[1] == (numel * k, 1) and stored:
            # x @ w.T, x[:, None] * w stores its second output in the loop of
            # the product (HelionScheduling.generate_node_schedule). Threads
            # then compute the product too, and may store anything.
            if not (epilogue or of_product):
                return False
            beside = True
    if not (tile and beside) or not all(
        isinstance(size, (int, sympy.Integer)) for size in (numel, k)
    ):
        return False
    product = dots[0].node
    assert isinstance(product, ComputedBuffer) and isinstance(product.data, Reduction)
    *batch, m, n = map(int, product.get_size())
    facts = _facts(
        product.data.src_dtype,
        product.get_device_or_error(),
        product.data.dtype,
        rank=3 if batch else 2,
        batch=math.prod(batch) if batch else None,
        m=m,
        n=n,
        k=int(k),
    )
    if get_backend(config.backend).supports_stores_beside_matmul(facts):
        return False
    # Inductor reads a short K whole, up to 1024 elements where every access
    # is contiguous. tcgen05 does not take that product:
    #     tmp2 = torch.mm(in0[tile_y, :], in1[:, tile_x])
    #     out1[tile_y, :, tile_x] = ...
    contiguous = all(
        isinstance(dep, MemoryDep) and dep.normalize().is_contiguous()
        for dep in dots[0].read_writes.reads_and_writes()
    )
    return int(k) > (1024 if contiguous else 64) or dot_keeps_k_loop(
        SIMDKernelFeatures([*dots], numel, k)
    )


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


def reduces_matrix_axis(node: torch.fx.Node, axes: Sequence[tuple[int, int]]) -> bool:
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
    if sorted(pair for pair in layout if pair[0] != 1) == expected:
        return True
    kept = []
    step = 0
    extent = 1
    for i, (size, stride) in enumerate(layout):
        if size == 1:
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
        if native and config.backend == "cute" and not self.sums_matmul(mat1, mat2):
            # Expose competing placements to fusion (realize_dot_operand).
            # A retained pad aligns the rows. For a @ b with row-major
            # b [528, 483], the dot reads the padded buffer directly:
            #     for tile_y, tile_x in hl.tile([528, 488]):
            #         tmp5 = hl.load(in0, [tile_y, tile_x], extra_mask=tmp4).to(torch.float32)
            #         ...
            #         out0[tile_y, tile_x] = tmp13.to(torch.bfloat16)
            #     # in the dot
            #         tmp1 = in1[tile_r, tile_x]
            #         acc = torch.addmm(acc, tmp0, tmp1)
            # Inlining the masked load would recompute the pad at each
            # tile_y and lose the aligned input to the tensor core dot.
            pending = [mat.maybe_get_layout() is None for mat in (mat1, mat2)]
            realized = [realize_dot_operand(mat) for mat in (mat1, mat2)]
            for i, operand in enumerate((mat1, mat2)):
                pointwise = realized[i]
                other = (mat2, mat1)[i]
                if pointwise is None or other.maybe_get_layout() is None:
                    continue
                # In relu(x) @ (w * s) both operands can get a kernel. Each
                # asks for aligned rows as if the other already had them:
                #     buf0 = empty_strided_cuda((5, 84, 288), (24192, 288, 1), ...)
                #     buf1 = empty_strided_cuda((5, 288, 2106), (608256, 2112, 1), ...)
                # TMA cannot load rows of 2106 elements, and a batch has no
                # aligned copy to fall back on.
                plan = self._plan(
                    mat1, mat2, (1 - i,), aligned_peer=True, stored_peer=all(pending)
                )
                arrange_dot_operand(
                    cast("TensorBox", operand), *pointwise, plan=plan, left=i == 0
                )
        return native

    def sums_matmul(self, mat1: IRNode, mat2: IRNode) -> bool:
        """Whether mat1 @ mat2 has one row or column and becomes a sum over K.

        A quantized weight stays with the dot, which decodes it in warps of its
        own. A sum reads int8 elements one by one: 37.6 us on GB300 instead of
        8.4 for x @ (w.to(x.dtype) * s) with an int8 w of [4096, 4096]."""
        m, k = mat1.get_size()[-2:]
        return (
            config.backend == "cute"
            and k != 1
            and (m == 1 or mat2.get_size()[-1] == 1)
            and native_matmul_enabled()
            and python_wrapper()
            and mat1.get_dtype() in MATMUL_DTYPES
            and static_layout(mat1)
            and static_layout(mat2)
            and not (reads_quantized(mat1) or reads_quantized(mat2))
        )

    @staticmethod
    def direct_matmul_loads(
        a: torch.Tensor, b: torch.Tensor, *, require_k_loop: bool = True
    ) -> bool:
        """Ask the backend about a pair of unpadded FX operands.

        Without require_k_loop, test just the row layouts, including
        those of small products that the backend reads in one block.
        """
        plan = HelionChoices.matmul_load_plan(a, b)
        return plan.direct_loads and (not require_k_loop or plan.keep_k_loop)

    @staticmethod
    def matmul_load_plan(
        a: torch.Tensor, b: torch.Tensor, *, padding_split_k: bool | None = None
    ) -> MatmulPlan:
        """Ask the backend about a pair of FX operands."""
        backend = _backend()
        if backend is None or a.device.type != "cuda":
            return MatmulPlan()
        for t in (a, b):
            if not all(
                isinstance(d, int) for d in (*t.shape, *t.stride(), t.storage_offset())
            ):
                return MatmulPlan()
        *batch, m, k = a.shape
        n = b.shape[-1]
        if min(m, n, k) <= 1 or k != b.shape[-2]:
            return MatmulPlan()
        facts = _facts(
            a.dtype,
            a.device,
            rank=a.ndim,
            batch=batch[0] if batch else None,
            padding_split_k=padding_split_k,
            m=m,
            n=n,
            k=k,
            a_strides=a.stride(),
            b_strides=b.stride(),
            a_offset=a.storage_offset(),
            b_offset=b.storage_offset(),
        )
        return backend.inductor_matmul_plan(facts)

    @staticmethod
    def _plan(
        mat1: IRNode,
        mat2: IRNode | None = None,
        operands: Sequence[int] = (),
        *,
        aligned_peer: bool = False,
        for_transpose: bool = False,
        stored_peer: bool = False,
    ) -> MatmulPlan:
        """The backend's plan for mat1 @ mat2 (torch.bmm at rank 3). Without mat2
        it reads mat1's dtype and device only; with it, the sizes, which
        static_layout() proved constant, and the strides and storage offsets of
        `operands` (0: mat1, 1: mat2), whose layouts the caller has. With
        `stored_peer`, a pointwise one counts as stored (pending_strides())."""
        backend = _backend()
        if backend is None:
            return MatmulPlan()
        sizes: dict[str, Any] = {}
        # Time added by storing the pointwise operands of a transposed dot.
        stored: float | None = None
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
                if stored_peer and (steps := pending_strides(mat)) is not None:
                    sizes["ab"[operand] + "_strides"] = steps
                    sizes["ab"[operand] + "_offset"] = 0
                    continue
                # BaseView.get_layout() describes the source. A reshape
                # of contiguous [B, M, K] feeds flatten(0, 1) @ w with
                # strides [K, 1], not [M*K, K, 1]. SliceView inherits View
                # but can change the offset or step.
                view = mat.data if isinstance(mat, TensorBox) else mat
                # Only orientation can use an inferred stride. For
                # example, staging [M, 1001] would ask a View for
                # get_stride() and raise NotImplementedError.
                #
                # The padded copy also hid a reshape of a reshape. Attention
                # merges its heads into [1, S, H * D], and the linear layer
                # flattens that again. Checking only the first view would
                # leave [129, 16384] @ [16384, 7168] as written, on single
                # CTAs, once its pad is dropped.
                source = view
                if type(view) is View:
                    source = view.data
                    while type(source) is View and unpadded_product():
                        source = source.data
                if (
                    for_transpose
                    and source is not view
                    and is_contiguous_storage_and_layout(source)
                ):
                    strides = FlexibleLayout.contiguous_strides(
                        [int(size) for size in view.get_size()]
                    )
                elif isinstance(view, BaseView) and not isinstance(
                    view, ReinterpretView
                ):
                    return MatmulPlan()
                else:
                    strides = mat.get_layout().stride
                # A prologue on a graph input can disappear into the dot.
                # Its tentative strides are no basis for transposing
                # gelu(a) @ b into b.T @ gelu(a).T.
                #
                # pad(gelu(a)) has fixed strides. Once the pad is dropped,
                # compare the dot as written with a transpose that reads a
                # stored gelu. For a [129, 8192] and b [8192, 4096] this is
                #     for tile_y, tile_x in hl.tile([129, 4096]):
                # on single CTAs (23.2 us for FP16 on GB300) against
                #     for tile_y, tile_x in hl.tile([4096, 129]):
                # on pairs of CTAs (15.5 us).
                buf = prologue_buffer(mat)
                if buf is not None:
                    tile = None
                    if for_transpose and not batch and unpadded_product():
                        tile = HelionChoices._plan(mat1, mat2).tile
                    if tile is None:
                        return MatmulPlan()
                    seconds = storing_seconds(buf, tile, left=operand == 0)
                    stored = (stored or 0.0) + max(seconds, 0.0)
                    trial = copy.copy(buf)
                    trial.decide_layout()
                    if not isinstance(view, BaseView):
                        strides = trial.get_stride()
                    elif not trial.get_layout().is_contiguous():
                        return MatmulPlan()
                name = "ab"[operand]
                sizes[f"{name}_strides"] = tuple(int(stride) for stride in strides)
                sizes[f"{name}_offset"] = storage_offset(mat)
        facts = _facts(
            mat1.get_dtype(),
            mat1.get_device_or_error(),
            aligned_peer=aligned_peer,
            **sizes,
        )
        plan = backend.inductor_matmul_plan(facts)
        if stored is not None:
            # Transpose only if this saves more than the producer costs.
            # Without a predicted time, e.g. for the rule on short M, the
            # transpose can lose: gelu(a) @ b.T with a [35, 1776] and
            # b [16256, 1776] took 16.2 us instead of 15.5 us on GB300.
            rates = matmul_rates(mat1.get_dtype(), mat1.get_device_or_error())
            macs = plan.transpose_macs
            if rates is None or macs is None or macs / rates.mma <= stored:
                return MatmulPlan()
        return plan

    def realize_addmm_bias(self, bias: IRNode, mat1: IRNode, mat2: IRNode) -> None:
        """Price packing a concatenation against reading its inputs in the dot."""
        if not isinstance(bias, TensorBox):
            return
        pointwise = _pointwise_storage(bias)
        if pointwise is None:
            return
        storage, pw = pointwise
        ops = pw.inner_fn_opcount().used_ops
        if "index_expr" not in ops:
            return
        # Packing turns the two column loops of addmm(cat([l, r]), a, b)
        # or the two masked loads of baddbmm into one bias[tile_x].
        # Keep that native loop for direct tile loads and alignment copies.
        # With scalar input copies, price the generic collective instead.
        # Only inline already rounded pieces. A pad or an arithmetic
        # expression like cat([l + r, zeros]) keeps its buffer.
        if (
            "masked" in ops
            and not padded_operand(pw)
            and isinstance(pw.get_numel(), (int, sympy.Integer))
            and ops <= {"index_expr", "constant", "ge", "lt", "masked", "load", "where"}
            and mat1.maybe_get_layout() is not None
            and mat2.maybe_get_layout() is not None
            # _plan reads every stride. A unit batch can have a symbolic one.
            and (len(mat1.get_size()) == 2 or mat1.get_size()[0] != 1)
        ):
            plan = self._plan(mat1, mat2, (0, 1))
            tile = plan.tile
            if (
                tile is not None
                and not plan.direct_loads
                and plan.stage == (None, None)
            ):
                rates = matmul_rates(mat1.get_dtype(), mat1.get_device_or_error())
                if (
                    rates is not None
                    and not splitting_products_pays(
                        dataclasses.replace(tile, rates=rates),
                        separated=((tile.bm, tile.bn),),
                        elements=int(pw.get_numel()),
                    )
                    and exact_bias_fills(pw)
                ):
                    return
        storage.realize()

    def leave_addmm_bias(self, bias: IRNode, mat1: IRNode, mat2: IRNode) -> bool:
        """Whether the kernel after this product should add the bias
        (place_transforms()). The scheduler then keeps the two apart."""
        source = _pointwise_storage(bias) if isinstance(bias, TensorBox) else None
        if source is not None and not source[1].get_read_names():
            return False
        *batch, m, k = map(int, mat1.get_size())
        n = int(mat2.get_size()[-1])
        dtype, device = mat1.get_dtype(), mat1.get_device_or_error()
        rates = matmul_rates(dtype, device)
        ask = functools.partial(
            _matmul_plan, m, n, k, dtype, device, batch=math.prod(batch)
        )
        tile = ask().tile
        if rates is None or tile is None:
            return False
        meta = V.graph.current_node.meta
        stored = meta.get(STORED_OPERANDS, ())
        a, b = buffers = [
            buffer
            if (buffer := prologue_buffer(operand)) is not None
            and buffer.get_name() not in stored
            and only_read_by_product(buffer)
            else None
            for operand in (mat1, mat2)
        ]
        left = None if a is None else LoopTransform.of(a, tile, left=True)
        right = None if b is None else LoopTransform.of(b, tile, left=False)
        if left is not None:
            left = left.over(buffer_dims(mat1)[-2:])
        if right is not None:
            right = right.over(buffer_dims(mat2)[:-3:-1])
        product_bytes = tile.batch * m * n * torch.float32.itemsize
        placed = place_transforms(
            ask, rates, (left, right), rates.split_seconds(product_bytes)
        )
        if placed is None or placed.epilogue:
            return False
        meta[PLAIN_OUTPUT] = frozenset(
            buffer.get_name()
            for buffer, chosen in zip(buffers, placed.inline, strict=True)
            if buffer is not None and chosen
        )
        return True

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
        if not self._plan(mat1, mat2, (0, 1), for_transpose=True).transpose:
            return False
        # The transpose was chosen for a dot that reads stored operands.
        # Keep the scheduler from asking again with the tile of the new
        # shape. For x.relu() @ w.T with x [129, 8192] and w [4096, 8192]
        # it would then move the relu into the K loop,
        #     for tile_y, tile_x in hl.tile([4096, 129]):
        #         tmp0 = in0[tile_r, tile_x].to(torch.float32)
        #         tmp1 = torch.relu(tmp0)
        #         acc = torch.addmm(acc, tmp2, tmp1.to(torch.float16))
        # and take 31.3 us on GB300 instead of 18.7 us with a stored relu.
        stored = [m.get_name() for m in (mat1, mat2) if prologue_buffer(m)]
        if stored:
            V.graph.current_node.meta[STORED_OPERANDS] = frozenset(stored)
        return True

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
        return self._plan(mat1, mat2, (0, 1), for_transpose=True).transpose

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
        """Whether the backend may copy or stage operands of a matmul of mat1,
        or transpose it as a bmm (MatmulPlan.may_rewrite). Reads no layout
        and realizes nothing."""
        return (
            mat1.get_device_or_error().type == "cuda"
            and inductor_config.cuda_backend == "helion"
            and HelionChoices._plan(mat1).may_rewrite
        )

    def _rewritable(self, mat1: IRNode, mat2: IRNode) -> bool:
        """may_rewrite(), then use_native_matmul(), which may realize a
        computed operand."""
        return self.may_rewrite(mat1) and self.use_native_matmul(mat1, mat2)

    def matmul_output_alignment(self, mat1: IRNode, mat2: IRNode) -> int:
        """Choose the pitch only for a private, unaliased dot result.

        For a BF16 linear followed by statistics, both kernels index
        h[y, x] over 483 columns. A 488-element row pitch lets the
        first kernel issue a TMA store without computing extra columns.
        Views and graph outputs retain Inductor's layout constraints.
        """
        if not self._rewritable(mat1, mat2):
            return 1
        plan = self._plan(mat1, mat2)
        alignment = plan.row_alignment
        node = V.graph.current_node
        if (
            plan.tile is None
            or int(mat2.get_size()[-1]) % alignment == 0
            or node.meta.get("dislike_padding")
            # F.linear(x, w, b) returns a view of its product. With a pitch of
            # 30528 for 30522 columns, .view(-1) fails on what the caller gets.
            or is_returned(node)
            or any(
                _is_view_op(user.target) and not regroups_rows(node, user)
                for user in node.users
            )
        ):
            return 1
        return alignment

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
        plan = self._plan(mat1, mat2, (operand,))
        stage = plan.stage[operand]
        if stage is not None or plan.tile is None or plan.row_alignment == 1:
            return stage
        # A private pointwise result can supply one aligned input at
        # no extra copy cost. A second unaligned operand would leave
        # both inputs on the scalar loading path.
        other = (mat2, mat1)[operand]
        if (
            other.maybe_get_layout() is None
            or not isinstance(
                peer := V.graph.try_get_buffer(other.get_name()), ComputedBuffer
            )
            or not isinstance(peer.data, Pointwise)
            # A lowering-inserted staging copy has no source op.
            # Never use that copy to demand another for a plain dot.
            or peer.get_origin_node() is None
            or isinstance(peer.layout, FlexibleLayout)
            or len(peer.get_size()) != 2
            # The physical rows can run along M or N as well as K.
            or int(peer.get_size()[-1]) % plan.row_alignment == 0
            or peer.get_stride()[-1] != 1
            or int(peer.get_stride()[-2]) % plan.row_alignment
        ):
            return stage
        return self._plan(mat1, mat2, (operand,), aligned_peer=True).stage[operand]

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
        online-softmax rdim of up to PERSISTENT_SOFTMAX_RDIM, and a Welford rdim
        of up to PERSISTENT_WELFORD_RDIM, is one block all the same in a kernel
        that reads each rdim again after it (rereads_rdim()), which the
        autotuner can keep in registers across those passes. Both kernels of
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
                    ) and rereads_rdim(features, reduction_type):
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
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or not isinstance(reader, SchedulerNode)
            or not isinstance(reader.node, ComputedBuffer)
            or (shared and len(reader.get_ranges()[0]) <= 2)
            or reader.has_aliasing_or_mutation()
        ):
            return shared
        dot = producer.get_nodes()[0]
        if (
            not is_native_matmul(dot)
            or not (producer.get_buffer_names() & reader.read_writes.buffer_names())
            or len(dot.get_ranges()[0]) != 2
        ):
            return shared
        sizes = dot.get_ranges()[0]
        iters, reductions = reader.get_ranges()
        if sympy_product([*iters, *reductions]) != sympy_product(sizes):
            return shared
        if isinstance(reader.node.data, Pointwise) and len(iters) > 2:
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
            reader.node.get_reduction_type() in ("sum", "max")
            and len(reductions) > 1
            and len(iters) == 1
            and iters[0] in sizes
        ):
            state = reader.snapshot_loop_state()
            # merge_loops normally runs after fusion. During a trial
            # tell Inductor to restore [N // 32, 32] if a later check
            # rejects the fused [N] read.
            reader._before_loop_state_mutation()
            reader.merge_loops()
            reader.refresh_dependencies(normalize=False, need_clear_tiling_cache=True)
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
    def align_matmul_reduction(
        producer: BaseSchedulerNode, reader: BaseSchedulerNode
    ) -> int:
        """Give Inductor's loop matcher the reduction's read as the desired
        order. For (a @ b).sum(0), the dot writes N*i+j while the sum reads
        i+N*r. Reorder the dot's iteration loops together with any pointwise
        epilogue. Inductor normally skips two reductions here, but the dot
        reduces K, independent of both M and N.
        """
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or not isinstance(reader, SchedulerNode)
            or not isinstance(reader.node, ComputedBuffer)
            or reader.node.get_reduction_type() not in ("sum", "max")
            or len(reader.read_writes.reads) != 1
        ):
            return 0
        parts = producer.get_nodes()
        if (
            not isinstance(producer, (SchedulerNode, FusedSchedulerNode))
            or not is_native_matmul(parts[0])
            or any(
                not isinstance(sn, SchedulerNode)
                or not isinstance(sn.node, ComputedBuffer)
                or sn.is_reduction()
                for sn in parts[1:]
            )
        ):
            return 0
        (read,) = reader.read_writes.reads
        if not isinstance(read, MemoryDep):
            return 0
        for write in producer.read_writes.writes:
            if (
                isinstance(write, MemoryDep)
                and write.name == read.name
                and write != read
                and producer.reorder_loops_by_dep_pair(write, read)
            ):
                if HelionChoices.matmul_reduction([*parts, reader]):
                    return producer.scheduler.score_fusion_memory(producer, reader)
                break
        return 0

    @staticmethod
    def reduces_matrix_rows(dot: SchedulerNode) -> bool:
        assert isinstance(dot.node, ComputedBuffer)
        rows_on_x = any(rows for rows, _ in dot_layouts(dot))
        return rows_on_x != dot.node.get_layout().is_transposed()

    @staticmethod
    def full_reduction_width(n: int) -> bool:
        # Keep the last axis in one accumulator for
        #   acc = torch.addmm(acc, a[tile_x, tile_r], b[tile_r, :])
        return 32 <= n <= 128 and next_power_of_2(n) == n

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
    def matmul_reduction_pays(free: int, r: int, k: int, device: torch.device) -> bool:
        """The fold needs enough work for a second launch. A full row
        needs enough independent work to compensate for losing split K.
        """
        props = DeviceProperties.create(device)
        if props.major != 10 or free < 128 or free % 64 or k % 16:
            return False
        if HelionChoices.full_reduction_width(r):
            # At K=1024 and 512 free rows on GB300, full BF16 row
            # sums over 64 columns took 2.81 us versus 3.50 us apart.
            # With 128 columns they took 3.72 us versus 3.63 us.
            if k > 1024:
                return free >= 2 * k
            return k <= 512 or free >= k or (r <= 64 and 2 * free >= k)
        # The fold costs another launch. Look for enough useful work
        # to keep all SMs busy with roughly one 128 x 128 dot per SM.
        return r >= 256 and free * r >= props.multi_processor_count * 128 * 128

    @staticmethod
    def defer_matmul_reduction_split(r: int, free: int, device: torch.device) -> bool:
        # Splitting (a @ b).sum(0) at lowering can give the scheduler
        # a [2, N] sum over 128 rows followed by a second sum. Keep the
        # reduction visible if the dot can produce the partials itself.
        node = V.graph.current_node
        if (
            r < 256
            or node is None
            or node.target != torch.ops.aten.sum.dim_IntList
            or any(user.op != "output" for user in node.users)
        ):
            return False
        source = node.args[0]
        if not isinstance(source, torch.fx.Node):
            return False
        product = V.graph.env.get(source)
        # A transposed native matmul exposes its output via a view.
        while isinstance(product, (MutableBox, BaseView)):
            product = product.data
        # An inline expression becomes part of the reduction loader.
        # A multiply there cannot be dropped by a direct sum of the dot.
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
                    # The inputs' views are also in get_origins(), e.g.
                    # squeeze(a) @ squeeze(b). Start at the dot itself.
                    roots = [
                        n for n in origins if not any(u in origins for u in n.users)
                    ]
                    if len(roots) != 1:
                        return False
                    (matrix,) = roots
                    origin = matrix
                    while origin is not epilogue:
                        uses = [u for u in origin.users if u.op != "output"]
                        if len(uses) != 1:
                            return False
                        (origin,) = uses
                        target = origin.target
                        if not isinstance(target, torch._ops.OpOverload):
                            return False
                    if not same_sum_axes(node, matrix):
                        return False
            product = producers[0]
        if (
            not isinstance(product, ComputedBuffer)
            or not isinstance(product.data, Reduction)
            or product.data.reduction_type != "dot"
            or product.get_dtype() not in (torch.float16, torch.bfloat16)
            or product.get_size() not in ([free, r], [r, free])
            or len(product.data.reduction_ranges) != 1
        ):
            return False
        (k,) = product.data.reduction_ranges
        if not isinstance(k, sympy.Integer) or not HelionChoices.matmul_reduction_pays(
            free, r, int(k), device
        ):
            return False
        result = node.meta.get("val")
        if (
            not isinstance(result, torch.Tensor)
            or result.dtype not in (product.get_dtype(), torch.float32)
            or not all(isinstance(size, int) for size in result.shape)
            or tuple(result.shape) not in ((free,), (free, 1), (1, free))
            or (promotion is not None and len(promotion.users) != 1)
            or not HelionChoices.only_matmul_sum(node, source, promotion)
        ):
            return False
        # An expanded operand or an offset slice can also rule out the
        # fusion. Check the same dense reads before and after scheduling.
        # Do not cache the store index on the original buffer before
        # layout selection. The final store may be transposed.
        body = tentative_loop_body(product)
        return HelionChoices.matrix_operands(product, body)

    @staticmethod
    def only_matmul_sum(
        node: torch.fx.Node,
        matrix: torch.fx.Node,
        promotion: torch.fx.Node | None,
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

        while matrix is promotion or view(matrix):
            if len(matrix.all_input_nodes) != 1:
                return False
            matrix = matrix.all_input_nodes[0]

        seen: OrderedSet[torch.fx.Node] = OrderedSet()
        pending = list(matrix.users)
        while pending:
            user = pending.pop()
            if user in seen or user.op == "output":
                continue
            seen.add(user)
            if user is node:
                continue
            if user is not promotion and not view(user):
                return False
            pending.extend(user.users)
        if node not in seen:
            return False
        return same_sum_axes(node, matrix)

    @staticmethod
    def matrix_operands(
        dot: ComputedBuffer,
        body: LoopBody,
        *,
        transpose: bool = False,
        copied: bool = False,
        tma_columns: bool = False,
    ) -> bool:
        """Does the dot read two matrices with rows that an MMA can load? With
        copied, also accept rows that a kernel copies into shared memory element
        by element, e.g. x[:, 1:] or 628 BF16 values without a gap. With
        tma_columns, TMA still has to load the operand with the columns."""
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
            if tma_columns and index.has(body.iter_vars[-1]):
                # w[4 * r + x] has 8 bytes between its rows, w[8 * r + x] 16.
                first, strided = index.as_coeff_Add()
                pitch = max(strided.coeff(v) for v in (*axes, r))
                if read.buffer_name in V.graph.unaligned_buffers or any(
                    int(step) * product.src_dtype.itemsize % 16
                    for step in (first, pitch)
                ):
                    return False
            if copied:
                # pyrefly: ignore [unsupported-operation]
                index -= index.as_coeff_Add()[0]
            if (
                read.buffer_name is None
                or (not copied and read.buffer_name in V.graph.unaligned_buffers)
                or V.graph.get_dtype(read.buffer_name) != product.src_dtype
                or len(axes) != 1
                or (
                    order := memory_order(
                        index,
                        [*axes, r],
                        body.var_ranges,
                        padded=copied,
                        row_alignment=alignment,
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
    def matmul_reduction(nodes: Sequence[BaseSchedulerNode]) -> bool:
        """One terminal reduction over the dot or its tile-local epilogue.
        The matrix may also be returned. A reduction reapplied to the matrix
        needs a different schedule. The matrix of an addmm is the value that
        the node after the dot rounds.
        """
        if (
            inductor_config.cuda_backend != "helion"
            or config.backend != "cute"
            or len(nodes) < 2
        ):
            return False
        dot, *epilogues, row = nodes
        if not is_native_matmul(dot):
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
            or row.node.data.reduction_type not in ("sum", "max")
            or dtype not in (torch.bfloat16, torch.float16)
            or row.node.get_dtype() not in (dtype, torch.float32)
            or len(siblings) > 1
            or any(sn.has_aliasing_or_mutation() for sn in nodes)
        ):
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
        persistent = HelionChoices.full_reduction_width(int(n))
        if not HelionChoices.matmul_reduction_pays(
            int(m), int(n), int(reduction[0]), product.get_device_or_error()
        ):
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
        # The threads that reduce a tile of the product load nothing else. For
        # F.linear(x, w, b).float().sum(0) CuTe refuses to compile
        #     tmp3 = in2[tile_x].to(torch.float32) + acc
        #     ws[tile_y.id, tile_x] = torch.sum(tmp3, -2)
        # Beside a store of the product they reuse the values with b.
        names = OrderedSet(sn.get_name() for sn in nodes)
        buffers = [name for sn in (dot, *epilogues) for name in sn.get_buffer_names()]
        stored = any(
            not dot.scheduler.can_buffer_be_removed_through_fusion(name, names)
            for name in buffers
        )
        if not stored and any(
            dep.name not in buffers for sn in epilogues for dep in sn.read_writes.reads
        ):
            return False
        # A full-column sum transposes the product. Keep the original
        # output layout when the product or its epilogue is returned.
        if (
            columns
            and persistent
            and (
                siblings
                or source is not dot
                or product.get_name() in V.graph.get_output_names()
            )
        ):
            return False
        if not HelionChoices.matrix_operands(
            product, dot._body, transpose=columns and persistent
        ):
            return False
        if (
            tuple(map(tuple, row.get_ranges())) != ((m,), (n,))
            or row.node.get_size() not in ([m], [m, 1], [1, m])
            or not row.node.get_layout().is_contiguous()
            or (not chained and row.read_writes.reads != source.read_writes.writes)
            or (
                value not in V.graph.get_output_names()
                and not dot.scheduler.can_buffer_be_removed_through_fusion(
                    value, OrderedSet(sn.get_name() for sn in nodes)
                )
            )
        ):
            return False
        # Do not silently drop operations in a reduction's loader.
        ops = row._body.op_counts
        if (
            ops.keys() - {"load", "to_dtype", "reduction", "store_reduction", "output"}
            or ops["load"] != 1
            or ops["to_dtype"] > int(row.node.data.src_dtype == torch.float32)
        ):
            return False
        return all(
            isinstance(sn, SchedulerNode)
            and isinstance(sn.node, ComputedBuffer)
            and isinstance(sn.node.data, Pointwise)
            # A pad or cat may split the axis into separate loops whose
            # tile_x.id each start at 0, overwriting the same partials.
            and not masked_loads(sn)
            and (not persistent or HelionChoices.full_row_pointwise(sn._body))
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
        ) and all(
            not isinstance(user.node, BaseSchedulerNode)
            for output in row.get_outputs()
            for user in output.users
        )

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
        the reduction's loops (reindex_onto_reduction()). Nor does a reader of
        a dot whose view splits a matrix axis, until its loops are merged
        (align_dot_reader()). A pointwise node
        computing a cat of equal parts stays out of a reduction kernel that
        loops over long chunks or runs (masked_into_looped_split()), and a
        reduction stays out of a BatchNorm over a cat kept as one kernel
        (reduction_beside_parts_kept_whole()). A mix-order pair's
        non-contiguous side takes no extension that would schedule a
        pointwise producer after its reduction (holds_reduction_prologue()). A dot
        may take a private operand broadcast over one output axis
        (project_dot_prologue).
        A pointwise reader that needs coordinates as values can prevent
        the backend from keeping the dot (unsupported_dot_coordinates), as can
        one that stores the product through a view (unsupported_dot_view).
        The projected producer may only fuse into its consumer. A terminal
        matrix reduction finishes its group. A full row writes the
        result directly, a fold uses just its partials."""
        if config.backend == "cute" and any(
            isinstance(group, FusedSchedulerNode)
            and HelionChoices.matmul_reduction(group.get_nodes())
            for group in (node1, node2)
        ):
            # silu(x) keeps the loops [M, N, K] of an earlier pair with the
            # dot, whose sum over M has since swapped them to [N, M, K].
            # Inductor's reorder round would try to merge the two.
            restore_unfused_reindex(node1)
            return False
        if (
            config.backend == "cute"
            and inductor_config.cuda_backend == "helion"
            and (device := node1.get_device()) is not None
            and device.type == "cuda"
        ):
            nodes = [*node1.get_nodes(), *node2.get_nodes()]
            if (
                split_matmul_stores(nodes, node1, node2)
                or unsupported_dot_coordinates(nodes)
                or unsupported_dot_view(nodes)
                or unsupported_stores_beside_dot(nodes)
            ):
                return False
            if (
                split_products(node1, node2)
                or loads_into_plain_output(nodes)
                or widens_shared_product(node1, node2)
            ):
                return False
            if leaves_register_mma(node1, node2):
                restore_unfused_reindex(node1)
                return False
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
                    (
                        node2.is_reduction()
                        and any(map(is_native_matmul, node2.get_nodes()))
                    )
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
            shared_data_score = (
                HelionChoices.align_dot_reader(node1, node2, shared_data_score)
                or reindex_onto_reduction(scheduler, node1, node2)
                or HelionChoices.align_matmul_reduction(node1, node2)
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
        tie so both readers can use the dot tile. The node that rounds an
        addmm goes to its dot first (rounded_dot()). For a returned matmul
        epilogue read by a row reduction, break ties with the proximity
        score only (reduce_matmul_side_output())."""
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
            and is_native_matmul(dot := rounded_dot(node1) or node1)
            and not node2.is_reduction()
        ):
            if rounded_dot(node2) is dot:
                # First of all, so that the readers of h = addmm(bias, a, b)
                # rank against each other with h in the dot's kernel.
                return dataclasses.replace(score, template_score=3)
            if dot is not node1:
                # Rank the readers of an addmm as those of its dot, a
                # reduction. Two pointwise nodes would score higher.
                score = dataclasses.replace(score, node_type_score=0)
            if any(
                isinstance(user.node, SchedulerNode)
                and HelionChoices.matmul_reduction(
                    [*OrderedSet([dot, node1]), node2, user.node]
                )
                for output in node1.get_outputs()
                for user in output.users
            ):
                return dataclasses.replace(score, node_type_score=1)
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
                    tmp0 = in0[tile_y, tile_r, tile_x]

        The sum of a vector product (sums_matmul()) over a w[K, N] is split like
        that over a w[N, K], by the number of outputs. A sum over the rows of a
        matrix would take 128 at a time, and a second kernel for x[1, 256] @ w:

            for tile_y, tile_x in hl.tile([2, 128]):
                for tile_r in hl.tile(128):"""
        node = V.graph.current_node
        if node is not None and node.target in SUMMED_MATMULS:
            inner_reduction = True
        split = super().reduction_split_factor(
            device, reduction_numel_hint, numel_hint, inner_reduction
        )
        if device.type != "cuda" or inductor_config.cuda_backend != "helion":
            return split
        if (
            split > 1
            and config.backend == "cute"
            and HelionChoices.defer_matmul_reduction_split(
                reduction_numel_hint, numel_hint, device
            )
        ):
            return 1
        # Inductor asks again when reducing the partial statistics.
        if node is not None and node.meta.get(MATMUL_WELFORD) == (
            numel_hint,
            reduction_numel_hint,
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
            parts = matmul_welford_parts(x, value, dims, rnumel, numel)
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
