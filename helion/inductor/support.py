"""What Helion kernels support, which helion.inductor asks both while lowering
(HelionChoices) and while generating code (HelionScheduling)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING
import weakref

import sympy
import torch
from torch._inductor import config
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.simd import SIMDKernel
from torch._inductor.codegen.simd import SIMDScheduling
from torch._inductor.ir import ComputedBuffer
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.runtime.hints import DeviceProperties
from torch._inductor.runtime.runtime_utils import is_power_of_2
from torch._inductor.runtime.runtime_utils import last_power_of_2
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet

from ..runtime.kernel import _tensor_index_class
from ..runtime.settings import Settings
from ..runtime.settings import _env_get_bool
from . import config as helion_config

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from torch._inductor.ir import IRNode
    from torch._inductor.scheduler import BaseSchedulerNode

MATMUL_DTYPES = OrderedSet([torch.float16, torch.bfloat16, torch.float32])

# The storage_range() of each graph input that a view leaves, by its name.
VIEWED_RANGES: weakref.WeakKeyDictionary[
    object, dict[str, tuple[sympy.Expr, sympy.Expr]]
] = weakref.WeakKeyDictionary()


def storage_range(buffer: IRNode) -> tuple[sympy.Expr, sympy.Expr]:
    """The first element of `buffer`'s storage that a kernel may read, counted
    from `buffer`'s own first, and the one after the last: 0 and storage_size()
    unless an as_strided of this graph input leaves it, or may leave it if the
    sizes are dynamic (lowering.strided_inputs)."""
    viewed = VIEWED_RANGES.get(V.graph, {}).get(buffer.get_name())
    return viewed or (sympy.S.Zero, buffer.get_layout().storage_size())


def stays_in_storage(buffer: IRNode, first: sympy.Expr, last: sympy.Expr) -> bool:
    """Whether a kernel may read `buffer` from element `first` to `last`, both
    counted from `buffer`'s own first (storage_range())."""
    start, stop = storage_range(buffer)
    sizevars = V.graph.sizevars
    return sizevars.statically_known_geq(first, start) and sizevars.statically_known_lt(
        last, stop
    )


def python_wrapper() -> bool:
    return not (V.graph.cpp_wrapper or V.graph.fx_wrapper)


# Inductor's numerics modes, which Helion kernels do not implement yet.
# emulate_precision_casts is not one of them: its rounding round trips are in
# the IR the kernels are generated from, HelionKernel compiles its kernels
# with Settings.fp_contraction=False, and link_toolkit_libdevice() links the
# libdevice stock Inductor links under it.
NUMERICS_MODES = (
    "strict_reduction",
    "batch_invariant",
    "deterministic",
    "eager_numerics.division_rounding",
    "eager_numerics.disable_ftz",
    "eager_numerics.use_pytorch_libdevice",
)


def numerics_modes() -> list[str]:
    """The NUMERICS_MODES that are on."""
    return [
        mode
        for mode in NUMERICS_MODES
        if functools.reduce(getattr, mode.split("."), config)
    ]


def native_matmul_enabled() -> bool:
    """Shared precision policy for graph rewrites and dot lowering."""
    # Under emulate_precision_casts the product is cuBLAS's (eager's
    # own mm), as with stock Inductor, whose native matmul is off:
    # a dot would sum K in another order.
    return (
        helion_config.native_matmul
        and not numerics_modes()
        and not config.emulate_precision_casts
    )


def uses_fast_math() -> bool:
    """Whether the kernels compile with Helion's fast_math: helion_config.fast_math
    puts it into their decorator, whose default comes from HELION_FAST_MATH. The graph
    cache and the emitter must agree on it."""
    return helion_config.fast_math or _env_get_bool("HELION_FAST_MATH", False)


def rounds_products() -> bool:
    """Whether the compiler keeps hl._mul_rn(x, y) and hl._div_rn(x, y) out of a sum. Helion
    has neither on Metal, and writes the product as x * y on CuTe with fast_math and with
    Triton on ROCm."""
    return (
        helion_config.backend != "metal"
        and not (helion_config.backend == "cute" and uses_fast_math())
        and torch.version.hip is None
    )


def emulate_half_erf() -> bool:
    """Whether an FP16 erf may use the single-rounding CuTe lowering.

    CUDA 13.0 eager rounds two half inputs differently from CuTe's
    FP32 erf. With CUDA 13.2 the FP32 lowering passes the ULP check
    against eager and stock. Limit widening to the affected build.
    """
    return (
        config.emulate_precision_casts
        and torch.version.cuda == "13.0"
        and helion_config.backend == "cute"
        and not uses_fast_math()
    )


def staged_row_seeds() -> bool:
    """Whether a search can start a CuTe loop over rows from staged layouts
    (choices.stages_rows()). These need Int32 indices, which
    HELION_INDEX_DTYPE=int64 rules out, and HELION_DISABLE_AUTOTUNER_HEURISTICS
    turns the start configs of every kernel off.

    The kernels follow both settings by their defaults. The key of the graph
    cache has to hold this choice, as emulate_half_erf().
    """
    settings = Settings(backend=helion_config.backend)
    return helion_config.backend == "cute" and (
        settings.index_dtype in (None, torch.int32)
        and not settings.disable_autotuner_heuristics
    )


def link_toolkit_libdevice() -> None:
    """Link the CUDA toolkit's libdevice into the Triton kernels this process
    compiles from now on, where Triton links its own copy otherwise: what
    stock Inductor does while emulate_precision_casts is on
    (compile_tasks._set_triton_libdevice_path, a process-wide Triton knob and
    TRITON_LIBDEVICE_PATH, which processes started later inherit). A Helion
    kernel compiles on its first call, outside the compile that generated it
    (and the tuner process loads it again), so the kernel's module calls this
    when it loads (HelionKernel.codegen_kernel()): libdevice.erf,
    libdevice.tanh and the like then compute what stock's kernels compute
    under the mode (bit for bit on every op measured on H100). No-op in a
    PyTorch from before stock's libdevice switch, which has no such
    function."""
    from torch._inductor.runtime import compile_tasks

    link = getattr(compile_tasks, "_set_triton_libdevice_path_impl", None)
    if link is not None:
        link()


def names_rdim(rnumel: sympy.Expr) -> bool:
    """Whether HelionKernel.rdim_code() can name an rdim of `rnumel` elements,
    so that its reduction can be persistent: any static rdim. A factory's dim
    names an rdim of 16 or more, or a power of two (factory_names_rdim());
    a shorter one is named by an input's full rdim, in0[tile_x, :].size(1)
    (HelionKernel.codegen_rdim()), and a persistent kernel that reads no input
    along it keeps a loop over tile_r of one block
    (HelionScheduling.create_kernel_choices())."""
    return bool(rnumel.is_Integer)


def indexes_with_int32(sizes: Sequence[sympy.Expr | int]) -> bool:
    """Whether Helion's automatic index width is Int32 for a kernel whose
    largest tensor is contiguous with `sizes`. A strided view can require
    wider indices even at the same sizes. False for symbolic sizes, whose
    width Helion picks per call."""
    if not all(isinstance(size, int) or size.is_Integer for size in sizes):
        return False
    tensor = torch.empty([int(size) for size in sizes], device="meta")
    return _tensor_index_class(tensor, None) == 0


def factory_names_rdim(size: int) -> bool:
    """Whether a factory beside a tile names an rdim of `size` elements,
    hl.zeros([tile_x, size]).size(1): not for an rdim of fewer than 16 that is
    not a power of two, which Helion sizes by its value, so
    hl.zeros([tile_x, 12]).size(1) is 12 rather than the reduction dim of
    in0[tile_x, :], and hl.arange(12) beside the slice fails with "The size of
    tensor a (u1) must match the size of tensor b (12)"."""
    return size >= 16 or size == next_power_of_2(size)


# The feature Inductor's mix-order check reads from PyTorch 2.17 on
# (https://github.com/pytorch/pytorch/pull/207497); None in the releases
# whose check asks for the Triton backend by name.
MIX_ORDER_REDUCTION: BackendFeature | None = getattr(
    BackendFeature, "MIX_ORDER_REDUCTION", None
)
# Whether Inductor asks the kernel for the reductions of a mix-order pair's
# partials (HelionKernel.mix_order_partial_finishes()), from PyTorch 2.17 on.
MIX_ORDER_FINISHES = hasattr(SIMDKernel, "mix_order_partial_finishes")
# Whether Inductor itself then puts them into the order of their buffers
# (https://github.com/pytorch/pytorch/pull/206417), which
# kernel.in_buffer_order() does for the versions before.
MIX_ORDER_LAYOUTS = hasattr(SIMDScheduling, "_mix_order_partial_layout")
# Whether Inductor plans a pair itself, as FusedMixOrderReductions then asks for
# its number of groups (https://github.com/pytorch/pytorch/pull/208218).
MIX_ORDER_PLAN = hasattr(MixOrderReduction, "plan")
# The features with which CSEProxy propagates the dtypes and shapes of op
# results, and upcast_compute_type() computes fp16 and bf16 in fp32, for a
# backend not called "triton" (https://github.com/pytorch/pytorch/pull/207499);
# None before PyTorch 2.17, which does so for Inductor's own backends by name.
DTYPE_SHAPE_PROPAGATION: BackendFeature | None = getattr(
    BackendFeature, "DTYPE_SHAPE_PROPAGATION", None
)
UPCAST_TO_FP32: BackendFeature | None = getattr(BackendFeature, "UPCAST_TO_FP32", None)
# The feature with which Inductor's post-grad pattern passes rewrite softmax to
# online softmax for a backend not called "triton"
# (https://github.com/pytorch/pytorch/pull/207498); None before PyTorch 2.17,
# whose rewrite is Triton's alone (HelionPostGradPass applies a copy).
ONLINE_SOFTMAX: BackendFeature | None = getattr(BackendFeature, "ONLINE_SOFTMAX", None)


def mix_order_split(xnumel: int, device: torch.device) -> int:
    """The x indices of each split of a mix-order reduction over `xnumel` of
    them (HelionScheduling.codegen_mix_order_reduction()), whose kernel tiles
    the splits and loops over the x indices of each: a power of two from 16 to
    128 that divides xnumel, the largest of those that leaves 8 splits per SM
    if one does, as Inductor's Triton kernel picks. If none divides it, the
    largest multiple of 4 up to that size that does, else the largest other
    divisor, else that size, and the last split is shorter
    (HelionKernel.split_x()). CuTe reads 4 rows of a split at once with packets
    along each row only where 4 divides the split. A split that divides xnumel
    gives the kernel a [splits, split, r] view of each [x, r] tensor,
    in0[tile_y, tile_x, :]."""
    splits = DeviceProperties.create(device).multi_processor_count * 8
    target = min(max(last_power_of_2(xnumel // splits), 16), 128)
    # The first size of the best kind
    return min(
        (size for size in range(target, 15, -1) if xnumel % size == 0),
        key=lambda size: (not is_power_of_2(size), size % 4 != 0),
        default=target,
    )


# The splits from which on a second launch pays (splits_partials_sum()). On a GB300
# 2**14 splits of 32 columns take CuTe 11.3 us in one kernel and 4.4 us in two, and
# Triton 12.5 and 10.1 us. With 2**13 splits some numbers of columns got slower.
MIN_SPLIT_PARTIALS = 2**14


def splits_partials_sum(splits: int, r: int, device: torch.device) -> bool:
    """Whether the sum of a mix-order reduction's [splits, r] partials over the
    splits is worth more than one launch.

    A block of partials_sum_source()'s kernel takes some of the columns and reads
    every split of them, one behind the other. With fewer than two columns per SM
    the SMs are not busy meanwhile, and from some number of splits on this takes
    longer than a second launch. It is Inductor that splits the reduction, unless
    the user has turned that off."""
    sms = DeviceProperties.create(device).multi_processor_count
    return config.split_reductions and splits >= MIN_SPLIT_PARTIALS and r < 2 * sms


def reduced_precision_reductions() -> dict[torch.dtype, tuple[bool, bool]]:
    """torch.backends.cuda.matmul's flag pair for each 16-bit dtype:
    (allow_bf16_reduced_precision_reduction, its _split_k) for bf16, whether
    cuBLAS may reduce a split K in that dtype and whether it may split K."""
    return {
        torch.bfloat16: torch._C._get_cublas_allow_bf16_reduced_precision_reduction(),
        torch.float16: torch._C._get_cublas_allow_fp16_reduced_precision_reduction(),
    }


# Helion's Settings.split_k_reduction, from the most to the least permissive.
SPLIT_K_REDUCTIONS = ("output", "accumulator", "none")


def split_k_reduction(dtypes: Iterable[torch.dtype]) -> str:
    """The Settings.split_k_reduction of a kernel whose dots multiply 16-bit
    operands of `dtypes`, the strictest over them: (True, True) -> "output",
    (False, True) -> "accumulator", (False, False) -> "none"."""
    flags = reduced_precision_reductions()
    return SPLIT_K_REDUCTIONS[
        max(
            (
                0 if reduced else 1 if split_k else 2
                for reduced, split_k in map(flags.__getitem__, dtypes)
            ),
            default=0,
        )
    ]


def dot_layouts(
    node: BaseSchedulerNode,
) -> OrderedSet[tuple[bool, tuple[sympy.Expr, ...]]]:
    """For each native matmul in `node`, whether its dot's rows are the x loop
    var rather than y: the var whose coefficient in the output's store index
    is the output's row stride (an N-contiguous output, as lowering/mm.py's
    transposed product writes, puts them on x).

    With one row or column Inductor drops that axis. Restore the matrix
    shape for the Helion tiles, with rows on y, columns on x and a batch
    of one omitted as usual. Dots of a kernel must agree on this shape:
    [M, 1] and [1, M] have identical flattened iteration spaces.
    """
    layouts: OrderedSet[tuple[bool, tuple[sympy.Expr, ...]]] = OrderedSet()
    for snode in node.get_nodes():
        if not (
            isinstance(snode, SchedulerNode)
            and isinstance(snode.node, ComputedBuffer)
            and snode.is_native_matmul()
        ):
            continue
        size = snode.node.get_size()
        if 1 in size[-2:]:
            shape = size[1:] if len(size) == 3 and size[0] == 1 else size
            layouts.add((False, tuple(shape)))
            continue
        body = snode._body
        pointwise = list(body.var_ranges)[: len(snode._sizes[0])]
        (store,) = body.memory_usage[MemoryUsageType.STORE_REDUCTION]
        index = body.indexing_exprs[store.index_name]
        row_stride = snode.node.get_layout().stride[-2]
        rows_on_x = len(pointwise) >= 2 and index.coeff(pointwise[-1]) == row_stride
        layouts.add((rows_on_x, ()))
    return layouts
