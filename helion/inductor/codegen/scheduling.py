from __future__ import annotations

import contextlib
from copy import copy
import dataclasses
import functools
import itertools
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
import torch
from torch._inductor import config
from torch._inductor import lowering
from torch._inductor import metrics
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.common import OpOverrides
from torch._inductor.codegen.common import WorkspaceZeroMode
from torch._inductor.codegen.simd import SIMDScheduling
from torch._inductor.codegen.simd_kernel_features import DisableReduction
from torch._inductor.codegen.simd_kernel_features import EnableReduction
from torch._inductor.codegen.simd_kernel_features import NodeScheduleMarker
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.custom_graph_pass import CustomSchedulerPass
from torch._inductor.custom_graph_pass import get_hash_for_files
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.dependencies import MemoryDep
from torch._inductor.dependencies import WeakDep
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import ConcatKernel
from torch._inductor.ir import Reduction
from torch._inductor.ir import Subgraph
from torch._inductor.ops_handler import OpsHandler
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import ForeachKernelSchedulerNode
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import FusedSchedulerNode
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import get_fused_kernel_name
from torch._inductor.virtualized import V
from torch.fx.experimental.proxy_tensor import make_fx
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Where

from ..._compiler._inductor.template_buffer import HelionTemplateBuffer
from ..._compiler.backend import HandlerOpOverrides
from ..._compiler.backend_registry import get_backend
from ..._compiler.metal._constants import MAX_DIRECT_BUFFER_SLOTS
from .. import config as helion_config
from ..choices import HelionChoices
from ..choices import OrderedFusion
from ..choices import SavedLoops
from ..choices import cute_keeps_apart
from ..choices import fused_reindex
from ..choices import holds_reduction_prologue
from ..choices import orders_partials
from ..choices import reduced_sizes
from ..choices import restore_unfused_reindex
from ..support import DTYPE_SHAPE_PROPAGATION
from ..support import MIX_ORDER_FINISHES
from ..support import MIX_ORDER_REDUCTION
from ..support import ONLINE_SOFTMAX
from ..support import UPCAST_TO_FP32
from ..support import dot_layouts
from ..support import factory_names_rdim
from ..support import mix_order_split
from ..support import numerics_modes
from ..support import python_wrapper
from .kernel import ARG_REDUCTIONS
from .kernel import REDUCTIONS
from .kernel import SPLIT_ONCE
from .kernel import HelionKernel
from .kernel import MatmulReduction
from .kernel import masked_parts
from .kernel import partial_order
from .kernel import partials_sum_source
from .overrides import HelionOverrides
from .sequence import module_key
from .sequence import note_definition
from .sequence import predecessor
from .tiling import UNROLLED_RDIM_MAX
from .tiling import natural_tiling

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Sequence

    from torch._inductor.codegen.multi_kernel import MultiKernel
    from torch._inductor.codegen.simd import SIMDKernel
    from torch._inductor.scheduler import Scheduler
    from torch._inductor.tiling_utils import CoalesceVarAnalysis

    from ..fusion_plan import SchedulerState
    from ..refusals import Refusals


# On PyTorch 2.16 builds predating the row epilogue hook,
# SIMDKernelFeatures need not have a separate indexing schedule.
_HAS_MATMUL_ROW_EPILOGUE = hasattr(
    SIMDScheduling, "_codegen_native_matmul_row_epilogue"
)


class ListLoops(ForeachKernelSchedulerNode):
    """The loops of a torch._foreach list or of the copies of a cat that share a
    launch (HelionScheduling.codegen_combo_kernel())."""


# What the loops of a list may load and store for each launch that they save. A launch
# less saves about 2 us, whatever the loops do. But the loops of a launch share a block
# size, and that can cost a part of their time, which grows with their bytes.
LIST_BYTES_A_LAUNCH = 32_000_000


def is_flat(node: BaseSchedulerNode) -> bool:
    """Whether the kernel of `node` is one loop over a single axis:

        for tile_x in hl.tile(4096):
            out0[tile_x] = in0[tile_x] + 1.5

    Not for a reduction, for x[i, j] + y[j], or for a kernel with a masked part,
    whose axis can become several loops (HelionKernel.segment_axis())."""
    if (
        not isinstance(node, (SchedulerNode, FusedSchedulerNode))
        or node.is_template()
        or node.is_extern()
        or node.is_reduction()
    ):
        return False
    nodes = [*node.get_nodes()]
    _, (numel, _) = nodes[0].group
    if not isinstance(numel, sympy.Integer) or masked_parts(nodes):
        return False
    tiling, _ = HelionScheduling.get_tiling_and_scores(nodes, numel)
    return len(tiling) == 2


def moved_bytes(node: BaseSchedulerNode) -> int:
    """What the loop of a flat `node` loads and stores, but for the boundaries that a
    torch.searchsorted in it reads (a StarDep)."""
    names = node.get_operation_names()
    removed = node.scheduler.can_buffer_be_removed_through_fusion
    stores = (dep for dep in node.read_writes.writes if not removed(dep.name, names))
    return sum(
        dep.numbytes_hint()
        for dep in (*node.read_writes.reads, *stores)
        # An update of x in place has a StarDep on x, too, and loads x once.
        if isinstance(dep, MemoryDep)
    )


def foreach_groups(nodes: list[BaseSchedulerNode]) -> list[list[BaseSchedulerNode]]:
    """The kernels among `nodes`, a schedule after fusion, that share a launch
    (GroupForeach): flat loops over the tensors of one list. A list leaves out its
    longest loops until it moves at most LIST_BYTES_A_LAUNCH for each launch saved.

    Only for a search. The default config of a kernel is made for one loop nest, and
    a block size that suits a loop alone need not suit a list."""
    if (
        not nodes
        or config.cuda_backend != "helion"
        or helion_config.autotune_effort == "none"
        # The wrapper runs a hook after each kernel.
        or config.generate_intermediate_hooks
    ):
        return []
    # The lists that Inductor registers for BackendFeature.FOREACH. HelionScheduling
    # does not declare it, as Inductor then stores each member before it fuses: for
    #     a, b = torch._foreach_add([x, y], 1); return a.sum(0), a.sum(1), b
    # all of a, where each sum can add the 1 itself.
    lists = {
        node for node in V.graph.graph.nodes if node.target in lowering.foreach_ops
    }
    lists.update(
        origin
        for node in nodes
        if isinstance(node.node, ConcatKernel)
        for origin in node.node.get_origins()
        if origin.target is torch.ops.aten.cat.default
    )
    if not lists:
        return []
    scheduler = nodes[0].scheduler
    scheduler.nodes = nodes
    # Conditionals can run collectives, which hang if two ranks start them in another
    # order. Inductor pins the order of the conditionals, but only after this pass. In
    #     f, g = torch._foreach_add([x, y], 1)
    #     s0 = torch.cond(p, *branches, (u,))
    #     s1 = torch.cond(p, *branches, (s0 + f,))
    #     s2 = torch.cond(p, *branches, (v,))
    #     return s1, s2 + g
    # a launch for s0 + f and s2 + g would run them as s0, s2, s1.
    scheduler._enforce_switch_ordering()
    groups: list[list[BaseSchedulerNode]] = []
    # Kernels of one level do not depend on each other. Those of a list can, as in
    # torch._foreach_add_([a, b], [b, a]).
    for level in scheduler._topological_sort_nodes():
        # The last group of each list on a device, in a stream and a memory pool, and
        # how many tensors it has.
        last: dict[tuple[Any, ...], tuple[list[BaseSchedulerNode], int]] = {}
        for node in level:
            device = node.get_device()
            origin = next(
                (
                    origin
                    for sn in node.get_nodes()
                    if isinstance(sn.node, ComputedBuffer)
                    for origin in sn.node.get_origins()
                    if origin in lists
                ),
                None,
            )
            if origin is None or device is None or device.type != "cuda":
                continue
            # A split sum can leave a kernel that it did not take with the loops of the
            # split, [784, 64, 128] for the 6422528 elements of a flat one.
            restore_unfused_reindex(node)
            if not is_flat(node):
                continue
            context = scheduler._combo_kernel_context_key(node)
            key = (origin, *context)
            tensors = len(node.read_writes.reads) + len(node.read_writes.writes)
            group, count = last.get(key, ([], 0))
            if not group or count + tensors > config.combo_kernel_max_num_args:
                group, count = [], 0
                groups.append(group)
            group.append(node)
            last[key] = group, count + tensors
    for group in groups:
        group.sort(key=moved_bytes)
        moved = [*itertools.accumulate(map(moved_bytes, group))]
        while group and moved[len(group) - 1] > LIST_BYTES_A_LAUNCH * (len(group) - 1):
            group.pop()
    return [group for group in groups if len(group) > 1]


class GroupForeach(CustomSchedulerPass):
    """Inductor's post-fusion pass that puts the kernels of each list into one launch
    (foreach_groups()).

    It comes after fusion, as fusion saves loads and stores, not only launches. For
    torch._foreach_mul([x, y], [x, x]), two loops would load x twice:

        for tile_x in hl.tile(n):
            tmp0 = in0[tile_x]
            tmp1 = in1[tile_x]
            out0[tile_x] = tmp0 * tmp0
            out1[tile_x] = tmp1 * tmp0"""

    def __repr__(self) -> str:
        # PyTorch writes its config into the scripts that reproduce a failed compile:
        #     torch._inductor.config._post_fusion_custom_pass = <repr>
        return f"__import__({__name__!r}, fromlist=['_']).{type(self).__name__}()"

    def __call__(self, nodes: list[BaseSchedulerNode]) -> list[BaseSchedulerNode]:
        joined: dict[BaseSchedulerNode, BaseSchedulerNode] = {}
        for group in foreach_groups(nodes):
            scheduler = group[0].scheduler
            _, stream, pool = scheduler._combo_kernel_context_key(group[0])
            loops = ListLoops(scheduler, group, use_custom_partition_algo=False)
            scheduler.node_to_stream[loops] = stream
            scheduler.node_to_mempool[loops] = pool
            for name in loops.get_operation_names():
                scheduler.name_to_fused_node[name] = loops
            joined.update(dict.fromkeys(group, loops))
        if not joined:
            return nodes
        return nodes[0].scheduler.topological_sort_schedule(
            list(dict.fromkeys(joined.get(node, node) for node in nodes))
        )

    def uuid(self) -> object:
        # Inductor's graph cache key holds it, with the config options that
        # foreach_groups() reads.
        return get_hash_for_files((__file__,))


def register_foreach() -> None:
    """Set GroupForeach as Inductor's post-fusion pass, unless there is one already.
    The option holds a single pass. register_fusion_plan() sets LeastTraffic, which
    ends with GroupForeach. With a pass of the user's, set before or later, each
    kernel of a list has its own launch."""
    if config._post_fusion_custom_pass is None:
        config._post_fusion_custom_pass = GroupForeach()


# Ops HelionOverrides inherits from OpOverrides that mean the same in a Helion
# kernel: Python operators (BasicMathOpsMixin's a + b, a < b, ~a), which mean the
# same on torch tensors, and load_seed, ops.load(seeds, i), which reads seeds[i]
# through a 0-d view of the seed buffer, reinterpret_tensor(buf0, (), (), i):
#     tmp0 = in0[()]
# Not every inherited spelling does: BasicMathOpsMixin.mod writes a % b, which
# floors on torch tensors (-7 % 2 == 1) while Inductor's mod truncates (-1).
INHERITED_OPS = OrderedSet(
    [
        "load_seed",
        "add",
        "sub",
        "mul",
        "truediv",
        "neg",
        "eq",
        "ne",
        "lt",
        "le",
        "gt",
        "ge",
        "and_",
        "or_",
        "xor",
        "bitwise_and",
        "bitwise_or",
        "bitwise_xor",
        "bitwise_not",
    ]
)
# Every op a Helion kernel emits: those HelionKernel (load, store, dot,
# check_bounds, ...) or HelionOverrides (exp, where, ...) implements, the
# inherited operators, SIMDKernel.store_reduction (which calls HelionKernel.store),
# indirect_indexing (whose symbol HelionKernel's indices read, see
# indirect_vars()) and the body's output. check_bounds, which the body of
# x.gather(1, arange-based index) holds next to its direct index, passes when
# Inductor proves the index in range (from its value ranges), and fails the
# compile with "Unsupported: check_bounds" otherwise.
HELION_OPS = (
    OrderedSet(
        name
        for cls in (HelionKernel, HelionOverrides)
        for name in vars(cls)
        if not name.startswith("_") and name in vars(OpsHandler)
    )
    | INHERITED_OPS
    | OrderedSet(["store_reduction", "indirect_indexing", "output"])
)


@functools.cache
def backend_ops(backend: str) -> OrderedSet[str]:
    """HELION_OPS less the ops that Helion's `backend` cannot compile.
    HelionOverrides writes an op as a torch call, e.g. torch.lgamma(x), which
    Helion compiles through the backend's Inductor op overrides. CuTe's have no
    lgamma, so a CuTe kernel with it would fail to compile with
    NotImplementedError; unsupported() names it instead: "Unsupported: lgamma".
    index_expr, value_expr and masked are HelionKernel code (hl.load, tile
    indices) rather than torch calls, rand is hl.rand(...), which CuTe
    compiles though its op overrides have no rand, and randn and randint64
    call helpers in rng.py."""
    cls = type(get_backend(backend).inductor_op_overrides())
    torch_calls = OrderedSet(
        name
        for name in vars(HelionOverrides)
        if name in vars(OpsHandler)
        and name
        not in ("index_expr", "value_expr", "masked", "rand", "randn", "randint64")
    )
    missing = OrderedSet(
        name for name in torch_calls if getattr(cls, name) is getattr(OpsHandler, name)
    )
    # Metal inherits a plain multiply, which can fuse with the next add.
    if cls.mul_rn is OpOverrides.mul_rn:
        missing.add("mul_rn")
    if not get_backend(backend).lowers_device_assertions:
        missing.add("device_assert_async")
    # hl._div_rn calls the backend's handler even under fast_math.
    handler = type(get_backend(backend).handler_op_overrides())
    if handler.div_rn is HandlerOpOverrides.div_rn:
        missing.add("div_rn")
    return HELION_OPS - missing


def has_dot(node: BaseSchedulerNode) -> bool:
    """Whether `node` holds a native matmul, which only HelionChoices lowers with
    cuda_backend "helion"."""
    return any(snode.is_native_matmul() for snode in node.get_nodes())


class Unsupported(RuntimeError):
    """A kernel that HelionKernel cannot emit yet. With cuda_backend "helion",
    it fails the compile, as HalideScheduling's Unsupported does."""


@functools.cache
def supported(backend: str) -> OrderedSet[str]:
    """The op and reduction names HelionKernel emits on Helion's `backend`."""
    return backend_ops(backend) | OrderedSet([*REDUCTIONS, "dot"])


def unsupported(node: SchedulerNode) -> list[str]:
    """What `node` uses that HelionKernel does not support: a dynamic shape, its
    op and reduction names that supported() lacks, e.g. "xor_sum",
    the numerics modes that are on (numerics_modes()), a CPU scalar input, a
    dynamic index, a direct index with a Where and an arg reduction over
    several dims."""
    body = node._body
    buffer = cast("ComputedBuffer", node.node)
    reduction_type = buffer.get_reduction_type()
    # HelionKernel tiles static sizes (supports_tiling()).
    if not all(isinstance(numel, (int, sympy.Integer)) for numel in node.group[1]):
        return ["dynamic_shape"]
    names = OrderedSet([*body.op_counts, *([reduction_type] if reduction_type else [])])
    # An arg reduction over several dims gets the flat index of its reduction
    # ranges, which loop reordering permutes: for torch.argmax(x) of a
    # transposed x, tile_r runs over x's storage, so its index is the storage
    # index of the max, not x's. Inductor passes the logical index along with
    # the value to Triton, MPS and C++, and to a backend with
    # BackendFeature.LOGICAL_INDEX_ARGREDUCE, which HelionScheduling does not
    # declare: HelionKernel.arg_reduce() reduces over tile_r's index.
    if isinstance(buffer.data, Reduction) and reduction_type in ARG_REDUCTIONS:
        dims = [size for size in buffer.data.reduction_ranges if size != 1]
        if len(dims) > 1:
            names.add("arg_reduction_over_dims")
    missing = [*sorted(names - supported(helion_config.backend)), *numerics_modes()]
    # x * torch.tensor(2.0): the kernel gets a CPU tensor, "Pointer argument
    # cannot be accessed from Triton (cpu tensor?)".
    if any(V.graph.is_unspec_arg(dep.name) for dep in node.read_writes.reads):
        missing.append("cpu_scalar_input")
    # x[:, :50] * 2 with a dynamic dim 1: the index holds that dim's stride,
    # "Unsupported Helion index: s27*((xindex//50)) + ...". An index may read
    # values (indirect0 in x.gather(1, i)), into a static dim: x[i] with a
    # dynamic dim 0 wraps a negative i by i + s0, "Unsupported Helion index: s0".
    known = OrderedSet([*body.var_ranges, *body.indirect_var_ranges])
    if not all(
        index.free_symbols <= known for index in body.indexing_exprs.values()
    ) or not all(
        isinstance(size, (int, sympy.Integer))
        for size in body.indirect_var_ranges.values()
    ):
        missing.append("dynamic_index")
    # x[torch.arange(10) - 1] wraps -1 at Where(p0 - 1 < 0, p0 + 9, p0 - 1),
    # which HelionKernel's index printer and bounds do not take.
    if any(index.has(Where) for index in body.indexing_exprs.values()):
        missing.append("where_index")
    return missing


def check_supported(nodes: Iterable[BaseSchedulerNode]) -> None:
    """Raises Unsupported for a C++ or FX wrapper, or for what one of `nodes`
    uses that HelionKernel does not support (unsupported())."""
    if not python_wrapper():
        raise Unsupported("cpp_wrapper" if V.graph.cpp_wrapper else "fx_wrapper")
    if missing := OrderedSet(
        name for node in nodes for name in unsupported(cast("SchedulerNode", node))
    ):
        raise Unsupported(", ".join(missing))


def define_partials_sum(
    splits: int, rnumel: int, *results: Sequence[torch.dtype]
) -> str:
    """The name of the wrapper's Helion kernel that sums a mix-order
    reduction's float32 [splits, rnumel] partials over the splits
    (HelionKernel.mix_order_partial_finishes()), defined once per shape and types of
    its results and tuned on its first call alone."""
    source = partials_sum_source(splits, rnumel, *results)
    wrapper = V.graph.wrapper_code
    if source in wrapper.src_to_kernel:
        return wrapper.src_to_kernel[source]
    name = f"helion_partials_sum_{wrapper.next_kernel_suffix()}"
    wrapper.src_to_kernel[source] = name
    wrapper.add_import_once("from torch._inductor.codecache import PyCodeCache")
    if helion_config.tune_in_sequence:
        wrapper.add_import_once(
            "from helion.inductor.kernel_sequence import "
            "in_sequence as helion_in_sequence"
        )
    wrapper.define_kernel(
        name,
        HelionScheduling.format_kernel_definition(name, source),
        gpu=False,
        standalone=True,
    )
    return name


def sum_partials(partials: torch.Tensor) -> torch.Tensor:
    """A mix-order reduction's float32 [splits, r] partials summed over the splits,
    with the adds of partials_sum_source()'s kernel: every 8 splits in a float32
    tree, the trees and the splits left over in float64."""
    splits, r = partials.shape
    trees = splits // 8
    terms = partials[: trees * 8].view(trees, 8, r).unbind(1)
    while len(terms) > 1:
        terms = [a + b for a, b in zip(terms[::2], terms[1::2], strict=True)]
    total = terms[0].double().sum(0)
    for split in partials[trees * 8 :].unbind():
        total = total + split.double()
    return total.float()


def define_partials_graph(splits: int, r: int) -> str:
    """The name of the wrapper's function that sums a mix-order reduction's
    [splits, r] partials over the splits, where one launch would leave SMs idle
    (splits_partials_sum()).

    It is the graph of sum_partials(), lowered and scheduled like any other, as
    Inductor compiles a matmul whose K it splits (torch._inductor.kernel.
    decompose_k): Inductor splits its reduction. 100,003 splits of 32 columns:
        for tile_y, tile_x in hl.tile([100, 32]):
            acc = hl.zeros([tile_y, tile_x], dtype=torch.float64)
            for tile_r in hl.tile(125):
                ...
    and then a kernel that sums the 100 rows."""
    # Its buffers are on the device it was compiled for, so each device has its own.
    device = V.graph.get_current_device_or_throw()
    name = f"partials_sum_{splits}_{r}_{device.type}{device.index}"
    written = V.graph.qualify_name(name)
    if written in V.graph.wrapper_code.already_codegened_subgraphs:
        return written
    with V.fake_mode:
        example = torch.empty(splits, r, dtype=torch.float32, device=device)
        module = make_fx(sum_partials, select_decomp_table())(example)
    # Two kernels. Inductor would split the 2,600 trees of 20,800 splits twice:
    #     for tile_y, tile_x in hl.tile([40, 32]):  # 65 trees each
    #     for tile_y, tile_x in hl.tile([20, 32]):  # 2 of those sums each
    #     for tile_x in hl.tile(32):  # 20 rows
    # Here the last kernel adds up the 40 rows. With the launch between them, 19,870
    # splits of 109 columns took Triton 16.4 us on a GB300, no less than one kernel
    # for all of it, and without it 12.3 us.
    for node in module.graph.nodes:
        node.meta[SPLIT_ONCE] = True
    graph = V.graph.make_subgraph(module, [example], name)
    with V.set_graph_handler(graph):
        graph.run(example)
        # The partials of a kernel's second sum begin anywhere in its workspace: behind
        # 16,385 splits of 17 columns they are at byte 1,114,180. Under
        # config.alignment_asserts_inputs the wrapper would assert multiples of 16.
        graph.unaligned_buffers.update(graph.graph_inputs)
    V.graph.wrapper_code.codegen_subgraph_common(
        Subgraph(name=name, graph_module=module, graph=graph)
    )
    return graph.name


def with_merged_loops(nodes: Sequence[BaseSchedulerNode]) -> BaseSchedulerNode:
    """The kernel of `nodes` as it is generated: after the fusion, Scheduler.merge_loops()
    merges the loops of each of them."""
    merged = []
    for node in nodes:
        if (
            config.loop_ordering_after_fusion
            and isinstance(node, SchedulerNode)
            and not node.is_template()
        ):
            node = copy(node)
            node.merge_loops()
        merged.append(node)
    if len(merged) == 1:
        return merged[0]
    return FusedSchedulerNode(merged[0].scheduler, merged)


class HelionScheduling(SIMDScheduling):
    """Inductor's CUDA scheduling for cuda_backend "helion", as HalideScheduling
    is for "halide", and the MPS device's under helion.backend "metal"
    (helion.inductor._register_mps()): every kernel is a Helion kernel, and a
    kernel HelionKernel cannot emit fails the compile with Unsupported."""

    kernel_type = HelionKernel  # pyrefly: ignore [bad-assignment]

    def __init__(self, scheduler: Scheduler | None) -> None:
        super().__init__(scheduler)
        self._template_scheduling = TritonScheduling(scheduler)
        # For HelionKernel.partial_orders, by codegen_mix_order_reduction().
        self.partial_orders: dict[str, list[int]] = {}
        # The nodes before the fusion and what its runs share, for
        # fusion_plan.LeastTraffic, and the run that it is in.
        self.unfused: tuple[SchedulerState, Refusals] | None = None
        self.ordered_fusion: OrderedFusion | None = None
        # The nodes that get a 16-bit float of their kernel as its buffer holds it, each
        # with the buffer (HelionCSEProxy.load()).
        self.rounded_loads: frozenset[tuple[str, str]] = frozenset()

    @classmethod
    def get_backend_features(cls, device: torch.device) -> OrderedSet[BackendFeature]:
        # Only what HelionKernel emits: in-place buffers, where an output takes
        # over the storage of an input of the kernel (kernel_params()). Without
        # the others, Inductor lowers scan and sort to aten kernels rather than
        # to ops Helion lacks. BUCKETIZE gives both bucketize and searchsorted
        # to HelionKernel.bucketize(), which emits the search inside the fused
        # kernel on CUDA. Where Inductor gates its mix-order check on a
        # feature (PyTorch 2.17:
        # https://github.com/pytorch/pytorch/pull/207497; before that it
        # asked for the Triton backend by name, which
        # HelionChoices.mix_order_reductions() answers), the mix-order pairs
        # of codegen_mix_order_reduction(), which can_fuse_mix_order() picks;
        # where it gates them on features (#207499), the dtypes and shapes
        # CSEProxy propagates and the fp32 compute of fp16 and bf16
        # (HelionCSEProxy._default(), upcast_compute_type()); and where it
        # gates its online softmax rewrite on one (#207498), that rewrite,
        # whose online_softmax_reduce HelionKernel emits (HelionPostGradPass
        # applies a copy of the rewrite before 2.17).
        features = OrderedSet([BackendFeature.INPLACE_BUFFERS])
        if device.type == "cuda":
            features.add(BackendFeature.BUCKETIZE)
        for feature in (
            MIX_ORDER_REDUCTION,
            DTYPE_SHAPE_PROPAGATION,
            UPCAST_TO_FP32,
            ONLINE_SOFTMAX,
        ):
            if feature is not None:
                features.add(feature)
        return features

    @classmethod
    def get_tiling_and_scores(
        cls,
        node_schedule: list[Any],
        numel: sympy.Expr,
        reduction_numel: sympy.Expr = sympy.S.One,
        coalesce_analysis: CoalesceVarAnalysis | None = None,
    ) -> tuple[dict[str, sympy.Expr], dict[str, sympy.Expr] | None]:
        """The N-D tiling that splits the kernel's flat ranges into the dims its
        tensors are indexed by (natural_tiling()), if it has more dims than one
        pointwise and one reduction dim; else Inductor's. Helion tiles N-D
        natively, and the kernel then indexes its tensors by tile instead of by
        // and % of a flat index. For the mean over H and W of a channels-last
        [128, 1536, 18, 18] tensor, the 1-D tiling {"x": 196608, "r0_": 324}
        reads it at

            1536*r + 497664*(tile_x.index // 1536) + tile_x.index % 1536

        and this one, {"y": 128, "x": 1536, "r0_": 324}, at

            1536*r + 497664*tile_y.index + tile_x.index

        a tile of a [128, 324, 1536] view, which the kernel subscripts by its
        tiles. Helion lowers the // and % of a reshaped index with sign
        corrections (it no longer knows the index is non-negative), and the
        backend does not see that consecutive tile_x are consecutive addresses,
        so its loads do not vectorize. A schedule with a matmul keeps
        Inductor's tiling unless it dropped a unit axis (dot_layouts()), loop
        merging flattened the matrix axes, or the tiling is that of y @ w while
        y @ b behind it has a matrix of b for each matrix of y."""
        inductor_tiling, scores = super().get_tiling_and_scores(
            node_schedule, numel, reduction_numel, coalesce_analysis
        )
        # Inductor tiles the kernel as its first product indexes the output. For y @ w,
        # y @ b with one w for all matrices of y, that is one matrix of rows and
        # columns, in which the rows of all matrices of y follow each other. If each
        # has a matrix of b to itself, there is no tile of b in it:
        #     in2[tile_y.index // 129, tile_r, tile_x]
        # With one b for all of them there is, and an MMA tile spans rows of several.
        for node in node_schedule:
            if not (isinstance(node, SchedulerNode) and has_dot(node)):
                continue
            ranges, _ = node.get_ranges()
            grid = cls.create_tiling(ranges, [reduction_numel])
            if len(grid) <= len(inductor_tiling):
                continue
            matrix, rows, *_ = node._body.iter_vars
            if any(
                index.has(matrix) and not index.has(rows)
                for index in node._body.indexing_exprs.values()
            ):
                inductor_tiling = grid
        for node in node_schedule:
            if isinstance(node, BaseSchedulerNode) and (layouts := dot_layouts(node)):
                ((rows_on_x, shape),) = layouts
                if shape:
                    return cls.create_tiling(shape, [reduction_numel]), scores
                if not isinstance(node, SchedulerNode):
                    return inductor_tiling, scores
                # When neither operand varies over M or N, Inductor can
                # merge both axes. In a 1-D loop the dot still emits
                #     tmp3 = tmp2.expand(tile_y, tile_r)
                # with no tile_y. Restore the axes from the dot's output.
                ranges, _ = node.get_ranges()
                *batch, m, n = cast("ComputedBuffer", node.node).get_size()
                # Keep [B*M, N] @ a shared weight a 2-D dot. Only
                # [M*N], [B, M*N] or [B*M*N] lost a matrix axis.
                if len(ranges) == 1 or (len(ranges) == 2 and batch == [ranges[0]]):
                    if rows_on_x:
                        m, n = n, m
                    size = [b for b in batch if b != 1] + [m, n]
                    tiling = cls.create_tiling(size, [reduction_numel])
                    if cls.tiling_is_compatible(
                        node_schedule, numel, reduction_numel, tiling
                    ):
                        return tiling, scores
                return inductor_tiling, scores
        if dims := natural_tiling(node_schedule, numel, reduction_numel):
            tiling = cls.create_tiling(*dims)
            # More than one pointwise dim beside r0_, of Integer sizes.
            if len(tiling) > 2 and cls.tiling_is_compatible(
                node_schedule, numel, reduction_numel, tiling
            ):
                # Inductor's scores, which say whether the reduction reads
                # contiguous memory (SIMDKernelFeatures.get_reduction_hint()):
                # without them an online softmax over rdims of 1001 elements
                # gets the hint DEFAULT, and Triton's rule (persistent up to 64
                # elements, not 1024) loops over them twice.
                return tiling, scores
        return inductor_tiling, scores

    @staticmethod
    def format_kernel_definition(
        name: str,
        source: str,
        after: str | None = None,
        after_key: str = "",
        *,
        followed: bool = False,
    ) -> str:
        escaped = source.replace("\\", "\\\\").replace('"""', '\\"""')
        # A kernel tuned behind another loads its module under that kernel's
        # source (after_key): PyCodeCache gives graphs with the same source
        # one module and one Kernel, whose config the first graph to call it
        # selects, so a graph that calls the kernel behind other work must
        # not get it. In the same graph's code, behind the same kernel, it is
        # the same module.
        load = (
            f"PyCodeCache.load({name}_source{f', {after_key!r}' if after_key else ''})"
        )
        definition = f'{name}_source = """\\\n{escaped}"""\n{name} = {load}.kernel'
        if helion_config.tune_in_sequence:
            # The kernel's first call is tuned behind the first call of
            # kernel ``after``, the Helion kernel call just before it, or
            # alone (helion.inductor.codegen.sequence).
            followed_arg = ", followed=True" if followed else ""
            definition += (
                f'\n{name} = helion_in_sequence({name}, globals(), "{name}", '
                f"after={after!r}{followed_arg})"
            )
        return definition

    def generate_node_schedule(
        self,
        nodes: Sequence[BaseSchedulerNode],
        numel: sympy.Expr,
        rnumel: sympy.Expr,
        *,
        required_post_reduction_index: int | None = None,
    ) -> list[Any]:
        # Keep the dots in one K loop, after their operand producers and
        # before any epilogue that reads the completed accumulators.
        if required_post_reduction_index is None and any(map(has_dot, nodes)):
            dots = [n for n in nodes if has_dot(n)]
            # For s = sum(x*x), y = x*s, y @ w, put *both* s and y
            # first. Looking only at direct reads computes y before s.
            inputs = {name for dot in dots for name in dot.ancestors}
            prologues = []
            epilogues = []
            for node in nodes:
                if not has_dot(node):
                    if inputs.intersection(node.get_operation_names()):
                        prologues.append(node)
                    else:
                        epilogues.append(node)
            nodes = [*prologues, *dots, *epilogues]
        return super().generate_node_schedule(
            nodes,
            numel,
            rnumel,
            required_post_reduction_index=required_post_reduction_index,
        )

    def codegen_node_schedule(
        self, kernel_features: SIMDKernelFeatures
    ) -> SIMDKernel[Any] | MultiKernel:
        check_supported(kernel_features.scheduler_nodes())
        return super().codegen_node_schedule(kernel_features)

    @staticmethod
    def _fits_fusion_resources(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Whether a Metal kernel of node1 and node2 fused binds at most its
        MAX_DIRECT_BUFFER_SLOTS buffers (any pair fits on other backends):
        those its nodes read and none writes, and those they write that stay
        outside the kernel (read by another node, returned or mutated:
        Scheduler.can_buffer_be_removed_through_fusion()). Inductor's
        fusion_prevent_too_many_reads_and_writes() keeps only node1's writes
        inside, so its count depends on the order of the pair, which
        SIMDScheduling.can_fuse() swaps for a reduction and its epilogue
        (can_fuse_horizontal(epilogue, reduction)), and counts the buffers
        internal to a fused node2. Names are an estimate: a buffer read
        through several views, or a by-value scalar, takes a slot of its
        own."""
        if helion_config.backend != "metal":
            return True
        nodes = [*node1.get_nodes(), *node2.get_nodes()]
        fused = OrderedSet(node.get_name() for node in nodes)
        # A WeakDep orders a mutation after an earlier read and binds nothing.
        reads = OrderedSet(
            dep.name
            for node in nodes
            for dep in node.read_writes.reads
            if not isinstance(dep, WeakDep)
        )
        writes = OrderedSet(
            dep.name for node in nodes for dep in node.read_writes.writes
        )
        outside = OrderedSet(
            name
            for name in writes
            if not node1.scheduler.can_buffer_be_removed_through_fusion(name, fused)
        )
        return len((reads - writes) | outside) <= MAX_DIRECT_BUFFER_SLOTS

    @staticmethod
    def _overwrites_before_read(
        node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Whether node2 stores to a tensor that node1 loads at another place, as the
        two nodes of x.copy_(x.t() + 1) do. In one kernel,

            for tile_y, tile_x in hl.tile([2048, 2048]):
                tmp0 = in0[tile_y, tile_x]     # in0 = x.t()
                ...
                out0[tile_y, tile_x] = tmp2    # out0 = x

        CTAs loaded elements that others had stored: 1.7 of 4.2 million were wrong
        on a GB300. The scheduler misses it. At first node1 loads x.t() column
        by column, at 2048*d0 + d1 like the stores to x, so fusable_weak_dep() drops
        the order of the two nodes. The loops of node1 are swapped only after that, to
        fuse it."""
        real_name = node2.scheduler.mutation_real_name
        return any(
            real_name.get(read.name, read.name) == real_name[write.name]
            and not (
                isinstance(read, MemoryDep)
                and isinstance(write, MemoryDep)
                and read.index == write.index
                and read.size == write.size
            )
            for write in node2.read_writes.writes
            if write.name in real_name
            for read in node1.read_writes.reads
        )

    def can_fuse(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
        """SIMDScheduling.can_fuse() without its check of a pointwise pair's
        tilings (config.triton.tiling_prevents_pointwise_fusion), which
        compares each node's tiling, from Inductor's select_tiling()
        (BaseSchedulerNode.get_tiling()), with the pair's, from
        natural_tiling() here (get_tiling_and_scores()): y = x.permute(0, 2,
        3, 1).contiguous() and y * 2, a pair natural_tiling() tiles [8, 1024,
        64], were two kernels, and y * 2 read y again. natural_tiling() cuts a
        fused kernel's space wherever any of its nodes' accesses need it, so
        the pair's tiling serves both nodes. Two native matmuls whose rows lie
        on different loop vars (a transposed product beside a plain one) never
        fuse: a kernel tiles its dots' rows on one axis
        (HelionKernel.dot_axes()). The same holds for two dots that restore
        different unit axes (dot_layouts())."""
        if not self._fits_fusion_resources(node1, node2):
            return False
        if self._overwrites_before_read(node1, node2):
            return False
        if not self._pair_takes(node1, node2):
            return False
        layouts = dot_layouts(node2)
        if len(dot_layouts(node1) | layouts) > 1:
            return False
        # The scalar axis dropped from the producer is restored inside
        # the dot. Fusing y = relu(a) into y @ b for b [128, 1], while
        # also returning y, asks for a store over [tile_y, tile_r, tile_x]
        # for a [tile_y, tile_r] value. Keep a separate producer.
        if any(shape for _, shape in layouts) and any(
            sn.is_native_matmul()
            and sn.used_buffer_names() & node1.get_buffer_names()
            and not all(
                node1.scheduler.can_buffer_be_removed_through_fusion(
                    name, node2.get_operation_names()
                )
                for name in node1.get_buffer_names()
            )
            for sn in node2.get_nodes()
        ):
            return False
        with config.patch({"triton.tiling_prevents_pointwise_fusion": False}):
            return super().can_fuse(node1, node2) and self._fits_dots(node1, node2)

    def _fits_dots(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
        """Whether a pointwise node over the outputs of a dot has loops that split into
        the tiles of their kernel. Inductor compares p = x @ b and
        p.view(129, 256) * c.t() by the number of their outputs alone. For b of
        [2, 76, 128] the kernel has

            for tile_z, tile_y, tile_x in hl.tile([2, 129, 128]):

        and no index of the 129 rows of the view: "CantSplit: 129 not divisible by 2".
        p.view(129, 256) * d fits for d of [129, 256]. Its loops over consecutive
        elements of p and of d become one when Scheduler.merge_loops() runs, after the
        fusion."""
        nodes = [*node1.get_nodes(), *node2.get_nodes()]
        dot = next(
            (
                node
                for node in nodes
                # A @helion.kernel in the compiled function has a TemplateBuffer.
                if isinstance(node.node, ComputedBuffer) and node.is_native_matmul()
            ),
            None,
        )
        if dot is None:
            return True
        numel, k = cast("tuple[sympy.Expr, sympy.Expr]", dot.group[1])
        readers, others = [], []
        for node in nodes:
            reads = isinstance(node, SchedulerNode) and node.group[1] == (numel, 1)
            (readers if reads else others).append(node)
        if not readers:
            return True
        # Without the readers: one that does not fit makes get_tiling_and_scores() keep
        # a merged M * N loop, in which the dot has no tile_y.
        tiles = self.select_tiling(with_merged_loops(others).get_nodes(), numel, k)
        return all(
            HelionKernel.is_compatible(tiles.values(), node.get_ranges(), k)
            for node in with_merged_loops(readers).get_nodes()
            if isinstance(node, SchedulerNode)
        )

    def _pair_takes(self, node1: BaseSchedulerNode, node2: BaseSchedulerNode) -> bool:
        """Whether a mixed pair can take `node2` beside `node1`, one of its two sides.
        True if `node1` is in no pair. The rules for two nodes that make up a pair
        (HelionChoices.takes_mix_order_pair()) hold for what joins it, too:

        Neither side takes what CuTe needs apart (cute_keeps_apart()).

        The side over x takes no producer of its reductions
        (holds_reduction_prologue()). For
            y = x * x; return x.sum(1), x.sum(0), y, y.sum(0)
        the wrapper would read y before its allocation (UnboundLocalError):
            helion_fused_sum_0(..., reinterpret_tensor(buf3, ...), ...)
            buf3 = empty_strided_cuda(...)
            helion_fused_mul_1(..., reinterpret_tensor(buf3, ...))

        And it takes only reductions of the same [x, r]. Inductor compares the loops.
        For an x of [65536, 384]
            return x.sum(1), x.sum(0), x.view(512, 128, 384).sum(1)
        the last sum has those of the split x.sum(0). The pair undoes the split, and
        codegen would fail:
            unexpected group: (65536, 384) != (128, 196608)
        A pair of join_sums_over_x() takes no further reduction at all, on either side. The
        sums over x that can join have done so, and _can_join() has not seen a reduction
        over r that comes later. It could be a slow one there, as the amax in
            return x.sum(-1), x.sum(0), x.amax(-1)
        if Inductor compares one reader of x at a time. Nor does one of Inductor's own
        pairs take a sum that waits for join_sums_over_x()."""
        pair = node1.scheduler.get_fused_node(node1)
        if not isinstance(pair, FusedMixOrderReductions):
            return True
        run = self.ordered_fusion
        joined = run is not None and run.only_joins(pair.node2, node2)
        if cute_keeps_apart(*pair.get_nodes(), node2, joined=joined):
            return False
        if joined and node2.is_reduction():
            return False
        if node1 is not pair.node2:
            return True
        return (
            not holds_reduction_prologue(node1, node2)
            and orders_partials(node2)
            and len(reduced_sizes(node1, node2)) == 1
        )

    def can_fuse_vertical(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        # Scheduler.can_fuse_vertical needs the reindexed write to match the
        # split's read. This is the last check on its success path; Inductor
        # rolls back earlier failures. Take the split's loops off the node
        # again until fuse(): they would keep other nodes from it. For
        # y = x * x.sum(-1, keepdim=True); return y, y.sum(0), y could no
        # longer join the first sum, which loads x as y does:
        #     for tile_x in hl.tile(65536):
        #         out0[tile_x] = torch.sum(in0[tile_x, :], -1)
        #     for tile_y, tile_x in hl.tile([512, 384]):
        #         for tile_r in hl.tile(128):
        #             tmp0 = in0[tile_y, tile_r, tile_x]
        #             tmp1 = in1[tile_y, tile_r]
        run = self.ordered_fusion
        if run is None or (trial := run.reindexes.pop((node1, node2), None)) is None:
            return self.can_fuse(node1, node2)
        try:
            fuses = self.can_fuse(node1, node2)
            if fuses:
                run.reindexes[node1, node2] = dataclasses.replace(
                    trial, loops=SavedLoops(trial.loops.node)
                )
            return fuses
        finally:
            trial.loops.install()

    def _native_matmul_row_epilogue_can_fuse(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        return isinstance(node2, SchedulerNode) and HelionChoices.matmul_reduction(
            [*node1.get_nodes(), node2]
        )

    @staticmethod
    def describe_matmul_reduction(nodes: Sequence[SchedulerNode]) -> MatmulReduction:
        dot, row = nodes[0], nodes[-1]
        (product,) = row.read_writes.reads
        assert isinstance(row.node, ComputedBuffer)
        (_, width), _ = dot.get_ranges()
        persistent = HelionChoices.full_reduction_width(int(width))
        # For a short axis, transpose the product if needed to turn that
        # axis into a full row. Partial tiles keep the output orientation.
        outer = not persistent and HelionChoices.reduces_matrix_rows(dot)
        return MatmulReduction(
            product.name, row.node, "y" if outer else "x", persistent
        )

    def _codegen_native_matmul_row_epilogue(self, nodes: list[SchedulerNode]) -> Any:  # noqa: ANN401
        epilogue = self.describe_matmul_reduction(nodes)
        if epilogue.persistent:
            return super()._codegen_native_matmul_row_epilogue(nodes)
        # Reuse the original reduction's codegen over the partials. Build
        # the fold before finalizing the dot as that can remove its input
        # from the scheduler's live buffers.
        row = nodes[-1]
        features = self._kernel_features_from_nodes([row])
        fold = HelionKernel(
            self.create_tiling([features.numel], [features.reduction_numel]),
            features=features,
            override_persistent_reduction=True,
            override_cooperative_reduction=False,
            no_runs=True,
            fold=epilogue,
        )
        self.codegen_node_schedule_with_kernel(features.node_schedule, fold)
        kernel = super()._codegen_native_matmul_row_epilogue(nodes)
        with V.set_kernel_handler(fold):
            source = fold.codegen_kernel()
            fold.kernel_name = self.define_kernel(source, features.node_schedule, fold)
            self._launch_kernel_and_cleanup(fold, [row], free_buffers=False)
        V.graph.wrapper_code.writeline(f"del {epilogue.partials}")
        return kernel

    def _codegen_native_matmul_row_epilogue_with_kernel(
        self,
        nodes: list[SchedulerNode],
        kernel: HelionKernel,
        m: sympy.Expr,
        n: int,
        first_row_node: int,
    ) -> None:
        assert kernel.epilogue is not None
        with kernel:
            kernel.store_buffer_names.add(kernel.epilogue.output.get_name())
            self._codegen_node_schedule_body(kernel.features.node_schedule, kernel)
            kernel.codegen_body()

    def can_fuse_mix_order(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        """Helion's conditions on a pair that passes Inductor's mix-order
        check (MixOrderReduction.can_fuse(), which asks this last, from
        PyTorch 2.17 on), so that every caller of that check gets the answer
        that HelionChoices.mix_order_reductions() gives before 2.17:
        mix_order_candidates() and takes_mix_order_pair()."""
        return HelionChoices.mix_order_candidates(
            node1, node2
        ) and HelionChoices.takes_mix_order_pair(node1, node2)

    def can_fuse_horizontal(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        # SIMDScheduling asks MixOrderReduction, which before PyTorch 2.17
        # takes Triton kernels only.
        return HelionChoices.mix_order_reductions(node1, node2) or self.can_fuse(
            node1, node2
        )

    def fuse(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> FusedSchedulerNode:
        if HelionChoices.mix_order_reductions(node1, node2):
            # Reached only without BackendFeature.MIX_ORDER_REDUCTION (before
            # PyTorch 2.17): from then on mix_order_reductions() is False and
            # super().fuse() builds the node from Inductor's plan. The
            # constructor's required row_groups came later
            # (https://github.com/pytorch/pytorch/pull/208218), so this
            # two-argument call matches every torch that reaches it.
            # pyrefly: ignore [missing-argument]
            return FusedMixOrderReductions(node1, node2)
        run = self.ordered_fusion
        if run is not None and (trial := run.reindexes.pop((node1, node2), None)):
            trial.loops.install()
            run.reordered |= node1.is_reduction()
        fused = super().fuse(node1, node2)
        fused_reindex(fused)
        return fused

    def codegen_node(
        self, node: FusedSchedulerNode | SchedulerNode
    ) -> SIMDKernel[Any] | MultiKernel | None:
        # A pointwise node reindexed onto a reduction that did not take it
        # walks its own loops again (reindex_onto_reduction()).
        restore_unfused_reindex(node)
        kernel = super().codegen_node(node)
        removed = V.graph.scheduler.removed_ops
        if all(part.get_name() in removed for part in node.get_nodes()):
            # A pair has emitted all that is in this kernel (partial_reductions()).
            # Inductor can have opened a context for it, a memory pool or a CUDA stream,
            # which needs a body:
            #     with torch.cuda.use_mem_pool(...):
            #     return (buf1, buf3, )
            # IndentationError: expected an indented block after 'with' statement
            V.graph.wrapper_code.writeline("pass")
        return kernel

    def codegen_mix_order_reduction(self, node: FusedMixOrderReductions) -> None:
        """One Helion kernel for a mix-order pair, reductions over r and over x
        of one [x, r] array (can_fuse_mix_order(), or
        HelionChoices.mix_order_reductions() before PyTorch 2.17):
        SIMDScheduling's codegen, with Helion's split of x (mix_order_split(),
        a divisor of x if one fits, whose view [splits, split, r] the kernel
        then indexes) in place of its search over powers of two. The kernel
        tiles the splits (tile_y) and loops over the x of a split (tile_x),
        reading each rdim as one block; it sums the terms of the reduction over
        x across its split into a partial, which it writes to a workspace that
        the wrapper reduces over the splits. For RMSNorm's backward over
        [1152000, 512]:
            for tile_y in hl.tile(9000):
                rdim = hl.zeros([tile_y, 512]).size(1)
                part0 = hl.zeros([tile_y, rdim], dtype=torch.float32)
                for tile_x in hl.tile(128):
                    tmp3 = in2[tile_y, tile_x, :].to(torch.float32)
                    ...
                    out0[tile_y, tile_x, :] = tmp20.to(torch.bfloat16)
                    part0 = part0 + torch.sum(tmp25, 1)
                ws[0, tile_y, :] = part0
        and then (see ``HelionKernel.mix_order_partial_finishes()``)
            helion_partials_sum_1(
                workspace_0[0 : 4608000].view(9000, 512), buf3.view(-1)
            )
        or, of many splits of few columns (``splits_partials_sum()``),
            buf3 = partials_sum_100003_32_cuda0(
                [workspace_0[0 : 3200096].view(100003, 32)]
            )[0].view([32])
        or, at ``autotune_effort="none"`` or with dynamic extents,
            buf3 = workspace_0[0 : 4608000].view(9000, 512).sum(dim=0).view([512])"""
        check_supported(node.get_nodes())
        numel, _ = MixOrderReduction.get_numel_rnumel(node.node1)
        device = node.node1.get_device()
        assert device is not None
        split = mix_order_split(int(numel), device)
        # The kernel no longer sees where the reductions over x store.
        if MIX_ORDER_FINISHES:
            self.partial_orders = {
                term.get_outputs()[0].node.get_name(): partial_order(term)
                for term in node.node2.get_nodes()
                if isinstance(term, SchedulerNode) and term.is_reduction()
            }
        with config.patch({"triton.mix_order_reduction_split_size": split}):
            if node.node2.ancestors & node.node1.get_operation_names():
                # A sum over x of what the loop computes (mix_order). Inductor's
                # public method checks that neither node needs the other.
                self._codegen_mix_order_reduction(node.node1, node.node2)
            else:
                super().codegen_mix_order_reduction(node)

    def codegen_template(
        self,
        template_node: BaseSchedulerNode,
        epilogue_nodes: Sequence[BaseSchedulerNode],
        prologue_nodes: Sequence[BaseSchedulerNode],
        **kwargs: Any,  # noqa: ANN401
    ) -> str | None:
        # Refused before rendering, which autotunes the Helion kernel: the
        # source it emits is Python (MetalScheduling refuses a C++ wrapper
        # there too).
        if not python_wrapper():
            raise Unsupported("cpp_wrapper" if V.graph.cpp_wrapper else "fx_wrapper")
        # A @helion.kernel called in the compiled function is Helion's own
        # template, which renders its Helion kernel and emits it through
        # TritonScheduling (emit_kernel_override), as with cuda_backend "triton".
        # Emitted as a generated kernel instead, its source fails to load:
        # "SyntaxError: expected '('". The prologues and epilogues fused into it
        # (torch_compile_fusion) need Inductor's dtype propagation for Triton,
        # without which "AssertionError: TritonCSEVariable must have dtype".
        # Other templates (CUTLASS's) are not Helion kernels.
        if not isinstance(template_node.node, HelionTemplateBuffer):
            raise Unsupported("template")
        with config.patch(cuda_backend="triton"):
            return self._template_scheduling.codegen_template(
                template_node, epilogue_nodes, prologue_nodes, **kwargs
            )

    def codegen_combo_kernel(
        self, combo_kernel_node: ForeachKernelSchedulerNode
    ) -> None:
        """One kernel for the loops of a list (GroupForeach), a loop for each. For
        torch._foreach_add([x, y], 1.5) over 512 and 256 elements:

            block_x = hl.register_block_size(512)
            for tile_x in hl.tile(512, block_size=block_x):
                tmp0 = in0[tile_x]
                tmp1 = 1.5
                tmp2 = tmp0 + tmp1
                out0[tile_x] = tmp2
            for tile_x in hl.tile(256, block_size=block_x):
                tmp0 = in1[tile_x]
                tmp1 = 1.5
                tmp2 = tmp0 + tmp1
                out1[tile_x] = tmp2"""
        if not isinstance(combo_kernel_node, ListLoops):
            # SIMDScheduling's combo kernels are Triton's: "expected
            # self.kernel_type to subclass TritonKernel". Some versions of
            # PyTorch group nodes for config.combo_kernels without asking the
            # backend for BackendFeature.FOREACH (test_unsupported).
            raise Unsupported("combo_kernels")
        loops: list[HelionKernel] = []
        for member in combo_kernel_node.get_subkernel_nodes():
            nodes = [*member.get_nodes()]
            check_supported(nodes)
            numel, _ = cast("tuple[sympy.Expr, sympy.Expr]", nodes[0].group[1])
            schedule = self.generate_node_schedule(nodes, numel, sympy.S.One)
            features = SIMDKernelFeatures(schedule, numel, sympy.S.One)
            tiling = self.create_tiling([numel], [sympy.S.One])
            loops.append(HelionKernel(tiling, features=features, shares_block=True))
        # Longest first: the short tails then come together, at the end of the launch.
        # And the first loop bounds the block sizes of the search.
        loops.sort(key=lambda loop: -int(loop.extents["x"]))
        first, *siblings = loops
        for loop in loops:
            # One list of parameters. The values stay the loop's own: a tensor that two
            # loops read is loaded in both.
            loop.args = first.args
            loop.arguments = first.arguments
            self.process_kernel(loop, loop.features.node_schedule)
            loop.codegen_body()
        for loop in siblings:
            metrics.generated_kernel_count -= 1
            first.inplace_update_buffers.update(loop.inplace_update_buffers)
            # What codegen_kernel() writes around the loops.
            first.extra_imports.update(loop.extra_imports)
            first.uses_rand |= loop.uses_rand
        schedule = [node for loop in loops for node in loop.features.node_schedule]
        with (
            V.set_kernel_handler(first),
            config.patch(**self._collect_config_patches(schedule)),
        ):
            source = first.codegen_kernel(siblings=siblings)
        first.kernel_name = self.define_kernel(source, schedule, first)
        self._launch_kernel_and_cleanup(first, [*combo_kernel_node.get_nodes()])

    def codegen_node_schedule_with_kernel(
        self, node_schedule: list[Any], kernel: SIMDKernel[Any]
    ) -> None:
        helion_kernel = cast("HelionKernel", kernel)
        helion_kernel.partial_orders = self.partial_orders
        helion_kernel.rounded_loads = self.rounded_loads
        super().codegen_node_schedule_with_kernel(node_schedule, kernel)
        # What only emitting the kernel shows: an indirect index that needs a
        # bounds check (HelionKernel.check_bounds()), an op the kernel cannot
        # express (HelionKernel.randint64()).
        if helion_kernel.needs_bounds_check:
            raise Unsupported("check_bounds")
        if helion_kernel.unsupported_ops:
            raise Unsupported(", ".join(helion_kernel.unsupported_ops))

    def _codegen_node_schedule_body(
        self, node_schedule: list[Any], kernel: SIMDKernel[Any]
    ) -> None:
        """SIMDScheduling's emission of the node schedule, once for each
        segment of a segmented pointwise axis (HelionKernel.segment_axis()):
        every node of the kernel, for the first segment and then the next
        (HelionKernel.pointwise_segment()). Each segment starts from the store
        cache the first one started with, as an rdim's segments do, so that a
        load of a buffer the kernel stores reads its own segment's part."""
        helion_kernel = cast("HelionKernel", kernel)
        if kernel.mix_order_reduction and helion_config.backend == "cute":
            # No output takes the buffer of an input. CuTe may run the body of the
            # loop over tile_x more than once: for each lane of a row, or again to
            # finish the reduction over r. For c = a.sum(1, True) + p * q beside
            # (x * p * q).sum(1) and x.sum(0), decide_inplace_update() would give c
            # the buffer of a.sum(1, True):
            #     tmp0 = in_out0[tile_y, tile_x]
            #     tmp3 = tmp1 * tmp2
            #     tmp4 = tmp0 + tmp3
            #     in_out0[tile_y, tile_x] = tmp4
            # and each run would add p * q once more, without an error.
            with config.patch(inplace_buffers=False):
                super()._codegen_node_schedule_body(node_schedule, kernel)
            return
        if helion_kernel.segments:
            self.codegen_rdim_segments(node_schedule, helion_kernel)
            return
        if helion_kernel.axis_segments is None:
            super()._codegen_node_schedule_body(node_schedule, kernel)
            return
        _, segments = helion_kernel.axis_segments
        store_cache = dict(helion_kernel.cse.store_cache)
        for index, (start, end) in enumerate(segments):
            helion_kernel.cse.store_cache.clear()
            helion_kernel.cse.store_cache.update(store_cache)
            with helion_kernel.pointwise_segment(start, end):
                if index == 0:
                    super()._codegen_node_schedule_body(node_schedule, kernel)
                else:
                    # The emitting pass of _codegen_node_schedule_body(), whose
                    # indexing pass the first segment ran.
                    with contextlib.ExitStack() as stack:
                        for node in node_schedule:
                            if node is DisableReduction:
                                stack.enter_context(kernel.disable_reduction())
                            elif node is EnableReduction:
                                stack.close()
                            else:
                                node.codegen(
                                    kernel.split_and_set_ranges(node.get_ranges())
                                )
                if helion_kernel.segment_loops:
                    # Its own top-level loop (HelionKernel.codegen_segment_loops()).
                    helion_kernel.end_segment_loop(start, end)

    def codegen_rdim_segments(
        self, node_schedule: list[Any], kernel: HelionKernel
    ) -> None:
        """SIMDScheduling._codegen_node_schedule_body() for a kernel that emits
        nodes over the segments of its rdim (HelionKernel.rdim_segment()).

        A reduction runs its body for each segment in turn and reduces them all
        together after the last (HelionCSEProxy.reduction()). The pointwise
        nodes behind the reductions, kernel.segment_nodes, run all of them for
        one segment, then the next, so that a node reads an earlier one's part
        of the segment through the CSE store cache."""

        def emit(nodes: Sequence[SchedulerNode]) -> None:
            for node in nodes:
                self._prepare_loop_body(node._body)
            ranges = [kernel.split_and_set_ranges(n.get_ranges()) for n in nodes]
            # Each segment starts from the store cache the group started with: a
            # node that stores a buffer the group reads (x.add_(...) of a load of
            # x) would otherwise hand the next segment its own stored part as x.
            store_cache = dict(kernel.cse.store_cache)
            for lo, hi in kernel.segments:
                kernel.cse.store_cache.clear()
                kernel.cse.store_cache.update(store_cache)
                with kernel.rdim_segment(lo, hi):
                    for node, index_vars in zip(nodes, ranges, strict=True):
                        node.codegen(index_vars)

        # As in SIMDScheduling, before the kernel names its first buffer.
        nodes = list(NodeScheduleMarker.only_nodes(node_schedule))
        for node in nodes:
            node.decide_inplace_update()
        tail = [node for node in nodes if node.get_name() in kernel.segment_nodes]
        with contextlib.ExitStack() as stack:
            for node in node_schedule:
                if node is DisableReduction:
                    stack.enter_context(kernel.disable_reduction())
                elif node is EnableReduction:
                    stack.close()
                elif node in tail:
                    if node is tail[0]:
                        emit(tail)
                elif kernel.reduce_segments and node.is_reduction():
                    emit([node])
                else:
                    self._prepare_loop_body(node._body)
                    node.codegen(kernel.split_and_set_ranges(node.get_ranges()))

    def create_kernel_choices(  # pyrefly: ignore [bad-override]
        self,
        kernel_features: SIMDKernelFeatures,
        kernel_args: list[Any],
        kernel_kwargs: dict[str, Any],
    ) -> Sequence[SIMDKernel[Any]]:
        cute = helion_config.backend == "cute"
        if cute and kernel_kwargs.get("mix_order_reduction"):
            # A loop that reduces over r and over x. There CuTe can run what needs no
            # reduction over r once for each lane of r. So the sum of a row of one value
            # stays a reduction, for an update in place that waits for it. As a product,
            #     tmp4 = tmp2 + tmp3  # tmp0 * 80.0 + 0.0
            #     in3[tile_y, tile_x] = tmp12 + tmp4
            # adds the sum 80 times, without an error. The rows that the loop reduces
            # over x give the reduction its threads.
            kernel_kwargs = {**kernel_kwargs, "keeps_reductions": True}
        (kernel,) = self.choose_kernel(kernel_features, kernel_args, kernel_kwargs)
        if (
            not cute
            or kernel.mix_order_reduction
            or all(
                node.is_reduction() or write.is_contiguous()
                for node in kernel_features.scheduler_nodes()
                for write in node.read_writes.writes
            )
        ):
            return [kernel]
        self.probe(kernel_features, kernel)
        if kernel.scatters_rdim and not kernel.reduces_rdim:
            # The sum of a row of one value, and a store of that row at a loaded index:
            #     rdim = hl.zeros([tile_x, 512]).size(1)
            #     tmp4 = tmp2 + tmp3  # tmp0 * 512.0 + 0.0
            #     out1[hl.arange(rdim) + 512*tmp5.reshape([tile_x, 1])] = ...
            # Without a reduction, the CuTe backend has no threads for hl.arange(512) in
            # a store. For a tile_x of 1024 rows it takes the range for
            # tile_x.index // 2, and each row stores one element (KNOWN_GAPS.md,
            # cute-free-range-matched-to-a-tile-by-size). It refuses an hl.atomic_add()
            # at such an index. So the sum stays a reduction, and comparisons keep the r
            # that gives it threads.
            kernel_kwargs = {
                **kernel_kwargs,
                "keeps_reductions": True,
                "keeps_carries": True,
            }
        return self.choose_kernel(kernel_features, kernel_args, kernel_kwargs)

    def choose_kernel(
        self,
        kernel_features: SIMDKernelFeatures,
        kernel_args: list[Any],
        kernel_kwargs: dict[str, Any],
    ) -> list[HelionKernel]:
        """The kernel for create_kernel_choices(), in a list. What it needs of its rdim
        and axes shows in kernels that are emitted only to tell (probe())."""
        (tiling,) = kernel_args
        if not HelionKernel.supports_tiling(tiling):
            raise Unsupported(f"tiling {tiling}")
        # In Inductor's native matmul row epilogue the indexing
        # schedule includes the reduction, the outer schedule does not.
        if (
            _HAS_MATMUL_ROW_EPILOGUE
            and kernel_features.indexing_node_schedule
            is not kernel_features.node_schedule
        ):
            nodes = list(kernel_features.indexing_scheduler_nodes())
            split = self._native_matmul_row_split(nodes)
            if split is not None and split[2] < len(nodes):
                kernel_kwargs = {
                    **kernel_kwargs,
                    "matmul_reduction": self.describe_matmul_reduction(nodes),
                }
        kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        if kernel.unrolls_runs and kernel.persistent_reduction:
            # A Welford's runs that unroll_runs() declines would stay a tile of
            # the outer loop, which the CuTe backend refuses at every config
            # ("threads sharing a tile axis race on a tensor in a body a later
            # pass rewrites (_helion_lane_reduce)"): such a kernel reads its
            # rdim flat, as it did before it read runs.
            self.probe(kernel_features, kernel)
            if not kernel.runs_unroll():
                kernel_kwargs = {**kernel_kwargs, "no_runs": True}
            kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        if kernel.mix_order_reduction:
            return [kernel]
        # A comparison of an index with an integer cuts an axis into segments
        # (HelionKernel.note_axis_cut(), pointwise_segments()) or the rdim of a
        # persistent reduction, for the reductions too (reduction_segments())
        # or for what trails them alone (rdim_segments()): a cat's or pad's
        # ops.masked() compares so, and so may any member (a where over an
        # iota). The probe that finds the cuts runs for a kernel with a
        # masked part, and for a pointwise kernel of three tile axes, which it
        # probes for axis_splits() anyway.
        masked = masked_parts(kernel_features.node_schedule)
        if not kernel.persistent_reduction:
            # A pointwise kernel of three tile axes, all natural_tiling() tiles,
            # may have joined two dims into one that an index no view reads
            # divides again (HelionKernel.axis_splits()); the probe tells.
            pointwise = not kernel_features.is_reduction()
            wide = pointwise and len(kernel.outer_axes) >= 3
            if not (masked or wide):
                return [kernel]
            self.probe(kernel_features, kernel)
            return [
                self.with_pointwise_segments(
                    kernel_features, kernel, kernel_args, kernel_kwargs
                )
            ]
        # One block holds one run where the runs are a tile (HelionKernel.runs).
        long_rdim = "override_persistent_reduction" not in kernel_kwargs and (
            V.graph.sizevars.statically_known_gt(
                kernel.extents["r0_"], UNROLLED_RDIM_MAX
            )
        )
        # An rdim of under 16 that is no power of two, which no factory names
        # (factory_names_rdim()): a kernel that names it needs an input's full
        # rdim to (HelionKernel.codegen_rdim()), ConvBert's softmax over
        # rdims of 9,
        #     rdim = in0[tile_x, :].size(1)
        #     tmp1 = in1[((hl.arange(rdim) + 9*tile_x.index.reshape([tile_x, 1])) % 54)]
        # and loops over tile_r without one.
        short_rdim = (
            "override_persistent_reduction" not in kernel_kwargs
            and kernel.runs is None
            and not factory_names_rdim(int(kernel.extents["r0_"]))
        )
        group, earlier = self.trailing_nodes(kernel_features.node_schedule)
        cuttable = any(node._body.subblocks for node in group)
        if not (long_rdim or short_rdim or masked):
            return [kernel]
        self.probe(kernel_features, kernel)
        if not kernel.keeps_carries and kernel.pointwise_segments() is not None:
            # In a segment of x more comparisons lose their r: where a cat cuts x at
            # 64, 128*(x // 3) + x + r < 640 is x // 3 < 5 in the first segment, whose
            # x + r is below 128. The probe has not seen these.
            carries = {**kernel_kwargs, "keeps_carries": True}
            chosen = self.choose_kernel(kernel_features, kernel_args, carries)
            if any(final.axis_segments or final.segments for final in chosen):
                return chosen
            # It has none after all (keeps_pointwise_segments(), or a loop over the
            # rdim), so the probe has seen every comparison. As in probe(), take back
            # the count of the kernels that are not returned.
            metrics.generated_kernel_count -= len(chosen)
            kernel.keeps_one_tile = True

        def loops_over_rdim(probe: HelionKernel) -> bool:
            return (
                probe.uses_rdim
                and probe.rdim_anchor is None
                and (
                    short_rdim
                    or (
                        long_rdim
                        and not self.rolls_factory_rdim(
                            probe,
                            masked,
                            lambda: self.late_read_runs(
                                group, earlier, probe, kernel_features
                            ),
                        )
                    )
                )
            )

        loops = loops_over_rdim(kernel)
        if (
            (long_rdim or short_rdim)
            and not loops
            and kernel.lost_carries
            and kernel.welford_reduces()
        ):
            # A group from either part of a cat names the rdim, in0[tile_y, tile_x, :],
            # so that one block would hold it. A variance that loops over the rdim
            # with every tile in its comparisons keeps its loop, whose numerics one
            # block has not: groups of 2048 values of 2**120 have a finite mean and
            # the variance 0.
            carries = {**kernel_kwargs, "keeps_carries": True}
            self.probe(kernel_features, kept := HelionKernel(*kernel_args, **carries))
            loops = loops_over_rdim(kept)
        if masked and (parts := self.reduction_segments(kernel, loops)) is not None:

            def over_parts() -> HelionKernel:
                final = HelionKernel(*kernel_args, **kernel_kwargs)
                final.segment_nodes, final.segments = parts
                final.reduce_segments = True
                final.masked_dtypes = kernel.masked_dtypes
                return final

            # What the segments read and store shows only in their emission.
            trial = over_parts()
            self.probe(kernel_features, trial)
            if self.keeps_segments(trial):
                return [over_parts()]
        if loops:
            # A short rdim that the kernel names (rdim) but no input's full
            # rdim does (HelionKernel.rdim_anchor) has no name at all (no
            # factory's dim names it, factory_names_rdim()), and loops. An rdim
            # past UNROLLED_RDIM_MAX that the kernel names but no input's full
            # rdim does has a factory's dim, which Helion cannot roll where it
            # is a power of two:
            # x.flip(-1).sum(-1) over rdims of 131072 would read each rdim as
            # one block of 131072 lanes. Such a kernel loops over the rdim, as
            # Triton's rule has it, unless rolls_factory_rdim() says one block
            # holds it. A gather's rdim, in1[tmp1, :], needs no rdim name and
            # stays one block. The loop probes for the segments of a pointwise
            # axis as any loop does (HelionKernel.pointwise_segments()).
            looped_kwargs = {**kernel_kwargs, "override_persistent_reduction": False}
            looped = HelionKernel(*kernel_args, **looped_kwargs)
            if not masked:
                return [looped]
            self.probe(kernel_features, looped)
            return [
                self.with_pointwise_segments(
                    kernel_features, looped, kernel_args, looped_kwargs
                )
            ]
        # An rdim past UNROLLED_RDIM_MAX keeps its tail in one emission over the
        # whole rdim, which Helion can roll: a segment's dim is a literal
        # (HelionKernel.rdim_code()), which it cannot. The segments of a
        # pointwise axis leave the rdim whole, at any length: cat([x,
        # sigmoid(y)], 1) of two [4, 64, 3000] parts and its sum over the last
        # dim tile [4, 64] and read both parts as views, where one tile of
        # [4, 128] loads x and y behind masks for every element.
        segmented = (
            self.rdim_segments(group, earlier, kernel)
            if cuttable and not long_rdim
            else None
        )
        if segmented is None:
            return [
                self.with_pointwise_segments(
                    kernel_features, kernel, kernel_args, kernel_kwargs
                )
            ]
        kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        kernel.segment_nodes, kernel.segments = segmented
        return [kernel]

    @staticmethod
    def rolls_factory_rdim(
        kernel: HelionKernel, masked: bool, late: Callable[[], tuple[int, int]]
    ) -> bool:
        """Whether the persistent `kernel`, whose rdim past UNROLLED_RDIM_MAX
        no input names, stays one block: it loads a tensor along the rdim
        (HelionKernel.rdim_reads), stock Inductor compiles the kernel
        persistent as well (HelionKernel.stock_persistent(): its multi_kernel
        bound, inner rdims of up to 16384), and the backend runs that block
        faster than the loop (Backend.prefers_persistent_padded_reduction(),
        given whether the kernel has `masked` parts, how many tensors it reads
        along the rdim only after its reductions and the length of the rdim's
        contiguous runs, which `late` computes (late_read_runs()) once the
        cheaper tests pass: CuTe measured its own bound, with masked parts
        too, but keeps the default for a kernel with a late read over a power
        of two, whatever its runs, or in runs of an even or an unknown length;
        the default, which the other backends keep, is a padded block of at
        most 2048 and a loop for masked parts and for a power of two). A factory's
        dim of no power of two is a reduction dim of its own
        (CompileEnvironment.padded_extent_dim()) that Config.reduction_loops
        rolls; a power of two is its own dim, one block whatever the config,
        as stock's persistent kernel is: DenseNet's BatchNorm over a cat of 16 +
        160 bf16 channels of 128 images of 8 x 8 (rdim 8192, read through
        r // 64 and r % 64), the form cdmk's persistent kernel takes, ran 4.29
        us as one block against 6.91 us looped (GB300, cold full searches).
        Such a block holds every config's rdim, also one that leaves a thread
        hundreds of lanes, which the CuTe backend sums in one chain where
        stock's Triton kernel sums in a tree (KNOWN_GAPS.md's
        cute-persistent-lane-sums-chain). So a power of two is one block only
        where the tensors read along it sum exactly within a binade in any
        order (HelionKernel.rdim_reads_sum_exactly(): bf16 and fp16 inputs);
        a float32 input keeps the loop (or, but for a variance, the reduction of
        its parts, reduction_segments()). The float32 BatchNorm over a cat of the
        same shape, one block, summed a constant channel 13 float32 spacings
        off at the default config (32 threads, 256 lanes each), where stock's
        is exact. Its loop is exact there on both backends, as a variance
        merges the means of its blocks. (The CuTe backend's loop adds plain
        sums in one chain: KNOWN_GAPS.md's cute-looped-sums-chain.)
        The BatchNorm in training of an NCHW bf16 [32, 1152, 7, 7], whose rdim
        of 32 runs of 49 the kernel reads through r // 49 and r % 49:
            for tile_x in hl.tile(1152):
                rdim = hl.zeros([tile_x, 1568]).size(1)
                tmp0 = in0[49*tile_x.index.reshape([tile_x, 1]) + 56448*(hl.arange(rdim) // 49) + ((hl.arange(rdim) % 49))].to(torch.float32)
        keeps its values in registers for the normalize pass, which a loop
        reads again; the CuTe backend holds such a padded block on whole warps
        in predicated packets and its seeds reach that layout (the seed family
        cute_unrolled_masked_rows). Over [16, 64, 28, 28], an rdim of 12544
        that CuTe would hold only on 512-thread CTAs, each pass keeps its loop:
            for tile_r in hl.tile(12544):
        The searches behind both are in the message of the commit that added
        this rule."""
        # A HelionKernel's extents are constants (supports_tiling()).
        extent = int(kernel.extents["r0_"])
        if kernel.parts_kept_whole():
            # A BatchNorm over a cat that HelionChoices.parts_stay_persistent()
            # kept as one kernel while lowering, judging the block from stock's
            # bound for the split's hint, the cat's dtype and no late read: its
            # rdim stays that one block. Asked again here with this kernel's
            # tiling scores, stock's bound may differ, and the kernel would
            # then loop over every part behind its mask, 25.4 us where the
            # block took 4.27 and the layout split it replaced 7.12. Its sums
            # still add only the cat's 16-bit values (rdim_sums_exact): a
            # reduction of other values fused beside it keeps the loop.
            return bool(kernel.rdim_reads) and kernel.rdim_sums_exact
        if not (
            # A kernel whose reductions read only indices along the rdim, as of
            # torch.arange(3000), keeps its loop: none of the kernels this rule was
            # measured on had one.
            bool(kernel.rdim_reads)
            and (extent & (extent - 1) != 0 or kernel.rdim_reads_sum_exactly())
            and kernel.stock_persistent()
        ):
            return False
        late_reads, run = late()
        return get_backend(helion_config.backend).prefers_persistent_padded_reduction(
            extent, masked=masked, late_reads=late_reads, run=run
        )

    @classmethod
    def late_read_runs(
        cls,
        group: list[SchedulerNode],
        earlier: list[BaseSchedulerNode],
        kernel: HelionKernel,
        features: SIMDKernelFeatures,
    ) -> tuple[int, int]:
        """How many buffers `kernel` reads along its rdim only after its
        reductions (late_reads()), and, where it reads one, the length of the
        contiguous runs it reads the rdim in: natural_tiling()'s innermost
        reduction dim, the HW of an NCHW BatchNorm's runs over N (49 for a
        [96, 160, 7, 7] input). 0 for no late read, an rdim read strided (an
        outer reduction, HelionKernel.reads_strided_rdim()) or of sizes that
        are not constants."""
        late = cls.late_reads(group, earlier, kernel)
        if not late or HelionKernel.reads_strided_rdim(features):
            return late, 0
        dims = natural_tiling(
            features.node_schedule,
            features.numel,
            features.reduction_numel,
            max_reduction_dims=2,
        )
        return late, 0 if dims is None else int(dims[1][-1])

    @staticmethod
    def late_reads(
        group: list[SchedulerNode],
        earlier: list[BaseSchedulerNode],
        kernel: HelionKernel,
    ) -> int:
        """How many buffers the probed persistent `kernel` reads along its rdim
        only after its reductions: those the trailing nodes after the last
        reduction (trailing_nodes(): `group`, after `earlier`) load with an
        index that moves with r (HelionKernel.rdim_reads), that no node before
        them reads and that the kernel does not write. The residual of a
        residual BatchNorm in training, which only the normalize pass adds:
            tmp33 = in5[64*tile_x.index.reshape([tile_x, 1]) + 16384*(hl.arange(rdim) // 64) + ((hl.arange(rdim) % 64))].to(torch.float32)
            ...
            tmp34 = tmp32 + tmp33
        A per-x weight or bias (in3[tile_x]) moves with x alone, and the
        input the reductions read is read before them."""
        written = OrderedSet(
            name
            for node in (*earlier, *group)
            for buffer in node.get_outputs()
            for name in (buffer.get_name(), *buffer.get_mutations())
        )
        read_before = OrderedSet(
            dep.name for node in earlier for dep in node.read_writes.reads
        )
        late = OrderedSet(
            name
            for node in group
            for name in kernel.rdim_reads.get(node.get_name(), ())
            if name not in read_before and name not in written
        )
        return len(late)

    def probe(self, kernel_features: SIMDKernelFeatures, kernel: HelionKernel) -> None:
        """Emit the body into `kernel`, which tells what the kernel needs of its
        rdim and axes (rdim_anchor, rdim_cuts, axis_cuts)."""
        self.codegen_node_schedule_with_kernel(kernel_features.node_schedule, kernel)
        # The kernel emitted to tell is not the one returned: take back the
        # count its Kernel.__init__ added to metrics.generated_kernel_count,
        # which tests compare with the kernels a graph launches.
        metrics.generated_kernel_count -= 1

    def with_pointwise_segments(
        self,
        kernel_features: SIMDKernelFeatures,
        probe: HelionKernel,
        kernel_args: list[Any],
        kernel_kwargs: dict[str, Any],
    ) -> HelionKernel:
        """A fresh kernel, emitted over the segments of the pointwise axis
        whose cuts the `probe` saw (HelionKernel.pointwise_segments()), if it
        saw such cuts, and a pointwise one over the tiles that the axes it saw
        divided split into (HelionKernel.axis_splits())."""
        segments = probe.pointwise_segments()
        splits = [] if kernel_features.is_reduction() else probe.axis_splits()

        def fresh() -> HelionKernel:
            kernel = HelionKernel(*kernel_args, **kernel_kwargs)
            if segments is not None:
                kernel.segment_axis(*segments)
            if splits:
                kernel.split_axes(splits)
            return kernel

        if segments is not None and (
            probe.persistent_reduction or helion_config.backend == "metal"
        ):
            # What the segments read and store shows only in their emission.
            trial = fresh()
            self.probe(kernel_features, trial)
            if not self.keeps_pointwise_segments(trial):
                segments = None
        return fresh()

    @staticmethod
    def keeps_pointwise_segments(kernel: HelionKernel) -> bool:
        """Whether `kernel`, emitted over the segments of a pointwise axis
        (pointwise_segments()), is one that its backend takes as it takes the
        kernel of one tile:
        - A persistent reduction has several threads for each element of the axis,
          and CuTe has to order two stores of theirs to one tensor. The cat of two
          [2, 64, 2, 64] parts, stored as it is and transposed beside the maximum
          of each row, has such stores, as no view over the rows reads the
          transposed one:
              out3[128*(tile_x.index.reshape([tile_x, 1]) // 128) + ...] = tmp7
              out3[256 + 128*(tile_x.index.reshape([tile_x, 1]) // 128) + ...] = tmp25
          CuTe refused the default config ("threads sharing a tile axis race on a
          tensor in a body a later pass rewrites (_helion_lane_reduce), where the
          barrier ordering them cannot be placed").
        - On Metal each segment's views take buffer slots of their own, which
          _fits_fusion_resources() counted once a tensor: four [64, 300] parts and
          six [256, 300] tensors added to them are 11 tensors with the output, and
          32 buffers of the shader. The parameters counted here are 36, four more:
          a segment also has the other parts' loads, whose masks are false in it,
          and Helion drops those with their arguments."""
        if kernel.persistent_reduction and any(
            len(starts) > 1 for starts in kernel.segment_stores.values()
        ):
            return False
        return (
            helion_config.backend != "metal"
            or len(kernel.kernel_params()) <= MAX_DIRECT_BUFFER_SLOTS
        )

    @staticmethod
    def trailing_nodes(
        node_schedule: list[Any],
    ) -> tuple[list[SchedulerNode], list[BaseSchedulerNode]]:
        """The nodes over the rdim after a persistent reduction's last
        reduction, which HelionScheduling.rdim_segments() may emit over
        segments of the rdim, and the nodes before them."""
        group: list[SchedulerNode] = []
        earlier: list[BaseSchedulerNode] = []
        inside = True
        for node in node_schedule:
            if node is DisableReduction:
                inside = False
            elif node is EnableReduction:
                inside = True
            elif isinstance(node, BaseSchedulerNode):
                if (
                    isinstance(node, SchedulerNode)
                    and inside
                    and not node.is_reduction()
                ):
                    group.append(node)
                else:
                    earlier.extend(group)
                    group = []
                    earlier.append(node)
        return group, earlier

    @staticmethod
    def reduction_segments(
        kernel: HelionKernel, loops: bool
    ) -> tuple[list[str], list[tuple[int, int]]] | None:
        """A persistent reduction whose masked inputs split r into equal parts.
        Emit e.g. sum(a + b, -1) for cat([a, b], -1).sum(-1), then write each
        segment with that sum. Parts of unequal lengths cannot be added
        element by element, and their stores have no common placement.

        Nor can one write what its reductions read along r, as for
            t = torch.cat([a, b], -1) + y
            y.copy_(t - t.mean(-1, True))
        whose threads store y[tile_x, 384:768] while others load y[tile_x, 0:384].
        CuTe cannot tell these apart where a thread has several lanes, and refuses
        the kernel. The whole rdim is loaded and stored at the same elements.

        A variance that would loop over the whole rdim (`loops`) keeps its loop. The
        merges of its blocks lose less than one block: a thread would add 256 lanes
        of two float32 parts of 8192 in one chain (KNOWN_GAPS.md,
        cute-persistent-lane-sums-chain).
        """
        if (
            not kernel.rdim_cuts
            or kernel.runs is not None
            or kernel.fold is not None
            or kernel.epilogue is not None
            or kernel.reduces_tuples
        ):
            return None
        reductions = kernel.features.reduction_nodes()
        if not reductions or any(
            not isinstance(node, SchedulerNode)
            or not isinstance(node.node, ComputedBuffer)
            or node.node.get_reduction_type() in ARG_REDUCTIONS
            or (loops and node.node.get_reduction_type() == "welford_reduce")
            or not node._body.subblocks
            or node.get_name() not in kernel.rdim_cuts
            for node in reductions
        ):
            return None
        segments = kernel.rdim_cut_segments(
            (node.get_name() for node in reductions), reduce=True
        )
        if segments is None or any(
            name in kernel.updated_buffers
            for node in reductions
            for name in kernel.rdim_reads.get(node.get_name(), ())
        ):
            return None
        inside = True
        tail: list[str] = []
        written: OrderedSet[str] = OrderedSet()
        after_tail = False
        for node in kernel.features.node_schedule:
            if node is DisableReduction:
                inside = False
                after_tail |= bool(tail)
            elif node is EnableReduction:
                inside = True
            elif not isinstance(node, SchedulerNode):
                return None
            elif node.is_reduction():
                if tail:
                    return None
            elif inside:
                # Replaying the tail as one group cannot move a read across
                # an intervening x-only producer (DisableReduction).
                if after_tail:
                    return None
                tail.append(node.get_name())
                written.update(node.get_buffer_names())
            elif any(dep.name in written for dep in node.read_writes.reads):
                return None
        return tail, segments

    @staticmethod
    def keeps_segments(kernel: HelionKernel) -> bool:
        """Whether `kernel`, a reduction emitted over the segments of its rdim
        (reduction_segments()), is one that the backend runs as well as the
        whole rdim's. The whole kernel's probe does not tell:
        - Its reductions still have an input along the rdim. For
          r = hl.arange(32) and a cat t of two parts of 16,
              torch.where(r < 16, x, torch.where(r >= 16, x + 1, t))
          is x[tile_x] in one segment and x[tile_x] + 1 in the other, whose
          reduction now needs the backend to prove the broadcast.
          Keep the whole rdim when the segments lose their live loads.
        - An input names the segments (HelionKernel.note_rdim()) where a factory's
          dim does not do. The parts of
              torch.cat((a.flip(-1), b.flip(-1)), -1).sum(-1)
          are flat loads, which name none. With parts of 2**21 elements
              rdim = hl.zeros([tile_x, 2097152]).size(1)
          is one block of 2**21 lanes, which Helion cannot roll, and with parts of
          12 it is the number 12 (factory_names_rdim()).
        - A Metal kernel has a buffer slot for each part of an output, which
          _fits_fusion_resources() counted once."""
        start, end = kernel.segments[0]
        return (
            not kernel.reduces_broadcast
            and (
                not kernel.uses_rdim
                or kernel.rdim_anchor is not None
                or (
                    int(kernel.extents["r0_"]) <= UNROLLED_RDIM_MAX
                    and factory_names_rdim(end - start)
                )
            )
            and (
                helion_config.backend != "metal"
                or len(kernel.kernel_params()) <= MAX_DIRECT_BUFFER_SLOTS
            )
        )

    @staticmethod
    def rdim_segments(
        group: list[SchedulerNode],
        earlier: list[BaseSchedulerNode],
        kernel: HelionKernel,
    ) -> tuple[list[str], list[tuple[int, int]]] | None:
        """The nodes of a persistent reduction to emit over segments of the
        rdim (HelionKernel.rdim_segment()), and the segments: the trailing
        nodes (trailing_nodes()), when their comparisons of the rdim index cut
        the rdim (rdim_cut_segments()) and none reads an rdim that a node before
        them writes, whose value is the whole rdim's.

        No node before them may read parts of its rdim itself, these or others, as the
        reductions of a LayerNorm over cat([a, b], -1) do, a of 512 elements along r
        and b of 256. They load the whole rdim under the masks of the parts, and beside
            tmp5 = hl.load(in0, [hl.arange(rdim) + 512*...], extra_mask=tmp4)
            out0[tile_x, 0:512] = tmp38.to(torch.bfloat16)
            out0[tile_x, 512:768] = tmp51.to(torch.bfloat16)
        the kernel would have three rdims, of 768, 512 and 256 elements, where
            out0[tile_x, :] = tmp38.to(torch.bfloat16)
        has the one that its reductions load. For three the CuTe backend finds no
        packets, and refuses the default config of a softmax over two parts of 256.
        """
        segments = kernel.rdim_cut_segments(node.get_name() for node in group)
        if segments is None or any(
            node.get_name() in kernel.rdim_cuts for node in earlier
        ):
            return None
        # extents: the tile of the runs, where the rdim is one run (rdim_runs()).
        numel = sympy.Mul(
            kernel.extents["r0_"], *(kernel.extents[axis] for axis in kernel.outer_axes)
        )
        earlier_full = OrderedSet(
            name
            for node in earlier
            for name in node.get_buffer_names()
            if V.graph.sizevars.statically_known_equals(
                V.graph.get_buffer(name).get_numel(), numel
            )
        )
        if any(
            dep.name in earlier_full for node in group for dep in node.read_writes.reads
        ):
            return None
        return [node.get_name() for node in group], segments

    def define_kernel(
        self, src_code: str, node_schedule: list[Any], kernel: SIMDKernel[Any]
    ) -> str:
        wrapper = V.graph.wrapper_code
        if src_code in wrapper.src_to_kernel:
            return wrapper.src_to_kernel[src_code]
        fused_name = (
            get_fused_kernel_name(node_schedule, config.triton.descriptive_names)
            if config.triton.descriptive_names
            else ""
        )
        name = "_".join(
            part
            for part in ("helion", fused_name, wrapper.next_kernel_suffix())
            if part
        )
        wrapper.src_to_kernel[src_code] = name
        wrapper.add_import_once("from torch._inductor.codecache import PyCodeCache")
        if helion_config.tune_in_sequence:
            wrapper.add_import_once(
                "from helion.inductor.kernel_sequence import "
                "in_sequence as helion_in_sequence"
            )
        after = after_key = None
        if helion_config.tune_in_sequence and not any(
            # A workspace the call zeroes first is a memset launched between
            # the two calls (generate_workspace_allocation writes it before
            # the call): the kernel is tuned alone.
            workspace.zero_mode != WorkspaceZeroMode.UNINITIALIZED
            for workspace in kernel.args.workspace_args
        ):
            after = predecessor(wrapper)
        if after is not None:
            (after_source,) = (
                source
                for source, kernel_name in wrapper.src_to_kernel.items()
                if kernel_name == after
            )
            after_key = module_key(
                wrapper,
                name,
                after,
                after_source,
                cast("HelionKernel", kernel).call_args(),
            )
        # gpu=False keeps it out of the compile-time autotune block, which has
        # no PyCodeCache import.
        wrapper.define_kernel(
            name,
            self.format_kernel_definition(name, src_code, after, after_key or ""),
            gpu=False,
            standalone=True,
        )
        if helion_config.tune_in_sequence and wrapper.lines:
            note_definition(
                wrapper,
                name,
                wrapper.lines[-1],
                self.format_kernel_definition(
                    name, src_code, after, after_key or "", followed=True
                ),
            )
        return name
