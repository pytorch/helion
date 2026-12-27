from __future__ import annotations

import contextlib
import functools
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import sympy
from torch._inductor import config
from torch._inductor import metrics
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.common import OpOverrides
from torch._inductor.codegen.common import WorkspaceZeroMode
from torch._inductor.codegen.simd import SIMDScheduling
from torch._inductor.codegen.simd_kernel_features import DisableReduction
from torch._inductor.codegen.simd_kernel_features import EnableReduction
from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
from torch._inductor.codegen.triton import TritonScheduling
from torch._inductor.dependencies import WeakDep
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import MultiOutputReduction
from torch._inductor.ir import Reduction
from torch._inductor.ops_handler import OpsHandler
from torch._inductor.scheduler import BaseSchedulerNode
from torch._inductor.scheduler import FusedMixOrderReductions
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.utils import get_fused_kernel_name
from torch._inductor.utils import sympy_product
from torch._inductor.virtualized import V
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import Where

from ..._compiler._inductor.template_buffer import HelionTemplateBuffer
from ..._compiler.backend import HandlerOpOverrides
from ..._compiler.backend_registry import get_backend
from ..._compiler.metal._constants import MAX_DIRECT_BUFFER_SLOTS
from .. import config as helion_config
from ..choices import HelionChoices
from ..choices import fused_reindex
from ..choices import restore_unfused_reindex
from ..column_groups import group_width
from ..support import DTYPE_SHAPE_PROPAGATION
from ..support import MIX_ORDER_FINISHES
from ..support import MIX_ORDER_LAYOUTS
from ..support import MIX_ORDER_REDUCTION
from ..support import ONLINE_SOFTMAX
from ..support import UPCAST_TO_FP32
from ..support import dot_layouts
from ..support import factory_names_rdim
from ..support import is_native_matmul
from ..support import mix_order_split
from ..support import numerics_modes
from ..support import python_wrapper
from ..support import rank_node
from ..support import split_readers
from .columns import ColumnValues
from .kernel import ARG_REDUCTIONS
from .kernel import REDUCTIONS
from .kernel import HelionKernel
from .kernel import MatmulReduction
from .kernel import masked_parts
from .kernel import partial_order
from .kernel import partials_sum_source
from .kernel import separate_indexing_schedule
from .overrides import HelionOverrides
from .sequence import module_key
from .sequence import note_definition
from .sequence import predecessor
from .tiling import UNROLLED_RDIM_MAX
from .tiling import natural_tiling

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    import torch
    from torch._inductor.codegen.multi_kernel import MultiKernel
    from torch._inductor.codegen.simd import SIMDKernel
    from torch._inductor.scheduler import FusedSchedulerNode
    from torch._inductor.scheduler import Scheduler
    from torch._inductor.tiling_utils import CoalesceVarAnalysis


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
    call helpers in rng.py. to_dtype_bitcast emits e.g. x.view(torch.int32),
    which CuTe lowers directly through view_dtype_lowering."""
    cls = type(get_backend(backend).inductor_op_overrides())
    torch_calls = OrderedSet(
        name
        for name in vars(HelionOverrides)
        if name in vars(OpsHandler)
        and name
        not in (
            "index_expr",
            "value_expr",
            "masked",
            "rand",
            "randn",
            "randint64",
            "to_dtype_bitcast",
        )
    )
    missing = OrderedSet(
        name for name in torch_calls if getattr(cls, name) is getattr(OpsHandler, name)
    )
    # Metal inherits a plain multiply, which can fuse with the next add.
    if cls.mul_rn is OpOverrides.mul_rn:
        missing.add("mul_rn")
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


def define_partials_sum(splits: int, rnumel: int) -> str:
    """The name of the wrapper's Helion kernel that sums a mix-order
    reduction's float32 [splits, rnumel] partials over the splits
    (HelionKernel.mix_order_partial_finishes()), defined once per shape and
    tuned on its first call alone."""
    source = partials_sum_source(splits, rnumel)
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

    @classmethod
    def get_backend_features(cls, device: torch.device) -> OrderedSet[BackendFeature]:
        # Only what HelionKernel emits: in-place buffers, where an output takes
        # over the storage of an input of the kernel (kernel_params()). Without
        # the others, Inductor lowers scan, sort, bucketize and the like to
        # aten kernels rather than to ops Helion lacks. And, where Inductor
        # gates its mix-order check on a feature (PyTorch 2.17:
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
        Inductor's tiling unless it dropped a unit axis (dot_layouts()) or
        loop merging flattened the matrix axes."""
        if t := rank_node(EnableReduction.filter(node_schedule)):
            anchor = node_schedule[0] if is_native_matmul(node_schedule[0]) else t
            return cls.create_tiling(anchor.get_ranges()[0], [reduction_numel]), None
        inductor_tiling, scores = super().get_tiling_and_scores(
            node_schedule, numel, reduction_numel, coalesce_analysis
        )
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

    @staticmethod
    def _independent_store_inputs(nodes: Iterable[SchedulerNode]) -> OrderedSet[str]:
        """Read-only inputs required by CuTe stores independent of a dot.

        In a second derivative, (z * 2) * (y + 1).pow(0) can schedule after
        y = a @ b because it loads y. Neither the load nor the add
        contributes to the value stored. Reusing z would generate

            out0[tile_y, tile_x] = acc.to(torch.bfloat16)
            in_out0[tile_y, tile_x] = in_out0[tile_y, tile_x] * 2

        CuTe requires separate inputs and outputs for this side store.
        A residual added to acc can still reuse its input.
        """
        nodes = tuple(nodes)
        if rank_node(nodes):
            # Returning p and p.topk(k) must not write p back over its
            # input. CuTe replays the loads to recover the selected values.
            # Keep internal temporaries available for reuse.
            outputs = {name for n in nodes for name in n.get_buffer_names()}
            return OrderedSet(
                dep.name
                for node in nodes
                for dep in node.read_writes.reads
                if dep.name not in outputs and node.can_inplace(dep)
            )
        products: OrderedSet[str] = OrderedSet()
        protected: OrderedSet[str] = OrderedSet()
        for node in nodes:
            if is_native_matmul(node):
                products.update(node.get_buffer_names())
            elif products and not node.is_reduction():
                graph = node._body.root_block.graph
                live = OrderedSet([graph.output_node()])
                for op in reversed(graph.nodes):
                    if op in live:
                        live.update(op.all_input_nodes)
                reads = OrderedSet(
                    op.args[1]
                    for op in live
                    if op.target == "load" and isinstance(op.args[1], str)
                )
                if products & reads:
                    products.update(node.get_buffer_names())
                else:
                    protected.update(
                        dep.name
                        for dep in node.read_writes.reads
                        if dep.name in reads and node.can_inplace(dep)
                    )
        return protected

    def codegen_node_schedule(
        self, kernel_features: SIMDKernelFeatures
    ) -> SIMDKernel[Any] | MultiKernel:
        nodes = kernel_features.scheduler_nodes()
        check_supported(nodes)
        if helion_config.backend != "cute" or not config.inplace_buffers:
            return super().codegen_node_schedule(kernel_features)
        protected = V.graph.never_reuse_but_free_buffers
        added = self._independent_store_inputs(nodes) - protected
        protected.update(added)
        try:
            return super().codegen_node_schedule(kernel_features)
        finally:
            protected.difference_update(added)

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
        if rank_node([*node1.get_nodes(), *node2.get_nodes()]):
            return True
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
            return super().can_fuse(node1, node2)

    can_fuse_vertical = can_fuse

    @staticmethod
    def _native_matmul_row_split(
        nodes: Sequence[BaseSchedulerNode],
    ) -> tuple[sympy.Expr, int, int] | None:
        # A router over eight experts can keep all of them. v.sum(-1) of
        # v, i = p.topk(8) then has the shape of a sum over the product's
        # row, but both belong to the one kernel that ranks the row:
        #     tmp10, tmp11 = torch.topk(tmp9, 8, -1, largest=True)
        #     tmp12 = torch.sum(tmp10, -1)
        if rank_node(nodes):
            return None
        # Use Inductor's row-epilogue dispatch and producer schedule.
        # BMM has a third iteration axis which stays in both folds.
        if nodes and is_native_matmul(dot := nodes[0]):
            sizes, _ = dot.get_ranges()
            if HelionChoices.matmul_row_pair(nodes):
                return sizes[0], int(sizes[1]), 1
            if (width := group_width(nodes)) is not None:
                return sympy.Integer(int(sympy_product(sizes)) // width), width, 1
            if len(sizes) == 3 and isinstance(sizes[-1], sympy.Integer):
                body, _ = split_readers(nodes)
                first = 2 if len(body) > 1 and not body[1].is_reduction() else 1
                source = body[first - 1]
                if isinstance(source, SchedulerNode) and all(
                    HelionChoices.batched_reduction_axis(dot, node, source)
                    for node in body[first:]
                ):
                    return sympy_product(sizes[:2]), int(sizes[2]), first
        return SIMDScheduling._native_matmul_row_split(nodes)

    def _native_matmul_row_epilogue_can_fuse(
        self, node1: BaseSchedulerNode, node2: BaseSchedulerNode
    ) -> bool:
        nodes = [*node1.get_nodes(), *node2.get_nodes()]
        if (
            HelionChoices.leading_reduction(node2) is node2
            and node2.is_reduction()
            and not isinstance(node2, SchedulerNode)
            and not (is_native_matmul(nodes[0]) and len(nodes[0].get_ranges()[0]) == 3)
        ):
            # Inductor schedules both slots of an online reduction together.
            return HelionChoices.matmul_row_pair(nodes)
        return HelionChoices.matmul_reduction(nodes)

    @staticmethod
    def matmul_reductions(
        nodes: Sequence[SchedulerNode],
    ) -> tuple[MatmulReduction, ...]:
        dot = nodes[0]
        if group_width(nodes) is not None:
            # The reduction and all its users live in the same tile.
            # It does not need a workspace or an extra kernel.
            return ()
        batched = len(dot.get_ranges()[0]) == 3
        body = cast("list[SchedulerNode]", split_readers(nodes)[0])
        if batched or HelionChoices.matmul_row_pair(nodes):
            partials = []
            source = dot if body[1].is_reduction() else body[1]
            for row in body[1:]:
                if not row.is_reduction():
                    continue
                axis = (
                    HelionChoices.batched_reduction_axis(dot, row, source)
                    if batched
                    else "x"
                )
                assert axis and isinstance(row.node, ComputedBuffer)
                if not batched and not isinstance(row.node.data, MultiOutputReduction):
                    partials.append(
                        MatmulReduction(
                            row.node.get_name(), row.node, "x", persistent=False
                        )
                    )
                    continue
                (product,) = row.read_writes.reads
                partials.append(
                    MatmulReduction(
                        product.name, row.node, axis, persistent=False, batched=batched
                    )
                )
            return tuple(partials)
        row = body[-1]
        (product,) = row.read_writes.reads
        assert isinstance(row.node, ComputedBuffer)
        persistent = HelionChoices.matrix_sum_plan(dot, row, len(body) > 2) == "row"
        # For a short axis, transpose the product if needed to turn that
        # axis into a full row. Partial tiles keep the output orientation.
        outer = not persistent and HelionChoices.reduces_matrix_rows(dot)
        return (
            MatmulReduction(product.name, row.node, "y" if outer else "x", persistent),
        )

    @staticmethod
    @contextlib.contextmanager
    def _keep_inputs(nodes: Iterable[SchedulerNode]) -> Iterator[None]:
        """Store no output in a buffer that nodes read."""
        protected = V.graph.never_reuse_but_free_buffers
        added = OrderedSet(dep.name for sn in nodes for dep in sn.read_writes.reads)
        added -= protected
        protected.update(added)
        try:
            yield
        finally:
            protected.difference_update(added)

    def _codegen_native_matmul_row_epilogue(self, nodes: list[SchedulerNode]) -> Any:  # noqa: ANN401
        # Inductor dispatches both full rows and partial tiles here.
        epilogues = self.matmul_reductions(nodes)
        if not epilogues or epilogues[0].persistent:
            return super()._codegen_native_matmul_row_epilogue(nodes)
        # Build the folds before finalizing the dot, which can remove
        # their inputs from the scheduler's live buffers.
        body, trailing = cast(
            "tuple[list[SchedulerNode], list[SchedulerNode]]", split_readers(nodes)
        )
        # The wrapper allocates every output of the group before the dot.
        # Reusing an input of the fold for its output needs an assignment
        # there. Without one the fold reads the new buffer as that input:
        #     buf0 = torch.ops.aten.cumsum.default(arg2_1, dim=0, dtype=None)
        #     buf4 = empty_strided_cuda((8192, ), (1, ), torch.float32)
        #     buf1_partials_0, buf1_partials_1 = dot(arg1_1, arg0_1, buf1)
        #     fold(buf1_partials_0, buf1_partials_1, buf4)  # in_out0 = buf4
        # Pass buf0 and buf4 instead.
        with self._keep_inputs(trailing):
            folds = self.partial_folds(body[-len(epilogues) :], epilogues, trailing)
        for fold, _, _ in folds:
            # A sum that only the fold's own nodes read needs no buffer.
            V.graph.removed_buffers.update(fold.removed_buffers)
        # The scheduler's last use spans both launches. A pointwise
        # consumer of the statistics can also read a separate input:
        #     high, total = dot(a, b, logits)
        #     del target
        #     fold(high, total, target, logits, loss)
        # Keep its inputs alive until that last call.
        assert self.scheduler is not None
        pending = self.scheduler.buffer_names_to_free
        delayed = pending & OrderedSet(
            dep.name for sn in trailing for dep in sn.read_writes.reads
        )
        pending.difference_update(delayed)
        # Nothing reads h after the gradient of F.relu(h) ** 2, so Inductor
        # would store the gradient there:
        #     tmp2 = in_out0[tile_y, tile_x].to(torch.float32)
        #     ...
        #     in_out0[tile_y, tile_x] = tmp10
        #     ws[...] = torch.sum(tmp11.view(parts, 128, tile_x), 1)
        # CuTe computes partials on tcgen05 only beside a separate output. The
        # other paths have no default tile for the 128 rows of each partial:
        #     reduction axis 0 has no thread budget left
        with self._keep_inputs(body if helion_config.backend == "cute" else ()):
            kernel = super()._codegen_native_matmul_row_epilogue(nodes)
        self.launch_partial_folds(folds)
        if delayed:
            pending.update(delayed)
            self.free_buffers_in_scheduler()
        return kernel

    def partial_folds(
        self,
        rows: Sequence[SchedulerNode],
        epilogues: Sequence[MatmulReduction],
        trailing: Sequence[SchedulerNode] = (),
    ) -> list[tuple[HelionKernel, list[SchedulerNode], list[MatmulReduction]]]:
        folds = []
        for axis in dict.fromkeys(e.axis for e in epilogues):
            inputs = [
                (r, e) for r, e in zip(rows, epilogues, strict=True) if e.axis == axis
            ]
            selected = [e for _, e in inputs]
            epilogue = selected[0]
            # y.sum(1) * 2 and y.sum(2) * 2 of a batched product read
            # the sums of two different folds.
            names = OrderedSet(r.get_name() for r, _ in inputs)
            readers = [
                sn
                for sn in trailing
                if len(inputs) == len(rows) or names & sn.ancestors
            ]
            schedule = [r for r, _ in inputs] + readers
            features = self._kernel_features_from_nodes(schedule)
            free_dims = [features.numel]
            if epilogue.batched and axis == "y":
                # batched_reduction_axis proves the free loops are [B, N].
                # Their input can be a pointwise buffer of shape [B*M, N].
                free_dims = list(schedule[0].get_ranges()[0])
            fold = HelionKernel(
                self.create_tiling(free_dims, [features.reduction_numel]),
                features=features,
                override_persistent_reduction=True,
                override_cooperative_reduction=False,
                no_runs=True,
                folds=selected,
            )
            if (
                not epilogue.batched
                and not readers
                and not isinstance(epilogue.output.data, MultiOutputReduction)
            ):
                with fold:
                    for e in selected:
                        fold.fold_partial(e)
                    fold.codegen_body()
            elif len(selected) > 2:
                with fold:
                    for e in selected[2:]:
                        value = fold.partial_input(e)
                        total = fold.reduce_block_value(
                            e.function, value, e.output.get_dtype()
                        )
                        V.ops.store_reduction(
                            e.output.get_name(), fold.symbols["x"], total
                        )
                    self._codegen_node_schedule_body(
                        [
                            node
                            for node in features.node_schedule
                            if node not in schedule[2 : len(selected)]
                        ],
                        fold,
                    )
                    fold.codegen_body()
            else:
                self.codegen_node_schedule_with_kernel(features.node_schedule, fold)
            folds.append((fold, schedule, selected))
        return folds

    def launch_partial_folds(
        self,
        folds: list[tuple[HelionKernel, list[SchedulerNode], list[MatmulReduction]]],
    ) -> None:
        for fold, schedule, selected in folds:
            with V.set_kernel_handler(fold):
                source = fold.codegen_kernel()
                fold.kernel_name = self.define_kernel(
                    source, fold.features.node_schedule, fold
                )
                self._launch_kernel_and_cleanup(fold, [*schedule], free_buffers=False)
            for e in selected:
                V.graph.wrapper_code.writeline(f"del {e.partials}")

    def _codegen_native_matmul_row_epilogue_with_kernel(
        self,
        nodes: list[SchedulerNode],
        kernel: HelionKernel,
        m: sympy.Expr,
        n: int,
        first_row_node: int,
    ) -> None:
        if group_width(nodes) is not None:
            with kernel:
                cols = ColumnValues(kernel, nodes)
                with V.set_ops_handler(cols):
                    cols.run(nodes)
            return
        assert kernel.epilogues
        readers = split_readers(nodes)[1] if kernel.full_row else []
        with kernel:
            for epilogue in kernel.epilogues:
                kernel.store_buffer_names.add(epilogue.output.get_name())
            with kernel.reads_full_row(readers):
                self._codegen_node_schedule_body(kernel.features.node_schedule, kernel)
                kernel.codegen_body()
                if readers:
                    with kernel.rows_only():
                        self._codegen_node_schedule_body(
                            [DisableReduction, *readers, EnableReduction], kernel
                        )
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
        fused = super().fuse(node1, node2)
        fused_reindex(fused)
        return fused

    def codegen_node(
        self, node: FusedSchedulerNode | SchedulerNode
    ) -> SIMDKernel[Any] | MultiKernel | None:
        # A failed fusion must not leave an expanded loop on its producer.
        restore_unfused_reindex(node)
        group = node.get_nodes()
        if selection := rank_node(group):
            # Coalescing assumes a common pointwise count. Here each
            # row stays local while its length changes from n to k.
            schedule: list[Any] = list(group)
            anchor = selection
            if is_native_matmul(group[0]):
                anchor = group[0]
                schedule = [anchor, DisableReduction, *group[1:], EnableReduction]
            numel, rnumel = map(sympy.prod, anchor.get_ranges())
            return self.codegen_node_schedule(
                SIMDKernelFeatures(schedule, numel, rnumel)
            )
        if (
            len(group) >= 3
            and is_native_matmul(dot := group[0])
            and len(dot.get_ranges()[0]) == 2
        ):
            # A group can read several projections of one private dot.
            # The final stage of a split sum reads the partial, not the dot.
            rows = [
                sn
                for sn in group[1:]
                if isinstance(sn, SchedulerNode)
                and sn.is_reduction()
                and dot.get_buffer_names() & sn.read_writes.buffer_names()
            ]
            # An online reduction has two slots but just one reader.
            if (
                len(rows) > 1
                and not HelionChoices.matmul_row_pair(group)
                and group_width(group) is None
            ):
                return self.codegen_product_reductions(node, dot, rows)
        return super().codegen_node(node)

    def codegen_product_reductions(
        self,
        node: FusedSchedulerNode | SchedulerNode,
        dot: SchedulerNode,
        rows: list[SchedulerNode],
    ) -> SIMDKernel[Any] | MultiKernel | None:
        """Project the terms of reductions onto the product's loop body."""
        assert self.scheduler is not None
        (matrix,) = dot.get_buffer_names()
        for reader in rows:
            last = MatmulReduction.final_reader(reader)
            if last is not reader:
                V.graph.removed_buffers.update(reader.get_buffer_names())
                self.scheduler.removed_ops.add(last.get_name())
                last.mark_run()
            reader.cancel_reduction_split()
        epilogues = [MatmulReduction.from_reader(reader, matrix) for reader in rows]
        folds = self.partial_folds(rows, epilogues)
        for reader, epilogue in zip(rows, epilogues, strict=True):
            axis = epilogue.axis
            reader.extract_pw_from_reduction()
            if axis == "y":
                reader.swap_pw_red_dimension()
            else:
                reader.apply_new_loop_order([0, 1])
            reader.group = (reader.group[0], self.group_fn(reader.get_ranges()))
        kernel = super().codegen_node(node)
        self.launch_partial_folds(folds)
        return kernel

    def codegen_mix_order_reduction(self, node: FusedMixOrderReductions) -> None:
        """One Helion kernel for a mix-order pair, reductions over r and over x
        of one [x, r] array (can_fuse_mix_order(), or
        HelionChoices.mix_order_reductions() before PyTorch 2.17):
        SIMDScheduling's codegen, with Helion's split of x (mix_order_split(),
        a divisor of x, whose view [splits, split, r] the kernel indexes) in
        place of its search over powers of two. The kernel tiles the splits
        (tile_y) and loops over the x of a split (tile_x), reading each rdim as
        one block; it sums the terms of the reduction over x across its split
        into a partial, which it writes to a workspace that the wrapper reduces
        over the splits. For RMSNorm's
        backward over [1152000, 512]:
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
            buf3 = helion_partials_sum_1(
                workspace_0[0 : 4608000].view(9000, 512)
            ).view([512])
        or, at ``autotune_effort="none"`` or with dynamic extents,
            buf3 = workspace_0[0 : 4608000].view(9000, 512).sum(dim=0).view([512])"""
        check_supported(node.get_nodes())
        numel, _ = MixOrderReduction.get_numel_rnumel(node.node1)
        device = node.node1.get_device()
        assert device is not None
        split = mix_order_split(int(numel), device)
        if split is None:
            raise AssertionError(f"no split of an x of {numel}")
        # The kernel no longer sees where the reductions over x store.
        if MIX_ORDER_FINISHES and not MIX_ORDER_LAYOUTS:
            self.partial_orders = {
                term.get_outputs()[0].node.get_name(): partial_order(term)
                for term in node.node2.get_nodes()
                if isinstance(term, SchedulerNode) and term.is_reduction()
            }
        with config.patch({"triton.mix_order_reduction_split_size": split}):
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

    def codegen_combo_kernel(self, combo_kernel_node: Any) -> None:  # noqa: ANN401
        # SIMDScheduling's combo kernels are Triton's: "expected self.kernel_type
        # to subclass TritonKernel". Only PyTorch before 2.17 hands one to a
        # backend without BackendFeature.FOREACH (test_unsupported).
        raise Unsupported("combo_kernels")

    def codegen_node_schedule_with_kernel(
        self, node_schedule: list[Any], kernel: SIMDKernel[Any]
    ) -> None:
        # The nodes create_kernel_choices() emits over segments of the rdim: all
        # of them for one segment, then the next (HelionKernel.rdim_segment()),
        # where a node reads an earlier one's part of the segment through the
        # CSE store cache. The first runs them; the others run within it.
        helion_kernel = cast("HelionKernel", kernel)
        helion_kernel.partial_orders = self.partial_orders
        group = [
            node
            for node in node_schedule
            if isinstance(node, SchedulerNode)
            and node.get_name() in helion_kernel.segment_nodes
        ]
        if group:
            emits = {node: node.codegen for node in group}

            def codegen(index_vars: Any) -> None:  # noqa: ANN401
                ranges = {group[0]: index_vars}
                for node in group[1:]:
                    self._prepare_loop_body(node._body)
                    ranges[node] = helion_kernel.split_and_set_ranges(node.get_ranges())
                # Each segment starts from the store cache the group started
                # with: a node that stores a buffer the group reads (x.add_(...)
                # of a load of x) would otherwise hand the next segment its own
                # stored part as x.
                store_cache = dict(helion_kernel.cse.store_cache)
                for lo, hi in helion_kernel.segments:
                    helion_kernel.cse.store_cache.clear()
                    helion_kernel.cse.store_cache.update(store_cache)
                    with helion_kernel.rdim_segment(lo, hi):
                        for node in group:
                            emits[node](ranges[node])

            setattr(group[0], "codegen", codegen)  # noqa: B010
            for node in group[1:]:
                setattr(node, "codegen", lambda index_vars: None)  # noqa: B010
        try:
            super().codegen_node_schedule_with_kernel(node_schedule, kernel)
        finally:
            for node in group:
                del node.codegen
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
            # CuTe may interchange the lane loop and the loop over tile_x,
            # then replay the body to finish the reduction over r. For
            # y = x + a.cumsum(-1) and y + y.sum(1, keepdim=True) beside
            # x.sum(0), decide_inplace_update() would reuse the cumsum:
            #     tmp1 = in_out0[tile_y, tile_x, :]
            #     tmp2 = tmp0 + tmp1
            #     tmp3 = torch.sum(tmp2, -1)
            #     ...
            #     in_out0[tile_y, tile_x, :] = tmp5
            # The replay could read tmp5 in place of tmp1 (BackendUnsupported).
            # Keep inputs of full-tile pointwise stores apart from their
            # outputs. Reduced epilogues outside the loop may still reuse.
            protected = V.graph.never_reuse_buffers
            added = (
                OrderedSet(
                    read.name
                    for node in EnableReduction.filter(node_schedule)
                    if not node.is_reduction()
                    for read in node.read_writes.reads
                    if node.can_inplace(read)
                )
                - protected
            )
            protected.update(added)
            try:
                super()._codegen_node_schedule_body(node_schedule, kernel)
            finally:
                protected.difference_update(added)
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

    def create_kernel_choices(  # pyrefly: ignore [bad-override]
        self,
        kernel_features: SIMDKernelFeatures,
        kernel_args: list[Any],
        kernel_kwargs: dict[str, Any],
    ) -> Sequence[SIMDKernel[Any]]:
        (tiling,) = kernel_args
        if not HelionKernel.supports_tiling(tiling):
            raise Unsupported(f"tiling {tiling}")
        # In Inductor's native matmul row epilogue the indexing
        # schedule includes the reduction, the outer schedule does not.
        if separate_indexing_schedule(kernel_features):
            nodes = list(kernel_features.indexing_scheduler_nodes())
            split = self._native_matmul_row_split(nodes)
            if split is not None and split[2] < len(nodes):
                epilogues = self.matmul_reductions(nodes)
                if epilogues:
                    kernel_kwargs = {**kernel_kwargs, "matmul_reductions": epilogues}
        if rank_node(kernel_features.scheduler_nodes()):
            return [
                HelionKernel(
                    *kernel_args,
                    **kernel_kwargs,
                    override_persistent_reduction=not any(
                        map(has_dot, kernel_features.scheduler_nodes())
                    ),
                )
            ]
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
        # (HelionKernel.note_axis_cut(), pointwise_segments()) or, trailing a
        # persistent reduction, its rdim (rdim_segments()): a cat's or pad's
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
            final = self.with_pointwise_segments(kernel, kernel_args, kernel_kwargs)
            if pointwise and (splits := kernel.axis_splits()):
                final.split_axes(splits)
            return [final]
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
        if not long_rdim and not short_rdim and not masked:
            return [kernel]
        self.probe(kernel_features, kernel)
        if (
            kernel.uses_rdim
            and kernel.rdim_anchor is None
            and (
                short_rdim
                or (
                    long_rdim
                    and not self.rolls_factory_rdim(
                        kernel,
                        masked,
                        lambda: self.late_read_runs(
                            group, earlier, kernel, kernel_features
                        ),
                    )
                )
            )
        ):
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
            return [self.with_pointwise_segments(looped, kernel_args, looped_kwargs)]
        # An rdim past UNROLLED_RDIM_MAX keeps its tail in one emission over the
        # whole rdim, which Helion can roll: a segment's dim is a literal
        # (HelionKernel.rdim_code()), which it cannot.
        segmented = (
            self.rdim_segments(group, earlier, kernel)
            if cuttable and not long_rdim
            else None
        )
        if segmented is None and not long_rdim:
            return [self.with_pointwise_segments(kernel, kernel_args, kernel_kwargs)]
        kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        if segmented is not None:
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
        a float32 input keeps the loop, whose block sums and merges are at
        least as accurate as stock's. The float32 BatchNorm over a cat of the
        same shape, one block, summed a constant channel 13 float32 spacings
        off at the default config (32 threads, 256 lanes each), where stock's
        is exact.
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
            # A reduction of a value broadcast over the rdim, which no load
            # indexes (x.expand(64, 3000).sum(-1)), keeps its loop: one block
            # of it is the Helion form of KNOWN_GAPS.md's
            # reduction-over-a-broadcast-rdim, and none of the kernels this
            # rule was measured on had one.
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

    @staticmethod
    def with_pointwise_segments(
        probe: HelionKernel, kernel_args: list[Any], kernel_kwargs: dict[str, Any]
    ) -> HelionKernel:
        """A fresh kernel, emitted over the segments of the pointwise axis
        whose cuts the `probe` saw (HelionKernel.pointwise_segments()), if it
        saw such cuts."""
        kernel = HelionKernel(*kernel_args, **kernel_kwargs)
        if (segments := probe.pointwise_segments()) is not None:
            kernel.segment_axis(*segments)
        return kernel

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
    def rdim_segments(
        group: list[SchedulerNode],
        earlier: list[BaseSchedulerNode],
        kernel: HelionKernel,
    ) -> tuple[list[str], list[tuple[int, int]]] | None:
        """The nodes of a persistent reduction to emit over segments of the
        rdim (HelionKernel.rdim_segment()), and the segments: the trailing
        nodes (trailing_nodes()), when their comparisons of the rdim index cut
        the rdim (rdim_cut_segments()) and none reads an rdim that a node before
        them writes, whose value is the whole rdim's."""
        segments = kernel.rdim_cut_segments(node.get_name() for node in group)
        if segments is None:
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
