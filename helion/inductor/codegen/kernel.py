from __future__ import annotations

import collections
import contextlib
import copy
from dataclasses import dataclass
import functools
from functools import cached_property
import itertools
import math
import re
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeVar
from typing import cast

import sympy
import torch
from torch._inductor import config as inductor_config
from torch._inductor.choices import InductorChoices
from torch._inductor.codegen.common import CSEProxy
from torch._inductor.codegen.common import CSEVariable
from torch._inductor.codegen.common import DeferredLine
from torch._inductor.codegen.common import TensorArg
from torch._inductor.codegen.simd import PartialAccumulate
from torch._inductor.codegen.simd import SIMDKernel
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.dependencies import MemoryDep
from torch._inductor.dependencies import extract_read_writes
from torch._inductor.dtype_propagation import DtypePropagationOpsHandler
from torch._inductor.ir import Buffer
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import FixedLayout
from torch._inductor.ir import IRNode
from torch._inductor.ir import MutationLayoutSHOULDREMOVE
from torch._inductor.ir import NonOwningLayout
from torch._inductor.ir import Reduction
from torch._inductor.ir import ReinterpretView
from torch._inductor.loop_body import MemoryUsageType
from torch._inductor.runtime.hints import ReductionHint
from torch._inductor.runtime.runtime_utils import next_power_of_2
from torch._inductor.scheduler import MixOrderReduction
from torch._inductor.scheduler import SchedulerBuffer
from torch._inductor.scheduler import SchedulerNode
from torch._inductor.shape_propagation import ShapePropagationOpsHandler
from torch._inductor.utils import IndentedBuffer
from torch._inductor.utils import prefix_is_reduction
from torch._inductor.utils import reduction_num_outputs
from torch._inductor.utils import sympy_product
from torch._inductor.utils import sympy_subs
from torch._inductor.virtualized import V
from torch._prims_common import make_contiguous_strides_for
from torch.utils._ordered_set import OrderedSet
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import Identity
from torch.utils._sympy.functions import ModularIndexing
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._sympy.value_ranges import bound_sympy

from .. import config as helion_config
from ..support import DTYPE_SHAPE_PROPAGATION
from ..support import MIX_ORDER_LAYOUTS
from ..support import dot_layouts
from ..support import factory_names_rdim
from ..support import indexes_with_int32
from ..support import names_rdim
from ..support import rounds_products
from ..support import split_k_reduction
from ..support import splits_partials_sum
from ..support import stays_in_storage
from ..support import storage_range
from ..support import uses_fast_math
from .bucketize import search_lookahead
from .one_block import ARG_REDUCTIONS as ARG_REDUCTIONS
from .one_block import block_products
from .overrides import HelionOverrides
from .overrides import HelionPrinter
from .overrides import number_constant
from .overrides import rounds_narrow_casts
from .overrides import upcast_compute_type
from .sequence import note_call
from .tiling import PACKET_BYTES
from .tiling import REDUCTION_RUNS_MAX
from .tiling import UNROLLED_RDIM_MAX
from .tiling import broadcast_run_loads
from .tiling import broadcast_runs
from .tiling import contiguous_reads
from .tiling import reduction_runs
from .tiling import rereads_rdim
from .tiling import static_int
from .unroll_runs import unroll_runs

_T = TypeVar("_T")

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    from typing_extensions import Self

    from torch._inductor.codegen.simd_kernel_features import SIMDKernelFeatures
    from torch._inductor.ops_handler import ReductionType


# A tile name per dim, or 1 for a broadcast dim.
TileShape = tuple[str | int, ...]
# q_ is no range tree of Inductor's: the runs of an rdim a kernel reads in
# one tile of its outer loop (HelionKernel.rdim_runs()). Nor are w_, v_, u_
# and t_: the outer tiles of the pointwise axes the kernel tiles as several
# (HelionKernel.split_axes()), in the order they are taken.
SPLIT_AXES = ("w_", "v_", "u_", "t_")
TILE_NAMES = {
    "z0_": "tile_z",
    "w_": "tile_w",
    "v_": "tile_v",
    "u_": "tile_u",
    "t_": "tile_t",
    "y": "tile_y",
    "x": "tile_x",
    "q_": "tile_q",
    "r0_": "tile_r",
}
TILE_AXES = {name: axis for axis, name in TILE_NAMES.items()}
# The index of tile_q, the run (HelionKernel.rdim_runs()).
RUN_INDEX = sympy.Symbol("q0", integer=True, nonnegative=True)
# The indices of the split tiles (HelionKernel.split_axes()), named apart
# from torch's symbol prefixes: u0 would read as an unbacked SymInt to
# free_unbacked_symbols().
SPLIT_INDICES = {
    axis: sympy.Symbol(f"tile_{axis[0]}0", integer=True, nonnegative=True)
    for axis in SPLIT_AXES
}
# The torch function that reduces a block for each plain reduction type.
REDUCTION_FUNCTIONS = {
    "sum": "sum",
    "prod": "prod",
    "max": "amax",
    "min": "amin",
    "any": "any",
}
REDUCTIONS = OrderedSet(
    [
        "sum",
        "prod",
        "max",
        "min",
        "any",
        "welford_reduce",
        "welford_combine",
        "online_softmax_reduce",
        *ARG_REDUCTIONS,
    ]
)


def ranks_beside_index(dtype: torch.dtype) -> bool:
    """Whether an int64 holds the rank of any value of `dtype` above an index, for an
    argmax in one pass over its rdim (HelionKernel.arg_reduce()): not one of 64 bits,
    and not a uint32, which eager does not reduce."""
    return dtype.itemsize <= 4 and dtype != torch.uint32


def accumulator_dtype(dtype: torch.dtype) -> torch.dtype:
    """fp16 and bf16 accumulate in fp32, as in Triton's reductions, also with
    config.triton.codegen_upcast_to_fp32 off. In bf16, a sum of 65536 ones in
    blocks of 128 stops at 32768, where 32768 + 128 rounds to 32768."""
    return torch.float32 if dtype in (torch.float16, torch.bfloat16) else dtype


def tile_axes(shape: Iterable[str | int] | None) -> list[str]:
    """The axes of the tiles in `shape`, without its size-1 dims."""
    return [TILE_AXES[str(dim)] for dim in shape or () if dim != 1]


def scope_shape(
    axes: Iterable[str], scope: Sequence[str], *, full_rank: bool = False
) -> TileShape:
    """Shape of a value over `axes` that broadcasts against the tiles of `scope`,
    e.g. (tile_y, 1) for {y} in (y, x). With `full_rank`, a shape that holds a 1
    has the leading 1s as well: (1, tile_y, 1) in (z0_, y, x)."""
    present = [axis for axis in scope if axis in axes]
    if not present:
        return ()
    start = scope.index(present[0])
    if full_rank and len(present) < len(scope) - start:
        start = 0
    return tuple(TILE_NAMES[axis] if axis in present else 1 for axis in scope[start:])


def misplaces_a_term(
    index: sympy.Basic,
    term_axes: Mapping[sympy.Symbol, Collection[str]],
    scope: Sequence[str],
) -> bool:
    """Whether Helion takes a term of the flat index `index` for one over other
    tiles of `scope`, with the shape of each symbol (over its `term_axes`) from
    scope_shape().

    Helion places an operand of a lower rank dim by dim: a tile at its own dim,
    and a 1 at the first dim of size 1 (TileStrategyDispatch.broadcast_expand_dims();
    KNOWN_GAPS.md, lower-rank-operand-placed-at-the-first-dim-of-its-size, whose
    fix makes this function needless). That dim is ahead of the operand's own
    where the sum so far skips an axis there. For (x + z.t()).sum(0) over 1025
    rows, the index is
        tile_z.index.reshape([tile_z, 1, 1, 1])
            + 128*tile_r.index.reshape([tile_r, 1])
            + 13184*tile_x.index
            + 26240*tile_y.index.reshape([tile_y, 1, 1])
    and tile_y joins last. In [tile_z, 1, tile_r, 1], the 1 behind tile_r goes to
    tile_y's dim: Triton got v[None, :, :, None], with tile_r where tile_y belongs,
    and no config compiled ("Loop-carried variable acc has initial type
    <1, 1, 1> but is re-assigned to <1, 128, 1>")."""
    summed: set[int] = set()
    for arg in index.args:  # in the order that the printer writes them
        if misplaces_a_term(arg, term_axes, scope):
            return True
        symbols = arg.free_symbols
        term = {
            scope.index(axis)
            for symbol, axes in term_axes.items()
            if symbol in symbols
            for axis in axes
        }
        if summed and term:
            higher, lower = sorted((summed, term), key=min)
            first = min(lower)
            if len(lower) < len(scope) - first and not higher.issuperset(
                range(min(higher), first)
            ):
                return True
        summed |= term
    return False


def feeds_only_dots(node: torch.fx.Node | None) -> bool:
    """Whether the value of loop-body `node` only reaches dots, through casts.
    Such a value keeps its dtype, since a dot reads bf16 operands as bf16; any
    other value is computed in the compute type, as in Triton kernels."""
    return node is not None and all(
        user.target == "dot" or (user.target == "to_dtype" and feeds_only_dots(user))
        for user in node.users
    )


def dot_reduction(node: torch.fx.Node | None) -> tuple[bool, torch.dtype | None]:
    """Whether loop-body dot `node` has a dot reduction, and the dtype
    it rounds its product to before anything else reads it. This is its
    reduction's dtype, reached through casts to that dtype only, as
    in ops.reduction(bf16, bf16, "dot", dot) for a bf16 a @ b, or with
    to_dtype(dot, bf16) between them when the product is saved for backward.
    None for a product read in fp32, as torch.mm(a, b, out_dtype=torch.float32)
    reads it."""
    dtypes: list[torch.dtype] = []
    while node is not None and len(node.users) == 1:
        (node,) = node.users
        if node.target == "to_dtype":
            dtypes.append(cast("torch.dtype", node.args[2]))
        elif node.target == "reduction" and node.args[3] == "dot":
            dtypes.append(cast("torch.dtype", node.args[1]))
            return True, dtypes[0] if len(set(dtypes)) == 1 else None
        else:
            break
    return False, None


@dataclass(frozen=True)
class MatmulReduction:
    """The same trailing reduction on either side of the kernel boundary.
    A complete row writes the result directly. Otherwise the dot returns
    fp32 partials and the second kernel reduces those along the same axis.
    """

    source: str
    output: ComputedBuffer
    axis: str
    persistent: bool

    @property
    def partials(self) -> str:
        return f"{self.source}_partials"

    @property
    def function(self) -> str:
        kind = self.output.get_reduction_type()
        assert kind is not None
        return REDUCTION_FUNCTIONS[kind]

    @property
    def per_cta(self) -> bool:
        # With two CTAs on M, write two sums of 128 rows instead of
        # exchanging the accumulator to write one sum of 256. Each group
        # needs 128 valid rows, even at the end of the matrix.
        assert isinstance(self.output.data, Reduction)
        rows = math.prod(int(d) for d in self.output.data.reduction_ranges)
        return self.axis == "y" and self.function == "sum" and rows % 128 == 0


@dataclass(frozen=True)
class HelionTensorArg:
    # Placeholder for the parameter, named by codegen_kernel().
    ref: str
    # Buffer or ReinterpretView of a buffer.
    operand: IRNode
    output: bool


@dataclass(frozen=True)
class HelionParam:
    """A parameter of the kernel (HelionKernel.kernel_params())."""

    name: str
    # What the wrapper passes for it.
    reference: str
    # The arguments it holds: one, or an input and an output an in-place
    # buffer joins.
    args: tuple[HelionTensorArg, ...]


# The ops Inductor writes as Python operators (BasicMathOpsMixin), which take
# a Python number for an operand: ops.add(x, 0.5) is x + 0.5.
OPERATOR_OPS = OrderedSet(
    ["add", "sub", "mul", "truediv", "eq", "ne", "lt", "le", "gt", "ge", "neg"]
)


# What no sum can fuse (HelionKernel.rounded_products).
ROUNDED_OPS = {"mul": "mul_rn", "truediv": "div_rn"}


class HelionCSEProxy(CSEProxy):
    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type: ReductionType,
        value: CSEVariable | tuple[CSEVariable, ...],
    ) -> CSEVariable | tuple[CSEVariable, ...]:
        kernel = cast("HelionKernel", self.kernel)
        if kernel.reduce_segments:
            # For cat([a, b], -1).sum(-1), collect a, then reduce (a, b)
            # together. Only the last pass emits a store_reduction: a store
            # of a partial would hand the epilogue the wrong value, or write
            # the same output twice. The earlier passes only need the arity
            # of the result for the getitems of a Welford or a softmax.
            assert isinstance(value, CSEVariable)
            kernel.segment_inputs.append(value)
            if kernel.segment != kernel.segments[-1]:
                count = reduction_num_outputs(reduction_type)
                return value if count == 1 else (value,) * count
            value = tuple(kernel.segment_inputs)
            kernel.segment_inputs.clear()
        return super().reduction(dtype, src_dtype, reduction_type, value)

    def store_reduction(self, name: str, index: sympy.Expr, value: CSEVariable) -> None:
        if not cast("HelionKernel", self.kernel).segment_inputs:
            super().store_reduction(name, index, value)

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:  # noqa: ANN401
        kernel = cast("HelionKernel", self.kernel)
        if (
            name in ROUNDED_OPS
            and V.interpreter.current_node in kernel.rounded_products
            and all(
                arg.dtype in (None, torch.float32, torch.float64)
                for arg in args
                if isinstance(arg, CSEVariable)
            )
        ):
            # fused into the softmax's t - t.amax(-1, True) in some passes, equal elements
            # of t would get other probabilities
            name = ROUNDED_OPS[name]
        # A Python number (HelionOverrides.constant()) is an operand of an
        # operator beside a tensor, which rounds it to the tensor's dtype as
        # eager does. Any other op takes a 0-d tensor of it, as
        # torch.maximum(x, hl.full([], 0.0, dtype=torch.float32)) does, and so
        # does an operator of numbers alone, which Python would compute in
        # doubles (16777217.0 == 16777216.0 is false, in fp32 true), and at
        # compile time (1.0 / 0.0 raises).
        if name == "where":
            condition, a, b = args
            if (chosen := kernel.proven_choice(condition, a, b)) is not None:
                return chosen
            args = (
                kernel.as_tensor(condition),
                a,
                kernel.as_tensor(b) if kernel.is_number(a) else b,
            )
        elif name not in OPERATOR_OPS:
            args = tuple(map(kernel.as_tensor, args))
        elif name == "truediv" and kernel.is_number(args[0]):
            # A number over a tensor: Python would evaluate c / x as
            # x.__rtruediv__(c), which Helion traces as a reciprocal times c,
            # inf for 1e-39 / 1e-39 (the reciprocal of 1e-39 overflows
            # float32), where hl.full([], c, ...) / x divides.
            args = (kernel.as_tensor(args[0]), *args[1:])
        elif all(kernel.is_number(arg) for arg in args if isinstance(arg, CSEVariable)):
            first = next(
                i for i, arg in enumerate(args) if isinstance(arg, CSEVariable)
            )
            args = (*args[:first], kernel.as_tensor(args[first]), *args[first + 1 :])
        high = None
        if name in ("lt", "le", "gt", "ge"):
            high = kernel.compare_high_part(name, args)
        if high is not None:
            name, args = high
        args = kernel.align_args(args)
        result = super()._default(name, args, kwargs)
        if name == "where" and isinstance(result, CSEVariable):
            kernel.note_exact_select(result, args[1], args[2])
        if (
            isinstance(result, CSEVariable)
            and name == "constant"
            and number_constant(*args)
        ):
            kernel.numbers.add(result.name)
        if isinstance(result, CSEVariable):
            cast("HelionKernel", self.kernel).note_predicate(
                name, args, result, cuts=high is None
            )
        # CSEProxy propagates dtypes and shapes for a backend with the feature
        # DTYPE_SHAPE_PROPAGATION, which HelionScheduling declares from PyTorch
        # 2.17 on, for every op but masked and dot (HelionKernel types those).
        # Before 2.17 it propagates them only for Inductor's own backends, not
        # for cuda_backend "helion": they are filled in here.
        # Without shapes, softmax's sum broadcasts exp(x - max), a
        # [tile_x, tile_r] value, as one without tile_r, and Helion fails on
        #     tmp5 = tmp4.expand(tile_r)
        # with "expand: the requested shape has too few dimensions!". Without
        # dtypes, (x * 2 - 1).to(torch.uint8) skips the int16 step that wraps a
        # negative value as eager does (HelionOverrides.to_dtype), and every
        # store casts: out0[tile_x] = tmp4.to(torch.float32).
        if (
            DTYPE_SHAPE_PROPAGATION is None
            and isinstance(result, CSEVariable)
            and name != "masked"
        ):
            if result.dtype is None:
                dtype = getattr(DtypePropagationOpsHandler(), name)(*args, **kwargs)
                # Its rules upcast as Inductor's upcast_compute_type() does, only
                # for cuda_backend "triton".
                if name != "to_dtype" or kwargs.get("use_compute_types", True):
                    dtype = upcast_compute_type(dtype)
                result.dtype = dtype
            if result.shape is None:
                result.shape = getattr(ShapePropagationOpsHandler(), name)(
                    *args, **kwargs
                )
        return result

    def indirect_indexing(
        self,
        var: CSEVariable,
        size: sympy.Expr | int,
        check: bool = True,
        wrap_neg: bool = True,
    ) -> sympy.Symbol:
        # Indices are int64, as in Triton, where an int8 or int32 i of x[i] meets
        # its wrap's tl.full([1], size, tl.int64) and promotes. A 0-d int64 does
        # not promote: max_pool2d's backward, which reads int8 offsets, would get
        #     tmp2 = tmp0 + hl.full([], 4, dtype=torch.int64)
        #     tmp4 = torch.where(tmp3, tmp2, tmp0)
        #     hl.atomic_add(out0, [... + 957*(tmp4 // 2) + ...], tmp5)
        # with 957*(tmp4 // 2) computed in int8, wrapping, and an illegal memory
        # access. var's recorded dtype does not say: Inductor records tmp2 as
        # int64, so the cast is unconditional (and free for an int64 var).
        kernel = cast("HelionKernel", self.kernel)
        var = kernel.as_tensor(var)
        var = kernel.cse.generate(
            kernel.compute,
            f"{var}.to(torch.int64)",
            bounds=var.bounds,
            dtype=torch.int64,
            shape=var.shape,
        )
        symbol = super().indirect_indexing(var, size, check, wrap_neg)
        # Named after var or its wrap, both CSE variables.
        kernel.indirect[symbol] = kernel.cse.varname_map[symbol.name]
        kernel.indirect_sizes[symbol] = sympy.sympify(size)
        return symbol

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        value = super().load(name, index)
        kernel = cast("HelionKernel", self.kernel)
        node = V.interpreter.current_node
        stored = V.graph.get_dtype(name)
        reader = kernel.current_node
        if (
            (
                inductor_config.emulate_precision_casts
                # In Inductor's plan this node loads it from memory
                # (fusion_plan.LeastTraffic).
                or (
                    reader is not None
                    and (reader.get_name(), name) in kernel.rounded_loads
                )
            )
            and value.dtype == upcast_compute_type(stored) != stored
            and kernel.upcast_loads.get(value.name) != stored
            and kernel.rounded_values.get(value.name) != stored
            and node is not None
            and any(u.target != "to_dtype" or u.args[2] != stored for u in node.users)
        ):
            # Under this config an elementwise op rounds what it reads, and most
            # round their result. torch.addcmul does not, and a reduction reads
            # its input as it is, so the argmax of a bf16 z would take the 257 of
            # an element that z holds as 256:
            #     tmp3 = torch.addcmul(tmp0, tmp1, tmp2)
            #     out0[tile_x, :] = tmp3.to(torch.bfloat16)
            #     tmp4 = tmp3.to(torch.bfloat16)
            #     tmp5 = tmp4.to(torch.float32)
            #     tmp7 = torch.amax(tmp5, -1)
            rounded = self.to_dtype(value, stored, use_compute_types=False)
            return self.to_dtype(rounded, stored)
        if value.dtype is None or feeds_only_dots(node):
            return value
        dtype = upcast_compute_type(value.dtype)
        if dtype == value.dtype:
            return value
        # A value stored and read again in the kernel comes from the CSE store
        # cache as it is: in the compute type, but for the bf16 product of a dot
        # whose K is one block (HelionKernel.dot()). (a @ b + 1000) - 1000 would
        # compute in bf16:
        #     tmp2 = torch.mm(tmp0, tmp1)
        #     tmp4 = tmp2 + tmp3  # tmp3 = hl.full([], 1000.0, dtype=torch.float32)
        # bf16, since a 0-d fp32 does not promote it, and bf16 spacing near 1000
        # is 4: off by up to 2 from Inductor's Triton kernel. Read in fp32, as
        # the load of out0 from memory would be:
        #     tmp3 = tmp2.to(torch.float32)
        line = f"{value}.to({dtype})"
        return kernel.cse.generate(kernel.compute, line, dtype=dtype, shape=value.shape)

    def dot(self, x: CSEVariable, y: CSEVariable) -> CSEVariable:
        kernel = cast("HelionKernel", self.kernel)
        reduced, rounded = dot_reduction(V.interpreter.current_node)
        if not reduced:
            # For K=1 Inductor drops the reduction. The pointwise dot may
            # itself be inlined into the operands of another, reduced dot.
            return self._default(
                "mul",
                (self.to_dtype(x, torch.float32), self.to_dtype(y, torch.float32)),
                {},
            )
        return kernel.dot(kernel.as_tensor(x), kernel.as_tensor(y), rounded)

    def div_rn(self, x0: CSEVariable, x1: CSEVariable) -> CSEVariable:
        # Even with compute upcasting off, addcdiv needs the fp32 quotient:
        # -1 + x / y for fp16 x = y = 33 gives -5.96e-8 on Triton. Widen
        # before CSE so it types tmp4 as fp32 and keeps the cast in
        #     tmp4 = hl._div_rn(tmp2, tmp3)
        #     tmp5 = tmp4.to(torch.float16)
        # Without it 2144 / 65 truncates to 32 instead of 33.
        def widen(arg: CSEVariable) -> CSEVariable:
            if arg.dtype in (torch.float16, torch.bfloat16):
                return self.to_dtype(arg, torch.float32)
            return arg

        return self._default("div_rn", (widen(x0), widen(x1)), {})

    def to_dtype(
        self,
        x: CSEVariable,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> CSEVariable:
        kernel = cast("HelionKernel", self.kernel)
        kwargs = {"src_dtype": src_dtype, "use_compute_types": use_compute_types}
        node = V.interpreter.current_node
        if (
            not use_compute_types
            and dtype in (torch.bfloat16, torch.float16)
            # An fp64 value would reach the store through fp32 and round twice.
            and x.dtype != torch.float64
            and kernel.store_rounds(node, dtype)
        ):
            return x
        if use_compute_types and x.dtype == dtype and feeds_only_dots(node):
            # A bf16 or fp16 value that only reaches dots keeps its dtype. Upcast,
            # as in
            #     tmp1 = tmp0.to(torch.float32)
            #     acc = torch.addmm(acc, tmp1, tmp3)
            # it makes the dot an fp32 one (dot_precision="ieee"). The result is
            # the same: bf16 and fp16 values are exact in fp32 and tf32, and the
            # dot accumulates in fp32 either way.
            return kernel.as_tensor(x)
        source = kernel.cast_sources.get(x.name)
        if source is not None and source.dtype == dtype:
            # A cast back to a value's dtype, through one that holds each of
            # its values exactly, is the value: any(x.to(torch.int64).to(
            # torch.bool)) reads the bool x, where each lane would widen to
            # int64 and back.
            return source
        if not (kernel.rolled and x in kernel.dot_results):
            value = self._typed_cast(x, dtype, kwargs)
            # Where a cast to bf16 or fp16 rounds through that dtype
            # (rounds_narrow_casts()), int16 to bf16 and back rounds, where
            # computed in float32 it would not.
            through = dtype if rounds_narrow_casts() else value.dtype
            if exact_cast(x.dtype, through):
                kernel.cast_sources[value.name] = x
            self._note_rounded_value(kernel, x, dtype, kwargs, value)
            return value
        # A bf16 matmul output saved for backward is rounded between the dot and
        # its reduction. Emitted in the K loop, the rounding reads the running sum
        # and the store after the loop cannot use it:
        #     for tile_r in hl.tile(64):
        #         acc = torch.addmm(acc, tmp1, tmp3)
        #         tmp4 = acc.to(torch.bfloat16)
        #         tmp5 = tmp4.to(torch.float32)
        #     out0[tile_y, tile_x] = tmp5.to(torch.bfloat16)
        # Helion: "Device value 'tmp5' cannot be carried between top-level loops".
        # After the loop it rounds the final sum once, as eager does. Only in the
        # K loop: an epilogue's cast, as in (a @ b).to(torch.int32) + 1, is already
        # after the loop, and in the stores it would follow the + 1 that reads it.
        # So would the epilogue of a K in one block (a persistent reduction),
        # which has no loop: silu(a @ b) would read tmp3 before
        #     tmp3 = tmp2.to(torch.float32)
        with kernel.swap_buffers(kernel.stores, kernel.stores, kernel.stores):
            value = self._typed_cast(x, dtype, kwargs)
        self._note_rounded_value(kernel, x, dtype, kwargs, value)
        # So that tmp5 = tmp4.to(torch.float32) follows tmp4 out of the loop.
        kernel.dot_results.add(value)
        # The epilogue then reads value, not out0[tile_y, tile_x] from memory.
        kernel.outer_vars.add(value)
        return value

    @staticmethod
    def _note_rounded_value(
        kernel: HelionKernel,
        x: CSEVariable,
        dtype: torch.dtype,
        kwargs: dict[str, Any],
        value: CSEVariable,
    ) -> None:
        """Record when float32 `value` is already rounded to a 16-bit float
        dtype (checked with rounds_narrow_casts() first, since a narrow cast
        from fp16 to bf16 rounds to bf16, not fp16)."""
        if (
            kwargs["use_compute_types"]
            and rounds_narrow_casts()
            and value.dtype == upcast_compute_type(dtype) != dtype
        ):
            kernel.rounded_values[value.name] = dtype
        elif (
            x.dtype is not None
            and value.dtype == upcast_compute_type(x.dtype) != x.dtype
        ):
            kernel.rounded_values[value.name] = x.dtype

    def _typed_cast(
        self, x: CSEVariable, dtype: torch.dtype, kwargs: dict[str, Any]
    ) -> CSEVariable:
        """ops.to_dtype(x, dtype), typed as HelionOverrides.to_dtype() computes
        it: with compute types in upcast_compute_type(dtype), float32 for bf16
        and fp16. CSEProxy types a value of the mps device by the rules of
        Inductor's MPS backend, whose compute type of bf16 is bf16 before
        PyTorch 2.17: the rounding x.to(torch.bfloat16).to(torch.float32) of
        emulate_precision_casts would be bf16, and a bitcast of it would
        reinterpret the float32 value (HelionOverrides.to_dtype_bitcast())."""
        value: CSEVariable = self._default("to_dtype", (x, dtype), kwargs)
        if kwargs["use_compute_types"]:
            value.dtype = upcast_compute_type(dtype)
        return value

    def to_dtype_bitcast(
        self, x: CSEVariable, dtype: torch.dtype, src_dtype: torch.dtype
    ) -> CSEVariable:
        """ops.to_dtype_bitcast(x, dtype, src_dtype), typed as
        HelionOverrides.to_dtype_bitcast() computes it: in
        upcast_compute_type(dtype), which CSEProxy does not give it on the mps
        device either (_typed_cast()). Typed bf16, the float32 value of
        x.view(torch.bfloat16) would reach a second bitcast,
        .view(torch.float16), as 16 bits it need not cast back first."""
        value: CSEVariable = self._default(
            "to_dtype_bitcast", (x, dtype, src_dtype), {}
        )
        value.dtype = upcast_compute_type(dtype)
        return value


def significand_bits(dtype: torch.dtype) -> int:
    """The significand bits of float `dtype`, the implicit one included: 8 for
    bfloat16, 11 for float16, 24 for float32 (eps is 2**(1 - bits))."""
    return 1 - int(math.log2(torch.finfo(dtype).eps))


def binade_sums_exact(dtype: torch.dtype, rdim: int) -> bool:
    """Whether values of float `dtype` that share an exponent, a constant rdim
    among them, sum exactly over an rdim of `rdim` values in float32 in any
    order: a float16 or bfloat16 whose significand bits and
    ceil(log2(rdim)) fit float32's 24. A BatchNorm over a bf16
    [4, 448, 28, 28] reads channels of 3136 values, 8 + 12 bits."""
    return dtype in (torch.float16, torch.bfloat16) and significand_bits(dtype) + (
        rdim - 1
    ).bit_length() <= significand_bits(torch.float32)


def first_origins(origins: Iterable[torch.fx.Node]) -> Iterable[torch.fx.Node]:
    """Inductor puts the node it lowers before any inputs it inlines.
    There can be an enclosing graph's node first in a subgraph."""
    first: dict[torch.fx.Graph, torch.fx.Node] = {}
    for origin in origins:
        first.setdefault(origin.graph, origin)
    return first.values()


def matmul_welford_stage(op: ComputedBuffer, features: SIMDKernelFeatures) -> bool:
    """Whether this reduction reads a row group or combines their statistics."""
    if op.get_reduction_type() not in ("welford_reduce", "welford_combine"):
        return False
    shape = (features.numel, features.reduction_numel)
    return any(
        MATMUL_WELFORD in origin.meta
        and shape in (origin.meta.get(SPLIT_LAYOUT), origin.meta[MATMUL_WELFORD])
        for origin in first_origins(op.get_origins())
    )


def kept_whole(node: SchedulerNode) -> bool:
    """Whether scheduler node `node` lowers a BatchNorm over a cat of channels
    that HelionChoices.parts_stay_persistent() kept as one kernel: an FX node
    among its origins carries PARTS_KEPT_WHOLE."""
    return node.node is not None and any(
        origin.meta.get(PARTS_KEPT_WHOLE) for origin in node.node.get_origins()
    )


def exact_cast(src: torch.dtype | None, dst: torch.dtype | None) -> bool:
    """Whether a cast from the bool or integer dtype `src` to `dst` and back is
    the identity: bool to any dtype but float8_e8m0fnu (whose values are the
    powers of two: False casts to 2**-127, and back to True), and an integer to
    a wider integer or to a float whose significand holds it (int8 to
    bfloat16, int32 to float64). A float `src` is left out: a cast back to
    bfloat16 or float16 computes in float32 (use_compute_types), which the
    narrow value would not."""
    if src is None or dst is None or src == dst or dst.is_complex:
        return False
    if src == torch.bool:
        return dst != torch.float8_e8m0fnu
    if src.is_floating_point or src.is_complex or dst == torch.bool:
        return False
    info = torch.iinfo(src)
    if dst.is_floating_point:
        # Integers up to 2 / eps are exact: 256 in bfloat16, 2**24 in float32.
        return 2 / torch.finfo(dst).eps >= max(-info.min, info.max)
    target = torch.iinfo(dst)
    return target.min <= info.min and info.max <= target.max


# The segments a persistent rdim is emitted over where only what trails its
# reductions runs per segment (HelionKernel.rdim_segment()): at most this many,
# each a power of two of at least this many elements; a pointwise axis's
# segments (pointwise_segment()) are as many and at least as long. Shorter ones
# turn a dense tile into strided runs: emitted per segment,
# torch.stack([a, b, c, d], -1) would tile [1024, 1] and store every fourth
# element four times over, where its [1024, 4] tile stores them in one run.
RDIM_SEGMENTS_MAX = 4
RDIM_SEGMENT_MIN = 16
# The boundary, in bytes, that the spans of a view of spans
# (HelionKernel.span_subscript()) must start on: the width of the widest packet
# a lane loads.
SPAN_ALIGNMENT = 16
# The key of the FX node meta that marks a reduction that
# HelionChoices.reduction_split_factor() splits by its layout (layout_split())
# with the shape of the split's first kernel, its numel and rdim: that kernel
# reduces runs or row groups that stock Inductor does not build. Where
# it is persistent, its Welford takes the loop's scaled mean where the sum of a
# run overflows (welford(), first_kernel_of_layout_split()).
SPLIT_LAYOUT = "helion_split_layout"
# The shape of the second Welford kernel. SPLIT_LAYOUT holds the first.
MATMUL_WELFORD = "helion_matmul_welford"
# The FX node meta key of a reduction that takes two kernels at most
# (HelionChoices.reduction_split_factor(), scheduling.define_partials_graph()).
SPLIT_ONCE = "helion_split_once"
# The FX node meta key of a BatchNorm over a cat of channels that
# HelionChoices.parts_stay_persistent() kept as one kernel on the condition
# that its rdim is one block (HelionKernel.parts_kept_whole()).
PARTS_KEPT_WHOLE = "helion_parts_kept_whole"
# The real dtype of each complex dtype whose outputs a kernel writes as the
# real and imaginary parts of their real view (store()).
REAL_OF_COMPLEX = {torch.complex64: torch.float32, torch.complex128: torch.float64}
# The most segments of a pointwise axis a reduction kernel emits as top-level
# loops of their own (HelionKernel.codegen_segment_loops()): DenseNet's cats of a
# block's inputs along channels, 64 + 5 * 32 channels before a BatchNorm,
# make 6. Each loop is a case of the kernel's one launch (Helion's
# ForEachProgramID), whose dispatch tests the program id against every
# earlier case's grid.
SEGMENT_LOOPS_MAX = 8
# The most runs of a persistent Welford that HelionKernel.rdim_runs() reads by
# runs and unrolls into one load per run (unroll_runs()): a BatchNorm over up
# to 16 images. Each run is as many copies of every statement that reads it,
# and as many values held per thread: 16 runs of 196 bf16 elements over 64
# threads of 4 lanes keep 64 values of each tensor a thread reads.
UNROLL_RUNS_MAX = 16


def masked_parts(node_schedule: list[Any]) -> bool:
    """Whether a node of the kernel has masked parts (ops.masked(): a cat's
    parts, a pad's source). A BatchNorm over a cat of channels whose runs
    unroll loads each run of each part behind a mask: DenseNet's over 64 + 5 *
    32 channels of 4 images of 3136 pixels (better-benchmark's
    var_mean_0a75c9632b84_da84b51a) ran 22 us so (GB300), where the layout
    split's partials, one loop per part (segment loops), took 7.3 us."""
    return any(
        isinstance(node, SchedulerNode) and node._body.subblocks
        for node in node_schedule
    )


def packet_runs(node_schedule: list[Any], run: int) -> bool:
    """Whether a run of `run` elements is a whole number of 16-byte packets of
    every buffer the kernel reads or writes: each image's run of 784 bf16
    elements of an NCHW [16, 128, 28, 28] (98 packets). Its flat rdim then
    moves every run in whole packets, as the CuTe backend proves 8 lanes
    share r // 784 (784 % 8 == 0),
        for tile_r in hl.tile(12544):
            tmp0 = in0[784*tile_x.index.reshape([tile_x, 1])
                + 100352*(tile_r.index // 784) + ((tile_r.index % 784))]
    and that kernel, a BatchNorm with its running statistics
    (better-benchmark's var_mean_0c1c9fc832f4_f584d38d), ran faster than
    the one whose runs unroll into a load each (unroll_runs()) on a GB300,
    each from a cold full search: 4.3 against 4.7 us (6.0 against 6.7 over
    8 images of 512 channels). Runs of 196 or 49 bf16 elements split
    packets, which the flat rdim then reads in narrower loads or element by
    element: 1.8-2.6x slower than the unrolled runs at the vector width of
    their packets, each form at its best configuration found."""
    sizes = {
        V.graph.get_dtype(dep.name).itemsize
        for node in node_schedule
        if isinstance(node, SchedulerNode)
        for dep in (*node.read_writes.reads, *node.read_writes.writes)
        if isinstance(dep, MemoryDep)
    }
    return bool(sizes) and all(run * size % 16 == 0 for size in sizes)


def flat_packet_runs(features: SIMDKernelFeatures, runs: tuple[int, int]) -> bool:
    """Whether a persistent Welford reads its runs (Q, W) flat rather than
    as a load each: where every run is whole packets (packet_runs()) and one
    trip over the flat rdim keeps their packets (one_trip_runs())."""
    return packet_runs(features.node_schedule, runs[1]) and one_trip_runs(
        features.node_schedule, int(features.numel), runs[0] * runs[1]
    )


# The bytes of packets one trip over a flat rdim keeps in registers for the
# sweeps after the first (the CuTe backend's issue_packets_first(): a quarter of
# the register file of 65536 4-byte registers, whatever the thread count from
# 256 threads on).
ONE_TRIP_PACKET_BYTES = 65536


def one_trip_runs(node_schedule: list[Any], numel: int, rnumel: int) -> bool:
    """Whether one trip over a flat rdim of `rnumel` elements, a block of its
    power of two, keeps in ONE_TRIP_PACKET_BYTES the packets of every buffer
    the kernel reads along it (rdim_vars()). Its normalize sweep then reads
    them from registers, as the runs read as loads (unroll_runs()) do: a
    BatchNorm over [16, 128, 28, 28] bf16 with a bf16 residual holds 16384 *
    (2 + 2) bytes, which fits. Past that, the flat rdim's normalize sweep
    loads them again, where the runs keep theirs in one persistent block: the
    same BatchNorm over [4, 64, 56, 56] float32 (16384 * (4 + 4) bytes) ran
    6.37 us flat against 5.25 us with its runs unrolled, and over [8, 128, 28,
    28] float32, at the budget (8192 * (4 + 4) bytes), 3.78 us flat against
    3.97 us (GB300). Each node's reads are taken unnormalized, in its own
    loop variables, so that a read through a slice of a larger buffer, or of
    a tensor stored in another order (a channel-major residual permuted to
    NCHW, 25088*d0 + 3136*d1 + d2), counts where its index moves along the
    rdim."""
    names: set[str] = set()
    for node in node_schedule:
        if not isinstance(node, SchedulerNode):
            continue
        reads = extract_read_writes(node._body, *node._sizes)
        # Unnormalized reads always carry their loop variables and ranges.
        along = rdim_vars(
            cast("list[sympy.Expr]", reads.range_vars),
            cast("dict[sympy.Expr, sympy.Expr]", reads.var_ranges),
            numel,
        )
        names |= {
            dep.name
            for dep in reads.reads
            if isinstance(dep, MemoryDep) and dep.index.free_symbols & along
        }
    held = sum(V.graph.get_dtype(name).itemsize for name in names)
    return next_power_of_2(rnumel) * held <= ONE_TRIP_PACKET_BYTES


def rdim_vars(
    range_vars: Sequence[sympy.Expr],
    var_ranges: Mapping[sympy.Expr, sympy.Expr],
    numel: int,
) -> set[sympy.Expr]:
    """A node's loop variables that move along the kernel's rdim: those past
    the leading ones whose sizes make up the kernel's `numel`, as d1 and d2 of
    a BatchNorm over 16 channels iterating (16, 8, 3136), its reduction and
    its normalize alike; none for a node over the channels alone (the running
    statistics' update). Every variable where no leading ones make up
    `numel`, so that such a node's reads all count."""
    size = 1
    for index, var in enumerate(range_vars):
        if size == numel:
            return set(range_vars[index:])
        size *= int(var_ranges[var])
    return set() if size == numel else set(range_vars)


def reduction_types(features: SIMDKernelFeatures) -> OrderedSet[str | None]:
    """The reduction types of a kernel's reductions: "sum", "welford_reduce"
    and so on."""
    return OrderedSet(
        cast("ComputedBuffer", node.node).get_reduction_type()
        for node in features.reduction_nodes()
    )


def stock_persistent_variant(features: SIMDKernelFeatures, cooperative: bool) -> bool:
    """Whether stock Inductor compiles the kernel of `features` persistent as
    well: Triton's rule as config.triton.multi_kernel asks it, which raises its
    bound 16-fold (inner rdims of up to 16384 elements) and benchmarks that
    persistent kernel against the loop, as better-benchmark's baseline
    (inductor_cdmk) runs them. That kernel computes a Welford's statistics in
    two sums, the mean, then the squared deviations from it
    (welford_reduce_fallback()); past the bound stock only loops, with
    Welford's updates. Asked with the kernel's tiling scores, as the kernel
    asks should_use_persistent_reduction()."""
    with inductor_config.patch({"triton.multi_kernel": 1}):
        return InductorChoices.should_use_persistent_reduction(features, cooperative)


def as_less(relation: sympy.Rel) -> tuple[sympy.Basic, sympy.Basic, bool]:
    """`relation` as lhs < rhs or lhs <= rhs, and whether it is strict: a > b
    as b < a (HelionKernel.proven(), masked_extents())."""
    lhs, rhs = relation.lhs, relation.rhs
    if isinstance(relation, (sympy.Gt, sympy.Ge)):
        lhs, rhs = rhs, lhs
    return lhs, rhs, isinstance(relation, (sympy.Lt, sympy.Gt))


def index_cut(relation: sympy.Rel) -> tuple[sympy.Basic, int, bool] | None:
    """The index that `relation`, a comparison with an integer, is of, where it
    cuts that index, and whether it divides it: (r, 128, False) for r < 128, and
    (x, 8192, True) for x // 1024 < 8, the cut of cat([a, b]) of two
    [8, 1024, D] parts whose first two dims are one loop. None for any other
    comparison."""
    lhs, rhs, strict = as_less(relation)
    if isinstance(rhs, sympy.Integer):
        index, cut = lhs, int(rhs) + (0 if strict else 1)
    elif isinstance(lhs, sympy.Integer):
        index, cut = rhs, int(lhs) + (1 if strict else 0)
    else:
        return None
    if not isinstance(index, FloorDiv):
        return index, cut, False
    index, divisor = index.args
    if not isinstance(divisor, sympy.Integer) or divisor <= 0:
        return None
    return index, cut * int(divisor), True


def reduce_call(fn: str, value: CSEVariable, tile: str, dtype: torch.dtype) -> str:
    """torch.<fn> of `value` over its dim `tile`, e.g. torch.sum(tmp0, -1),
    for an accumulator of `dtype`. torch.sum and torch.prod return int64 for
    an integer tile: for x.sum(-1, dtype=torch.int32), acc = acc +
    torch.sum(tmp0, -1) would make the int32 acc int64 ("Tensor mismatch in
    control flow for variable 'None': dtype torch.int32 != torch.int64"), so
    an integer sum or product of another dtype names it."""
    dims = [str(dim) for dim in value.shape or ()]
    args = [str(value), str(dims.index(tile) - len(dims))]
    integer = value.dtype is not None and not value.dtype.is_floating_point
    if fn in ("sum", "prod") and integer and dtype != torch.int64:
        args.append(f"dtype={dtype}")
    return f"torch.{fn}({', '.join(args)})"


def shared_rdim_block(shared: dict[str, str], index: int) -> str:
    """The name of the r block that pass `index` of a group of shared segment
    loops shares (HelionKernel.shared_segment_blocks()). A reduction that a
    later pass of the kernel reads again, as a LayerNorm's normalize reads its
    statistics, loops over tile_r once per pass, and each pass keeps a block of
    its own across the group: block_r0, then block_r0_1."""
    return shared["r0_"] + (f"_{index}" if index else "")


def _kernel_header(
    extra_imports: Sequence[str] = (),
    before_fast_math: Sequence[str] = (),
    after_fast_math: Sequence[str] = (),
    *,
    searches: bool = True,
) -> tuple[list[str], str]:
    """The common import lines and ``@helion.kernel(...)`` settings string for
    every Helion kernel helion.inductor emits (``codegen_kernel()`` and
    ``partials_sum_source()``).

    A kernel that searches its config on its first call runs the search in
    helion.inductor's tuner process (``helion.inductor.tuner``). Without it,
    the search runs in the process that runs the graph, whose benchmark worker
    reruns the user's script before timing anything: a script whose top level
    calls the compiled function without ``if __name__ == "__main__":`` calls it
    again in the worker and fails with ``NoConfigFound``. A kernel with
    ``autotune_effort="none"`` searches nothing and names no ``autotuner_fn``:
    every kernel under that setting, and one for which ``searches`` is False.
    """
    effort = helion_config.autotune_effort if searches else "none"
    tuner = helion_config.tune_in_subprocess and effort != "none"
    # Under emulate_precision_casts a Triton kernel links the CUDA toolkit's
    # libdevice, as stock Inductor's do; its module links it when it loads, in
    # this process and in the tuner process (support.link_toolkit_libdevice()).
    # CuTe links the DSL's own.
    toolkit_libdevice = (
        inductor_config.emulate_precision_casts and helion_config.backend == "triton"
    )
    imports = [
        "import torch",
        "import helion",
        *(["import helion.inductor.tuner"] if tuner else []),
        "import helion.language as hl",
        *extra_imports,
        *(
            [
                "from helion.inductor.support import link_toolkit_libdevice",
                "",
                "link_toolkit_libdevice()",
            ]
            if toolkit_libdevice
            else []
        ),
        "",
    ]
    # Under emulate_precision_casts no multiply and add contract into an FMA,
    # as in stock Inductor's Triton kernels (enable_fp_fusion=False).
    parts = [
        f'backend="{helion_config.backend}"',
        "static_shapes=True",
        f'autotune_effort="{effort}"',
        *(["autotuner_fn=helion.inductor.tuner.autotuner_fn"] if tuner else []),
        *before_fast_math,
        # (HELION_FAST_MATH, too: PyCodeCache runs one source with the setting of its first
        # load.)
        *(["fast_math=True"] if uses_fast_math() else []),
        *(["fp_contraction=False"] if inductor_config.emulate_precision_casts else []),
        *after_fast_math,
    ]
    return imports, ", ".join(parts)


def _holds_sum(node: IRNode, r: int) -> bool:
    """Whether a launch can store a sum of r values one after another in the buffer of
    `node`, which may be a slice of a cat."""
    layout = node.get_layout()
    return (
        type(layout) in (FixedLayout, NonOwningLayout)
        and layout.is_contiguous()
        and node.get_numel() == r
        # Helion has no complex tensors. HelionKernel passes torch.view_as_real() of them.
        and not node.get_dtype().is_complex
    )


def _ends_in(result: IRNode, order: list[int], r: int) -> bool:
    """Whether the launch that ends several sums over x can write one of r values into
    `result`. `order` is that of its partials (partial_order())."""
    return order == sorted(order) and _holds_sum(result, r)


def _casts(node: object, r: int) -> list[torch.dtype] | None:
    """The types of the values that a kernel node of r elements makes of the one that it
    loads, if all it does is to cast it. For the node of .bfloat16().float()
        out0[tile_x] = in0[tile_x].to(torch.bfloat16).to(torch.float32)"""
    if not (
        isinstance(node, SchedulerNode)
        and isinstance(node.node, ComputedBuffer)
        and not node.is_reduction()
        and _holds_sum(node.node, r)
    ):
        return None
    # Until Scheduler.merge_loops(), a node of [12, 32] values has two loops.
    deps = [
        dep.normalize()
        for dep in (*node.read_writes.reads, *node.read_writes.writes)
        if isinstance(dep, MemoryDep) and dep.mode is None
    ]
    if (
        len(deps) != 2
        or len(node.read_writes.reads | node.read_writes.writes) != 2
        or any(dep.var_names != (dep.index,) or dep.size != (r,) for dep in deps)
    ):
        return None
    value, casts = None, []
    for op in node._body.root_block.graph.nodes:
        if op.target == "load":
            value = op
            casts.append(upcast_compute_type(V.graph.get_dtype(op.args[1])))
        elif op.target == "to_dtype" and op.args[1] is value:
            value, dtype = op, op.args[2]
            # As HelionOverrides.to_dtype() casts
            compute = op.kwargs.get("use_compute_types", True)
            if not compute or rounds_narrow_casts():
                casts.append(dtype)
            if compute:
                casts.append(upcast_compute_type(dtype))
        elif op.target == "store" and op.args[3] is value:
            casts.append(node.node.get_dtype())
        elif op.op not in ("placeholder", "output") and op.target != "get_index":
            return None
    return casts


def cast_of_sum(
    total: SchedulerBuffer, r: int
) -> tuple[SchedulerNode, list[torch.dtype]] | None:
    """The node that casts `total`, the result of a split sum of r values, in the last
    kernel of that sum, and the types that it casts to in turn. None if something else
    reads the sum, or if the node does more, as y.sum(0).bfloat16() * 2."""
    if len(total.users) != 1:
        return None
    user = total.users[0].node
    scheduler = V.graph.scheduler
    # nan_asserts checks what a kernel loads and stores, but not this launch.
    if (
        inductor_config.nan_asserts
        or not isinstance(user, SchedulerNode)
        or scheduler.get_fused_node(user)
        is not scheduler.get_fused_node(cast("SchedulerNode", total.defining_op))
        or (types := _casts(user, r)) is None
    ):
        return None
    return user, types


def _take_cast(total: str, r: int, split: bool) -> tuple[str, list[torch.dtype]]:
    """Where a launch that adds up partials stores the sum `total`, and the types that it
    casts it to in turn. Of a split sum the pair takes the last kernel over. If all that
    is left of that kernel casts the sum, as for y.sum(0).bfloat16(), the launch stores
    the cast, and the kernel goes."""
    buffer = V.graph.scheduler.name_to_buf[total]
    casts = [V.graph.get_dtype(total)]
    if split and (found := cast_of_sum(buffer, r)):
        user, more = found
        V.graph.scheduler.removed_ops.add(user.get_name())
        V.graph.removed_buffers.add(total)
        (result,) = user.get_outputs()
        total, casts = result.get_name(), casts + more
    # A widened value that is rounded to the same type again stays as it is. fp32 holds
    # each value of a type with fewer bytes, but it rounds an int32, an int64 or an fp64.
    needed: list[torch.dtype] = []
    for dtype in casts:
        if (
            needed[-2:] == [dtype, torch.float32]
            and dtype.itemsize < torch.float32.itemsize
        ):
            needed.pop()
        elif dtype != (needed or [torch.float32])[-1]:
            needed.append(dtype)
    return total, needed


def partials_sum_source(
    splits: int, rnumel: int, *results: Sequence[torch.dtype]
) -> str:
    """The Helion source of a kernel that sums a mix-order reduction's
    partials, a float32 [splits, rnumel] slice of its workspace, over the
    splits (HelionKernel.mix_order_partial_finishes()), with the settings of
    the kernels helion.inductor generates (HelionKernel.codegen_kernel()).
    For >= 16 splits, each group of 8 splits is pre-summed in a balanced
    float32 binary tree before promoting to float64 and reducing over tiles
    (with any remaining splits % 8 added in float64): this cuts float64 work
    8x while keeping every tile_r reduction in float64 so accuracy avoids
    tile-order and lane-chain drift (KNOWN_GAPS.md's
    cute-persistent-lane-sums-chain); as with any float32 reduction order,
    extreme values near float32's overflow limit can overflow in an order
    where torch.sum does not (and vice versa). Below 16 splits, the plain
    float64 loop runs directly.

    With `results`, the kernel adds up the partials of one sum after another and
    stores each in a tensor of the caller, cast to the types that `results` has for it:
        def kernel(in0, in1, out0, out1) -> None:
            ...
            for tile_x in hl.tile(512, block_size=block_x):
                ...
                out0[tile_x] = acc0.to(torch.float32).to(torch.bfloat16)
            for tile_x in hl.tile(512, block_size=block_x):
                ...
                out1[tile_x] = acc1.to(torch.float32)
    One loop with acc0 and acc1 would give the same few blocks twice the work: for two
    sums of a few thousand partials into 128 x it takes 4.9 us, the two loops 3.7, and
    two launches 7.0 (GB300, CuTe)."""
    imports, settings = _kernel_header()
    q, rem = divmod(splits, 8) if splits >= 16 else (splits, 0)
    lines = [*imports, f"@helion.kernel({settings})"]
    if results:
        args = (f"{side}{i}" for side in ("in", "out") for i in range(len(results)))
        lines += [
            f"def kernel({', '.join(f'{arg}: torch.Tensor' for arg in args)}) -> None:",
            f"    block_x = hl.register_block_size({rnumel})",
            f"    block_r = hl.register_block_size({q})",
        ]
    else:
        lines += [
            "def kernel(in0: torch.Tensor) -> torch.Tensor:",
            f"    out0 = torch.empty([{rnumel}], dtype=torch.float32, device=in0.device)",
        ]
    loops = []
    for i, casts in enumerate(results or [()]):
        head, acc = (f"head{i}", f"acc{i}") if results else ("head", "acc")
        block_x, block_r = (
            (", block_size=block_x", ", block_size=block_r") if results else ("", "")
        )
        loops += [
            f"    for tile_x in hl.tile({rnumel}{block_x}):",
            f"        {acc} = hl.zeros([tile_x], dtype=torch.float64)",
            f"        for tile_r in hl.tile({q}{block_r}):",
        ]
        if splits >= 16:
            lines.append(f"    {head} = in{i}[:{q * 8}].view({q}, 8, {rnumel})")
            loops += [
                f"            p{j} = {head}[tile_r, {2 * j}, tile_x] + {head}[tile_r, {2 * j + 1}, tile_x]"
                for j in range(4)
            ]
            term = "((p0 + p1) + (p2 + p3))"
        else:
            term = f"in{i}[tile_r, tile_x]"
        loops.append(
            f"            {acc} = {acc} + torch.sum({term}.to(torch.float64), 0)"
        )
        loops += [
            f"        {acc} = {acc} + in{i}[{q * 8 + j}, tile_x].to(torch.float64)"
            for j in range(rem)
        ]
        rounded = "".join(f".to({dtype})" for dtype in (torch.float32, *casts))
        loops.append(f"        out{i}[tile_x] = {acc}{rounded}")
    if not results:
        loops.append("    return out0")
    return "\n".join([*lines, *loops, ""])


def partial_order(term: SchedulerNode) -> list[int]:
    """The dims of the result of `term`, a reduction over x, in the order in
    which a mix-order kernel loops over them, the outermost first: that of the
    values in its partial. Dims of size 1 have no loop. With x [4096, 100, 130]
    and w, b [100, 130], the loops of
        (x * w + b).transpose(1, 2).sum(0)      # [130, 100]
    follow the reads, over the 100 of dim 1 and in it the 130 of dim 0: [1, 0]."""
    # Inductor takes a split of the reduction back before it emits the pair,
    # and the reduction then stores into a contiguous layout.
    split = MixOrderReduction.is_split_reduction(term)
    term = copy.copy(term)
    # (which caches its unsplit loops)
    node = term.node = copy.copy(term.node)
    term.cancel_reduction_split()
    assert isinstance(node, ComputedBuffer)
    shape = [int(size) for size in node._original_ranges or node.get_size()]
    strides = node.get_stride()
    if split:
        strides = make_contiguous_strides_for(shape)
    body = term._body
    steps = V.graph.sizevars.stride_vars(
        body.get_write_expr(node.get_name()), body.iter_vars
    )
    order = []
    for size, step in zip(body.sizes[0], steps, strict=True):
        # Inductor merges the loops over dims that are neighbors in every access.
        low, high = int(step), int(step * size)
        dims = [
            dim
            for dim, stride in enumerate(strides)
            if shape[dim] != 1 and low <= int(stride) < high
        ]
        order += sorted(dims, key=lambda dim: -strides[dim])
    return order


def result_of(term: SchedulerNode) -> SchedulerBuffer:
    """What `term`, a reduction over x, ends in: of a split one, the result of its last
    step."""
    (output,) = term.get_outputs()
    if MixOrderReduction.is_split_reduction(term):
        second = output.users[0].node
        assert isinstance(second, SchedulerNode)
        (output,) = second.get_outputs()
    return output


def partial_is_result(term: SchedulerNode) -> bool:
    """Whether the partials of `term`, a reduction over x, hold the values of
    its result in the order in which its buffer stores them."""
    layout = result_of(term).node.get_layout()
    order = partial_order(term)
    return order == sorted(order) and (
        isinstance(layout, NonOwningLayout) or layout.is_contiguous()
    )


def ends_with_others(term: SchedulerNode, r: int) -> bool:
    """Whether one launch ends `term`, a reduction over x to r values, and others like it
    (HelionKernel.partial_reductions())."""
    is_sum = cast("ComputedBuffer", term.node).get_reduction_type() == "sum"
    return is_sum and _ends_in(result_of(term).node, partial_order(term), r)


def in_buffer_order(buffer: str, result: str, order: list[int]) -> str:
    """`result`, the reduction of a partial over the splits, a flat vector in
    the order of the kernel's loops (partial_order()), as the tensor `buffer`.
    Inductor's wrapper only gives it the shape of the buffer:
        buf0 = workspace_0[...].view(256, 13000).sum(dim=0).view([130, 100])
    With loops over dim 1 and then dim 0, that takes the sums for other
    elements. The view has to follow the loops:
        buf0 = workspace_0[...].view(256, 13000).sum(dim=0)
            .view([100, 130]).permute([1, 0]).view([130, 100])
    It has the strides of the buffer, (1, 130), where Inductor stores it as the
    reduction reads its input. An output of the graph is stored as [130, 100],
    and takes a copy:
        buf0 = empty_strided_cuda((130, 100), (100, 1), torch.float32)
        buf0 = buf0.copy_(workspace_0[...]...)"""
    node = V.graph.get_buffer(buffer)
    assert isinstance(node, Buffer)
    layout = node.get_layout()
    shape = [int(size) for size in layout.size]
    dims, loops = sorted(order), [shape[dim] for dim in order]
    strides = tuple(int(layout.stride[dim]) for dim in order)
    if order != dims:
        result += f".view({loops}).permute({[order.index(dim) for dim in dims]})"
    # The wrapper copies into a part of another buffer (cat) by itself.
    if isinstance(layout, NonOwningLayout) or (
        strides == make_contiguous_strides_for(loops)
    ):
        return result
    V.graph.wrapper_code.codegen_allocation(node)
    return f"{buffer}.copy_({result}.view({shape}))"


def split_low_part(
    index: sympy.Expr, whole: int, ranges: dict[sympy.Symbol, ValueRanges]
) -> tuple[sympy.Expr, int, sympy.Expr] | None:
    """`index` as (high, step, low), step * high + low with low in [0, step) for
    the tiles' `ranges` and `whole` a multiple of step; None if it has no such
    split. low then never carries into the rest: with r < 144,
        r + 144*x < 4608 where x < 32.
    None also for an index with a modulo of what may be negative. bound_sympy() takes
    C's, whose remainder is negative as well, and the kernel prints Python's %:
        2*(((x - 9) // 2) % 3) - ((r - 1) // 2) % 3 < 4
    has a last term of 0 to 1 in C for r up to 2, but -2 to 0 as printed."""
    if any(
        bound_sympy(cast("sympy.Expr", arg), ranges).lower < 0
        for modulo in index.atoms(ModularIndexing)
        for arg in modulo.args  # x // -2 is negative, and % -3 takes that sign
    ):
        return None
    terms = []
    for part in sympy.Add.make_args(sympy.expand(index)):
        scale, factor = cast("sympy.Expr", part).as_coeff_Mul()
        if not isinstance(scale, sympy.Integer):
            return None
        terms.append((int(scale), factor))
    terms.sort(key=lambda term: abs(term[0]))
    for cut in reversed(range(len(terms))):  # as much of the index as stays below
        step = math.gcd(whole, *(scale for scale, _ in terms[cut:]))
        low = sympy.Add(*itertools.starmap(sympy.Mul, terms[:cut]))
        bound = bound_sympy(low, ranges)
        if step > 1 and bound.lower >= 0 and bound.upper < step:
            high = (sympy.Mul(scale // step, factor) for scale, factor in terms[cut:])
            return sympy.Add(*high), step, low
    return None


class HelionKernel(SIMDKernel[CSEVariable]):
    """A Helion kernel: pointwise range trees become one hl.tile loop and the
    reduction range tree an inner hl.tile loop, or, in a persistent reduction
    (should_use_persistent_reduction()), one block of the whole row. Loads and
    stores subscript tensors by tile, e.g. in0[tile_y, tile_r], or in0[tile_y, :]
    for the whole row; Helion picks block sizes and masks partial tiles."""

    # SIMDScheduling's mix-order codegen reads a Triton kernel's fixed config
    # (codegen_mix_order_reduction()); Helion's autotuner picks the kernel's.
    fixed_config = None

    overrides = HelionOverrides  # type: ignore[assignment]

    @staticmethod
    def supports_tiling(tiling: dict[str, sympy.Expr]) -> bool:
        return OrderedSet(tiling) <= OrderedSet(TILE_NAMES) and all(
            isinstance(numel, (int, sympy.Integer)) for numel in tiling.values()
        )

    def __init__(self, tiling: dict[str, sympy.Expr], **kwargs: Any) -> None:  # noqa: ANN401
        # The runs (Q, W) the rdim is read by, set before SIMDKernel.__init__
        # asks should_use_persistent_reduction(); see rdim_runs().
        # no_runs: a kernel whose runs unroll_runs() declined reads its rdim
        # flat (HelionScheduling.create_kernel_choices()).
        no_runs = kwargs.pop("no_runs", False)
        # Whether comparisons keep the tiles that cannot decide them
        # (compare_high_part()), as in a kernel whose x has segments
        # (HelionScheduling.create_kernel_choices()).
        self.keeps_carries = kwargs.pop("keeps_carries", False)
        # Whether a comparison lost one, r + 8*x < 128 being x < 16.
        self.lost_carries = False
        # Whether a persistent kernel reduces equal values, too, rather than compute
        # the result from one of them (reduce_one_value()). And whether it has a
        # reduction over the rdim, and a store along the rdim that is no slice,
        # out1[hl.arange(rdim) + 512*tmp5.reshape([tile_x, 1])]. See
        # HelionScheduling.create_kernel_choices().
        self.keeps_reductions = kwargs.pop("keeps_reductions", False)
        self.reduces_rdim = False
        self.scatters_rdim = False
        self.fold: MatmulReduction | None = kwargs.pop("fold", None)
        self.epilogue: MatmulReduction | None = kwargs.pop("matmul_reduction", None)
        # A flat loop that shares its block size with those of other tensors, in one
        # kernel (HelionScheduling.codegen_combo_kernel()).
        self.shares_block: bool = kwargs.pop("shares_block", False)
        self.full_row = self.epilogue is not None and self.epilogue.persistent
        features = kwargs["features"]
        mix_order = bool(kwargs.get("mix_order_reduction"))
        welford = "welford_reduce" in reduction_types(features)
        self.runs = (
            None
            if no_runs
            else self.rdim_runs(
                features,
                mix_order_reduction=mix_order,
                override_persistent_reduction=kwargs.get(
                    "override_persistent_reduction"
                ),
            )
        )
        # A Welford over runs, persistent under the CuTe backend (rdim_runs()),
        # unrolls them into one value per run (unroll_runs()).
        self.unrolls_runs = self.runs is not None and welford
        # Runs a persistent Welford would unroll but reads flat, as whole
        # packets (packet_runs()), in a loop over its rdim where no input names
        # it (HelionScheduling.create_kernel_choices()): each block takes the
        # two-pass welford() picks for it.
        # Asked without override_persistent_reduction: the looped kernel
        # create_kernel_choices() builds with it False finds the runs its
        # persistent first build would have unrolled.
        runs = (
            self.rdim_runs(features, mix_order_reduction=mix_order, packets=False)
            if self.runs is None
            and not no_runs
            and helion_config.backend == "cute"
            and welford
            else None
        )
        self.flat_runs = runs is not None and flat_packet_runs(features, runs)
        super().__init__(tiling, **kwargs)
        # The products that one block rounds for its argmax.
        self.rounded_products: set[torch.fx.Node] = set()
        if (
            self.persistent_reduction
            and rounds_products()
            and any(
                cast("ComputedBuffer", node.node).get_reduction_type() in ARG_REDUCTIONS
                for node in self.features.reduction_nodes()
            )
        ):
            self.rounded_products = block_products(self.features) or set()
        self.outer_vars: OrderedSet[CSEVariable] = OrderedSet()
        # A matmul orders r0_ between its dot's row and column axes, so dot
        # operands read [y, r0_] and [r0_, x] (dot_axes()). An outer
        # reduction orders r0_ before x: its x is contiguous in memory and
        # r0_ strided, so that a tile's last dim is the contiguous one, as in the
        # first kernel of a split var_mean over the first dim of a [401408, 144]:
        #     tmp0 = in0[tile_y, tile_r, tile_x]          # x of stride 1
        #     tmp7 = torch.sum(tmp6, -2)
        # where in0[tile_y, tile_x, tile_r] puts the dim of stride 144 last,
        # and the autotuner must find lanes and vectors along a dim that is not.
        matmul = self.is_native_matmul
        outer = (
            self.fold.axis == "y"
            if self.fold is not None
            else self.inside_reduction and self.reads_strided_rdim(self.features)
        )
        self.swap_dot_inputs = False
        order = (
            ("z0_", "y", "r0_", "x")
            if matmul or outer
            else ("z0_", "y", "x", "q_", "r0_")
        )
        numels = {**self.numels}
        roots = {tree.prefix: tree for tree in self.range_trees}
        if matmul and "y" in roots and "x" in roots:
            # Keep the dot's rows on tile_y and columns on tile_x even for
            # (b.T @ a.T).T, where Inductor's contiguous x indexes the rows:
            #     for tile_y, tile_x in hl.tile([N, M]):
            #         ...
            #         out0[tile_y, tile_x] = acc.to(torch.bfloat16)
            row, col = self.dot_axes()
            # For a column reduction Inductor reorders the loops to
            # [N, M]. Keep the product orientation for partials, or
            # use b.T[tile_x, tile_r] @ a.T[tile_r, :] to reduce all
            # M rows directly in a full-width accumulator.
            self.swap_dot_inputs = (
                row == self.epilogue.axis
                if self.epilogue is not None
                else self.transpose_shared_rhs(col)
            )
            if self.swap_dot_inputs:
                row, col = col, row
            roots["y"], roots["x"] = roots[row], roots[col]
            numels["y"], numels["x"] = numels[row], numels[col]
        if self.runs is not None:
            # The runs are a tile of the outer loop and tile_r spans one run
            # (rdim_runs()).
            numels["q_"], numels["r0_"] = map(sympy.Integer, self.runs)
        self.axes = tuple(axis for axis in order if axis in numels)
        self.outer_axes = tuple(axis for axis in self.axes if axis != "r0_")
        self.symbols = {
            axis: RUN_INDEX if axis == "q_" else roots[axis].index_sym()
            for axis in self.axes
        }
        # Each tile's extent: the axis's numel, but for a split x
        # (split_x()) and the runs (rdim_runs()).
        self.extents = {axis: numels[axis] for axis in self.axes}
        self.tile_ranges: dict[sympy.Expr, sympy.Expr] = {
            self.symbols[axis]: self.extents[axis] for axis in self.axes
        }
        self.arguments: dict[tuple[Any, ...], HelionTensorArg] = {}
        # The CSE variables that hold a Python number (HelionOverrides.constant()),
        # not a tensor; see as_tensor().
        self.numbers: OrderedSet[str] = OrderedSet()
        self.load_masks: list[CSEVariable] = []
        # The loop-body nodes of the ops.masked() calls being computed, whose
        # bodies are graphs of their own; see store_rounds().
        self.masked_calls: list[torch.fx.Node] = []
        # The index or integer each CSE variable of index_expr() or constant()
        # holds, and the bounds on tiles each mask of them proves; see
        # note_predicate().
        self.symbolic: dict[str, sympy.Expr] = {}
        self.predicates: dict[str, list[sympy.Rel]] = {}
        # The value each cast that keeps every value exactly was cast from
        # (HelionCSEProxy.to_dtype()).
        self.cast_sources: dict[str, CSEVariable] = {}
        # Float32 values already rounded to a 16-bit float dtype (widened from
        # bf16/fp16 or rounded by rounds_narrow_casts()), keyed by var name.
        self.rounded_values: dict[str, torch.dtype] = {}
        # The 16-bit float of each load upcast to the compute type, by the
        # load's name (load()), and of each select whose values all are such
        # loads (note_exact_select(), masked()): a cat's parts, each behind
        # its channel range.
        self.upcast_loads: dict[str, torch.dtype] = {}
        # Whether every sum the kernel reduces over its rdim adds 16-bit
        # values (exact_binade_sums()), its Welford reductions' means too
        # (reduction(), rdim_reads_sum_exactly()).
        self.rdim_sums_exact = True
        self.accumulator_count = 0
        self.has_fp32_dot = False
        # The 16-bit dtypes of the dots' operands (split_k_reduction).
        self.half_dot_dtypes: OrderedSet[torch.dtype] = OrderedSet()
        # hl.rand needs CuTe's word0 stream. The other draws inline helpers
        # from rng.py that address the Philox words directly.
        self.uses_rand = False
        self.extra_imports: OrderedSet[str] = OrderedSet()
        # Whether a persistent reduction names its rdim (rdim = ...), and the
        # parameter and subscript of a full rdim it defines rdim by; see
        # rdim_code() and codegen_rdim().
        self.uses_rdim = False
        self.rdim_anchor: tuple[str, list[str]] | None = None
        # The buffers each node of a persistent reduction loads along its rdim
        # (an index that moves with r), by node name; see
        # HelionScheduling.late_reads().
        self.rdim_reads: dict[str, OrderedSet[str]] = {}
        # Dot accumulators and the casts of them that run after the K loop.
        self.dot_results: OrderedSet[CSEVariable] = OrderedSet()
        # The order of the values in each partial of a mix-order pair, by the
        # buffer of its reduction over x (partial_order()).
        self.partial_orders: dict[str, list[int]] = {}
        # HelionScheduling.rounded_loads
        self.rounded_loads: frozenset[tuple[str, str]] = frozenset()
        # Values stored outside the current reduction loop; see disable_reduction().
        self.outer_stores: dict[str, CSEVariable] = {}
        # Whether an indirect index needs a bounds check; see check_bounds().
        self.needs_bounds_check = False
        # The ops only emitting the kernel finds it cannot express (randint64
        # over more than 2**31 integers), which HelionScheduling reports as
        # Unsupported after the emission; see randint64().
        self.unsupported_ops: OrderedSet[str] = OrderedSet()
        # The values indices read, by the symbols that stand for them, and the
        # size of the dim each indexes.
        self.indirect: dict[sympy.Symbol, CSEVariable] = {}
        self.indirect_sizes: dict[sympy.Symbol, sympy.Expr] = {}
        # A persistent rdim's constant cuts that each node's comparisons of the
        # r index make (a cat's or pad's r < 128); the nodes emitted over
        # segments of the rdim, and the segments, each in turn (rdim_segment());
        # see HelionScheduling.create_kernel_choices().
        self.rdim_cuts: dict[str, OrderedSet[int]] = {}
        self.segment_nodes: list[str] = []
        self.segments: list[tuple[int, int]] = []
        self.segment: tuple[int, int] | None = None
        self.rdim_extent = 0
        # The probe keeps the dtype of each masked subblock by its FX call and
        # the masks of each reduction's loads along r.
        self.masked_dtypes: dict[torch.fx.Node, torch.dtype] = {}
        self.rdim_masks: dict[str, OrderedSet[tuple[CSEVariable, ...]]] = {}
        # When the reduction itself uses the segments, collect a and b for
        # sum(a + b) before emitting the store (HelionCSEProxy.reduction).
        self.reduce_segments = False
        self.segment_inputs: list[CSEVariable] = []
        # Whether a reduction takes no value that spans the tile, only values
        # broadcast along r (over_tile_r()) or over another tile.
        self.reduces_broadcast = False
        # Whether a reduction takes several values for each element: the mean, m2
        # and weight of a welford_combine, or the (x, 1) of a split softmax.
        self.reduces_tuples = False
        # The constant cuts that comparisons of a pointwise axis's index make
        # (a cat's c < 60 along channels), the axis whose equal segments the
        # kernel emits its whole body over, and the segment's start while it
        # does; see pointwise_segments() and pointwise_segment().
        self.axis_cuts: dict[str, OrderedSet[int]] = {}
        # The cuts that comparisons of its quotient make, x // 1024 < 8.
        self.quotient_cuts: dict[str, OrderedSet[int]] = {}
        # The segments, by their starts, that store through each argument.
        self.segment_stores: dict[str, OrderedSet[int]] = {}
        # Whether pointwise_segments() has none, whatever the cuts
        # (HelionScheduling.choose_kernel()).
        self.keeps_one_tile = False
        # The sizes by which an index that no view reads divides each axis or
        # takes it modulo them (note_axis_divisors()), those of stores alone,
        # those of paired contiguous packet-aligned loads alone, the element
        # sizes of the tensors any index reads along each axis with a unit
        # stride (note_unit_strides()), and each split tile with the axis it
        # splits and its step there (split_axes()).
        self.axis_divisors: dict[str, OrderedSet[int]] = {}
        self.store_divisors: dict[str, OrderedSet[int]] = {}
        self.load_divisors: dict[str, OrderedSet[int]] = {}
        self.unit_stride_axes: dict[str, OrderedSet[int]] = {}
        self.splits: list[tuple[str, str, int]] = []
        self.axis_segments: tuple[str, list[tuple[int, int]]] | None = None
        self.axis_segment: tuple[str, int] | None = None
        # Whether each segment is a top-level loop of its own, and the bodies
        # of the loops emitted so far with their segments' [start, end); see
        # codegen_segment_loops() and end_segment_loop().
        self.segment_loops = False
        self.segment_bodies: list[tuple[int, int, IndentedBuffer]] = []
        # The passes over tile_r of the segment loop being emitted, and the most
        # of any segment of each length (shared_rdim_block()).
        self.segment_pass = 0
        self.segment_passes: dict[int, int] = {}

    @staticmethod
    def _split_iteration_ranges(
        groups: Iterable[sympy.Expr], lengths: Sequence[Sequence[sympy.Expr]]
    ) -> tuple[
        list[list[sympy.Expr]], list[list[Callable[[list[sympy.Expr]], sympy.Expr]]]
    ]:
        # A fused producer of [M, K] may have one flat loop spanning
        # [M, 1, K]. The restored unit axis has no loop variable.
        groups = list(groups)
        ranges, getters = SIMDKernel._split_iteration_ranges(
            [size for size in groups if size != 1], lengths
        )
        nonunit = iter(ranges)
        return [next(nonunit) if size != 1 else [] for size in groups], getters

    def dot_axes(self) -> tuple[str, str]:
        """The axes of the dot's rows and columns: (y, x), or (x, y) where the loop
        order Inductor picks from the output's layout puts the rows on x
        (dot_layouts()), as for the transposed product of lowering/mm.py.
        The kernel's dots agree (HelionScheduling.can_fuse())."""
        rows_on_x: OrderedSet[bool] = OrderedSet()
        for node in self.features.node_schedule:
            if isinstance(node, SchedulerNode):
                rows_on_x.update(rows for rows, _ in dot_layouts(node))
        assert len(rows_on_x) <= 1, "a kernel's dots run their rows on one axis"
        return ("x", "y") if True in rows_on_x else ("y", "x")

    def transpose_shared_rhs(self, col_axis: str) -> bool:
        """Put a common operand on the left of independent CuTe matmuls.

        For (a @ b, c @ b) this emits b.T @ a.T and b.T @ c.T, writing
        the transposed tiles into the original outputs. This also undoes
        lowering's transpose of (a @ b, a @ c), where the common a.T
        would be on the right. Keep the skinny orientation below CuTe's
        64-row MMA minimum in either direction.
        """
        schedule = self.features.node_schedule
        if (
            helion_config.backend != "cute"
            or len(schedule) < 2
            or self.numels.keys() != {"x", "y", "r0_"}
            or min(self.numels["x"], self.numels["y"]) < 64
        ):
            return False
        plain = {"load", "to_dtype", "dot", "reduction", "store_reduction", "output"}
        shared = None
        for node in schedule:
            if not isinstance(node, SchedulerNode) or not node.is_native_matmul():
                return False
            body = node._body
            loads = body.memory_usage[MemoryUsageType.LOAD]
            if (
                len(body.iter_vars) != 2
                or len(body.reduce_vars) != 1
                or len(loads) != 2
                or not body.op_counts.keys() <= plain
            ):
                return False
            y, x = body.iter_vars
            (k,) = body.reduce_vars
            col = x if col_axis == "x" else y
            # The same buffer can supply two different slices of weights.
            # Match the complete load, including its offset.
            rhs = None
            for load in loads:
                name = load.buffer_name
                if name is None or V.graph.get_dtype(name) not in (
                    torch.float16,
                    torch.bfloat16,
                ):
                    return False
                index = body.indexing_exprs[load.index_name]
                if index.free_symbols == {col, k}:
                    rhs = (name, index)
            if rhs is None or (shared is not None and shared != rhs):
                return False
            shared = rhs
        return True

    def __enter__(self) -> Self:
        if self.mix_order_reduction and "y" not in self.symbols:
            self.split_x()
        super().__enter__()
        self.exit_stack.enter_context(
            V.set_ops_handler(HelionCSEProxy(self, HelionOverrides()))
        )
        return self

    def split_x(self) -> None:
        """Tile x of a mix-order reduction (HelionScheduling.
        codegen_mix_order_reduction()) as splits of rsplit_size: tile_y over
        the splits, on the grid, and tile_x over the x of a split, in a loop.
        Index x is x % split of split x // split, so an index reads
        x = split * tile_y + tile_x (tile_index()): the rdim at x of an [x, r]
        tensor is in0[tile_y, tile_x, :], in its [splits, split, r] view.

        With a split that does not divide x there is no such view. Then tile_y
        holds the x of a split, tile_x runs over those (codegen_split_x()), and
        the rdim at x is in0[tile_x, :], as in a kernel of the reduction over r
        alone."""
        split = self.rsplit_size
        if self.numels["x"] % split:
            return
        self.axes = ("y", "x", "r0_")
        self.outer_axes = ("y", "x")
        self.symbols["y"] = sympy.Symbol("ysplit", integer=True, nonnegative=True)
        self.extents |= {"y": self.x_splits(), "x": sympy.Integer(split)}
        self.tile_ranges = {self.symbols[a]: self.extents[a] for a in self.axes}

    def x_splits(self) -> sympy.Expr:
        """How many splits of x a mix-order reduction has (split_x()). The last one
        can be shorter."""
        return (self.numels["x"] + self.rsplit_size - 1) // self.rsplit_size

    def note_unit_strides(self, index: sympy.Expr, itemsize: int) -> None:
        """Keep the element size, `itemsize` bytes, of a tensor that `index`
        reads along an axis with a unit stride, as the run x % 513 of
        513*(x // 513) + x % 513, the plain x of 16*z + x or tile_x of a view
        in2[..., tile_x]: split at K, such an axis holds runs of K elements
        (axis_splits()). subscript() and flat_subscript() note every index,
        a view's too."""
        axis_of = {symbol: axis for axis, symbol in self.symbols.items()}
        for rest, coefficient in sympy.expand(index).as_coefficients_dict().items():
            if abs(coefficient) != 1:
                continue
            if isinstance(rest, ModularIndexing) and rest.args[1] == 1:
                rest = rest.args[0]
            if rest in axis_of:
                self.unit_stride_axes.setdefault(axis_of[rest], OrderedSet()).add(
                    itemsize
                )

    def note_axis_divisors(
        self,
        index: sympy.Expr,
        output: bool,
        itemsize: int,
        bounds: dict[str, sympy.Expr] | None = None,
    ) -> None:
        """Keep the sizes by which `index`, over the tile indices, divides an
        axis or takes it modulo them (axis_splits()): 256 for y of the store of
        MobileViT's unfold, which reads y as 36*(y // 256) + 432*(y % 256).
        subscript() notes each index that it reads as spans or flat, which
        a probe emitted before its segments may read either way, and a
        store's (`output`) apart as well. A view's subscript notes none:
        repeat_kv's [Hk, S, D] view read at z // 2 (quotient_subscript())
        already is one. Only a tile index itself counts as divided: a sum's,
        as Swin's roll reads (3 + y + 7*(z % 8)) % 56, is not noted, and its
        index stays flat whatever the split.

        For a load (`not output`) whose modular terms all divide bare tile
        indices, also record `load_divisors` for any axis split into both a
        quotient (`a // K`, or `(a // K) % m` covering the remaining extent)
        and a contiguous remainder (`a % K` with stride `step == 1`, or `step`
        equal to the innermost axis's integer extent or its masked bound in
        `bounds` from `masked_extents()`, when that axis has unit stride) whose
        contiguous byte span fills whole 16-byte packets (`K * step * itemsize
        % PACKET_BYTES == 0`): splitting `a` at `K` turns a reshaped
        permute-copy or masked slice-scatter load into a strided view without
        touching broadcasts (`a % K` alone) or non-contiguous band gathers."""
        axis_of = {symbol: axis for axis, symbol in self.symbols.items()}
        atoms = index.atoms(FloorDiv, ModularIndexing, sympy.Mod)
        if not atoms:
            return
        unsplittable = False
        quotients: dict[str, OrderedSet[int]] = {}
        remainders: dict[str, list[tuple[int, sympy.Expr]]] = {}
        for term in atoms:
            base, *args = term.args
            sizes = [int(arg) for arg in args if isinstance(arg, sympy.Integer)]
            if base not in axis_of or len(sizes) < len(args):
                unsplittable = True
                continue
            axis = axis_of[base]
            if isinstance(term, ModularIndexing):
                divisor, modulus = sizes
                sizes = [divisor, divisor * modulus] if divisor != 1 else [modulus]
                if divisor == 1:
                    remainders.setdefault(axis, []).append((modulus, term))
                else:
                    quotients.setdefault(axis, OrderedSet()).add(divisor)
            elif isinstance(term, FloorDiv):
                quotients.setdefault(axis, OrderedSet()).add(sizes[0])
            else:
                remainders.setdefault(axis, []).append((sizes[0], term))
            self.axis_divisors.setdefault(axis, OrderedSet()).update(sizes)
            if output:
                self.store_divisors.setdefault(axis, OrderedSet()).update(sizes)
        if output or unsplittable or not remainders:
            return
        coeffs = sympy.expand(index).as_coefficients_dict()
        innermost = self.outer_axes[-1]
        inner_extents: set[int] = set()
        if coeffs.get(self.symbols[innermost]) == 1:
            for candidate in (
                self.extents[innermost],
                bounds.get(innermost) if bounds else None,
            ):
                if isinstance(candidate, sympy.Integer) and int(candidate) > 0:
                    inner_extents.add(int(candidate))
        for axis, terms in remainders.items():
            q_sizes = quotients.get(axis)
            if not q_sizes:
                continue
            for size, term in terms:
                if size not in q_sizes:
                    continue
                coeff = coeffs.get(term)
                if not isinstance(coeff, sympy.Integer):
                    continue
                step = int(coeff)
                if (step == 1 or (axis != innermost and step in inner_extents)) and (
                    size * step * itemsize
                ) % PACKET_BYTES == 0:
                    self.load_divisors.setdefault(axis, OrderedSet()).add(size)

    def axis_splits(self) -> list[tuple[str, list[int]]]:
        """The pointwise axes that the kernel's indices no view reads divide,
        or take modulo, by sizes below their extents (note_axis_divisors()),
        each with its sizes, ascending: split_axes() tiles such an axis as one
        tile per size, over which every such index is affine (a division of a
        sum of tile indices, which note_axis_divisors() does not note, stays
        flat). Empty unless every divided axis splits, since a split would
        leave the others flat: an axis's sizes must form a mixed radix of its
        extent (each divides the next and the extent), each size must come from
        a store's index (`store_divisors`) or, on a pointwise kernel
        (`not self.features.is_reduction()`), from a paired contiguous
        packet-aligned load split (`load_divisors`), and where an index reads
        the innermost axis with a unit stride, the smallest size must keep its
        runs whole 16-byte packets (PACKET_BYTES). The rdim, the runs and an
        axis whose index is compared with an integer (`axis_cuts`) do not
        count: segments make such an axis affine where they form
        (pointwise_segments()), and where they do not, its masked accesses keep
        it as it was. An axis whose quotient is compared (`quotient_cuts`)
        counts, and its segments are tiled by the sizes.

        MobileViT's fold after a LayerNorm over 240 channels stores [512,
        240, 16] at 2*(x % 4) + 8*(z // 256) + 16*(x // 4) + 64*y
        + 15360*(z % 128) + ((z // 128) % 2) and reads its input at
        y + 240*x + 3840*(z // 128) + 15360*(z % 128): z splits at 128 and 256,
        x at 4 (its per-(z, x) statistics, read at 16*(4*(z % 128) + z // 128)
        + x, keep runs of four float32 values, one packet), and every access is
        a view of six tiles.

        Split at K, the innermost axis holds runs of K elements where an index
        reads it with a unit stride. In the band kernels of a
        Longformer training graph (better-benchmark's
        sum_444779f98932_47e7063f), the x of 262656 = 512 * 513 that loads
        divide by 513 would hold runs of 513 elements, odd and misaligned for
        16-byte packets: two of its kernels took 146 and 184 us where they had
        taken 114 and 111 (GB300, each after a full search); such a split is
        left out.

        Unrestricted load-only splits cost time: the band copy of that
        Longformer graph (y of 768 = 3 * 256 read at x + 513*(y // 256) +
        2052*(y % 256), where y % 256 has stride 2052, neither 1 nor 513) and
        the broadcast copy of another (G02's sum_7ba9dcb96142_39dafa96, z of
        2048 = 8 * 256 read at x + 257*(z % 256), with no z // 256) drew slower
        configs for the graph's other kernels (the graphs at x0.951 and x0.944
        of their helion time on G02's final tree, each confirmed in an
        interleaved A/B of three rounds). Swin's window partition after a
        LayerNorm stores z at 7*((z // 2) % 7) + 49*(z % 2) + 98*(z // 14), and
        its roll reads z // 28 (with no z % 28): splitting at 28 leaves the
        roll's modulo of a sum flat and slowed two such graphs by 3.7 and 4%
        (var_mean_a4aad49412c5_2038fe94 and var_mean_d3e13f25b442_1ae3d509,
        median of three full searches each, GB300).

        The exception (`load_divisors`, pointwise kernels only) is a load whose
        modular terms all divide bare tile symbols and split an axis `a` at `K`
        into BOTH a quotient (`a // K`) and a contiguous remainder (`a % K`
        with stride `step == 1`, or `step` equal to a unit-stride innermost
        axis's integer extent or masked bound) whose contiguous byte span fills
        whole 16-byte packets (`K * step * itemsize % PACKET_BYTES == 0`). That
        excludes the Longformer band gather (stride 2052), the G02 broadcast
        (no `z // 256`), and Swin's roll (no `z % 28`), while turning reshaped
        permute-copy and masked slice-scatter loads into direct 4D strided views
        (GB300 cold full autotune, 4 re-times: `[32, 128, 16, 128]`
        permute-copy 6.16 -> 5.22 us = 1.18x speedup; `[16, 16, 512, 64]`
        transpose-copy 8.63 -> 5.60 us = 1.54x speedup; `[32, 512, 12, 64]`
        head-permute 14.40 -> 11.75 us = 1.23x speedup; `[512, 256, 4, 36]`
        masked slice-scatter 18.70 -> 15.42 us = 1.21x speedup)."""
        splits: list[tuple[str, list[int]]] = []
        innermost = self.outer_axes[-1]
        # Outermost first, the order split_axes() names the tiles in: the
        # order in which the indices noted the axes can come from a set.
        for axis in self.outer_axes:
            divisors = self.axis_divisors.get(axis)
            if not divisors or axis == "q_" or axis in self.axis_cuts:
                continue
            extent = int(self.extents[axis])
            # A size of the whole extent divides nothing: y // E is 0 and
            # y % E is y.
            sizes = sorted(size for size in divisors if size < extent)
            if not sizes:
                continue
            radix = [1, *sizes, extent]
            allowed = self.store_divisors.get(axis, OrderedSet())
            if not self.features.is_reduction():
                allowed = allowed | self.load_divisors.get(axis, OrderedSet())
            if (
                sizes[0] <= 1
                or any(b % a for a, b in itertools.pairwise(radix))
                or not OrderedSet(sizes) <= allowed
                or (
                    axis == innermost
                    and any(
                        sizes[0] * itemsize % PACKET_BYTES
                        for itemsize in self.unit_stride_axes.get(axis, ())
                    )
                )
            ):
                return []
            splits.append((axis, sizes))
        if sum(len(sizes) for _, sizes in splits) > len(SPLIT_AXES):
            return []
        return splits

    def split_axes(self, splits: list[tuple[str, list[int]]]) -> None:
        """Tile each pointwise axis of `splits` as one tile per size K of it
        (axis_splits()), outermost first, each over its quotient of the next
        size, and its own over the smallest size: index a is a plus K * tile
        over its split tiles (tile_index()). Natural_tiling() tiles at most
        three pointwise dims, Inductor's range trees, so it joins the fourth
        of MobileViT's unfold, a cat of three trimmed [512, 4, 256, 40] parts
        copied to [512, 256, 3, 4, 36], into y = 256 * k + q, which the store
        divides back:

            for tile_z, tile_y, tile_x in hl.tile([512, 1024, 36]):
                tmp8 = in0[tile_z, tile_y, tile_x].to(torch.float32)
                ...
                out0[tile_x.index + 36*(tile_y.index.reshape([tile_y, 1]) // 256)
                    + 432*((tile_y.index.reshape([tile_y, 1]) % 256))
                    + 110592*tile_z.index.reshape([tile_z, 1, 1])] = ...

        with two more stores, of the other parts, at 144 and 288. The CuTe
        backend cannot prove the three apart across the lanes of a thread and
        refuses 93% of the configs (56 of 60 random ones). Split, every load
        and store is a view:

            for tile_z, tile_w, tile_y, tile_x in hl.tile([512, 4, 256, 36]):
                tmp8 = in0[tile_z, tile_w, tile_y, tile_x].to(torch.float32)
                ...
                out0[tile_z, tile_w, tile_y, tile_x] = tmp8.to(torch.bfloat16)

        and the kernel takes 43 us where it took 68 (cold, each after a quick
        search, on a GB300)."""
        names = iter(SPLIT_AXES)
        for axis, divisors in splits:
            extent = int(self.extents[axis])
            # The quotients of a segment (segment_axis()) of 32 elements by 32
            # and by 64 are constants (equal_segments()).
            sizes = [size for size in divisors if size < extent]
            if not sizes:
                continue
            tiles = []
            for size, upper in zip(sizes, [*sizes[1:], extent], strict=True):
                name = next(names)
                self.symbols[name] = SPLIT_INDICES[name]
                self.extents[name] = sympy.Integer(upper // size)
                self.splits.append((name, axis, size))
                tiles.append(name)
            position = self.axes.index(axis)
            self.axes = (*self.axes[:position], *reversed(tiles), *self.axes[position:])
            self.extents[axis] = sympy.Integer(sizes[0])
        self.outer_axes = tuple(name for name in self.axes if name != "r0_")
        self.tile_ranges = {
            self.symbols[name]: self.extents[name] for name in self.axes
        }

    def partial_accumulate(
        self,
        name: str,
        reduction_type: ReductionType,
        value: CSEVariable,
        extra_meta: dict[str, Any],
    ) -> None:
        """A term of a mix-order pair's reduction over x, which codegen_kernel()
        reduces over the x of each split."""
        if reduction_type not in ("sum", "prod"):
            raise AssertionError(f"a reduction over x of {reduction_type}")
        # For y = x * x.sum(1, True); return y.sum(1), y.sum(0), this term is the last
        # to use x.sum(1). remove_kernel_local_buffers() has to see that the term is in
        # this kernel. Else the loop also stores x.sum(1), which nothing reads:
        #     out0[tile_y, tile_x] = tmp1
        self.store_buffer_names.add(name)
        value = self.as_tensor(value)
        self.saved_partial_accumulate.append(
            PartialAccumulate(name, reduction_type, value)
        )

    def mix_order_partial_finishes(
        self, ws_name: str, nsplit: str, rnumel: str, rename: dict[str, str]
    ) -> list[tuple[str, str]]:
        """The reductions of a mix-order pair's partials over the splits
        (partial_reductions()), each in the order of its buffer."""
        orders = {
            rename.get(buffer, buffer): order
            for buffer, order in self.partial_orders.items()
        }
        results = self.partial_reductions(ws_name, nsplit, rnumel, rename, orders)
        if MIX_ORDER_LAYOUTS:
            return results
        return [
            (buffer, in_buffer_order(buffer, result, orders[buffer]))
            for buffer, result in results
        ]

    def partial_reductions(
        self,
        ws_name: str,
        nsplit: str,
        rnumel: str,
        rename: dict[str, str],
        orders: dict[str, list[int]],
    ) -> list[tuple[str, str]]:
        """Inductor's reduction of each mix-order partial over the splits, the
        wrapper's torch.sum of the partial's [splits, r] slice of the
        workspace, with a sum's taken by a Helion kernel of its own instead
        (``define_partials_sum()``, ``partials_sum_source()``), where the
        splits and r are static: torch.sum's reduction of a float32 workspace
        over its first dim is slow beside the mix-order kernel (the
        measurements are in the message of the commit that added this). Its
        search is the reason for the kernel: at autotune effort "none" the
        finishes stay torch.sum's.
            buf3 = workspace_0[0 : 2304000].view(4500, 512).sum(dim=0).view([512])
        becomes
            buf3 = helion_partials_sum_1(workspace_0[0 : 2304000].view(4500, 512)).view([512])
        One launch takes all sums whose results are tensors of their own in the order of the
        partials (``orders``), and the cast of each (``_take_cast()``). It writes them here,
        and they are not among what this returns. For a LayerNorm's backward:
            helion_partials_sum_1(workspace_0[0 : 2304000].view(4500, 512),
                workspace_0[2304000 : 4608000].view(4500, 512), buf3.view(-1), buf5.view(-1))
        Many splits of few columns are summed by a graph of its own
        (``splits_partials_sum()``, ``define_partials_graph()``):
            buf3 = partials_sum_100003_32_cuda0(
                [workspace_0[0 : 3200096].view(100003, 32)]
            )[0].view([32])
        A product keeps torch.prod."""
        # A PyTorch whose mix-order codegen asks no kernel for its finishes
        # never calls its caller.
        # pyrefly: ignore [missing-attribute]
        finishes = super().mix_order_partial_finishes(ws_name, nsplit, rnumel, rename)
        # Unsearched, the kernel's default config is slower than torch.sum.
        if helion_config.autotune_effort == "none" or not (
            nsplit.isdigit() and rnumel.isdigit()
        ):
            return finishes
        sums = {
            rename.get(partial.buffer_name, partial.buffer_name): index
            for index, partial in enumerate(self.saved_partial_accumulate)
            if partial.reduction_type == "sum"
        }
        if not any(buffer in sums for buffer, _ in finishes):
            return finishes
        from .scheduling import define_partials_graph
        from .scheduling import define_partials_sum

        splits, r = int(nsplit), int(rnumel)
        stride = f"({nsplit}) * ({rnumel})"
        # The partials' slices of the workspace, as torch.sum's finish reads them.
        slices = {
            buffer: f"{ws_name}[{i} * {stride} : ({i} + 1) * {stride}]"
            f".view({nsplit}, {rnumel})"
            for buffer, i in sums.items()
        }
        if splits_partials_sum(splits, r, V.graph.get_current_device_or_throw()):
            graph = define_partials_graph(splits, r)
            return [
                (
                    buffer,
                    f"{graph}([{slices[buffer]}])[0]" if buffer in sums else result,
                )
                for buffer, result in finishes
            ]
        # (As ends_with_others() says ahead of time.)
        together = [
            buffer
            for buffer, _ in finishes
            if buffer in sums
            and _ends_in(V.graph.get_buffer(buffer), orders[buffer], r)
        ]
        if together:
            wrapper = V.graph.wrapper_code
            args, stores = [slices[buffer] for buffer in together], []
            for buffer in together:
                name, casts = _take_cast(buffer, r, buffer in rename.values())
                wrapper.codegen_allocation(V.graph.scheduler.name_to_buf[name].node)
                args.append(f"{name}.view(-1)")
                stores.append(casts)
            kernel = define_partials_sum(splits, r, *stores)
            wrapper.writeline(wrapper.wrap_kernel_call(kernel, args))
        return [
            (
                buffer,
                f"{define_partials_sum(splits, r)}({slices[buffer]})"
                if buffer in sums
                else result,
            )
            for buffer, result in finishes
            if buffer not in together
        ]

    @property
    def in_reduction(self) -> bool:
        """Whether codegen is in the reduction, not in a DisableReduction part of
        the node schedule."""
        return self.inside_reduction and self.features.is_reduction()

    @property
    def rolled(self) -> bool:
        """Whether codegen is in a loop over tile_r: in the reduction, and not
        a persistent one."""
        return self.in_reduction and not self.persistent_reduction

    def welford_reduces(self) -> bool:
        """Whether the kernel has a welford_reduce (Welford's reduction of its
        input, var_mean's)."""
        return any(
            isinstance(node.node, ComputedBuffer)
            and node.node.get_reduction_type() == "welford_reduce"
            for node in self.features.scheduler_nodes()
        )

    def should_use_persistent_reduction(self) -> bool:
        """Whether the reduction reads each rdim as one block (a persistent
        reduction) instead of in a loop over tile_r. e / e.sum(-1, keepdim=True)
        with e = torch.exp(x - x.amax(-1, keepdim=True)) * 2 and x [64, 300]:
            for tile_x in hl.tile(64):
                tmp0 = in0[tile_x, :]
                tmp1 = torch.amax(tmp0, -1)
                ...
                tmp4 = torch.exp(tmp3)
                ...
                tmp7 = torch.sum(tmp6, -1)
                ...
                out0[tile_x, :] = tmp9
        reads x once and computes the exp once, where three loops over tile_r
        read x in each and compute the exp in the last two. Helion can still roll
        the rdim into a loop (Config.reduction_loops), unless a factory's dim of
        a power of two names it (codegen_rdim())."""
        # An rdim that rdim_code() cannot name keeps its loop, whatever the
        # InductorChoices class in use decides; with its runs a tile
        # (rdim_runs()), one block holds one run. A short rdim, which no
        # factory's dim names (factory_names_rdim()), is one block only where
        # an input's full rdim names it (codegen_rdim(); create_kernel_choices()
        # loops otherwise), and keeps its loop as a tile's run and under
        # welford_reduce, whose loop takes the mean from the scaled sum (9
        # values of 2**126 keep a finite mean there, and overflow summed). A
        # split's welford_combine over a short count of partials is one block:
        # it computes the block's mean and m2 as the loop's one trip does,
        # which only merged them into empty accumulators.
        rnumel = (
            self.features.reduction_numel
            if self.runs is None
            else sympy.Integer(self.runs[1])
        )
        if (
            names_rdim(rnumel)
            and not factory_names_rdim(int(rnumel))
            and (self.runs is not None or self.welford_reduces())
        ):
            return False
        return (
            self.inside_reduction
            and names_rdim(rnumel)
            and V.choices.should_use_persistent_reduction(
                self.features.with_tiling_scores(self.tiling_scores),
                self.cooperative_reduction,
            )
        )

    @staticmethod
    def reads_strided_rdim(features: SIMDKernelFeatures) -> bool:
        """Whether the reduction is an outer one, whose rdims are strided and
        whose pointwise dims are contiguous: Inductor's hint says so (OUTER,
        OUTER_TINY), or, for the hint DEFAULT that Inductor gives a reduction
        with an x too large to split, its loads read more bytes with a unit
        stride along a pointwise dim than along r0_ (contiguous_reads()), as
        Inductor's num_splits() decides from their strides: the sum over y of a
        [16384, 30522] gradient (a bias's), but not F.embedding(i, w).sum(-1),
        whose gathered rdims of w are contiguous along r0_."""
        hint = features.get_reduction_hint()
        if hint in (ReductionHint.OUTER, ReductionHint.OUTER_TINY):
            return True
        if hint != ReductionHint.DEFAULT:
            return False
        numel = static_int(features.numel)
        rnumel = static_int(features.reduction_numel)
        if numel is None or rnumel is None:
            return False
        found = contiguous_reads(features.node_schedule, numel, rnumel)
        if found is None:
            return False
        along_r, along_x = found
        return along_r < along_x

    @staticmethod
    def rdim_runs(
        features: SIMDKernelFeatures,
        *,
        mix_order_reduction: bool = False,
        override_persistent_reduction: bool | None = None,
        packets: bool = True,
    ) -> tuple[int, int] | None:
        """The runs (Q, W) of a reduction over dims apart in memory
        (reduction_runs()), which the kernel reads as a tile of its outer loop
        whose block holds every run, beside tile_r over one run, and reduces
        over at the end. The sum over N and W of a [4, 1024, 364] tensor x, Q
        = 4 runs of W = 364 elements per channel, reads x at 364*x +
        372736*(r // 364) + r % 364 over a flat rdim,
            for tile_x in hl.tile(1024):
                ...
                for tile_r in hl.tile(1456):
                    tmp0 = in0[364*tile_x.index.reshape([tile_x, 1])
                        + 372736*(tile_r.index // 364) + ((tile_r.index % 364))]
        one element per lane, as the backend cannot tell that consecutive lanes
        read consecutive elements, and with the runs a tile, at 364*x +
        372736*q + r,
            for tile_x, tile_q in hl.tile([1024, 4], block_size=[None, 4]):
                acc = hl.zeros([tile_x, tile_q], dtype=torch.float32)
                for tile_r in hl.tile(364):
                    tmp0 = in0[tile_x, tile_q, tile_r]
                    ...
                    acc = acc + torch.sum(tmp3, -1)
                tmp4 = torch.sum(acc, -1)
        a tile of a [1024, 4, 364] view, which it reads in vectors, the runs
        side by side; a persistent kernel reads in0[tile_x, tile_q, :] and
        reduces tile_q after its block's reduction. None for a pointwise
        kernel, a mix-order reduction (codegen_split_x()), an outer reduction,
        whose rdim is no run of memory (reads_strided_rdim()), and a reduction
        other than sum, prod, max, min and any: a native matmul's dot, whose K
        loop is tile_r, or a Welford's or an argmax's, whose partials of the
        runs would need a combine of their own. A Welford's all the same under
        the CuTe backend in a persistent kernel of up to UNROLL_RUNS_MAX runs,
        a BatchNorm's in training: each statistic's sum over the block and
        then over the runs, which the kernel unrolls into one sum of the runs
        added elementwise (unroll_runs()); but not in a kernel with masked
        parts (masked_parts(): a cat over channels, whose parts the unrolled
        runs would each load behind a mask), nor in one whose runs its flat
        rdim reads faster (flat_packet_runs(): runs of whole 16-byte packets
        that one trip keeps in registers; packets False asks without that
        test), nor in one with a load or an index expression that varies along
        a run but not along the runs (broadcast_run_loads()).
        Under the CuTe backend, None
        too for a kernel with a reduction that reads another of its
        reductions (the sum of (x - x.mean(...)) ** 2 over the runs), for
        one that loops over a run and writes a buffer in place
        (o.add_(x.sum(...))): their lane split has no proven restore of the
        first reduction per lane, and its threads race on the buffer; and for
        one that reduces a value broadcast along a run or along the runs
        (broadcast_runs()), which would reach the rdim by a broadcast alone.
        The kernel loops over a run where it is not persistent: where
        should_use_persistent_reduction() says no (a run no factory's dim
        names, factory_names_rdim(), among others), or it is built with
        override_persistent_reduction False. Decided here, before
        SIMDKernel.__init__, which an override_persistent_reduction keeps
        from asking should_use_persistent_reduction()."""
        types = reduction_types(features)
        if (
            features.reduction_numel == 1
            or mix_order_reduction
            or any(
                kind not in REDUCTION_FUNCTIONS and kind != "welford_reduce"
                for kind in types
            )
            or HelionKernel.reads_strided_rdim(features)
        ):
            return None
        # A persistent Welford unrolls its runs (unroll_runs()), up to
        # UNROLL_RUNS_MAX of them.
        runs = reduction_runs(
            features,
            UNROLL_RUNS_MAX if "welford_reduce" in types else REDUCTION_RUNS_MAX,
        )
        if runs is None:
            return None

        def persistent() -> bool:
            if override_persistent_reduction is not None:
                return override_persistent_reduction
            return factory_names_rdim(
                runs[1]
            ) and V.choices.should_use_persistent_reduction(features, False)

        if "welford_reduce" in types and (
            helion_config.backend != "cute"
            or not persistent()
            or masked_parts(features.node_schedule)
            or (packets and flat_packet_runs(features, runs))
            or broadcast_run_loads(features, runs)
        ):
            return None
        if helion_config.backend == "cute":
            reductions = features.reduction_nodes()
            names = OrderedSet(
                name for node in reductions for name in node.get_operation_names()
            )
            if any(node.ancestors & names for node in reductions):
                return None
            if not persistent() and any(
                node.has_aliasing_or_mutation() for node in features.scheduler_nodes()
            ):
                return None
            if broadcast_runs(features, runs):
                return None
        return runs

    def dim_code(self, dim: object) -> str:
        """A dim of a value's shape, as code: in a persistent reduction tile_r
        is no loop variable but the whole rdim (rdim_code()), or the segment of it
        emitted (rdim_segment()). In a full matrix row the last axis
        is a constant and tile_y becomes the sole tile_x loop."""
        if self.full_row:
            if str(dim) == "tile_x":
                return str(self.extents["x"])
            if str(dim) == "tile_y":
                return "tile_x"
        if self.persistent_reduction and str(dim) == "tile_r":
            return self.rdim_code()
        return str(dim)

    def rdim_code(self) -> str:
        """The dim of a whole rdim, as code, in a persistent reduction: rdim,
        the dim of an operand's full rdim (codegen_rdim()), as with R = 3000:
            rdim = in0[tile_x, :].size(1)
            tmp1 = tmp0.reshape([tile_x, 1]).expand(tile_x, rdim)
            tmp5 = (hl.arange(rdim)).to(torch.int64)
        The literal 3000 is not the dim of in0[tile_x, :], which Helion pads to
        4096 lanes: .expand(tile_x, 3000) fails with "The size of tensor a (u1)
        must match the size of tensor b (3000)", and so does hl.arange(3000)
        beside the slice. A literal power of two, or the dim of a factory,
        hl.zeros([tile_x, 262144]).size(1), is a dim the rdim shares, but one
        Helion cannot roll into a loop: with hl.arange(262144) in the kernel,
        its Config has no reduction_loops, and an rdim of 262144 elements is read
        as one block whatever the autotuner tries."""
        if self.segment is not None and not self.reduce_segments:
            # A power of two (rdim_cut_segments()), which Helion takes as the dim of
            # the segment's slices, in0[tile_y, tile_x, 128:256]
            # (segment_subscript()).
            lo, hi = self.segment
            return str(hi - lo)
        self.uses_rdim = True
        return "rdim"

    def dims_code(self, shape: Iterable[object]) -> str:
        return ", ".join(map(self.dim_code, shape))

    def coordinate(self, tile: str) -> str:
        """A subscript's coordinate for `tile`: `:`, the whole row, for tile_r in
        a persistent reduction, or for tile_x in a full matrix row."""
        if self.full_row and tile != "tile_r":
            assert tile in ("tile_x", "tile_y")
            return ":" if tile == "tile_x" else "tile_x"
        return ":" if self.persistent_reduction and tile == "tile_r" else tile

    def create_cse_var(self, *args: Any, **kwargs: Any) -> CSEVariable:  # noqa: ANN401
        var = super().create_cse_var(*args, **kwargs)
        if not self.in_reduction:
            self.outer_vars.add(var)
        return var

    def dtype_to_str(self, dtype: torch.dtype) -> str:
        return str(dtype)

    def indirect_vars(self, index: sympy.Expr) -> dict[sympy.Symbol, CSEVariable]:
        """The values that `index` reads: x.gather(1, i) loads x at 100*x1 + tmp4,
        tmp4 = i[x1, x0] (see HelionCSEProxy.indirect_indexing())."""
        return {
            symbol: self.indirect[symbol]
            for symbol in index.free_symbols
            if symbol in self.indirect
        }

    @property
    def is_one_of_many(self) -> bool:
        """Whether this is a loop over one element that shares a launch."""
        return self.shares_block and self.extents["x"] == 1

    def index_axes(self, index: sympy.Expr) -> list[str]:
        """The axes of `index`: those of its tile indices and of the values it
        reads (indirect_vars())."""
        axes = OrderedSet(
            axis
            for var in self.indirect_vars(index).values()
            for axis in tile_axes(var.shape)
        )
        return [
            axis
            for axis in self.axes
            if self.symbols[axis] in index.free_symbols or axis in axes
        ]

    def value_shape(self, axes: Iterable[str]) -> TileShape:
        """Shape of a value over `axes`: their tiles in the kernel's axis order,
        (z, rows, r0_, cols) with a dot (dot_axes()), (z, y, r0_, x) with an
        outer reduction (reads_strided_rdim()) and (z, y, x, r0_) without. A
        value holds only its own tiles, since an r0_-only value in a matmul's K
        loop is [tile_r] next to [tile_y, tile_r] but [tile_r, 1] next to
        [tile_r, tile_x]; align_args() reshapes values as ops combine them."""
        return tuple(TILE_NAMES[axis] for axis in self.axes if axis in axes)

    def index_tensor(
        self, axis: str, scope: Sequence[str], *, full_rank: bool = False
    ) -> str:
        name = f"{TILE_NAMES[axis]}.index"
        if axis == "r0_" and self.persistent_reduction:
            # The whole row's indices, e.g. for a flat index:
            #     in1[1024*tile_x.index.reshape([tile_x, 1]) + hl.arange(rdim)]
            name = f"hl.arange({self.rdim_code()})"
        shape = scope_shape([axis], scope, full_rank=full_rank)
        if len(shape) == 1:
            return name
        # reshape() rather than slicing: Helion's tcgen05 store path proves the
        # layout of a store subscript only through reshape, +, *, // and %.
        return f"{name}.reshape([{self.dims_code(shape)}])"

    def align(
        self, value: CSEVariable, target: TileShape, *, full_rank: bool = False
    ) -> str:
        shape = tuple(value.shape or ())
        present = tile_axes(shape)
        target_axes = tile_axes(target)
        if any(axis not in target_axes for axis in present) or present != sorted(
            present, key=target_axes.index
        ):
            raise NotImplementedError(f"Cannot broadcast Helion {shape} to {target}")
        if not present:
            return str(value)
        aligned = scope_shape(present, target_axes, full_rank=full_rank)
        if aligned == shape:
            return str(value)
        return f"{value}.reshape([{self.dims_code(aligned)}])"

    def align_args(self, args: tuple[Any, ...]) -> tuple[Any, ...]:
        """The values among an op's `args`, reshaped to broadcast against each
        other. F.pad(a, (0, 8, 0, 4)) @ b masks a with (tile_y < 36) & (tile_r < 64):
        [tile_y] & [tile_r] fails with "expected str(d1) == str(d2), got tile_y !=
        tile_r", while [tile_y, 1] & [tile_r] gives the [tile_y, tile_r] mask."""
        values = [arg for arg in args if isinstance(arg, CSEVariable)]
        axes = OrderedSet(axis for value in values for axis in tile_axes(value.shape))
        scope = [axis for axis in self.axes if axis in axes]

        def align(arg: object) -> object:
            if not isinstance(arg, CSEVariable):
                return arg
            axes = tile_axes(arg.shape)
            shape = scope_shape(axes, scope)
            if shape == tuple(arg.shape or ()):
                return arg
            line = f"{arg}.reshape([{self.dims_code(shape)}])"
            aligned = self.cse.generate(
                self.compute, line, dtype=arg.dtype, shape=shape
            )
            # A reshape keeps what the tiles' ranges prove of a condition
            # (proven()): the masks of torch.cat([x, y], 0) over x's part of y
            # only reach torch.where as [tile_y, 1].
            if arg.name in self.predicates:
                self.predicates.setdefault(aligned.name, self.predicates[arg.name])
            return aligned

        return tuple(map(align, args))

    def tile_index(self, index: sympy.Expr) -> sympy.Expr:
        """`index` over the range tree roots, i.e. the tile indices. Without
        Identity, which Inductor wraps around a term to keep it from being
        simplified, as cat's lowering does: x[:, :50] of cat([x, y], -1) reads
        x at 100*y0 + Identity(x1), which no view of x matches, and the load
        would be flat:
            tmp5 = hl.load(in0, [100*tile_y.index.reshape([tile_y, 1])
                + (tile_x.index)], extra_mask=tmp4)
        rather than tmp5 = in0[tile_y, tile_x]."""
        index = sympy.sympify(index).replace(Identity, lambda arg: arg)
        entries: dict[sympy.Expr, sympy.Expr] = {
            symbol: self.range_tree_nodes[symbol].expr
            for symbol in index.free_symbols
            if symbol in self.range_tree_nodes
        }
        index = sympy.expand(sympy_subs(index, entries))
        if self.runs is not None:
            # With the runs a tile (rdim_runs()), the flat r index is W * q + r.
            r = self.symbols["r0_"]
            run = sympy.Mul(sympy.Integer(self.runs[1]), RUN_INDEX)
            index = sympy.expand(index.xreplace({r: sympy.Add(run, r)}))
        if self.splits:
            # The split axes (split_axes()): index a is a plus K * tile over
            # its split tiles.
            steps: dict[str, list[sympy.Expr]] = {}
            for name, axis, size in self.splits:
                steps.setdefault(axis, []).append(
                    sympy.Mul(sympy.Integer(size), self.symbols[name])
                )
            index = sympy.expand(
                index.xreplace(
                    {
                        self.symbols[axis]: sympy.Add(self.symbols[axis], *outer)
                        for axis, outer in steps.items()
                    }
                )
            )
        if "y" in self.symbols and self.mix_order_reduction:
            # Split x (split_x()): index x is tile_x of split tile_y.
            x = self.symbols["x"]
            index = sympy.expand(
                # pyrefly: ignore [unsupported-operation]
                index.xreplace({x: self.extents["x"] * self.symbols["y"] + x})
            )
        if self.segment is not None:
            # Within a segment of the rdim (rdim_segment()), its tile counts from
            # the segment's start.
            r = self.symbols["r0_"]
            lo = sympy.Integer(self.segment[0])
            index = sympy.expand(index.xreplace({r: sympy.Add(r, lo)}))
        if self.axis_segment is not None:
            # Within a segment of a pointwise axis (pointwise_segment()), its
            # tile counts from the segment's start too.
            axis, start = self.axis_segment
            symbol = self.symbols[axis]
            index = sympy.expand(
                index.xreplace({symbol: sympy.Add(symbol, sympy.Integer(start))})
            )
        return V.graph.sizevars.simplify_with_ranges(index, self.tile_ranges)

    def tensor_arg(self, operand: IRNode, *, output: bool = False) -> HelionTensorArg:
        layout = operand.get_layout()
        key = (
            operand.get_name(),
            tuple(layout.size),
            tuple(layout.stride),
            layout.offset,
        )
        if key not in self.arguments:
            ref = f"__arg{len(self.arguments)}__"
            self.arguments[key] = HelionTensorArg(ref, operand, output)
            if output:
                self.args.output(operand.get_name())
            else:
                self.args.input(operand.get_name())
        return self.arguments[key]

    def tiled_view(
        self,
        buffer: IRNode,
        index: sympy.Expr,
        axes: Sequence[str],
        extents: dict[str, sympy.Expr],
    ) -> IRNode | None:
        """A view of `buffer` with one dim per axis in `axes`, of `extents`, if
        `index` is affine in those tiles and the view stays inside the storage
        (affine_view())."""
        return self.affine_view(
            buffer,
            index,
            [self.symbols[axis] for axis in axes],
            [extents[axis] for axis in axes],
        )

    def affine_view(
        self,
        buffer: IRNode,
        index: sympy.Expr,
        symbols: Sequence[sympy.Expr],
        sizes: Sequence[sympy.Expr],
    ) -> IRNode | None:
        """A view of `buffer` with a dim of each of `sizes` along each of
        `symbols`, if `index` is affine in them and the view stays inside the
        storage: its strides are the symbols' coefficients and its offset the
        rest of the index."""
        expanded = sympy.expand(index)
        strides = [expanded.coeff(symbol) for symbol in symbols]
        offset = expanded.xreplace(dict.fromkeys(symbols, sympy.S.Zero))
        if not all(
            isinstance(value, (int, sympy.Integer))
            for value in (*sizes, *strides, offset)
        ):
            return None
        expected = offset + sum(
            symbol * stride for symbol, stride in zip(symbols, strides, strict=True)
        )
        end = offset + sum(
            # pyrefly: ignore [unsupported-operation]
            (size - 1) * stride
            for size, stride in zip(sizes, strides, strict=True)
        )
        # The storage size can be symbolic, e.g. x[0] @ w with x [s, 40, 72] and a
        # dynamic s: end = 2879 < 2880 * s holds since s >= 2.
        if (
            any(stride < 0 for stride in strides)
            or not stays_in_storage(buffer, offset, end)
            or not V.graph.sizevars.statically_known_equals(index, expected)
        ):
            return None
        return self.view(buffer, sizes, strides, offset)

    @staticmethod
    def view(
        buffer: IRNode,
        sizes: Sequence[sympy.Expr | int],
        strides: Sequence[sympy.Expr],
        offset: sympy.Expr,
    ) -> IRNode:
        """`buffer`, or a view of its storage with these sizes, strides and offset."""
        layout = buffer.get_layout()
        if (list(sizes), list(strides), offset) == (
            list(layout.size),
            list(layout.stride),
            layout.offset,
        ):
            return buffer
        view = FixedLayout(
            layout.device,
            layout.dtype,
            list(sizes),
            list(strides),
            offset,
            layout.is_pinned,
        )
        return ReinterpretView(data=buffer, layout=view)

    def dim_assignments(
        self,
        sizes: tuple[sympy.Expr | int, ...],
        axes: tuple[str, ...],
        extents: dict[str, sympy.Expr],
    ) -> Iterator[tuple[str | None, ...]]:
        """Each way to give the dims of `sizes` the tile `axes`, in order, and
        None to the size-1 dims left out. Choosing per dim among the axes of its
        size and None, then keeping the choices that hold `axes` in order, would
        try 2**21 choices for the 21 size-1 dims of x.sum(-1, keepdim=True)'s
        output with x: [1] * 20 + [128], where tile_x is 1."""
        if not sizes:
            if not axes:
                yield ()
            return
        size, rest = sizes[0], sizes[1:]
        if axes and V.graph.sizevars.statically_known_equals(size, extents[axes[0]]):
            for dims in self.dim_assignments(rest, axes[1:], extents):
                yield (axes[0], *dims)
        if size == 1:
            for dims in self.dim_assignments(rest, axes, extents):
                yield (None, *dims)

    def subscript(
        self,
        buffer: IRNode,
        index: sympy.Expr,
        axes: Sequence[str],
        *,
        output: bool = False,
        bounds: dict[str, sympy.Expr] | None = None,
        spans: bool = True,
        mask_axes: Collection[str] = (),
        gather: bool = False,
    ) -> tuple[HelionTensorArg, list[str], TileShape]:
        """The parameter and subscript that read `buffer` at `index`, and its shape.

        Tries an rdim segment's slice of the whole rdim (segment_subscript()), the
        buffer's own dims (dropping size-1 dims the index skips) or a
        tiled_view() (tiled_subscript()), for a load (or an atomic_add when
        `gather` is set) a gather_subscript(), for a load a quotient_subscript(),
        a span_subscript() unless `spans` is off, then a flat_subscript().
        `bounds` are the extents a masked load's mask bounds
        its tiles to (masked_extents()): the view need only cover those (a
        buffer the kernel writes in place keeps its parameter's view where it
        can), as the pad of x from 30522 to 30528 reads
            tmp5 = hl.load(in0, [tile_y, tile_x], extra_mask=tmp4)
        of in0 [16384, 30522], where without them the view of an x of 30528
        would run past the storage and the load be flat:
            tmp5 = hl.load(in0, [tile_x.index + 30522*tile_y.index.reshape(
                [tile_y, 1])], extra_mask=tmp4)
        whose lanes the backend cannot tell are consecutive along x.
        `mask_axes` lists the axes present in `load()`'s extra_mask and gates
        only `span_subscript()`'s non-innermost views so `load()`'s
        `align(mask, shape)` never needs to reorder mask axes.
        """
        self.note_unit_strides(index, buffer.get_dtype().itemsize)
        if (sliced := self.segment_subscript(buffer, index, axes, output)) is not None:
            return sliced
        extents = {**self.extents, **(bounds or {})}
        candidates = [extents]
        if bounds and buffer.get_name() in self.args.inplace_buffers:
            # Inductor reuses a buffer in place only where every access of
            # the fused node has the store's index (Scheduler can_inplace()
            # and single_index_in_fused_node()), so a masked load of it reads
            # the store's view: one parameter (kernel_params()) of the
            # kernel's tile extents, where the view stays inside the storage.
            # Through a view of the mask's bound instead, the buffer is passed
            # twice, as in0 of [128, 8, 513] and in_out0 of [128, 32, 513]
            # for a conv output the graph updates at y < 8 beside its amax
            # over r, which the CuTe backend refuses at configs whose
            # lane loops run the reduction ("synthetic-lane reduction would
            # reorder a potentially aliasing write").
            candidates.insert(0, self.extents)
        for view_extents in candidates:
            if (
                tiled := self.tiled_subscript(buffer, index, axes, view_extents, output)
            ) is not None:
                return tiled
        if (not output or gather) and (
            gathered := self.gather_subscript(buffer, index, axes, output=output)
        ):
            return gathered
        if not output and (quotient := self.quotient_subscript(buffer, index, axes)):
            return quotient
        # No view reads the index: it may divide an axis that tiled as two
        # tiles would read through one (axis_splits()).
        self.note_axis_divisors(index, output, buffer.get_dtype().itemsize, bounds)
        if spans and (
            span := self.span_subscript(
                buffer, index, axes, output, mask_axes=mask_axes
            )
        ):
            return span
        return self.flat_subscript(buffer, index, axes, output=output)

    def tiled_subscript(
        self,
        buffer: IRNode,
        index: sympy.Expr,
        axes: Sequence[str],
        extents: dict[str, sympy.Expr],
        output: bool,
    ) -> tuple[HelionTensorArg, list[str], TileShape] | None:
        """The parameter and subscript that read `buffer` at `index` through
        its own dims (dropping size-1 dims the index skips) or a tiled_view(),
        a coordinate per tile; None when neither does, with no parameter or
        rdim taken on the way (segment_subscript() tries this alone, where
        subscript()'s flat fallback would name the rdim)."""
        layout = buffer.get_layout()
        for dims in self.dim_assignments(tuple(layout.size), tuple(axes), extents):
            expected = layout.offset + sum(  # pyrefly: ignore [unsupported-operation]
                self.symbols[dim] * stride  # pyrefly: ignore [unsupported-operation]
                for dim, stride in zip(dims, layout.stride, strict=True)
                # Restored unit matrix axes contribute zero to the index,
                # whatever stride the original operand has on that axis.
                if dim is not None
                and (not self.is_native_matmul or self.extents[dim] != 1)
            )
            if V.graph.sizevars.statically_known_equals(index, expected):
                kept = [i for i, dim in enumerate(dims) if dim is not None]
                operand = self.view(
                    buffer,
                    [layout.size[i] for i in kept],
                    [layout.stride[i] for i in kept],
                    layout.offset,
                )
                tiles = tuple(TILE_NAMES[dim] for dim in dims if dim is not None)
                arg = self.tensor_arg(operand, output=output)
                coordinates = [*map(self.coordinate, tiles)] or ["()"]
                self.note_rdim(arg, coordinates)
                return arg, coordinates, tiles
        if (view := self.tiled_view(buffer, index, axes, extents)) is not None:
            tiles = tuple(TILE_NAMES[axis] for axis in axes)
            coordinates = [*map(self.coordinate, tiles)] or ["()"]
            arg = self.tensor_arg(view, output=output)
            self.note_rdim(arg, coordinates)
            return arg, coordinates, tiles
        return None

    def segment_subscript(
        self, buffer: IRNode, index: sympy.Expr, axes: Sequence[str], output: bool
    ) -> tuple[HelionTensorArg, list[str], TileShape] | None:
        """Within a segment of a persistent rdim (rdim_segment()), the subscript
        of the whole rdim, its dim sliced to the elements the segment reads:
        the second half of rdims of 256 as in0[tile_y, tile_x, 128:256], of the
        parameter that reads whole rdims, in0[tile_y, tile_x, :]. A pointwise
        tail alone uses literal segments. In that unrolled code, slices of
        one output can store in packets where two parameters sharing its
        storage would store a lane at a time (cute_tensor_base_is_aligned())."""
        if self.segment is None or "r0_" not in axes:
            return None
        # A kernel that reduces the parts has a view of each part of a whole rdim
        # instead, in2 and in4 of a LayerNorm's weight and out0 and out1 of its
        # result. Where the config rolls r, CuTe loads w[0:768] an element at a
        # time, and in2[:] in packets.
        if self.reduce_segments:
            return None
        r = self.symbols["r0_"]
        length = self.segment[1] - self.segment[0]
        stride = index.coeff(r)
        # sympify: of the index r alone, xreplace() returns the int itself.
        start = sympy.sympify(index.xreplace(dict.fromkeys(self.symbols.values(), 0)))
        if not (
            isinstance(stride, sympy.Integer)
            and stride > 0
            and isinstance(start, sympy.Integer)
        ):
            return None
        # Where the segment starts within its rdim of the parameter.
        first = (
            int(start - buffer.get_layout().offset) // int(stride) % self.rdim_extent
        )
        if first + length > self.rdim_extent:
            return None
        shifted = sympy.expand(index.xreplace({r: sympy.Add(r, sympy.Integer(-first))}))
        with self.rdim_state(self.rdim_extent, None):
            # The parameter's own dims or a tiled view, a coordinate per tile:
            # subscript() would fall back to a flat read, which takes a
            # parameter and names the rdim even where this declines.
            tiled = self.tiled_subscript(
                buffer, shifted, axes, dict(self.extents), output
            )
        if tiled is None:
            return None
        # tile_r's coordinate is the whole rdim, ":", in a persistent rdim.
        arg, coordinates, tiles = tiled
        coordinates = list(coordinates)
        coordinates[tiles.index("tile_r")] = f"{first}:{first + length}"
        return arg, coordinates, tiles

    def quotient_subscript(
        self, buffer: IRNode, index: sympy.Expr, axes: Sequence[str]
    ) -> tuple[HelionTensorArg, list[str], TileShape] | None:
        """The parameter, subscript and shape that read `buffer` at an index
        that takes the quotient of the first tile's index by a constant, and
        is affine in it and in the other tiles: a view of the storage whose
        first dim the quotient indexes, as gather_subscript() does for a value
        read from memory. repeat_kv's expand of k, stored token-major [S, Hk,
        D] with Hk = 4 and D = 256, to Hk * n heads, x + 256*(z // 2) +
        1024*y, would read flat,
            in0[tile_x.index + 256*(tile_z.index.reshape([tile_z, 1, 1]) // 2)
                + 1024*tile_y.index.reshape([tile_y, 1])]
        one element per lane, where the [Hk, S, D] view subscripted by the
        quotient and the tiles,
            in0[tile_z.index // 2, tile_y, tile_x]
        reads consecutive elements along x, which the backend vectorizes."""
        quotients = index.atoms(FloorDiv)
        if len(quotients) != 1:
            return None
        ((quotient),) = quotients
        numerator, divisor = quotient.args
        axis_of = {symbol: axis for axis, symbol in self.symbols.items()}
        if (
            numerator not in axis_of
            or not isinstance(divisor, sympy.Integer)
            or divisor <= 1
        ):
            return None
        axis = axis_of[numerator]
        if axis == "r0_":
            # A reduced dim's quotient (w.repeat_interleave(2) read at r // 2)
            # is a one-dim gather either way: the flat read keeps it.
            return None
        head = sympy.Symbol("quotient", integer=True, nonnegative=True)
        affine = index.xreplace({quotient: head})
        if numerator in affine.free_symbols:
            return None
        extent = self.extents[axis]
        if not isinstance(extent, (int, sympy.Integer)):
            return None
        size = sympy.Integer(-(-int(extent) // int(divisor)))
        code = f"{TILE_NAMES[axis]}.index // {int(divisor)}"
        return self.leading_subscript(buffer, affine, axes, (head, size, code), [axis])

    def leading_subscript(
        self,
        buffer: IRNode,
        index: sympy.Expr,
        axes: Sequence[str],
        lead: tuple[sympy.Symbol, sympy.Expr, str],
        lead_axes: Sequence[str],
        output: bool = False,
        *,
        allow_permute: bool = False,
    ) -> tuple[HelionTensorArg, list[str], TileShape] | None:
        """The parameter, subscript and shape that read `buffer` at `index`
        through a view whose first dim a leading index indexes, `lead`: its
        symbol in `index`, the dim's size and its code, a value read from
        memory (gather_subscript()), a tile's quotient (quotient_subscript())
        or the span the other tiles select (span_subscript()). The view's
        other dims are the tiles of `axes` the leading index's tiles
        `lead_axes` leave; unless `allow_permute` is set (for loads that
        permute the result back to kernel axis order), they must follow
        `lead_axes` in the kernel's axis order. An `output` view is a parameter
        written."""
        symbol, size, code = lead
        other = [axis for axis in axes if axis not in lead_axes]
        scope = [axis for axis in self.axes if axis in axes]
        if not allow_permute and scope != [*lead_axes, *other]:
            return None
        view = self.affine_view(
            buffer,
            index,
            [symbol, *(self.symbols[axis] for axis in other)],
            [size, *(self.extents[axis] for axis in other)],
        )
        if view is None:
            return None
        tiles = [TILE_NAMES[axis] for axis in other]
        coordinates = [code, *map(self.coordinate, tiles)]
        shape = tuple(TILE_NAMES[axis] for axis in (*lead_axes, *other))
        return self.tensor_arg(view, output=output), coordinates, shape

    def span_subscript(
        self,
        buffer: IRNode,
        index: sympy.Expr,
        axes: Sequence[str],
        output: bool = False,
        mask_axes: Collection[str] = (),
    ) -> tuple[HelionTensorArg, list[str], TileShape] | None:
        """The parameter, subscript and shape that read (or, for an `output`,
        write) `buffer` at an index that adds a unit-stride tile's index, with
        coefficient 1, to an offset the other tiles select that is a multiple
        of that tile's extent: a view of the storage as spans of that extent,
        whose first dim the offset's span indexes. Swin's window partition
        after a roll, over [28672, 7, 128] tiles, reads its LayerNorm's input
        flat at 128 times the rolled, windowed token plus x,
            in0[tile_x.index + 128*(((3 + tile_y.index.reshape([tile_y, 1])
                + 7*((tile_z.index.reshape([tile_z, 1, 1]) % 8))) % 56)) + ...]
        one element per lane, where the [200704, 128] view subscripted by the
        token's span and the tile,
            in0[((3 + tile_y.index + 7*((tile_z.index.reshape([tile_z, 1])
                % 8))) % 56) + ..., tile_x]
        reads 128 consecutive elements a span, which the backend vectorizes;
        its store of each window's tokens likewise. For a load (`not output`),
        a non-innermost unit-stride axis (e.g. a 1D sliding-window gather over
        `[tile_z, tile_y, tile_x]` with `tile_y` contiguous of extent 192 and
        `tile_x` of extent 7, reading `(-576) + tile_y + 192*tile_x +
        192*tile_z`) also yields a span view `in0[span, tile_y]` when the
        load's mask does not invert axis order with `tile_y`, and `load()`
        permutes the result back to kernel axis order. A persistent rdim is the
        innermost tile as well: in1[span, :]. A store in a kernel emitted over
        segments keeps the flat index (store() passes `spans` off): the CuTe
        backend cannot tell apart the spans of the segments' stores to one
        output, as a cat's parts at spans 0, 4 and 8 of each 36-wide span set,
        and refuses their lane loops ("an access of out0 ... conflicts with
        another access of it across the lanes of one lane loop"). An access in
        the loop over tile_r keeps its flat index, which the backend's V-loop
        sink already reads in packets there (and with the config's load
        eviction policy, which its packets of a span's view do not take: a
        reduction over a cat of [36, 1536] parts read 8.5% slower so), as does
        a looped rdim, and so does a load that a mask turns off on every lane
        (load() passes `spans` off), and a segment's loop of its own, whose flat
        view starts at its part (flat_subscript())."""
        if self.rolled or (self.segment_loops and self.axis_segment is not None):
            return None
        scope = [axis for axis in self.axes if axis in axes]
        if len(scope) < 2 or self.indirect_vars(index):
            return None
        # Reduction loads (r0_ or run-tiled q_) keep only the innermost span
        # view so non-innermost permutes are never introduced inside a
        # reduction loop, where V-loop sinking and persistent rdim reads expect
        # canonical axis order.
        candidates = (
            [scope[-1]]
            if output or "r0_" in axes or "q_" in axes
            else list(reversed(scope))
        )
        itemsize = buffer.get_dtype().itemsize
        first, size = storage_range(buffer)
        # The symbolic storage of a dynamic buffer, as x[:16] of x [s0, 64]
        # rolled and summed in a kernel of static tiles: its flat index stays,
        # where int(size) below would fail "Cannot convert symbols to int".
        # So does the index of a view that starts before its input: the spans
        # start at 0 or later.
        if not isinstance(size, (int, sympy.Integer)) or first != 0:
            return None
        sizevars = V.graph.sizevars
        for inner in candidates:
            is_innermost = inner == scope[-1]
            if not is_innermost and (
                inner in mask_axes
                and any(a in mask_axes for a in scope[scope.index(inner) + 1 :])
            ):
                continue
            length = self.extents[inner]
            if not isinstance(length, (int, sympy.Integer)) or length < 2:
                continue
            lane = self.symbols[inner]
            rest = sympy.expand(sympy.Add(index, sympy.Mul(sympy.S.NegativeOne, lane)))
            lead_axes = [
                axis
                for axis in scope
                if axis != inner and self.symbols[axis] in rest.free_symbols
            ]
            if not lead_axes or lane in rest.free_symbols:
                continue
            start = int(rest.as_coeff_Add()[0]) % int(length)
            # The view's spans start every `length` elements from `start`. Only
            # where those starts fall on SPAN_ALIGNMENT does the view let the
            # backend read a span's elements in full packets, as Swin's spans of
            # 128 bf16 elements do (in0[span, tile_x]: 8 elements a packet). Spans
            # of 257 bf16 elements (514 bytes) are read one element a lane as the
            # flat index is, only through the view's strides,
            #     tmp0 = in0[(tile_z.index % 256), tile_x]
            # for in0[tile_x.index + 257*((tile_z.index.reshape([tile_z, 1]) %
            # 256))], and spans of 6156 (12312 bytes, every other one 8 bytes off)
            # in packets of at most 8 bytes. Both keep the flat index, whose code,
            # and autotune cache entries, the view would change for no full packet.
            if (int(length) * itemsize) % SPAN_ALIGNMENT or (
                start * itemsize
            ) % SPAN_ALIGNMENT:
                continue
            span = sympy.expand(
                sympy.Mul(
                    sympy.Add(rest, sympy.Integer(-start)),
                    sympy.Rational(1, int(length)),
                )
            )
            # A stride the inner extent does not divide, as x[:, :64] of x [16, 72]
            # rolled along dim 0 and summed, keeps the flat index,
            #     in0[hl.arange(rdim) + 72*(((15 + tile_x.index...) % 16))]
            # whose span, in0[(9/8)*(((15 + tile_x.index) % 16)), :], is none.
            if not all(
                isinstance(term, sympy.Expr) and term.as_coeff_Mul()[0].is_Integer
                for term in sympy.Add.make_args(span)
            ):
                continue
            head = sympy.Symbol("span", integer=True, nonnegative=True)
            spans = sympy.Integer((int(size) - start) // int(length))
            # The view holds the storage's whole spans from `start` on. A span the
            # tiles' ranges can reach outside it keeps the flat index, whose bound
            # is the storage's: below span 0 where the view starts past the
            # storage's start (a left pad's valid elements before `start`, which
            # a size-1 view would read at span 0), and past its last span where
            # the storage ends in a partial span (a padded rdim's last elements).
            # A view from the storage's start that holds every whole span reaches
            # no valid element outside it: a span below 0 is before the storage.
            reach = bound_sympy(span, self.value_ranges(lead_axes))
            if (start and not sizevars.statically_known_geq(reach.lower, 0)) or (
                (int(size) - start) % int(length)
                and not sizevars.statically_known_lt(reach.upper, spans)
            ):
                continue
            code = self.index_tensor_expr(span, lead_axes)
            result = self.leading_subscript(
                buffer,
                sympy.Add(
                    sympy.Mul(head, sympy.Integer(length)), lane, sympy.Integer(start)
                ),
                axes,
                (head, spans, code),
                lead_axes,
                output,
                allow_permute=not is_innermost,
            )
            if result is not None:
                return result
        return None

    def gather_subscript(
        self,
        buffer: IRNode,
        index: sympy.Expr,
        axes: Sequence[str],
        *,
        output: bool = False,
    ) -> tuple[HelionTensorArg, list[str], TileShape] | None:
        """The parameter, subscript and shape that access `buffer` at an index of
        one value i, as in w[i] of an embedding table w [V, E] or its backward
        atomic_add into [V, E]: a view of the storage whose first dim i indexes
        and whose other dims are tiles the value does not have. Read at
        1024*tmp1 + r, with tmp1 = i[tile_y, tile_x], the flat subscript
            in1[hl.arange(1024) + 1024*tmp1.reshape([tile_y, tile_x, 1])]
        becomes the [V, 1024] view of w subscripted by the value and the rdim:
            in1[tmp1, :]
        and an embedding-backward atomic_add at tile_x + 1024*tmp9 becomes:
            hl.atomic_add(out0, [tmp9, tile_x], tmp21)
        whose consecutive elements along tile_x the backend can vectorize.
        Helion puts the value's tiles first in the result, then the other
        tiles, so those must come after the value's in the kernel's axis
        order; and an index that also reads one of the value's tiles, as in
        x.gather(1, i), is a gather along a tile, which stays flat."""
        indirect = self.indirect_vars(index)
        if len(indirect) != 1:
            return None
        ((symbol, value),) = indirect.items()
        size = self.indirect_sizes[symbol]
        # Helion keeps a size-1 dim of the value: tmp1 of [tile_y, 1] would
        # read [tile_y, 1, tile_x] beside the kernel's [tile_y, tile_x].
        if any(str(dim) == "1" for dim in value.shape or ()):
            return None
        value_axes = tile_axes(value.shape)
        if not value_axes or any(
            self.symbols[axis] in index.free_symbols for axis in value_axes
        ):
            return None
        if output:
            # For an atomic_add output, keep the multi-dim gather view only
            # when there is at least one trailing tile axis and every trailing
            # tile axis actively indexes the buffer (none of stride 0),
            # keeping 1-D and stride-0 atomics flat.
            other = [axis for axis in axes if axis not in value_axes]
            if not other or any(
                self.symbols[axis] not in index.free_symbols for axis in other
            ):
                return None
        return self.leading_subscript(
            buffer,
            index,
            axes,
            (symbol, size, str(value)),
            value_axes,
            output=output,
        )

    def note_rdim(self, arg: HelionTensorArg, coordinates: list[str]) -> None:
        """Keep the first full rdim of an input (in0[tile_x, :]) as the rdim
        codegen_rdim() defines rdim by."""
        if self.segment is not None and not self.reduce_segments:
            # Only the reduction's own extent can name rdim. When just
            # the tail is segmented, its in0[:].size(0) of 16 would cut
            # the sum of cat([a, b], -1) from 32 elements to a alone.
            return
        if self.rdim_anchor is None and ":" in coordinates and not arg.output:
            self.rdim_anchor = (arg.ref, coordinates)

    def flat_subscript(
        self,
        buffer: IRNode,
        index: sympy.Expr,
        axes: Sequence[str],
        *,
        output: bool = False,
    ) -> tuple[HelionTensorArg, list[str], TileShape]:
        """A flat view of the storage read at `index`, like a Triton pointer offset.

        In a segment's loop of its own (segment_axis() with loops), the view
        starts at the index's positive constant term, the segment's start
        along the axis times its stride. A buffer that one segment's loop
        writes, read or written again flat through its whole storage in a
        later loop, fails Helion's check of the loops' order
        ("LoopDependencyError: 'out0' was written in a previous loop"),
        although the segments' parts of the axis are disjoint and none reads
        another's writes. The second segment's out0[c + 784*tile_x.index +
        ...], c its start times the axis's stride, is out0[784*tile_x.index +
        ...] of a view at c, a parameter of its own.

        For x = data[1:], x.as_strided((3,), (1,), 0).flip(0) starts one
        element before x (storage_range()): in0[2 + (-1)*tile_x.index] of a view
        at -1, not in0[1 + (-1)*tile_x.index] of x."""
        self.note_unit_strides(index, buffer.get_dtype().itemsize)
        self.note_axis_divisors(index, output, buffer.get_dtype().itemsize)
        offset, end = storage_range(buffer)
        flat = sympy.Add(index, sympy.Mul(-1, offset))
        if self.segment_loops and self.axis_segment is not None:
            # The view starts at the constant only where it holds every
            # element the rest of the index reaches: the constant below the
            # storage size, which may be symbolic (x[0] of a dynamic x [s0,
            # 40, 72], as in affine_view()), and the rest never negative over
            # the tiles' ranges, which a flip's 159 - tile_x.index is not.
            # Another part's load in this segment, whose constant lies past
            # its storage (the cat's mask, proven false, drops it), keeps the
            # whole storage too.
            constant, rest = index.as_coeff_Add()
            sizevars = V.graph.sizevars
            if (
                isinstance(constant, sympy.Integer)
                and constant > 0
                and sizevars.statically_known_lt(constant, end)
                and sizevars.statically_known_geq(
                    bound_sympy(rest, self.value_ranges(axes)).lower, 0
                )
            ):
                offset = constant
                flat = rest
        size = sympy.Add(end, sympy.Mul(-1, offset))
        operand = self.view(buffer, [size], [sympy.S.One], offset)
        arg = self.tensor_arg(operand, output=output)
        return arg, [self.index_tensor_expr(flat, axes)], self.value_shape(axes)

    def disable_reduction(self) -> contextlib.AbstractContextManager[None]:
        outside = super().disable_reduction()

        @contextlib.contextmanager
        def ctx() -> Iterator[None]:
            with outside:
                yield
            if self.persistent_reduction:
                # No loop: the CSE store cache keeps the values stored outside
                # the reduction.
                return
            # Back in a reduction loop: values stored outside it are read
            # from outer_stores instead of the CSE store cache.
            for name, value in [*self.cse.store_cache.items()]:
                if value in self.outer_vars:
                    self.outer_stores[name] = value
                    del self.cse.store_cache[name]

        return ctx()

    def codegen_body(self) -> None:
        if not (self.loads or self.compute or self.stores):
            return
        # A persistent reduction has no loop: one body, so that a value stored
        # and read again in the kernel comes from the CSE store cache, and a
        # buffer only the kernel reads is not written (remove_kernel_local_buffers()).
        if self.rolled:
            # tile_r spans one run in a kernel that reads them as a tile
            # (rdim_runs()); in a segment's loop of its own, the r block of
            # this pass that the loops of its length share (shared_rdim_block()).
            shared = self.axis_segment and self.shared_segment_blocks(
                int(self.extents[self.axis_segment[0]])
            )
            block = ""
            if shared:
                block = f", block_size={shared_rdim_block(shared, self.segment_pass)}"
                self.segment_pass += 1
            self.body.writeline(f"for tile_r in hl.tile({self.extents['r0_']}{block}):")
            with self.body.indent():
                self.body.splice(self.loads)
                self.body.splice(self.compute)
            self.body.splice(self.stores)
            # Values from the loop cannot be carried to the next top-level loop.
            self.cse.invalidate(self.outer_vars)
        else:
            self.body.splice(self.loads)
            self.body.splice(self.compute)
            self.body.splice(self.stores)
        self.loads.clear()
        self.compute.clear()
        self.stores.clear()

    def codegen_kernel(self, *, siblings: Sequence[HelionKernel] = ()) -> str:
        """The kernel's source. `siblings` are kernels over other tensors whose loops
        follow this one's in the same launch, with the same parameters
        (HelionScheduling.codegen_combo_kernel())."""
        # No buffer or kernel names, so identical schedules share one module.
        self.codegen_body()
        code = IndentedBuffer()
        before_fast_math: list[str] = []
        if self.has_fp32_dot:
            tf32 = torch.backends.cuda.matmul.fp32_precision == "tf32"
            before_fast_math.append(f'dot_precision="{"tf32" if tf32 else "ieee"}"')
        if self.half_dot_dtypes:
            # from torch's reduced-precision flags for the operands' dtypes, as
            # cuBLASLt reads them (support.split_k_reduction())
            reduction = split_k_reduction(self.half_dot_dtypes)
            before_fast_math.append(f'split_k_reduction="{reduction}"')
        after_fast_math: list[str] = []
        kernel_params = self.kernel_params()
        # CuTe's hl.rand draws offset i from Philox(seed, i // 4)[i % 4] by
        # default (cute_rng_stream "auto", four numbers per Philox evaluation),
        # where Inductor and Helion's Triton backend draw Philox(seed, i)[0]:
        # word0 keeps a model's dropout masks the same on every backend.
        if self.uses_rand and helion_config.backend == "cute":
            after_fast_math.append('cute_rng_stream="word0"')
        imports, settings = _kernel_header(
            extra_imports=list(self.extra_imports),
            before_fast_math=before_fast_math,
            after_fast_math=after_fast_math,
            # The autotuner takes the device from a tensor.
            searches=any(param.args for param in kernel_params),
        )
        code.writelines(imports)
        code.writeline(f"@helion.kernel({settings})")
        # The parameter name of each argument's placeholder.
        names = {arg.ref: param.name for param in kernel_params for arg in param.args}
        params = [param.name for param in kernel_params]
        if self.mix_order_reduction:
            # The [partials, splits, r] workspace of the partials of the
            # reduction over x (codegen_split_x()).
            params.append("ws")
        kinds = ["Tensor" if param.args else "device" for param in kernel_params]
        kinds += ["Tensor"] * (len(params) - len(kinds))
        signature = ", ".join(
            f"{name}: torch.{kind}" for name, kind in zip(params, kinds, strict=True)
        )
        result = "None" if self.partial_buffer is None else "torch.Tensor"
        code.writeline(f"def kernel({signature}) -> {result}:")
        with code.indent():
            if siblings:
                # One block size for all of them, as they run one after the other:
                #     block_x = hl.register_block_size(4096)
                #     for tile_x in hl.tile(4096, block_size=block_x): ...
                #     for tile_x in hl.tile(317, block_size=block_x): ...
                # With one for each loop, a search over the 148 tensors of an
                # optimizer step would have 148 axes.
                loops = (self, *siblings)
                longest = max(int(loop.extents["x"]) for loop in loops)
                code.writeline(f"block_x = hl.register_block_size({longest})")
                for loop in loops:
                    loop.codegen_loop(code)
            elif self.mix_order_reduction:
                self.codegen_split_x(code)
            elif self.segment_bodies:
                self.codegen_segment_loops(code)
            else:
                self.codegen_loop(code)
        source = re.sub(r"__arg\d+__", lambda ref: names[ref[0]], code.getvalue())
        if self.unrolls_runs and self.persistent_reduction:
            assert self.runs is not None
            # One value per run, added elementwise before each reduction over
            # the run (unroll_runs()). HelionScheduling.create_kernel_choices()
            # probed this kernel's body (runs_unroll()); one it would decline
            # reads its rdim flat, as the tile of the runs does not compile:
            # the probe and this kernel are one body.
            source = cast("str", unroll_runs(source, self.runs[0]))
        return source

    @property
    def partial_buffer(self) -> str | None:
        if self.epilogue is not None and not self.full_row:
            return self.epilogue.partials
        return None

    def codegen_loop(self, code: IndentedBuffer) -> None:
        """The kernel's one loop over its outer tiles, with its body."""
        tiles = ", ".join(TILE_NAMES[axis] for axis in self.outer_axes)
        sizes = ", ".join(str(self.extents[axis]) for axis in self.outer_axes)
        sizes = sizes if len(self.outer_axes) == 1 else f"[{sizes}]"
        if self.shares_block:
            sizes += ", block_size=block_x"
        if self.full_row:
            tiles = "tile_x"
            sizes = str(self.extents["y"])
        if self.partial_buffer is not None:
            assert self.epilogue is not None
            # Register both tunable block sizes in loop
            # order so that block_sizes still reads [M, N, K].
            m, n = (self.extents[axis] for axis in self.outer_axes)
            # The last tile of 8064 rows has only one group of 128.
            # Allowing block_y=256 would write ws[63] past its 63 rows.
            # The tuner uses powers of two, so bound it by the largest
            # power of two dividing M when the store indexes groups.
            y_range = f"128, {int(m) & -int(m)}" if self.epilogue.per_cta else str(m)
            group = "128" if self.epilogue.per_cta else "block_y"
            code.writeline(f"block_y = hl.register_block_size({y_range})")
            code.writeline(f"block_x = hl.register_block_size({n})")
            workspace_shape = (
                f"helion.cdiv({m}, {group}), {n}"
                if self.epilogue.axis == "y"
                else f"{m}, helion.cdiv({n}, block_x)"
            )
            code.writeline(
                f"ws = torch.empty([{workspace_shape}], "
                "dtype=torch.float32, device=in0.device)"
            )
            sizes += ", block_size=[block_y, block_x]"
        if self.runs is not None:
            # One block holds every run (rdim_runs()): a power of two, as
            # Triton's tl.arange takes, whose lanes past the runs Helion masks.
            block = 1 << (self.runs[0] - 1).bit_length()
            blocks = ", ".join(
                str(block) if axis == "q_" else "None" for axis in self.outer_axes
            )
            sizes += f", block_size=[{blocks}]"
        code.writeline(f"for {tiles} in hl.tile({sizes}):")
        with code.indent():
            self.codegen_rdim(code, self.rdim_tile())
            code.splice(self.body)
        if self.partial_buffer is not None:
            code.writeline("return ws")

    def runs_unroll(self) -> bool:
        """Whether unroll_runs() unrolls the kernel's runs, once a probe has
        emitted its body (HelionScheduling.create_kernel_choices()): its loop
        with each argument named by its placeholder, __arg3__ as arg3. No
        kernel with a value over the rdim but not the runs unrolls: an [x]
        value that meets it is reshaped to [tile_x, 1], which unroll_runs()
        reads as [tile_x, tile_q] and drops the runs' 1 from,

            tmp2 = ((hl.arange(rdim) // 14) % 14).to(torch.float32)
            tmp3 = tmp1.reshape([tile_x])        # was tmp1.reshape([tile_x, 1])
            tmp4 = tmp3 * tmp2                   # [tile_x] against [rdim]

        a kernel that does not compile (a BatchNorm of x + w.view(1, 32, 1, 1)
        * torch.arange(14).view(1, 1, 14, 1), runs of 196, where the height
        index (r // 14) % 14 takes no term of q; broadcast_run_loads()'s
        samples of the index miss it, as the index is 0 at r = 0, 1 and
        196)."""
        assert self.runs is not None
        self.codegen_body()
        for var in self.cse.varname_map.values():
            axes = tile_axes(var.shape)
            if "r0_" in axes and "q_" not in axes:
                return False
        code = IndentedBuffer()
        code.writeline("def kernel(params) -> None:")
        with code.indent():
            self.codegen_loop(code)
        source = code.getvalue()
        refs = dict.fromkeys(re.findall(r"__arg\d+__", source))
        source = source.replace("params", ", ".join(ref.strip("_") for ref in refs), 1)
        source = re.sub(r"__arg\d+__", lambda ref: ref[0].strip("_"), source)
        return unroll_runs(source, self.runs[0]) is not None

    def codegen_segment_loops(self, code: IndentedBuffer) -> None:
        """One top-level loop per segment of the segmented axis
        (segment_axis() with loops), over that segment's extent, with the body
        end_segment_loop() kept for it. Helion launches them as one kernel
        whose program ids run the first loop's tiles, then the next one's. For
        the partial statistics of DenseNet's BatchNorm over a cat of 64 + 5 *
        32 channels, per image over its 3136 pixels, whose five loops over 32
        channels share their blocks (shared_segment_blocks()):
            block_y0 = hl.register_block_size(4)
            ...
            for tile_y, tile_x in hl.tile([4, 64]):
                acc = hl.zeros([tile_y, tile_x], dtype=torch.float32)
                ...
                for tile_r in hl.tile(3136):
                    tmp5 = in0[tile_y, tile_x, tile_r].to(torch.float32)
                    ...
                out1[tile_y, tile_x] = acc
                ...
            for tile_y, tile_x in hl.tile([4, 32], block_size=[block_y0, block_x0]):
                acc3 = hl.zeros([tile_y, tile_x], dtype=torch.float32)
                ...
                for tile_r in hl.tile(3136, block_size=block_r0):
                    tmp69 = in7[tile_y, tile_x, tile_r].to(torch.float32)
                    ...
        and four more loops over [4, 32], where one loop over [4, 224] loaded
        all six parts for each element behind their masks and selected one."""
        assert self.axis_segments is not None
        segmented = self.axis_segments[0]
        tiles = ", ".join(TILE_NAMES[axis] for axis in self.outer_axes)

        def extent(axis: str, length: int) -> object:
            return length if axis == segmented else self.extents[axis]

        shares = {
            end - start: self.shared_segment_blocks(end - start)
            for start, end, _ in self.segment_bodies
        }
        for length, shared in shares.items():
            if not shared:
                continue
            for axis in self.outer_axes:
                code.writeline(
                    f"{shared[axis]} = hl.register_block_size({extent(axis, length)})"
                )
            for index in range(self.segment_passes.get(length, 0)):
                name = shared_rdim_block(shared, index)
                code.writeline(
                    f"{name} = hl.register_block_size({self.extents['r0_']})"
                )
        for start, end, body in self.segment_bodies:
            sizes = ", ".join(
                str(extent(axis, end - start)) for axis in self.outer_axes
            )
            sizes = sizes if len(self.outer_axes) == 1 else f"[{sizes}]"
            shared = shares[end - start]
            if shared:
                names = [shared[axis] for axis in self.outer_axes]
                blocks = names[0] if len(names) == 1 else f"[{', '.join(names)}]"
                sizes = f"{sizes}, block_size={blocks}"
            code.writeline(f"for {tiles} in hl.tile({sizes}):")
            with code.indent():
                self.codegen_rdim(code, self.rdim_tile())
                code.splice(body)

    def shared_segment_blocks(self, length: int) -> dict[str, str] | None:
        """The names of the block sizes that the loops of the segments of
        `length` share, by axis (the outer axes, and r0_ for their loops over
        tile_r, whose passes shared_rdim_block() names), where two or more
        segments of the segmented axis have that length and each has a loop of
        its own (codegen_segment_loops()); else None. Loops of one shape tile
        alike, and one config entry per block then serves them all:
        DenseNet's BatchNorm statistics over a cat of 64 + 5 * 32 channels
        share the five [4, 32] loops' blocks,
            block_y0 = hl.register_block_size(4)
            block_x0 = hl.register_block_size(32)
            block_r0 = hl.register_block_size(3136)
            for tile_y, tile_x in hl.tile([4, 64]):
                ...
            for tile_y, tile_x in hl.tile([4, 32], block_size=[block_y0, block_x0]):
                ...
                for tile_r in hl.tile(3136, block_size=block_r0):
        Groups count in the order their lengths first appear. Asked of a
        kernel with segment loops: one that loops over tile_r and has
        segments has their loops (pointwise_segments())."""
        assert self.axis_segments is not None
        lengths = [end - start for start, end in self.axis_segments[1]]
        repeated = [n for n in OrderedSet(lengths) if lengths.count(n) >= 2]
        if length not in repeated:
            return None
        group = repeated.index(length)
        return {
            axis: f"block_{TILE_NAMES[axis].removeprefix('tile_')}{group}"
            for axis in [*self.outer_axes, "r0_"]
        }

    def rdim_tile(self) -> str:
        """The tile beside which codegen_rdim() defines rdim: the innermost
        outer tile, but tile_x rather than tile_q where the runs unroll
        (unroll_runs()), whose kernel has no tile_q:
            rdim = hl.zeros([tile_x, 49]).size(1)
        where hl.zeros([tile_q, 49]) would keep the runs a tile."""
        axes = [
            axis for axis in self.outer_axes if not (self.unrolls_runs and axis == "q_")
        ]
        return TILE_NAMES[(axes or list(self.outer_axes))[-1]]

    def rolls_strided_rdim(self, extent: int) -> bool:
        """Whether codegen_rdim() names an rdim of `extent` elements after its operand,
        so that Helion can roll it: a strided one (reads_strided_rdim()) that the kernel
        goes through once, as in the sum over r beside the stores of its terms:
            for tile_x in hl.tile(159744):
                rdim = in0[:, tile_x].size(0)
                tmp0 = in0[:, tile_x].to(torch.float32)
                tmp2 = tmp0 - in1[:].reshape([rdim, 1])
                out0[:, tile_x] = tmp2
                out1[tile_x] = torch.sum(tmp2, -2)
        No packet runs along such an rdim. Rolled, its loop goes around the lanes of
        tile_x, which then read and write packets; under the factory's name each lane
        goes through r by itself, an element at a time. A kernel that goes through r
        again after the sum (rereads_rdim()), as a normalization does, keeps it in
        registers under the factory's name, where a loop would load it again.

        Not for an rdim that is no power of two, whose factory's dim rolls too
        (CompileEnvironment.padded_extent_dim()), nor without a search: the default
        config is not always the faster one of the two. Nor for the K of a product
            tmp3 = torch.bmm(tmp0, tmp1.expand(tile_z, rdim, tile_x))
        which the MMA reads as one block. Rolled, 80 x 8 by 8 x 127 ran on threads."""
        kinds = reduction_types(self.features)
        return (
            helion_config.autotune_effort != "none"
            and extent == next_power_of_2(extent)
            and "dot" not in kinds
            and self.reads_strided_rdim(self.features)
            and not any(
                rereads_rdim(self.features, cast("str", kind)) for kind in kinds
            )
        )

    def codegen_rdim(self, code: IndentedBuffer, tile: str) -> None:
        """Define rdim (rdim_code()): for an rdim of more than UNROLLED_RDIM_MAX
        elements, or one no factory's dim names (factory_names_rdim(): under 16
        and no power of two), the dim of the first full rdim the kernel reads,
        as in rdim = in0[tile_x, :].size(1), whose load Helion drops as only its
        size is used; else the dim of a factory beside `tile`, hl.zeros([tile_x,
        1024]).size(1), which the rdim shares, but which Helion cannot roll
        where it is a power of two. A strided rdim that Helion had better roll
        (rolls_strided_rdim()) has its operand's name too. A mix-order kernel
        defines rdim outside its loop over tile_x, where an rdim of an operand
        has no tile_x to read it at."""
        if not self.uses_rdim:
            return
        # One run in a kernel whose runs are a tile (rdim_runs()).
        extent = self.extents["r0_"]
        rolled = extent > UNROLLED_RDIM_MAX
        if self.reduce_segments:
            lo, hi = self.segments[0]
            extent = hi - lo
        # An rdim of under 16 that is no power of two has no factory dim
        # (factory_names_rdim()): only an input's full rdim names it.
        short = not factory_names_rdim(int(extent))
        if (
            self.rdim_anchor is not None
            and not self.mix_order_reduction
            and (rolled or short or self.rolls_strided_rdim(int(extent)))
        ):
            ref, coordinates = self.rdim_anchor
            dim = coordinates.index(":")
            code.writeline(f"rdim = {ref}[{', '.join(coordinates)}].size({dim})")
        else:
            code.writeline(f"rdim = hl.zeros([{tile}, {extent}]).size(1)")

    def codegen_split_x(self, code: IndentedBuffer) -> None:
        """The loops of a mix-order reduction (split_x()): the body over the x
        of each split, and the terms of the reduction over x (one partial per
        partial_accumulate()) summed over them, as for RMSNorm's backward:
            for tile_y in hl.tile(9000):
                rdim = hl.zeros([tile_y, 512]).size(1)
                part0 = hl.zeros([tile_y, rdim], dtype=torch.float32)
                for tile_x in hl.tile(128):
                    ...
                    part0 = part0 + torch.sum(tmp25, 1)
                ws[0, tile_y, :] = part0
        and over 100003 of them, which no split divides:
            split = hl.register_block_size(64, 64)
            for tile_y in hl.tile(100003, block_size=split):
                rdim = hl.zeros([tile_y, 512]).size(1)
                part0 = hl.zeros([rdim], dtype=torch.float32)
                for tile_x in hl.tile(tile_y.begin, tile_y.end):
                    ...
                    part0 = part0 + torch.sum(tmp11, 0)
                ws[0, tile_y.id, :] = part0
        One block of tile_y is one split there. Registered, it stays one of the
        two tiles of the loop nest to the autotuner, with one size for every
        config: CuTe has no staged layouts beside
            for tile_y in hl.tile(100003, block_size=64):
        Helion reduces only the x a partial tile_x holds: torch.sum over a
        tile's dim masks the lanes past its end."""
        rdim = self.rdim_code()  # before codegen_rdim(), as it can name rdim
        shape = self.value_shape(self.axes)
        dim = shape.index("tile_x")
        split = self.rsplit_size
        if "y" in self.symbols:
            splits, rows = f"hl.tile({self.x_splits()})", f"hl.tile({split})"
            lead, row = "tile_y, ", "tile_y"
        else:
            code.writeline(f"split = hl.register_block_size({split}, {split})")
            splits = f"hl.tile({self.numels['x']}, block_size=split)"
            rows = "hl.tile(tile_y.begin, tile_y.end)"
            lead, row = "", "tile_y.id"
        code.writeline(f"for tile_y in {splits}:")
        with code.indent():
            self.codegen_rdim(code, "tile_y")
            for index, partial in enumerate(self.saved_partial_accumulate):
                if partial.reduction_type == "sum":
                    line = f"hl.zeros([{lead}{rdim}], dtype=torch.float32)"
                else:
                    line = f"hl.full([{lead}{rdim}], 1.0, dtype=torch.float32)"
                code.writeline(f"part{index} = {line}")
            code.writeline(f"for tile_x in {rows}:")
            with code.indent():
                code.splice(self.body)
                for index, partial in enumerate(self.saved_partial_accumulate):
                    value = partial.value
                    term = self.align(value, shape)
                    if tuple(value.shape or ()) != shape:
                        term = f"{term}.expand({self.dims_code(shape)})"
                    if value.dtype != torch.float32:
                        term = f"{term}.to(torch.float32)"
                    fn = REDUCTION_FUNCTIONS[partial.reduction_type]
                    combine = "+" if partial.reduction_type == "sum" else "*"
                    code.writeline(
                        f"part{index} = part{index} {combine} torch.{fn}({term}, {dim})"
                    )
            for index in range(len(self.saved_partial_accumulate)):
                code.writeline(f"ws[{index}, {row}, :] = part{index}")

    def kernel_args(self) -> list[HelionTensorArg]:
        """Inputs, then outputs whose stores were not removed."""
        removed = (
            self.removed_buffers
            | self.inplaced_to_remove
            | V.graph.removed_buffers
            | V.graph.inplaced_to_remove
        )
        args = [
            arg
            for arg in self.arguments.values()
            if not (arg.output and arg.operand.get_name() in removed)
        ]
        return sorted(args, key=lambda arg: arg.output)

    def kernel_params(self) -> list[HelionParam]:
        """The kernel's parameters, inputs first.

        An input whose storage an output took over (an in-place buffer) is
        passed as that output. Arguments passed the same storage at the same
        view are one parameter, named in_out0 for an input and an output, as
        Triton's in_out_ptr0, rather than one each, as for the RMSNorm after a
        matmul whose output it adds to (buf1 takes over the matmul's buf0):
            def kernel(in0, in1, in2, out0, out1):
                tmp1 = in1[tile_x, :]
                ...
                out0[tile_x, :] = tmp2.to(torch.bfloat16)
            kernel(arg2_1, buf1, arg3_1, buf1, buf3)
        is
            def kernel(in0, in_out0, in1, out0):
                tmp1 = in_out0[tile_x, :]
                ...
                in_out0[tile_x, :] = tmp2.to(torch.bfloat16)
            kernel(arg2_1, buf1, arg3_1, buf3)
        CuTe must assume that two parameters which share elements alias at any
        offset, and rejects each config that reduces an rdim over fewer threads
        than its elements ("synthetic-lane reduction would reorder a potentially
        aliasing write"): with in1 and out0, only num_threads=[1, 512] (a thread per
        element of the rdim of 512) compiles; with in_out0, also
        num_threads=[2, 32] (a warp per rdim), as Triton's kernel reduces it.
        """
        # Reuse can chain inside one kernel: with buf1 reusing buf0 and buf2
        # reusing buf1, the wrapper runs `buf1 = buf0; del buf0` and
        # `buf2 = buf1; del buf1`, so buf0 is passed as buf2.
        reused = {inp: out for out, inp in self.inplace_update_buffers.items()}
        groups: dict[tuple[Any, ...], tuple[str, list[HelionTensorArg]]] = {}
        for arg in self.kernel_args():
            operand = arg.operand
            name = operand.get_name()
            while name in reused:
                name = reused[name]
            if name != operand.get_name():
                target = V.graph.get_buffer(name)
                operand = ReinterpretView(data=target, layout=operand.get_layout())
            reference = (
                operand.codegen_reference()
                if isinstance(operand, ReinterpretView)
                else operand.get_name()
            )
            layout = operand.get_layout()
            if layout.dtype.is_complex:
                # A complex output (lowering.complex_outputs) is passed as its
                # real view, whose last dim holds the real and imaginary parts
                # store() writes: kernel(..., torch.view_as_real(buf4)).
                reference = f"torch.view_as_real({reference})"
            view = (
                name,
                layout.dtype,
                tuple(layout.size),
                tuple(layout.stride),
                layout.offset,
            )
            groups.setdefault(view, (reference, []))[1].append(arg)
        counts: collections.Counter[str] = collections.Counter()
        params: list[HelionParam] = []
        for reference, args in groups.values():
            kinds = {arg.output for arg in args}
            prefix = "in_out" if len(kinds) == 2 else "out" if True in kinds else "in"
            params.append(
                HelionParam(f"{prefix}{counts[prefix]}", reference, tuple(args))
            )
            counts[prefix] += 1
        if not params:
            # An assertion about a constant, as F.one_hot makes for no class ids. The
            # wrapper sets the current device.
            first = next(iter(self.features.scheduler_nodes()))
            assert first.node is not None
            device = first.node.get_device()
            assert device is not None
            params.append(HelionParam("device", f"torch.device({device.type!r})", ()))
        return params

    def argument_name(self, name: str) -> str:
        # The wrapper binds the original buffer to the returned partials:
        #     buf0_partials = dot(a, b)
        #     fold(buf0_partials, buf1)
        # A nan check of buf0 would read the full product, which may
        # never have been allocated.
        if self.fold is not None and self.fold.source == name:
            return self.fold.partials
        return name

    def call_args(self) -> list[str]:
        return [self.argument_name(param.reference) for param in self.kernel_params()]

    def codegen_nan_check(self) -> None:
        # Check each buffer, as Triton does, not call_args(): a flat operand is
        # passed as a view of its whole storage span, which can include memory
        # outside the tensor.
        wrapper = V.graph.wrapper_code
        _, call_args, signatures, _ = self.args.python_argdefs()
        for arg, signature in zip(call_args, signatures, strict=True):
            if isinstance(signature, TensorArg):
                arg = self.argument_name(arg)
                wrapper.writeline(f"assert not {arg}.isnan().any().item()")
                wrapper.writeline(f"assert not {arg}.isinf().any().item()")

    def call_kernel(
        self, name: str, node: IRNode | None = None, deallocate_ws: bool = True
    ) -> None:
        wrapper = V.graph.wrapper_code
        args = self.call_args()
        for workspace in self.args.workspace_args:
            wrapper.generate_workspace_allocation(workspace)
        if self.mix_order_reduction:
            # The workspace as [partials, splits, r] (codegen_split_x()).
            (workspace,) = self.args.workspace_args
            dims = (
                len(self.saved_partial_accumulate),
                self.x_splits(),
                self.numels["r0_"],
            )
            args.append(f"{workspace.outer_name}.view{dims}")
        call = wrapper.wrap_kernel_call(name, args)
        if self.partial_buffer is not None:
            call = f"{self.partial_buffer} = {call}"
        wrapper.writeline(call)
        note_call(wrapper, name, args)
        if deallocate_ws:
            self.deallocate_workspaces()

    def dot_load_axes(self, axes: list[str]) -> list[str]:
        """Keep a singleton matrix axis on a direct dot load. Without it a
        [1, K] GEMV operand loads as [K] and expands inside the K loop,
        hiding its matrix layout from the backend."""
        node = V.interpreter.current_node
        while node is not None and len(node.users) == 1:
            user = next(iter(node.users))
            if user.target == "dot" and dot_reduction(user)[0]:
                lhs, rhs = user.args[1:]
                if node is lhs and node is not rhs and self.extents["y"] == 1:
                    return [*axes[:-1], "y", "r0_"]
                if node is rhs and node is not lhs and self.extents["x"] == 1:
                    return [*axes, "x"]
            if user.target != "to_dtype":
                break
            node = user
        return axes

    def load(self, name: str, index: sympy.Expr) -> CSEVariable:
        if name in self.outer_stores:
            return self.outer_stores[name]
        buffer = V.graph.get_buffer(name)
        if self.fold is not None and self.fold.source == name:
            arg = self.tensor_arg(buffer)
            subscript = ":, tile_x" if self.fold.axis == "y" else "tile_x, :"
            return self.cse.generate(
                self.loads,
                f"{arg.ref}[{subscript}]",
                dtype=torch.float32,
                shape=self.value_shape(
                    ["r0_", "x"] if self.fold.axis == "y" else ["x", "r0_"]
                ),
            )
        index = self.tile_index(index)
        axes = self.index_axes(index)
        if (
            self.is_native_matmul
            and "r0_" in axes
            and 1 in (self.extents["y"], self.extents["x"])
        ):
            axes = self.dot_load_axes(axes)
        if (
            self.persistent_reduction
            and "r0_" in axes
            and (node := self.current_node) is not None
        ):
            self.rdim_reads.setdefault(node.get_name(), OrderedSet()).add(name)
            # Each part needs a load spanning the whole tile. A cat with a part
            # broadcast over x, cat([a.expand_as(b), b], -1), keeps its form:
            # with both parts broadcast,
            #     torch.sum(a[:] + b[:], -1)
            # would have no x, and CuTe sums it serially in shared memory
            # instead of across a warp. A bias beside a full load is fine.
            if self.load_masks and node.is_reduction() and tuple(axes) == self.axes:
                self.rdim_masks.setdefault(node.get_name(), OrderedSet()).add(
                    tuple(self.load_masks)
                )
        mask, mask_axes = self.load_mask(
            axes,
            bool(self.indirect_vars(index))
            or (bool(self.load_masks) and not self.in_range(buffer, index)),
        )
        if not mask_axes <= OrderedSet(axes):
            axes = [axis for axis in self.axes if axis in axes or axis in mask_axes]
            arg, coordinates, shape = self.flat_subscript(buffer, index, axes)
        elif self.is_one_of_many and isinstance(index, sympy.Integer):
            # The parameter that store() writes, in0 of in0[tile_x] = in0[0] + 1.
            arg, coordinates, _ = self.subscript(
                buffer, sympy.Add(index, self.symbols["x"]), ["x"]
            )
            assert coordinates == ["tile_x"]
            coordinates, shape = ["0"], ()
        else:
            bounds = None if mask is None else self.masked_extents(mask)
            # A load under a mask that the tiles' ranges prove false on every
            # lane reads nothing: masked() takes `other` for its value and
            # Helion drops the load. A cat's other parts are such loads within
            # one part's tiles, as b's of cat([a, b], 1) over tiles of a's 256 y:
            #     tmp9 = tmp0 >= tmp3                      # y >= 256
            #     tmp17 = hl.load(in3, [(-16384) + tile_x.index
            #         + 64*tile_y.index.reshape([tile_y, 1])
            #         + 16384*tile_z.index.reshape([tile_z, 1, 1])],
            #         extra_mask=tmp9.reshape([tile_y, 1]))
            # It keeps its flat index. As a span (span_subscript()),
            #     tmp17 = hl.load(in3, [(-256) + tile_y.index
            #         + 256*tile_z.index.reshape([tile_z, 1]), tile_x], ...)
            # it compiles to the same code under every config, and changes only
            # the kernel's source, which keys its autotune cache entries.
            spans = not any(self.proven(guard) is False for guard in self.load_masks)
            arg, coordinates, shape = self.subscript(
                buffer, index, axes, bounds=bounds, spans=spans, mask_axes=mask_axes
            )
        canonical = self.value_shape(axes)
        permute_suffix = ""
        if shape != canonical:
            perm = ", ".join(str(shape.index(tile)) for tile in canonical)
            permute_suffix = f".permute({perm})"
        # A bf16 a in (a + 1).float() @ b is read as fp32, so that a + 1 is fp32 as
        # its CSE dtype says. Read as bf16, bf16 + hl.full([], 1.0, dtype=float32)
        # stays bf16 and the dot fails: "lhs and rhs bitwidth must be the same".
        dtype = buffer.get_dtype()
        if not feeds_only_dots(V.interpreter.current_node):
            dtype = upcast_compute_type(dtype)
        cast_suffix = "" if dtype == buffer.get_dtype() else f".to({dtype})"
        # A float16 or bfloat16 load upcast to float32 (exact_binade_sums()).
        upcast_from = buffer.get_dtype() if cast_suffix else None
        subscript = ", ".join(coordinates)
        if mask is None:
            line = f"{arg.ref}[{subscript}]{permute_suffix}{cast_suffix}"
        else:
            # Helion masks only lanes past the tile range; the body of
            # ops.masked() must not read where its mask is false.
            mask = self.align(mask, shape)
            indices = "" if coordinates == ["()"] else self.index_list(coordinates)
            line = f"hl.load({arg.ref}, [{indices}], extra_mask={mask}){permute_suffix}{cast_suffix}"
        # As Inductor's Triton kernels do (TritonKernel.get_load_buffer()), the
        # loads that need no computed value come first, then the computation:
        # a dropout's seeds, tmp0 = in0[()] and tmp5 = in1[()], are read before
        # the first draw, where CuTe takes a persistent rdim only when no 0-d
        # load sits between the lanes' statements of a sweep. A masked load
        # (its mask a computed value) or an indirect one (its index read from
        # memory) follows that computation.
        buffer = (
            self.compute
            if mask is not None or self.indirect_vars(index)
            else self.loads
        )
        result = self.cse.generate(buffer, line, dtype=dtype, shape=canonical)
        if upcast_from is not None:
            self.upcast_loads[result.name] = upcast_from
        return result

    def is_number(self, value: object) -> bool:
        """Whether `value` is a CSE variable that holds a Python number."""
        return isinstance(value, CSEVariable) and value.name in self.numbers

    def as_tensor(self, value: _T) -> _T:
        """`value`, or for a variable that holds a Python number, a 0-d tensor
        of it, for an op that takes no Python number:
            tmp2 = 0.0
            tmp3 = hl.full([], tmp2, dtype=torch.float32)
            tmp4 = torch.maximum(tmp1, tmp3)"""
        if not self.is_number(value):
            return value
        assert isinstance(value, CSEVariable) and value.dtype is not None
        line = f"hl.full([], {value}, dtype={value.dtype})"
        return cast(
            "_T", self.cse.generate(self.compute, line, dtype=value.dtype, shape=())
        )

    def device_assert_async(self, cond: CSEVariable, msg: str) -> None:
        """An assertion on the device, as F.one_hot makes of its class ids:
        torch._assert_async(torch.all(acc), "one_hot: Class values must be ...")
        An accumulator has the dim of the tile over the one output, which the
        backends do not know to have one element."""
        predicate = str(cond) if cond.shape == () else f"torch.all({cond})"
        # The rewrites of the source (__arg0__, and its quotes in the wrapper's
        # string) leave these alone.
        text = msg.encode("unicode_escape").decode()
        text = text.replace('"', r"\x22").replace("__arg", r"\x5f_arg")
        buffer_code = self.compute if self.in_reduction else self.stores
        buffer_code.writeline(f'torch._assert_async({predicate}, "{text}")')

    def store(
        self,
        name: str,
        index: sympy.Expr,
        value: CSEVariable,
        mode: str | None = None,
    ) -> None:
        if mode not in (None, "atomic_add"):
            raise NotImplementedError(f"Helion kernels do not support {mode} stores")
        value = self.as_tensor(value)
        buffer = V.graph.get_buffer(name)
        layout = buffer.get_layout()
        if isinstance(layout, MutationLayoutSHOULDREMOVE):
            buffer = layout.get_buffer()
        index = self.tile_index(index)
        if self.is_one_of_many:
            # The longer loops of the launch give this one many threads, too. In
            #     tmp0 = in0[0]
            #     in0[tile_x] = tmp0 + 1
            # the thread of the first element stores alone, after its own load. Of
            # in0[()] = in0[()] + 1, as in a launch of its own, all threads store on
            # CuTe. A tensor and its torch.from_dlpack() are two parameters over one
            # memory, for which CuTe has no barrier ahead of the stores, so that a
            # thread could add to what another has stored. And CuTe refuses
            # in0[tile_x] + 1 with several lanes a thread: "a lane-invariant load of
            # in0 would repeat after another store to it".
            index = sympy.Add(index, self.symbols["x"])
        # The subscript has the tiles of the index and of the value, so the
        # index broadcasts to the value as Triton's pointer does. index_put(out,
        # (arange(n) * 0,), x, True) adds each x[i] at out[0], index 0:
        #     hl.atomic_add(out0, [tile_x], tmp0)  # out0: a stride-0 view of out
        # Subscripted out0[()], the [tile_x] value fails: "Cannot broadcast Helion
        # ('tile_x',) to ()".
        store_axes = OrderedSet([*self.index_axes(index), *tile_axes(value.shape)])
        if mode == "atomic_add":
            # Each element the node iterates over adds once, so an atomic
            # store has every tile of the node's, also one that neither the
            # index nor the value has. index_put(out, (arange(n) * 0,),
            # ones(n), True) adds 1.0 at out[0] n times,
            #     hl.atomic_add(out0, [tile_x], tmp1)  # tmp1: 1.0, 0-d
            # where hl.atomic_add(out0, [], tmp1) added it once per tile:
            # out[0] was 32, not 1024, in blocks of 32. The runs of a
            # reduction over them (tile_q, rdim_runs()) are reduced dims as
            # r0_ is: a store after the reduction has neither.
            store_axes |= OrderedSet(
                axis
                for axis in self.axes
                if axis not in ("q_", "r0_") or self.in_reduction
            )
        axes = [axis for axis in self.axes if axis in store_axes]
        # A kernel emitted over segments stores each segment's part through
        # the flat index (span_subscript()), as does an atomic. An unsegmented
        # atomic_add with an indirect leading index uses gather_subscript() so
        # trailing tile axes stay structured (e.g. out0[tmp9, tile_x]).
        unsegmented = self.axis_segments is None and not self.segments
        spans = mode is None and unsegmented
        gather = mode == "atomic_add" and unsegmented
        arg, coordinates, shape = self.subscript(
            buffer, index, axes, output=True, spans=spans, gather=gather
        )
        if mode is None and self.axis_segment is not None:
            starts = self.segment_stores.setdefault(arg.ref, OrderedSet())
            starts.add(self.axis_segment[1])
        self.scatters_rdim |= (
            self.persistent_reduction
            and "r0_" in axes
            and not any(":" in coordinate for coordinate in coordinates)
        )
        dtype = buffer.get_dtype()
        complex_parts = dtype.is_complex
        if complex_parts:
            # A complex output, its value the real part (a real value converted
            # to complex, lowering.complex_outputs), is written through the
            # real view kernel_params() passes, the value and a zero:
            #     out1[tile_x, :, 0] = tmp20
            #     out1[tile_x, :, 1] = torch.zeros_like(tmp20)
            dtype = REAL_OF_COMPLEX[dtype]
        cast_suffix = "" if value.dtype == dtype else f".to({dtype})"
        buffer_code = self.compute if self.in_reduction else self.stores
        epilogue = self.epilogue
        stored = value
        if epilogue is not None and epilogue.source == name and cast_suffix:
            # The store and its reduction read the same rounded product:
            #     tmp2 = acc.to(torch.bfloat16)
            #     out0[tile_y, tile_x] = tmp2
            #     tmp3 = tmp2.to(torch.float32)
            #     ws[tile_y, tile_x.id] = torch.amax(tmp3, -1)
            # With a second acc.to(torch.bfloat16), CuTe has two epilogues
            # and cannot take the maximum directly over the packed store.
            stored = self.cse.generate(
                buffer_code, f"{value}{cast_suffix}", dtype=dtype, shape=value.shape
            )
            self.outer_vars.add(stored)
            cast_suffix = ""
        value_code = self.align(stored, shape)
        value_axes = tile_axes(value.shape)
        aligned = scope_shape(value_axes, tile_axes(shape))
        if value_axes and len(aligned) < len(shape):
            # A value without the store's leading tiles, which align() leaves
            # out, expanded over them. x.expand(64, 7, 31) * 2 reads x's
            # stride-0 dim with no tile:
            #     tmp0 = in0[tile_x]
            #     out0[tile_y, tile_x] = tmp2
            # fails with "Expected ndim=2, but got ndim=1", where
            #     out0[tile_y, tile_x] = tmp2.expand(tile_y, tile_x)
            # stores tmp2 at every y. A value align() gives the store's rank
            # stores as it is, as out0[tile_x, :] = tmp3.reshape([tile_x, 1])
            # does, and so does a 0-d value (out0[tile_x] = tmp1 of tmp1 =
            # hl.full([], 0.0, ...)): Helion broadcasts both.
            value_code = f"{value_code}.expand({self.dims_code(shape)})"
        value_code += cast_suffix
        if epilogue is not None and epilogue.source == name:
            buffer_code.writeline(
                DeferredLine(
                    name, f"{arg.ref}[{', '.join(coordinates)}] = {value_code}"
                )
            )
            # Other nodes that read the product keep `value` as computed.
            compute = upcast_compute_type(dtype)
            rounded = self.cse.generate(
                buffer_code, f"{stored}.to({compute})", dtype=compute, shape=value.shape
            )
            self.store_matmul_reduction(buffer_code, epilogue, rounded, dtype)
            return
        if mode == "atomic_add":
            # index_put(out, (i,), x, accumulate=True) with i = arange(4) // 2
            # adds x[0] and x[1] to out[0]:
            #     hl.atomic_add(out0, [(tile_x.index // 2)], tmp0)
            index_list = "" if coordinates == ["()"] else self.index_list(coordinates)
            line = f"hl.atomic_add({arg.ref}, [{index_list}], {value_code})"
        elif complex_parts:
            real = f"{arg.ref}[{', '.join([*coordinates, '0'])}] = {value_code}"
            buffer_code.writeline(DeferredLine(name, real))
            line = (
                f"{arg.ref}[{', '.join([*coordinates, '1'])}] = "
                f"torch.zeros_like({value_code})"
            )
        else:
            line = f"{arg.ref}[{', '.join(coordinates)}] = {value_code}"
        # DeferredLine, so that remove_kernel_local_buffers() can drop it.
        buffer_code.writeline(DeferredLine(name, line))

    def store_matmul_reduction(
        self,
        code: IndentedBuffer,
        epilogue: MatmulReduction,
        rounded: CSEVariable,
        dtype: torch.dtype,
    ) -> None:
        if epilogue.per_cta:
            code.writeline("parts = tile_y.block_size // 128")
            code.writeline(
                "ws[tile_y.begin // 128 + hl.arange(0, parts), tile_x] = "
                f"torch.{epilogue.function}({rounded}.view(parts, 128, tile_x), 1)"
            )
            return
        total = reduce_call(
            epilogue.function,
            rounded,
            TILE_NAMES[epilogue.axis],
            upcast_compute_type(dtype),
        )
        if epilogue.persistent:
            # The store indexes one axis even for a [1, M] BMM sum or
            # [M, 1] with keepdim. Pass a vector view to out[tile_x].
            layout = epilogue.output.get_layout()
            vector = self.view(
                epilogue.output,
                [epilogue.output.get_numel()],
                [sympy.S.One],
                layout.offset,
            )
            dest = self.tensor_arg(vector, output=True)
            code.writeline(
                f"{dest.ref}[tile_x] = {total}.to({epilogue.output.get_dtype()})"
            )
        else:
            indices = (
                "tile_y.id, tile_x" if epilogue.axis == "y" else "tile_y, tile_x.id"
            )
            code.writeline(f"ws[{indices}] = {total}")

    def store_rounds(self, node: torch.fx.Node | None, dtype: torch.dtype) -> bool:
        """Whether the cast `node` to the 16-bit float `dtype` only reaches a
        store in `dtype`, directly or as a value that a where() selects:
            tmp4 = torch.where(tmp2, tmp0, tmp3)
            out0[tile_x] = tmp4.to(torch.bfloat16)
        rounds torch.where(x > 0, x.bfloat16(), -1.0) as well as casting tmp0
        first, and keeps the source that saved configs are keyed by. A node
        that reads out0 back gets tmp4 from the CSE store cache, so the cast
        stays for it: y = x.bfloat16(); return y, y.float().sum(0) over 32
        copies of 1 - 2**-10 would return 31.96875, not 32."""
        calls = [*self.masked_calls]
        while node is not None and len(node.users) == 1:
            (user,) = node.users
            if user.target == "store":
                name = cast("str", user.args[1])
                output = cast("SchedulerNode", self.current_node).get_output(name)
                return V.graph.get_dtype(name) == dtype and self.fused_reads.isdisjoint(
                    [name, *output.get_mutations()]
                )
            if user.op == "output":
                user = calls.pop()
            elif not (
                (user.target == "to_dtype" and user.args[2] == dtype)
                or (user.target == "where" and user.args[1] is not node)
            ):
                break
            node = user
        return False

    @cached_property
    def fused_reads(self) -> set[str]:
        """The buffers the kernel's nodes read."""
        return {
            dep.name
            for node in self.features.scheduler_nodes()
            for dep in node.read_writes.reads
        }

    @cached_property
    def updated_buffers(self) -> set[str]:
        """The buffers whose memory the kernel reads and writes: those it reads and
        mutates, and each output that takes over an input, with that input."""
        mutated = {
            name
            for node in self.features.scheduler_nodes()
            for output in node.get_outputs()
            for name in output.get_mutations()
        }
        taken = self.inplace_update_buffers
        return (mutated & self.fused_reads) | {*taken, *taken.values()}

    @staticmethod
    def index_list(coordinates: Sequence[str]) -> str:
        """`coordinates` as the index list of hl.load or hl.atomic_add, where the
        whole rdim is slice(None) and a segment of it (segment_subscript())
        slice(lo, hi): a masked load through its buffer's own layout in a
        persistent reduction is
            tmp0 = hl.load(in0, [tile_x, slice(None)], extra_mask=tmp3)
        where hl.load(in0, [tile_x, :], extra_mask=tmp3) is a SyntaxError."""

        def entry(coordinate: str) -> str:
            if coordinate == ":":
                return "slice(None)"
            if bounds := re.fullmatch(r"(\d+):(\d+)", coordinate):
                return f"slice({bounds[1]}, {bounds[2]})"
            return coordinate

        return ", ".join(map(entry, coordinates))

    def index_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> CSEVariable:
        return self.index_value(self.tile_index(expr), dtype)

    def compare_high_part(
        self, name: str, args: tuple[Any, ...]
    ) -> tuple[str, tuple[Any, ...]] | None:
        """The comparison `name` of an index and an integer without the tiles
        that cannot decide it (split_low_part()), None if it has none. An
        RMSNorm over groups of 128 of cat([a, b], 1).view(n, 256, 128), with a
        [n, 4096], asks each element for its part,
            tmp0 = (hl.arange(rdim) + 128*tile_x.index.reshape([tile_x, 1])).to(...)
            tmp4 = tmp0 < tmp3                        # 4096
        where a group is in one part: tile_x.index < 32, one mask for its rdim. Not in
        a pointwise kernel, which has no rdim to share a mask."""
        if not self.features.is_reduction():
            return None
        lhs, rhs = (
            self.symbolic.get(arg.name) if isinstance(arg, CSEVariable) else None
            for arg in args
        )
        if lhs is None or rhs is None or self.keeps_carries:
            return None
        less = name in ("lt", "le")
        # n <= c is n < c + 1, and n > c is n >= c + 1; c > n is n < c.
        above = name in ("le", "gt")
        if isinstance(lhs, sympy.Integer):
            lhs, rhs, less, above = rhs, lhs, not less, not above
        if not isinstance(rhs, sympy.Integer):
            return None
        bound = int(rhs) + above
        ranges = self.value_ranges(self.symbols)
        if (split := split_low_part(lhs, bound, ranges)) is None:
            return None
        high, step, low = split
        first, tiles = high.as_coeff_Add()
        if not low.free_symbols or not tiles.free_symbols:
            return None
        # In int64, whatever the index was compared in: (x + 32*y + 96).to(
        # torch.uint8) < 64 leaves y < -1, and in uint8 -1 is 255.
        bound = bound // step - int(first)
        extremes = bound_sympy(tiles, ranges)
        if min(bound, extremes.lower) < -(2**63) or max(bound, extremes.upper) >= 2**63:
            return None
        reduced = {self.symbols.get(axis) for axis in ("q_", "r0_")}
        if not reduced.isdisjoint(lhs.free_symbols - tiles.free_symbols) and (
            self.mix_order_reduction or self.runs is not None
        ):
            # Under CuTe, a kernel over runs takes no value that is broadcast along
            # them (rdim_runs()), and a mix-order kernel was not measured without its r.
            return None
        self.lost_carries = True
        return "lt" if less else "ge", (
            self.index_value(tiles, torch.int64),
            V.ops.constant(bound, torch.int64),
        )

    def index_value(self, index: sympy.Expr, dtype: torch.dtype) -> CSEVariable:
        """`index`, over the tile indices, as a value of `dtype`."""
        dtype = upcast_compute_type(dtype)
        if not index.free_symbols:
            value = int(index) if index.is_Integer else float(index)
            line = HelionOverrides.constant(value, dtype)
            var = self.cse.generate(self.compute, line, dtype=dtype, shape=())
            if number_constant(value, dtype):
                self.numbers.add(var.name)
        else:
            axes = self.index_axes(index)
            var = self.cse.generate(
                self.compute,
                f"({self.index_tensor_expr(index, axes)}).to({dtype})",
                dtype=dtype,
                shape=self.value_shape(axes),
            )
        if dtype != torch.bool and not dtype.is_floating_point:
            # Only where the cast keeps every value: int8(tile_x.index) < 100
            # holds at 128..255 too, where the cast wraps negative. And where the
            # kernel's int64 has the values that sympy bounds: sums and products
            # that wrap are undone by the terms after them, but
            #     torch.minimum(x * (2**62 + 1), 3)
            # is negative at x = 2, not 3.
            ranges = self.value_ranges(self.symbols)
            wraps = [
                arg
                for term in sympy.preorder_traversal(index)
                if not isinstance(term, (sympy.Add, sympy.Mul))
                for arg in term.args
            ]
            sizevars = V.graph.sizevars
            if all(
                sizevars.statically_known_geq(bound.lower, info.min)
                and sizevars.statically_known_leq(bound.upper, info.max)
                for terms, info in (
                    ((index,), torch.iinfo(dtype)),
                    (wraps, torch.iinfo(torch.int64)),
                )
                for bound in (bound_sympy(term, ranges) for term in terms)
            ):
                self.symbolic[var.name] = index
        return var

    def note_predicate(
        self, name: str, args: tuple[Any, ...], result: CSEVariable, *, cuts: bool
    ) -> None:
        """Keep what `result` of op `name` says of the tiles: the integer of a
        constant, and the comparisons of indices and integers (and their
        conjunctions) a mask is, as the mask tile_x.index < 30522 of a pad of
        x from 30522 to 30528 (masked_extents()).

        `cuts`: whether the comparison may cut an axis into segments
        (pointwise_segments()). Not one that compare_high_part() shortened: the
        groups that a norm takes from either part of a cat, tile_x.index < 16 of
        32, have one mask for each rdim already. As two segments the kernel
        would hold the norm twice, over half the groups."""

        def value(arg: object) -> sympy.Expr | None:
            if isinstance(arg, CSEVariable):
                return self.symbolic.get(arg.name)
            if isinstance(arg, int) and not isinstance(arg, bool):
                return sympy.Integer(arg)
            return None

        if name == "constant" and isinstance(args[0], bool):
            # A bool constant is a comparison that always or never holds.
            one, zero = sympy.Integer(1), sympy.Integer(0)
            self.predicates[result.name] = [
                sympy.Lt(zero, one, evaluate=False)
                if args[0]
                else sympy.Lt(one, zero, evaluate=False)
            ]
        elif name == "constant":
            number, dtype = args[0], args[1]
            if (
                isinstance(number, int)
                and not isinstance(number, bool)
                and dtype != torch.bool
                and not dtype.is_floating_point
                and torch.iinfo(dtype).min <= number <= torch.iinfo(dtype).max
            ):
                self.symbolic[result.name] = sympy.Integer(number)
        elif name in ("lt", "le", "gt", "ge") and len(args) == 2:
            lhs, rhs = value(args[0]), value(args[1])
            if lhs is not None and rhs is not None:
                relation = {
                    "lt": sympy.Lt,
                    "le": sympy.Le,
                    "gt": sympy.Gt,
                    "ge": sympy.Ge,
                }
                self.predicates[result.name] = [
                    relation[name](lhs, rhs, evaluate=False)
                ]
                self.note_rdim_cut(self.predicates[result.name][0])
                if cuts:
                    self.note_axis_cut(self.predicates[result.name][0])
        elif name in ("and_", "logical_and") and len(args) == 2:
            parts = [
                self.predicates.get(arg.name) if isinstance(arg, CSEVariable) else None
                for arg in args
            ]
            if parts[0] is not None and parts[1] is not None:
                self.predicates[result.name] = [*parts[0], *parts[1]]

    def note_rdim_cut(self, relation: sympy.Rel) -> None:
        """Keep where `relation`, a comparison of a persistent rdim's index with
        an integer, cuts the rdim, by the node it is of: r < 128 at 128, the
        cut of rotate_half's cat([-y[..., 128:], y[..., :128]], -1)."""
        if not self.persistent_reduction or self.segment is not None:
            return
        node = self.current_node
        if node is None or "r0_" not in self.symbols:
            return
        if (where := index_cut(relation)) is None or where[0] != self.symbols["r0_"]:
            return
        _, cut, divided = where
        if divided and not node.is_reduction():
            return
        extent = self.extents["r0_"]
        if isinstance(extent, (int, sympy.Integer)) and 0 < cut < int(extent):
            self.rdim_cuts.setdefault(node.get_name(), OrderedSet()).add(cut)

    def note_axis_cut(self, relation: sympy.Rel) -> None:
        """Keep where `relation`, a comparison of a pointwise axis's index with
        an integer, cuts the axis: c < 60 at 60, the cut of a cat of two
        [N, 60, H, W] parts along channels (pointwise_segments()). Apart
        (quotient_cuts), x // 1024 < 8 at 8192, the cut of a cat of two
        [8, 1024, D] batches whose first two dims are one axis."""
        if self.axis_segment is not None or self.mix_order_reduction:
            return
        if (where := index_cut(relation)) is None:
            return
        index, cut, divided = where
        axis = next((a for a in self.outer_axes if self.symbols[a] == index), None)
        if axis is None:
            return
        extent = self.extents[axis]
        if isinstance(extent, (int, sympy.Integer)) and 0 < cut < int(extent):
            noted = self.quotient_cuts if divided else self.axis_cuts
            noted.setdefault(axis, OrderedSet()).add(cut)

    def pointwise_segments(self) -> tuple[str, list[tuple[int, int]], bool] | None:
        """The pointwise axis, the segments of it to emit the whole body over
        (pointwise_segment()) and whether each segment is a loop of its own,
        when the cuts of one axis (note_axis_cut()) make:
        - 2 to RDIM_SEGMENTS_MAX segments of one length, at least
          RDIM_SEGMENT_MIN, in a kernel that does not loop over tile_r: one
          loop whose tile spans a segment and whose body is emitted once for
          each, the parts of cat([x, relu(bn(y))], 1) of two [512, 60, 28, 28]
          channels-last parts, cut at 60 of 120 channels. So where an rdim of
          any length stays whole, the mean over 3000 values of each row of
          cat([a, b]), two batches of [8, 256, 3000]: their first two dims are
          one axis of 4096, which x // 256 < 8 cuts at 2048. A segment is tiled
          by the sizes of axis_splits(), too: two [16, 2, 32, 60] parts joined
          along dim 1 and stored as [16, 32, 4, 60] tile [16, 2, 32, 60]. Cuts
          of another axis stay masks: pad(cat([a, b]).t(), (0, 0, 0, 4)) of two
          [256, 60] parts tiles [256, 64], reads a and b as views where x < 60
          and stores two views of the output;
        - else 2 to SEGMENT_LOOPS_MAX segments of a reduction that loops over
          tile_r, over rdims that are runs of memory (not
          reads_strided_rdim()) and that no index divides or takes modulo
          (note_axis_divisors()): one top-level loop per segment, over that
          segment's extent (codegen_segment_loops()). The partial statistics
          of DenseNet's BatchNorm over a cat of 64 + 5 * 32 channels, per
          image over its 3136 pixels, read each part in its own loop as a
          view, in packets, where one loop loads all six parts for each
          element behind masks and selects one: 4.35 us against 8.05
          (GB300, each at its best known config). A BatchNorm of 128 + 5 *
          32 channels over 4 images of 784 pixels, its statistics and its
          normalize in one kernel, reads its rdim through r // 784 and r %
          784; its parts stay flat in loops of their own, and one loop's
          masked loads ran faster (6.69 against 8.28 us). A persistent rdim
          keeps one loop: each part's rdims are spans of its parameter
          (span_subscript()), and one root gets the autotuner's seeds of a
          reduction, which a kernel of several roots does not: ViT's
          LayerNorm of cat([cls, patches], 1), cut at 1 of 197 along x, took
          14.5 to 14.9 us in one loop (two searches), and 16.0 to 26.0 us in
          two (three searches).
        The cuts that comparisons of an index make come first, and those of
        quotients count only where these leave no axis in such segments. None
        where they leave two axes in them, for a loop over tile_r with cuts on
        several axes, for a persistent reduction that updates a tensor it loads
        (updated_buffers), and for the unequal segments of a
        pointwise kernel or of an outer reduction (a pad's 355 and 23567 of
        23923 along a dim of unit stride), whose short segments would be
        strided runs of their tensors."""
        if self.keeps_one_tile:
            return None
        if self.rolled_reduction():
            if len(self.axis_cuts) != 1:
                return None
            ((axis, cuts),) = self.axis_cuts.items()
            segments = self.cut_axis(axis, cuts)
            if (
                not self.mix_order_reduction
                and self.runs is None
                and not self.reads_strided_rdim(self.features)
                and "r0_" not in self.axis_divisors
                and len(segments) <= SEGMENT_LOOPS_MAX
            ):
                return axis, segments, True
            return None
        splits: dict[str, list[int]] = {}
        if not self.features.is_reduction():
            splits = dict(self.axis_splits())
        elif self.updated_buffers & {
            arg.operand.get_name() for arg in self.arguments.values() if not arg.output
        }:
            # w of w.copy_(cat([a, b]) * w), whose rows the kernel also centers,
            # would be a view for each part, in2 and in5:
            #     tmp11 = in2[tile_x, :]
            #     in2[tile_x, :] = tmp12
            #     tmp25 = in5[tile_x, :]
            #     in5[tile_x, :] = tmp26
            # Nothing shows that the two lie apart where an unversioned AOT bundle
            # may hold the code (ConfigSpec.unversioned_aot_code). There CuTe refuses
            # each config without a thread per element of the rdim, all of them for
            # one of 2048: "synthetic-lane reduction would reorder a potentially
            # aliasing write". One tile has one parameter for w:
            #     tmp16 = in2[tile_x, :]
            #     in2[tile_x, :] = tmp17
            # Elsewhere both compile, on Triton too, and one tile is as fast (within
            # 3%).
            return None
        every = {
            axis: self.axis_cuts.get(axis, OrderedSet())
            | self.quotient_cuts.get(axis, OrderedSet())
            for axis in (*self.axis_cuts, *self.quotient_cuts)
        }
        # The cuts of quotients count where the others make no segments:
        # cat([a, b], 1) of two [16, 64, 300] parts, cut at 64, times cat([c, d], 1)
        # of 2 and 6 maps of [16, 300], cut at 32, has two segments of 64, with c
        # and d behind masks.
        for cuts_of in (self.axis_cuts, every):
            equal = [
                (axis, segments)
                for axis, cuts in cuts_of.items()
                if (segments := self.equal_segments(axis, cuts, splits.get(axis, ())))
            ]
            if equal:
                return (*equal[0], False) if len(equal) == 1 else None
        return None

    def cut_axis(self, axis: str, cuts: Iterable[int]) -> list[tuple[int, int]]:
        """The segments between the `cuts` of pointwise `axis`."""
        return list(itertools.pairwise([0, *sorted(cuts), int(self.extents[axis])]))

    def equal_segments(
        self, axis: str, cuts: Iterable[int], sizes: Iterable[int]
    ) -> list[tuple[int, int]] | None:
        """The segments between the `cuts` of pointwise `axis`, if they are 2 to
        RDIM_SEGMENTS_MAX of one length of at least RDIM_SEGMENT_MIN, and if in
        each of them the axis has an affine quotient by each of the `sizes` it is
        split at (axis_splits()): a size that divides the length is a tile there,
        and the quotient by a multiple of the length is constant."""
        segments = self.cut_axis(axis, cuts)
        length = segments[0][1]
        if (
            2 <= len(segments) <= RDIM_SEGMENTS_MAX
            and length >= RDIM_SEGMENT_MIN
            and all(hi - lo == length for lo, hi in segments)
            and all(length % size == 0 or size % length == 0 for size in sizes)
        ):
            return segments
        return None

    def rolled_reduction(self) -> bool:
        """Whether the kernel reduces in a loop over tile_r (not persistent)."""
        return self.features.is_reduction() and not self.persistent_reduction

    def segment_axis(
        self, axis: str, segments: list[tuple[int, int]], loops: bool = False
    ) -> None:
        """Emit the kernel over the `segments` of pointwise `axis`
        (pointwise_segments()): equal ones in one loop whose tile spans one
        segment, with the body emitted once for each (pointwise_segment()),
        or, with `loops`, each segment in a top-level loop of its own over
        its extent (codegen_segment_loops())."""
        self.axis_segments = (axis, segments)
        self.segment_loops = loops
        if loops:
            # Each segment's emission sets its own extent (pointwise_segment()).
            return
        length = segments[0][1] - segments[0][0]
        self.extents[axis] = sympy.Integer(length)
        self.tile_ranges[self.symbols[axis]] = sympy.Integer(length)

    def end_segment_loop(self, start: int, end: int) -> None:
        """Close the top-level loop of the segment [start, end) of the
        segmented axis (codegen_segment_loops()): flush its body, keep it for
        codegen_kernel(), and start the next segment's loop from a fresh CSE,
        as no value of one loop is defined in the next."""
        self.codegen_body()
        self.segment_bodies.append((start, end, self.body))
        self.body = IndentedBuffer()
        passes = self.segment_passes.get(end - start, 0)
        self.segment_passes[end - start] = max(passes, self.segment_pass)
        self.segment_pass = 0
        # CSE.invalidate() is the way to drop the cached values; the stores it
        # marks invalidated would keep every buffer the next loop reads back
        # (must_keep_buffers): the welford's mean of a LayerNorm, which its
        # normalize reads, would be stored to memory. The next loop stores its
        # own part of each before it reads it, as the first did
        # (HelionScheduling._codegen_node_schedule_body()).
        invalidated = OrderedSet(self.cse.invalidated_stores)
        self.cse.invalidate(OrderedSet())
        self.cse.invalidated_stores = invalidated
        self.cse.reduction_cache.clear()
        self.outer_vars.clear()
        self.outer_stores.clear()

    @contextlib.contextmanager
    def pointwise_segment(self, start: int, end: int | None = None) -> Iterator[None]:
        """Emit within the segment of the segmented axis (segment_axis()) that
        starts at `start`: its tile counts from `start` (tile_index()), so that
        the comparisons of a cat's mask are proven (proven()) and its parts are
        read and written as views of their parameters. For the GhostNet cat
        of x and relu(bn(y)) along channels and its mean over H and W, the
        whole channel axis of 120 reads y flat, behind a mask:
            for tile_y, tile_x in hl.tile([512, 120]):
                tmp5 = hl.load(in0, [tile_y, slice(None), tile_x], extra_mask=tmp4)
                tmp11 = hl.load(in1, [(-60) + tile_x.index + 60*hl.arange(rdim)
                    .reshape([rdim, 1]) + 47040*tile_y.index...], extra_mask=tmp8)
        and its two segments of 60 read both parts as tiles, the second
        stored through a view of the output that starts at channel 60:
            for tile_y, tile_x in hl.tile([512, 60]):
                tmp0 = in0[tile_y, :, tile_x]
                out0[tile_y, :, tile_x] = tmp0
                ...
                tmp11 = in1[tile_y, :, tile_x].to(torch.float32)
                ...
                out2[tile_y, :, tile_x] = tmp21.to(torch.bfloat16)
        A segment in a loop of its own (codegen_segment_loops()) tiles its own extent,
        `end` - `start`, while it is emitted."""
        assert self.axis_segments is not None
        axis = self.axis_segments[0]
        saved = self.axis_segment
        symbol = self.symbols[axis]
        saved_extent = self.extents[axis], self.tile_ranges[symbol]
        self.axis_segment = (axis, start)
        if self.segment_loops:
            assert end is not None
            self.extents[axis] = sympy.Integer(end - start)
            self.tile_ranges[symbol] = sympy.Integer(end - start)
        try:
            yield
        finally:
            self.axis_segment = saved
            self.extents[axis], self.tile_ranges[symbol] = saved_extent

    def rdim_cut_segments(
        self, names: Iterable[str], *, reduce: bool = False
    ) -> list[tuple[int, int]] | None:
        """The segments the cuts of `names` make of the rdim. A pointwise
        tail alone uses literal powers of two; a reduction uses one shared
        dim of the equal-length parts (codegen_rdim())."""
        names = tuple(names)
        cuts = OrderedSet(cut for name in names for cut in self.rdim_cuts.get(name, ()))
        extent = self.extents.get("r0_")
        if not cuts or not isinstance(extent, (int, sympy.Integer)):
            return None
        points = [0, *sorted(cuts), int(extent)]
        segments = list(itertools.pairwise(points))
        lengths = [hi - lo for lo, hi in segments]
        if not reduce:
            if len(segments) > RDIM_SEGMENTS_MAX or min(lengths) < RDIM_SEGMENT_MIN:
                return None
            return None if any(n & (n - 1) for n in lengths) else segments
        if len(set(lengths)) != 1:
            return None
        # Each segment must select one distinct part. r < 64 alone also cuts
        # a pad into equal halves, one of them without a load: a pad keeps
        # its form. Check the actual masks, not just the cuts (which include
        # comparisons feeding a where).
        for name in names:
            loads = self.rdim_masks.get(name, ())
            if len(loads) != len(segments):
                return None
            seen = OrderedSet[int]()
            for segment in segments:
                # A cat of cats loads a part under the mask of each.
                truths = [
                    {self.proven(mask, segment=segment) for mask in masks}
                    for masks in loads
                ]
                live = [i for i, truth in enumerate(truths) if False not in truth]
                if len(live) != 1 or None in truths[live[0]]:
                    return None
                seen.add(live[0])
            if len(seen) != len(segments):
                return None
        return segments

    @contextlib.contextmanager
    def rdim_segment(self, lo: int, hi: int) -> Iterator[None]:
        """Emit within the segment [lo, hi) of a persistent rdim: its tile
        counts from lo (tile_index()) over hi - lo elements, so that the
        comparisons of a cat's or pad's mask are proven (proven()) and its
        parts are read and written as slices of the whole rdim's parameters
        (segment_subscript()), as rotate_half after an RMSNorm (Gemma's q/k
        norm and RoPE), where the whole rdim would read the halves as flat
        masked loads:
            tmp8 = hl.load(in1, [128 + hl.arange(rdim) + 256*tile_x.index...],
                           extra_mask=tmp7)              # r < 128
        and the segments read and write them as the hand-written kernel does,
            tmp8 = in0[tile_y, tile_x, 128:256]
            out0[tile_y, tile_x, 0:128] = ...
        HelionScheduling.create_kernel_choices() picks the segments."""
        self.rdim_extent = int(self.extents["r0_"])
        with self.rdim_state(hi - lo, (lo, hi)):
            yield

    @contextlib.contextmanager
    def rdim_state(
        self, extent: int, segment: tuple[int, int] | None
    ) -> Iterator[None]:
        """Within the block, tile_r spans `extent` elements of the rdim and the
        kernel emits within `segment` (None: the whole rdim); rdim_segment() and
        segment_subscript() each set and restore these together."""
        r = self.symbols["r0_"]
        saved = (self.extents["r0_"], self.tile_ranges[r], self.segment)
        self.extents["r0_"] = self.tile_ranges[r] = sympy.Integer(extent)
        self.segment = segment
        try:
            yield
        finally:
            self.extents["r0_"], self.tile_ranges[r], self.segment = saved

    def masked_extents(self, mask: CSEVariable) -> dict[str, sympy.Expr]:
        """The tile extents `mask` bounds below the kernel's: the axes it
        proves below a number, as tile_x.index < 30522 bounds tile_x of a pad
        to 30528 at 30522."""
        extents: dict[str, sympy.Expr] = {}
        axis_of = {symbol: axis for axis, symbol in self.symbols.items()}
        for relation in self.predicates.get(mask.name, ()):
            lhs, rhs, strict = as_less(relation)
            # lhs < rhs, or lhs <= rhs
            if lhs in axis_of and isinstance(rhs, sympy.Integer):
                bound = sympy.Integer(int(rhs) + (0 if strict else 1))
                axis = axis_of[lhs]
                # Not a persistent rdim, whose whole rdim in0[tile_x, :] would
                # be the view's, shorter than the kernel's.
                if self.coordinate(TILE_NAMES[axis]) == ":":
                    continue
                current = extents.get(axis, self.extents[axis])
                if bound > 0 and V.graph.sizevars.statically_known_lt(bound, current):
                    extents[axis] = bound
        return extents

    def index_tensor_expr(self, index: sympy.Expr, axes: Sequence[str]) -> str:
        """`index` as a tensor expression over the tiles of `axes`, in the
        printer's order. The CuTe backend moves a flat gather's lane last in
        such a sum where the reordering keeps each add's dtype and value
        (flat_gather_lane.reassociate_flat_gather_lanes(): a narrower prefix
        only when it proves that the prefix cannot wrap); a sum it cannot
        bound, such as a prefix holding a loaded value, keeps this order."""
        indirect = self.indirect_vars(index)
        values = OrderedSet(indirect)
        symbols = OrderedSet(self.symbols[axis] for axis in axes)
        if index.free_symbols - symbols - values:
            raise NotImplementedError(f"Unsupported Helion index: {index}")
        scope = [axis for axis in self.axes if axis in axes]
        # tile.index is int32; widen it if any subexpression could overflow. One
        # that reads a value with tiles is int64 already
        # (HelionCSEProxy.indirect_indexing()): x.gather(1, i) reads x at
        # tmp1 + 100*(tile_x.index // 10). A 0-d value does not promote an int32
        # tensor, so an index that reads one always widens: in
        # ((tile_x.index + 4*tmp0) % 100) with tmp0 = 2**29, the sum would wrap.
        ranges = self.value_ranges(axes)
        # The terms without a value are summed in int32 before the value's term
        # joins: bound their sum too.
        rest = index.xreplace(dict.fromkeys(values, sympy.Integer(0)))
        bounds = [
            bound_sympy(term, ranges)
            for term in (rest, *sympy.preorder_traversal(index))
            if not term.free_symbols & values
        ]
        widen = any(not (b.lower >= -(2**31) and b.upper < 2**31) for b in bounds)
        widen |= any(not tile_axes(var.shape) for var in indirect.values())
        # Int32 terms add modulo 2**32, so a partial sum that wraps is undone
        # by the terms after it, unless an int64 value's term joins in
        # between: x - 2**31 - 8*((y + 1) // 2) + 16*tmp0 + 64*((y + 4) // 3)
        # fits int32, yet -2**31 - 8 wraps before 16*tmp0 promotes it. Widen
        # where a sum that holds a value, at any depth (a ModularIndexing's
        # dividend too), has terms without one some partial sum of which, in
        # some order, could leave int32 (their negative lower bounds summing
        # below -2**31, or their positive upper bounds to 2**31 or more): then
        # no order wraps, the printer's nor the CuTe backend's reassociated
        # one, which sums the terms other than the lane before the lane joins.
        if values and not widen:
            for add in sympy.preorder_traversal(index):
                if not isinstance(add, sympy.Add) or not add.free_symbols & values:
                    continue
                term_bounds = [
                    bound_sympy(term, ranges)
                    for term in add.args
                    if not term.free_symbols & values
                ]
                if not (
                    sum(min(bound.lower, 0) for bound in term_bounds) >= -(2**31)
                    and sum(max(bound.upper, 0) for bound in term_bounds) < 2**31
                ):
                    widen = True
                    break
        suffix = ".to(torch.int64)" if widen else ""
        # A value read as an index broadcasts like a tile index: in
        # F.embedding(i, w).t(), over [tile_y, tile_x], tmp1 of tmp0 =
        # in0[tile_x] indexes w at
        #     in1[tile_y.index.reshape([tile_y, 1]) + 64*tmp1]
        # where the value is [tile_x] beside [tile_y, 1]. (A gather whose
        # value's tiles come first is a view instead, in1[tmp1, tile_r] or
        # in1[tmp1, :], gather_subscript().)
        shape = self.value_shape(scope)

        def written(*, full_rank: bool) -> dict[sympy.Symbol, sympy.Symbol]:
            terms = {
                self.symbols[axis]: self.index_tensor(axis, scope, full_rank=full_rank)
                + suffix
                for axis in axes
            }
            for symbol, var in indirect.items():
                terms[symbol] = self.align(var, shape, full_rank=full_rank)
            return {symbol: sympy.Symbol(term) for symbol, term in terms.items()}

        terms = written(full_rank=False)
        # In CuTe and Metal each thread computes the address of its own element,
        # and no operand is placed.
        if helion_config.backend == "triton":
            term_axes: dict[sympy.Symbol, Collection[str]] = {
                terms[self.symbols[axis]]: [axis] for axis in axes
            }
            for symbol, var in indirect.items():
                term_axes[terms[symbol]] = tile_axes(var.shape)
            if misplaces_a_term(index.xreplace(terms), term_axes, scope):
                # An operand of the full rank is not placed. The terms without a
                # 1 keep their shape: they lie on the last axes.
                terms = written(full_rank=True)
        expr = HelionPrinter().doprint(index.xreplace(terms), simplify=False)
        # Broadcast to the tiles of `axes` the index skips, e.g. those of a store's
        # value or a load's mask: (tile_x.index // 2).expand(tile_y, tile_x), or
        # hl.full([tile_x], 0, dtype=torch.int32) for the index 0.
        if OrderedSet(self.index_axes(index)) >= OrderedSet(scope):
            return expr
        tiles = self.dims_code(TILE_NAMES[axis] for axis in scope)
        if not index.free_symbols:
            dtype = torch.int64 if widen else torch.int32
            return f"hl.full([{tiles}], {expr}, dtype={dtype})"
        return f"({expr}).expand({tiles})"

    def value_ranges(self, axes: Iterable[str]) -> dict[sympy.Symbol, ValueRanges]:
        """The range of each tile of `axes`' index, 0 to its extent - 1, as
        bound_sympy() takes it."""
        return {
            cast("sympy.Symbol", self.symbols[axis]): ValueRanges(
                0, self.extents[axis] - 1
            )
            for axis in axes
        }

    def proven_choice(self, condition: object, a: object, b: object) -> object | None:
        """The operand torch.where(condition, a, b) takes on every lane when the
        tiles' ranges prove `condition` (proven()), if it is a value of the
        where's dtype and shape; else None. Within a cat's segment
        (pointwise_segment()) the select of the parts,
            tmp25 = torch.where(tmp4, tmp7, tmp24)
        with tmp4 = tile_x.index + 60 < 60, false on every lane of the second
        segment, is the second part's value tmp24, with no select."""
        if not isinstance(condition, CSEVariable):
            return None
        truth = self.proven(condition)
        if truth is None:
            return None
        chosen, other = (a, b) if truth else (b, a)
        if not isinstance(chosen, CSEVariable) or self.is_number(chosen):
            return None
        shapes = {
            tuple(value.shape or ())
            for value in (condition, chosen, other)
            if isinstance(value, CSEVariable) and not self.is_number(value)
        }
        widest = max(shapes, key=len)
        if tuple(chosen.shape or ()) != widest or not all(
            set(tile_axes(shape)) <= set(tile_axes(widest)) for shape in shapes
        ):
            return None
        if isinstance(other, CSEVariable) and other.dtype != chosen.dtype:
            return None
        return chosen

    def proven(
        self, condition: CSEVariable, *, segment: tuple[int, int] | None = None
    ) -> bool | None:
        """Whether the tiles' ranges make `condition` true on every lane (True)
        or false (False), from the comparisons note_predicate() kept of it;
        None if they do neither or it kept none. Inductor's value ranges of the
        variable would not do: they ignore an integer cast's wrap, so the
        condition int8(tile_x.index) < 0 over tiles of 128 to 255 has the
        ranges [False, False], where every lane is true."""
        relations = self.predicates.get(condition.name)
        if not relations:
            return None
        ranges = self.value_ranges(self.symbols)
        if segment is not None:
            lo, hi = segment
            ranges[self.symbols["r0_"]] = ValueRanges(lo, hi - 1)
        known = V.graph.sizevars
        truths = []
        for relation in relations:
            lhs, rhs, strict = as_less(relation)
            # lhs - rhs, against 0
            bound = bound_sympy(sympy.Add(lhs, sympy.Mul(-1, rhs)), ranges)
            low, high = bound.lower, bound.upper
            if strict:
                truth = (
                    known.statically_known_lt(high, 0),
                    known.statically_known_geq(low, 0),
                )
            else:
                truth = (
                    known.statically_known_leq(high, 0),
                    known.statically_known_gt(low, 0),
                )
            truths.append(True if truth[0] else False if truth[1] else None)
        if False in truths:
            return False
        return True if all(truths) else None

    def in_range(self, buffer: IRNode, index: sympy.Expr) -> bool:
        """Whether a direct `index` is within `buffer`'s storage on every lane."""
        bound = bound_sympy(index, self.value_ranges(self.symbols))
        return stays_in_storage(buffer, bound.lower, bound.upper)

    def load_mask(
        self, axes: Sequence[str], unproven: bool
    ) -> tuple[CSEVariable | None, OrderedSet[str]]:
        """The extra_mask of a load over `axes`, and its axes: the masks that are
        0-d or over any of those axes, or all of them for a load whose address
        is not proven in range. A mask over other axes only cannot move a direct
        load's address and is left to masked(), but an indirect one's can be out
        of range on the lanes a mask turns off, even at one address for all of
        them, as for _unsafe_masked_index(x, mask, [i.expand(64)], 0.0), and so
        can a direct one: [torch.full((64,), 2**40)] reads x at 2**40."""
        load_axes = OrderedSet(axes)
        guards = []
        guard_axes: OrderedSet[str] = OrderedSet()
        for mask in self.load_masks:
            mask_axes = OrderedSet(tile_axes(mask.shape))
            if unproven or not mask_axes or mask_axes & load_axes:
                guards.append(mask)
                guard_axes |= mask_axes
        if not guards:
            return None, guard_axes
        result = guards[0]
        for guard in guards[1:]:
            result = V.ops.logical_and(result, guard)
        return result, guard_axes

    def masked(
        self,
        mask: CSEVariable,
        body: Callable[[], CSEVariable],
        other: bool | float,
    ) -> CSEVariable:
        """body() where `mask` is true, else `other`; body() alone when the
        tiles' ranges prove `mask` true (proven()), as for the tile_x.index < 100
        of (torch.cat([x, y], -1) * 2)[:, :50] over tiles of x < 50 only,
        where the masked load
            tmp4 = tmp0 < tmp3
            tmp5 = hl.load(in0, [100*tile_y.index.reshape([tile_y, 1])
                + (tile_x.index)], extra_mask=tmp4)
            tmp6 = 0.0
            tmp7 = torch.where(tmp4, tmp5, tmp6)
        becomes tmp5 = in0[tile_y, tile_x], with no where."""
        truth = self.proven(mask)
        if truth is True:
            return body()
        if truth is False and self.reduce_segments:
            # Use the dtype of the probe's masked body. Emitting the dead
            # b[r - 384] in a's segment would pass b twice, both flat and
            # as the tile b[tile_x, :] of its own segment.
            if (dtype := self.masked_dtypes.get(self.masked_calls[-1])) is not None:
                return V.ops.constant(other, dtype)
        self.load_masks.append(mask)
        try:
            result = body()
        finally:
            self.load_masks.pop()
        if result.dtype is None:
            raise AssertionError(f"expected a dtype for masked value {result}")
        if self.persistent_reduction and self.segment is None:
            self.masked_dtypes[self.masked_calls[-1]] = result.dtype
        if truth is False:
            # Proven false, as cat's mask for the sink over those tiles: the
            # value is `other`, and Helion drops the body's unused loads.
            return V.ops.constant(other, result.dtype)
        selected = V.ops.where(mask, result, V.ops.constant(other, result.dtype))
        # A masked 16-bit load whose `other` (a cat's 0.0) the 16-bit dtype
        # holds selects 16-bit values (exact_binade_sums()).
        half = self.upcast_loads.get(result.name)
        if (
            half is not None
            and isinstance(selected, CSEVariable)
            and float(torch.tensor(float(other), dtype=half)) == float(other)
        ):
            self.upcast_loads[selected.name] = half
        return selected

    def check_bounds(
        self, expr: sympy.Expr, size: sympy.Expr, lower: bool, upper: bool
    ) -> None:
        # Triton checks x.gather(1, i) with an i of unknown range by
        #     tl.device_assert((0 <= tmp4) & (tmp4 < 100), "index out of bounds: ...")
        # Helion kernels do not check an index per lane, so such a kernel fails with
        # "Unsupported: check_bounds" (HelionScheduling). Raising here, inside
        # the node's codegen, would log "Error in codegen" before the error.
        self.needs_bounds_check |= lower or upper

    def bucketize(
        self,
        values: CSEVariable,
        boundaries: tuple[str, sympy.Expr, sympy.Expr, sympy.Expr],
        boundary_indices: CSEVariable | int,
        indexing_dtype: torch.dtype,
        right: bool,
        sorter: tuple[str, sympy.Expr] | None = None,
        sorter_indices: CSEVariable | None = None,
    ) -> CSEVariable:
        """Inline the search at the point where Inductor wants its result.

        For searchsorted(b[:, 1::2], x) with b of shape [Y, 10]:
            tmp0 = in0[tile_y, tile_x]
            tmp1 = (1 + 10*tile_y.index).to(torch.int64)
            tmp2 = tmp1.reshape([tile_y, 1])
            tmp3 = binary_search(tmp0, in1, 5, 2, tmp2, False, torch.int64)
        The base includes the slice offset; each probe adds twice its index
        into the flat storage, not into the already strided slice.

        A kernel can also compute the padding of z = searchsorted(b, x), where b has no
        row. For F.pad(z, (0, 0, 1, 3)), beside the same pad of z.t(), and b [16, 31]:
            tmp5 = tmp2 & tmp4                               # a row of z
            tmp7 = ((-31) + 31*tile_y.index).to(torch.int64)
            tmp8 = torch.where(tmp5, tmp7, tmp1)             # tmp1 = 0
            tmp9 = tmp8.reshape([tile_y, 1])
            tmp10 = binary_search(tmp6, in1, 31, 1, tmp9, False, torch.int64)
        With tmp7 as the base the search would probe addresses outside of b. Nobody
        reads what it finds there, but far from b the load fails: "CUDA error: an
        illegal memory access was encountered".
        """
        assert sorter is None and sorter_indices is None
        # Use the view's storage span, including its offset. If b is a
        # one-element slice of [1, 2, 3], b.as_strided((3,), (1,)) needs
        # three elements. Passing b itself makes hl.load(b, [mid]) broadcast
        # b[0] for every probe and places 1.5 at 3 instead of 1.
        name, length, size, stride = boundaries
        buffer = V.graph.get_buffer(name)
        arg = self.tensor_arg(self.view(buffer, [size], [sympy.S.One], sympy.S.Zero))
        values = self.as_tensor(values)
        shape = values.shape
        if isinstance(boundary_indices, CSEVariable) and length != 0:
            mask, _ = self.load_mask(tile_axes(boundary_indices.shape), unproven=False)
            if mask is not None:
                assert boundary_indices.dtype is not None
                start = V.ops.constant(0, boundary_indices.dtype)
                boundary_indices = V.ops.where(mask, boundary_indices, start)
            values, boundary_indices = self.align_args((values, boundary_indices))
            shape = self.value_shape(
                [*tile_axes(values.shape), *tile_axes(boundary_indices.shape)]
            )
        self.extra_imports.add(
            "from helion.inductor.codegen.bucketize import binary_search"
        )
        queries = math.prod(int(self.extents[axis]) for axis in tile_axes(shape))
        ahead = search_lookahead(buffer.get_layout().device, queries)
        option = ", lookahead=True" if ahead else ""
        return self.cse.generate(
            self.compute,
            f"binary_search({values}, {arg.ref}, {length}, {stride}, "
            f"{boundary_indices}, {right}, {indexing_dtype}{option})",
            bounds=ValueRanges(0, length),
            dtype=indexing_dtype,
            shape=shape,
        )

    def rand(self, seed: CSEVariable, offset: CSEVariable) -> str:
        """Inductor's ops.rand: Triton's tl.rand(seed, offset.to(tl.uint32)), a
        uniform float32 from the first word of Philox(seed) at the counter
        (offset, 0, 0, 0), where offset is the element's flat index in int32.
        hl.rand with explicit offsets draws the same numbers:
            tmp0 = in0[()]                          # seeds[i] (ops.load_seed)
            tmp1 = (tile_x.index).to(torch.int32)   # offset
            tmp2 = hl.rand([], seed=tmp0, offsets=tmp1.to(torch.int64) & 0xFFFFFFFF)
        Its counter is the offset's low and high 32 bits. Past 2**31 elements the
        int32 offset wraps negative, whose high word would be 0xFFFFFFFF in
        hl.rand(..., offsets=tmp1.to(torch.int64)) but is 0 in Triton's uint32:
        the elements from 2**31 on would get other numbers than Inductor's."""
        self.uses_rand = True
        return (
            f"hl.rand([], seed={seed}, offsets={offset}.to(torch.int64) & 0xFFFFFFFF)"
        )

    def randn(self, seed: CSEVariable, offset: CSEVariable) -> str:
        self.extra_imports.add("from helion.inductor.codegen.rng import randn")
        return f"randn({seed}, {offset})"

    def randint64(
        self,
        seed: CSEVariable,
        offset: CSEVariable,
        low: CSEVariable,
        high: CSEVariable,
    ) -> str:
        """Inductor's ops.randint64, which has no Helion op: the integers in
        [low, high) that triton_helpers.randint64 draws, from the call of a
        helper that Helion inlines (rng.randint64()), as for
        torch.randint(0, 44100, (4, 4), device="cuda"):
            tmp0 = in0[()]                          # seeds[i] (ops.load_seed)
            tmp1 = (tile_x.index).to(torch.int32)   # offset
            tmp4 = randint64(tmp0, tmp1, 0, 44100)
        with the helper imported by the kernel's module. The bounds are
        Inductor's index_expr constants; a range past 2**31 integers, whose
        remainder the helper's int64 math would overflow, or bounds that are
        not constants, fail the compile with "Unsupported: randint64"."""
        bounds = [self.symbolic.get(str(value)) for value in (low, high)]
        lo, hi = (int(b) if isinstance(b, sympy.Integer) else None for b in bounds)
        if lo is None or hi is None or not 0 < hi - lo <= 2**31:
            # HelionScheduling fails the kernel with "Unsupported: randint64"
            # once it is emitted, as for check_bounds(): raising here, inside
            # the node's codegen, would log "Error in codegen" before the error.
            self.unsupported_ops.add("randint64")
            return "0"
        self.extra_imports.add("from helion.inductor.codegen.rng import randint64")
        return f"randint64({seed}, {offset}, {lo}, {hi})"

    def reduction_accumulator(
        self, reduction_type: str, src_dtype: torch.dtype, dtype: torch.dtype
    ) -> CSEVariable:
        """An accumulator of `dtype` that starts at `reduction_type`'s initial
        value for `src_dtype`, e.g. -inf for max."""
        init = Reduction.default_accumulator(
            reduction_type, accumulator_dtype(src_dtype)
        )
        if not isinstance(init, (bool, float, int)):
            raise AssertionError(f"expected one initial value, got {init}")
        return self.accumulator(init, dtype)

    def accumulator(self, init: bool | float, dtype: torch.dtype) -> CSEVariable:
        tiles = tuple(TILE_NAMES[axis] for axis in self.outer_axes)
        name = f"acc{self.accumulator_count or ''}"
        self.accumulator_count += 1
        acc = CSEVariable(name, ValueRanges.unknown(), dtype, tiles)
        self.outer_vars.add(acc)
        shape = self.dims_code(tiles)
        if init == 0 and dtype != torch.bool:
            self.body.writeline(f"{acc} = hl.zeros([{shape}], dtype={dtype})")
        else:
            value = constant_repr(init)
            self.body.writeline(f"{acc} = hl.full([{shape}], {value}, dtype={dtype})")
        return acc

    def dot(
        self, lhs: CSEVariable, rhs: CSEVariable, rounded: torch.dtype | None
    ) -> CSEVariable:
        """`lhs @ rhs`, whose product is rounded to `rounded` (dot_reduction())
        before anything else reads it."""
        batch = ["z0_"] if "z0_" in self.numels else []
        if self.swap_dot_inputs:
            lhs, rhs = rhs, lhs
        lhs = self.dot_operand(lhs, [*batch, "y", "r0_"])
        rhs = self.dot_operand(rhs, [*batch, "r0_", "x"])
        self.has_fp32_dot |= torch.float32 in (lhs.dtype, rhs.dtype)
        for dtype in (lhs.dtype, rhs.dtype):
            if dtype is torch.bfloat16 or dtype is torch.float16:
                self.half_dot_dtypes.add(dtype)
        if self.persistent_reduction and lhs.dtype == rhs.dtype == rounded:
            # K in one block: one matmul of the whole rows, which accumulates in
            # fp32 and rounds once, as the store of an accumulator would:
            #     tmp2 = torch.bmm(tmp0, tmp1)
            #     out0[tile_z, tile_y, tile_x] = tmp2
            # rather than
            #     acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
            #     acc = torch.baddbmm(acc, tmp0, tmp1)
            #     out0[tile_z, tile_y, tile_x] = acc.to(torch.bfloat16)
            # Both round the fp32 sum once, so the first gives the same result
            # and leaves the backend a plain matmul, which its matmul path can
            # take as it stands. A product read in fp32 (rounded is None), as
            # by torch.mm(a, b, out_dtype=torch.float32), keeps the
            # accumulator: torch.mm of bf16 tiles would round it to bf16.
            op = "bmm" if batch else "mm"
            tiles = tuple(TILE_NAMES[axis] for axis in self.outer_axes)
            line = f"torch.{op}({lhs}, {rhs})"
            return self.cse.generate(self.compute, line, dtype=rounded, shape=tiles)
        # Each dot has its own accumulator, so horizontally fused dots stay apart.
        acc = self.accumulator(0, torch.float32)
        op = "baddbmm" if batch else "addmm"
        self.compute.writeline(f"{acc} = torch.{op}({acc}, {lhs}, {rhs})")
        self.dot_results.add(acc)
        return acc

    def dot_operand(self, value: CSEVariable, axes: Sequence[str]) -> CSEVariable:
        """`value` as the matrix tile over `axes`: without other axes, which have one
        element, and expanded to those it lacks. x @ torch.ones(72, 136) multiplies by
        a constant, and with its 0-d tensor (HelionCSEProxy.dot()),
        tmp2 = hl.full([], tmp1, ...) of tmp1 = 1.0, torch.addmm(acc, tmp0, tmp2)
        fails with "b must be 2D"."""
        tiles = tuple(TILE_NAMES[axis] for axis in axes)
        # An x of one row, in x @ (v - v.mean(-1, keepdim=True)).mT, leaves the axis of
        # that row in the mean, which this kernel computes as well:
        #     acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        # torch.amax takes its one element, also from a tile that is longer. Helion
        # refuses tmp6.reshape([tile_z, tile_r, tile_x]): it traces the block of tile_y
        # with a size of its own.
        for axis in tile_axes(value.shape):
            if axis not in axes and self.extents[axis] == 1:
                assert value.dtype is not None
                tile = TILE_NAMES[axis]
                value = self.cse.generate(
                    self.compute,
                    reduce_call("amax", value, tile, value.dtype),
                    dtype=value.dtype,
                    shape=tuple(dim for dim in value.shape or () if dim != tile),
                )
        if tuple(value.shape or ()) == tiles:
            return value
        line = f"{self.align(value, tiles)}.expand({self.dims_code(tiles)})"
        return self.cse.generate(self.compute, line, dtype=value.dtype, shape=tiles)

    def reduction(
        self,
        dtype: torch.dtype,
        src_dtype: torch.dtype,
        reduction_type: ReductionType,
        value: CSEVariable | tuple[CSEVariable, ...],
    ) -> CSEVariable | tuple[CSEVariable, ...]:
        if reduction_type == "dot":
            return value
        if reduction_type not in REDUCTIONS:
            raise AssertionError(f"Helion kernels do not support {reduction_type}")
        value = (
            tuple(self.as_tensor(v) for v in value)
            if isinstance(value, tuple)
            else self.as_tensor(value)
        )
        if isinstance(value, tuple) and reduction_type not in (
            "welford_combine",
            "online_softmax_reduce",
        ):
            assert self.reduce_segments, f"expected one value to reduce, got {value}"

        def upcast(value: CSEVariable) -> CSEVariable:
            if value.dtype is None or accumulator_dtype(value.dtype) == value.dtype:
                return value
            line = f"{value}.to(torch.float32)"
            return self.cse.generate(
                self.compute, line, dtype=torch.float32, shape=value.shape
            )

        # As in Triton, a reduction of a value already reduced reuses its result:
        # the mean and m2 of torch.var_mean(x, -1) are two buffers, whose nodes
        # each reduce x with welford_reduce. Without the reuse, the second node
        # writes three more accumulators, acc3 to acc5, which recompute the
        # mean, m2 and weight.
        cache_key = (src_dtype, reduction_type, value)
        if cache_key in self.cse.reduction_cache:
            return self.cse.reduction_cache[cache_key]
        parts = value if isinstance(value, tuple) else (value,)
        acc_dtype = accumulator_dtype(dtype)
        if (
            self.segment is None
            and not self.reduce_segments
            and not (self.keeps_reductions and self.persistent_reduction)
            and reduction_type != "welford_combine"
            and (
                self.runs is None
                or (self.persistent_reduction and reduction_type in REDUCTION_FUNCTIONS)
            )
            and not any("r0_" in tile_axes(part.shape) for part in parts)
        ):
            result = self.reduce_one_value(
                reduction_type, [upcast(part) for part in parts], acc_dtype
            )
            if not self.persistent_reduction:
                result = (
                    tuple(map(self.behind_loop, result))
                    if isinstance(result, tuple)
                    else self.behind_loop(result)
                )
            self.cse.reduction_cache[cache_key] = cast("Any", result)
            return result
        self.reduces_rdim = True
        # A sum or Welford mean of 16-bit values is exact within a binade in
        # any order (exact_binade_sums()); a Welford reduction's centered
        # squares then are 0 over a constant rdim, whose mean is exact. Any
        # other value, and any other reduction whose rounding depends on the
        # order of its terms, may round differently in another order
        # (rdim_reads_sum_exactly()).
        if reduction_type in ("sum", "welford_reduce"):
            self.rdim_sums_exact &= all(
                self.exact_binade_sums(v)
                for v in (value if isinstance(value, tuple) else (value,))
            )
        elif reduction_type not in ("max", "min", "argmax", "argmin", "any"):
            self.rdim_sums_exact = False
        self.reduces_tuples |= isinstance(value, tuple) and not self.reduce_segments
        self.reduces_broadcast |= not any(
            tuple(tile_axes(part.shape)) == self.axes for part in parts
        )
        values = [self.over_tile_r(upcast(part)) for part in parts]
        if reduction_type in ARG_REDUCTIONS:
            result = self.arg_reduce(reduction_type, values[0], src_dtype)
        elif reduction_type in ("welford_reduce", "welford_combine"):
            result = self.welford(reduction_type, values, acc_dtype)
        elif reduction_type == "online_softmax_reduce":
            result = self.online_softmax_reduce(values, acc_dtype)
        elif self.persistent_reduction:
            # The row is one block, whose reduction is the result,
            #     tmp1 = torch.sum(tmp0, -1)
            # rather than acc = hl.zeros([tile_x], ...) and acc = acc + tmp1.
            fn = REDUCTION_FUNCTIONS[reduction_type]
            result = self.reduce_parts(fn, values, acc_dtype)
            if self.runs is not None:
                result = self.reduce_runs(fn, result)
        else:
            acc = self.reduction_accumulator(reduction_type, src_dtype, acc_dtype)
            fn = REDUCTION_FUNCTIONS[reduction_type]
            part, _ = self.reduce_block(fn, values[0], acc_dtype)
            block = {
                "sum": f"{acc} + {part}",
                "prod": f"{acc} * {part}",
                "max": f"torch.maximum({acc}, {part})",
                "min": f"torch.minimum({acc}, {part})",
                "any": f"{acc} | {part}",
            }[reduction_type]
            self.compute.writeline(f"{acc} = {block}")
            result = acc if self.runs is None else self.reduce_runs(fn, acc)
        self.cse.reduction_cache[cache_key] = cast("Any", result)
        return result

    def reduce_one_value(
        self, reduction_type: str, values: Sequence[CSEVariable], dtype: torch.dtype
    ) -> CSEVariable | tuple[CSEVariable, ...]:
        """The reduction of an rdim that holds one value n times, computed from that
        value. For x.expand(64, 128).sum(-1), x [64, 1]:
            tmp1 = tmp0 * 128.0
            tmp2 = tmp1 + 0.0
        The second line makes 0.0 of -0.0, as a sum does. As a reduction,
            tmp1 = tmp0.reshape([tile_x, 1]).expand(tile_x, rdim)
            tmp2 = torch.sum(tmp1, -1)
        the CuTe backend would need to establish the replication of the
        expanded input and preserve its reduction lanes."""
        ops = V.ops
        value, *weight = values
        axes = tile_axes(value.shape)
        n = math.prod(
            int(self.extents[axis])
            for axis in ("q_", "r0_")
            if axis in self.extents and axis not in axes
        )
        if reduction_type in ("max", "min", "any") or dtype == torch.bool:
            result = value
        elif reduction_type in ARG_REDUCTIONS:
            # The first of n equal values, as for a row of NaN
            return ops.constant(0, torch.int64)
        elif reduction_type == "prod":
            # By squaring: for n = 5, tmp1 = tmp0 * tmp0, tmp2 = tmp1 * tmp1 and
            # tmp3 = tmp0 * tmp2. Its rounding error has the bound of a product of n
            # factors, and pow()'s has not.
            square = ops.to_dtype(value, dtype)
            factors = []
            while n:
                if n & 1:
                    factors.append(square)
                n >>= 1
                if n:
                    square = ops.mul(square, square)
            result = functools.reduce(ops.mul, factors)
        elif reduction_type == "sum":
            value = ops.to_dtype(value, dtype)
            if dtype.is_floating_point:
                result = ops.add(
                    ops.mul(value, ops.constant(float(n), dtype)),
                    ops.constant(0.0, dtype),
                )
            else:
                # The count wraps as the sum does: x.expand(4, 2**33) in int32
                info = torch.iinfo(dtype)
                wrapped = (n - info.min) % 2**info.bits + info.min
                result = ops.mul(value, ops.constant(wrapped, dtype))
        else:
            count = ops.constant(float(n), dtype)
            # 0, or NaN for a value that is not finite, as inf - inf in eager
            zero = ops.sub(value, value)
            if reduction_type == "welford_reduce":
                return ops.add(value, ops.constant(0.0, dtype)), zero, count
            assert reduction_type == "online_softmax_reduce"
            total = ops.add(zero, count)
            return value, ops.mul(weight[0], total) if weight else total
        if "q_" in axes:
            result = self.reduce_runs(REDUCTION_FUNCTIONS[reduction_type], result)
        return result

    def behind_loop(self, value: CSEVariable) -> CSEVariable:
        """`value`, the same in every block of the loop over tile_r, for the code
        behind the loop:
            acc = hl.zeros([tile_x], dtype=torch.float32)
            for tile_r in hl.tile(4096):
                ...
                acc = tmp3"""
        value = self.dot_operand(self.as_tensor(value), self.outer_axes)
        assert value.dtype is not None
        acc = self.accumulator(False, value.dtype)
        self.compute.writeline(f"{acc} = {value}")
        return acc

    def reduce_parts(
        self, fn: str, values: Sequence[CSEVariable], dtype: torch.dtype
    ) -> CSEVariable:
        """torch.<fn> of a block over tile_r, or of the parts of a segmented
        rdim together:
            tmp4 = tmp0 + tmp2                 # a and b, [tile_x, tile_r]
            tmp5 = torch.sum(tmp4, -1)
        Each torch.sum over an rdim is a reduction across its threads. With
        torch.sum(tmp0, -1) + torch.sum(tmp2, -1) a LayerNorm over four parts
        would take eight of them, where one over the whole rdim takes two."""

        def combined(parts: Sequence[CSEVariable]) -> CSEVariable:
            if len(parts) == 1:
                return parts[0]
            # In pairs, (a + b) + (c + d). torch.maximum(a, b) propagates a
            # NaN of either part, unlike torch.where(a > b, a, b).
            half = len(parts) // 2
            op = {
                "sum": V.ops.add,
                "prod": V.ops.mul,
                "amax": V.ops.maximum,
                "amin": V.ops.minimum,
                "any": V.ops.logical_or,
            }[fn]
            return op(combined(parts[:half]), combined(parts[half:]))

        return self.reduce_block_value(fn, combined(values), dtype)

    def reduce_runs(self, fn: str, part: CSEVariable) -> CSEVariable:
        """torch.<fn> over tile_q of `part`, the partials of the runs of each
        element in a kernel whose runs are a tile (rdim_runs()): of a
        persistent reduction's block, or after the loop over tile_r of its
        accumulator, as tmp4 = torch.sum(acc, -1) of acc [tile_x, tile_q].
        Integer sums and products keep the partials' dtype, as in
        reduce_block()."""
        assert part.dtype is not None
        shape = tuple(dim for dim in part.shape or () if str(dim) != "tile_q")
        line = reduce_call(fn, part, "tile_q", part.dtype)
        buffer = self.compute if self.persistent_reduction else self.stores
        result = self.cse.generate(buffer, line, dtype=part.dtype, shape=shape)
        if not self.persistent_reduction:
            # Read after the loop, as the accumulator is (accumulator()).
            self.outer_vars.add(result)
        return result

    def over_tile_r(self, value: CSEVariable) -> CSEVariable:
        """`value`, broadcast over tile_r if it has no tile_r, so that each block
        reduces one copy per lane: tmp1 = tmp0.reshape([tile_x, 1]).expand(tile_x,
        tile_r). That is left for values that reduce_one_value() does not take: in a
        loop over runs, in a segment, and in a kernel that keeps its reductions. Adding
        hl.zeros([tile_x, tile_r]) instead would turn a maximum of -0.0 into 0.0. With
        the runs a tile (rdim_runs()), over tile_q too, where it varies not by run: the
        sum of
        w[None].expand(4, 16, 100) over N and W counts each of the 4 copies,
        which reduce_runs() then sums."""
        dims = [str(dim) for dim in value.shape or ()]
        if "tile_r" in dims and (self.runs is None or "tile_q" in dims):
            return value
        axes = tile_axes(value.shape)
        runs = ["q_"] if self.runs is not None else []
        shape = self.value_shape([*axes, *runs, "r0_"])
        line = f"{self.align(value, shape)}.expand({self.dims_code(shape)})"
        return self.cse.generate(self.compute, line, dtype=value.dtype, shape=shape)

    def reduce_block(
        self, fn: str, value: CSEVariable, dtype: torch.dtype
    ) -> tuple[str, TileShape]:
        """torch.<fn> of a block of `value` over tile_r, e.g. torch.sum(tmp0, -1),
        for an accumulator of `dtype`, and its shape."""
        # Reduce tile_r wherever the axis order puts it: last without a dot or an
        # outer reduction, before tile_x in an outer reduction (torch.sum(tmp0,
        # -2) of in0[tile_y, tile_r, tile_x]) and before the dot's columns in a
        # matmul's K loop (dot_axes()), as in (a @ b, (a[:, :, None] *
        # b[None]).sum(1)):
        #     acc = torch.addmm(acc, tmp0, tmp1)
        #     tmp3 = tmp2 * tmp1                     # [tile_y, tile_r, tile_x]
        #     acc1 = acc1 + torch.sum(tmp3, -2)
        # A sum over -1 there reduces tile_x: "Shape mismatch between [u0, u1] and
        # [u0, u2]". The result is aligned to the accumulator, e.g. (tile_y, 1).
        dims = [str(dim) for dim in value.shape or ()]
        kept = [TILE_AXES[dim] for dim in dims if dim not in ("tile_r", "1")]
        if self.fold is not None and fn == "sum":
            # The matrix values were 16-bit but the partial sums are
            # FP32. With 256 partials of 0.1 and 32 reduction threads,
            # torch.sum(tmp0, -1) chains eight per thread and misses the
            # rounded 25.6 by one ULP. Widen only the final reduction.
            axis = dims.index("tile_r") - len(dims)
            part = f"torch.sum({value}.to(torch.float64), {axis}).to(torch.float32)"
        else:
            part = reduce_call(fn, value, "tile_r", dtype)
        aligned = scope_shape(kept, self.outer_axes)
        if aligned != self.value_shape(kept):
            part = f"{part}.reshape([{self.dims_code(aligned)}])"
        return part, aligned

    def reduce_block_value(
        self, fn: str, value: CSEVariable, dtype: torch.dtype
    ) -> CSEVariable:
        """reduce_block() as a value, for a combine written with V.ops."""
        line, shape = self.reduce_block(fn, value, dtype)
        return self.cse.generate(self.compute, line, dtype=dtype, shape=shape)

    def arg_reduce(
        self, reduction_type: str, value: CSEVariable, src_dtype: torch.dtype
    ) -> CSEVariable:
        """The first index of the max (argmax) or min (argmin) of x over tile_r, as
        torch.argmax gives it: a NaN is both the max and the min. Each element becomes
        one integer, its rank above its index, and the smallest one holds the first
        index of the max. Of a bf16 x whose rdim has at most 65536 elements:
            tmp1 = (tile_r.index).to(torch.int32)
            ...
            tmp10 = tmp9 + tmp1                       # arg_rank() + index
            tmp11 = torch.amin(tmp10, -1)
            tmp13 = tmp11 & tmp12                     # 0xffff
        A max and a search for the first element equal to it would pass over the rdim
        twice, and might compute x with other bits in each pass (KNOWN_GAPS.md,
        inductor-value-compared-with-its-own-max). They remain where an int64 has no
        room for both numbers (arg_reduce_wide())."""
        ops = V.ops
        fits = functools.partial(
            V.graph.sizevars.statically_known_leq, self.numels["r0_"]
        )
        if not ranks_beside_index(src_dtype) or not fits(2**32):
            return self.arg_reduce_wide(
                reduction_type, value, accumulator_dtype(src_dtype)
            )
        # (eager reduces no uint16, whose rank takes more than half an int32)
        narrow = src_dtype.itemsize <= 2 and src_dtype != torch.uint16 and fits(2**16)
        dtype, low = (torch.int32, 2**16 - 1) if narrow else (torch.int64, 2**32 - 1)
        index = ops.index_expr(self.symbols["r0_"], dtype)
        rank = self.arg_rank(value, src_dtype, dtype, reduction_type)
        first = self.reduce_block_value("amin", ops.add(rank, index), dtype)

        def index_of(key: CSEVariable) -> CSEVariable:
            return ops.to_dtype(
                ops.bitwise_and(key, ops.constant(low, dtype)), torch.int64
            )

        if self.persistent_reduction:
            return index_of(first)
        acc = self.accumulator(torch.iinfo(dtype).max, dtype)
        acc_index = self.accumulator(0, torch.int64)
        first = ops.minimum(acc, first)
        first_index = index_of(first)
        self.compute.writeline(f"{acc} = {first}")
        self.compute.writeline(f"{acc_index} = {first_index}")
        return acc_index

    def arg_rank(
        self,
        value: CSEVariable,
        src_dtype: torch.dtype,
        dtype: torch.dtype,
        reduction_type: str,
    ) -> CSEVariable:
        """An integer of `dtype`, int32 or int64, for each element of x: the smaller, the
        earlier the element comes for `reduction_type`, and 0 in its lower half. Of a
        bf16 x in an int32, for an argmax:
            tmp4 = tmp0.view(torch.int32) & tmp3      # 0x7fffffff: the magnitude
            tmp6 = torch.minimum(tmp4, tmp5)          # 0x7f810000: any NaN
            tmp8 = tmp0 < tmp7                        # 0.0
            tmp10 = torch.where(tmp8, tmp6, tmp9)     # -tmp6
        It falls by one step from each value to the next larger one, and is 0 for 0.0
        and -0.0 and lowest for a NaN. An fp16 x gives its own 16 bits, moved up. A
        16-bit x that the kernel computes in fp32 is rounded first, as eager reduces it.
        An integer x is its own rank, moved up, and for an argmax ~x is."""
        ops = V.ops
        largest = reduction_type.startswith("argmax")
        half = 2 ** (4 * dtype.itemsize)

        def number(value: int, dtype: torch.dtype = torch.int32) -> CSEVariable:
            return ops.constant(value, dtype)

        if not src_dtype.is_floating_point:
            rank = ops.to_dtype(value, dtype)
            rank = ops.bitwise_not(rank) if largest else rank
            return ops.mul(rank, number(half, dtype))
        if src_dtype != torch.float32 and src_dtype not in (
            self.upcast_loads.get(value.name),
            self.rounded_values.get(value.name),
        ):
            value = ops.to_dtype(value, src_dtype, use_compute_types=False)
            value = ops.to_dtype(value, torch.float32)
        nan = 0x7F800001
        if dtype == torch.int32:
            nan = (0x7F81 if src_dtype == torch.bfloat16 else 0x7C01) * half
        if dtype == torch.int32 and src_dtype == torch.float16:
            bits = ops.to_dtype(value, src_dtype, use_compute_types=False)
            bits = ops.to_dtype_bitcast(bits, torch.int16, src_dtype)
            bits = ops.mul(ops.to_dtype(bits, torch.int32), number(half))
        else:
            bits = ops.to_dtype_bitcast(value, torch.int32, torch.float32)
        size = ops.minimum(ops.bitwise_and(bits, number(0x7FFFFFFF)), number(nan))
        zero = ops.constant(0.0, torch.float32)
        behind = ops.lt(value, zero) if largest else ops.gt(value, zero)
        rank = ops.where(behind, size, ops.neg(size))
        if dtype == torch.int32:
            return rank
        return ops.mul(ops.to_dtype(rank, dtype), number(half, dtype))

    def arg_reduce_wide(
        self, reduction_type: str, value: CSEVariable, dtype: torch.dtype
    ) -> CSEVariable:
        """arg_reduce() in two passes over the rdim, for an x of 64 bits, a uint32 or an
        rdim of more than 2**32 elements.
        Each block is reduced to its max and the smallest index that holds it, and
        folded into the accumulators acc and acc_index as Triton's
        max_with_first_index and maximum_with_index do, with V.ops.
        torch.argmax(x, -1), with the locals each line comes from:
            tmp1 = (tile_r.index).to(torch.int64)          # index
            tmp2 = torch.amax(tmp0, -1)                    # block
            ...
            tmp6 = torch.logical_or(tmp4, tmp5)            # hit: x == block or isnan(x)
            tmp7 = hl.full([], 9223372036854775807, dtype=torch.int64)
            tmp8 = torch.where(tmp6, tmp1, tmp7)
            tmp9 = torch.amin(tmp8, -1)                    # first
            tmp10 = tmp2 > acc                             # larger
            ...
            tmp21 = torch.logical_or(tmp16, tmp20)         # take
            tmp22 = torch.where(tmp21, tmp9, acc1)
            tmp23 = torch.where(tmp21, tmp2, acc)
            acc1 = tmp22
            acc = tmp23
        take is "larger, or equal at a smaller index". The tie makes the first
        block of a row of -inf win: argmax is 0 there, not the initial index,
        int64 max."""
        ops = V.ops
        index = ops.index_expr(self.symbols["r0_"], torch.int64)
        largest = reduction_type.startswith("argmax")
        index_max = torch.iinfo(torch.int64).max
        block = self.reduce_block_value("amax" if largest else "amin", value, dtype)
        hit = ops.eq(value, block)
        floating = dtype.is_floating_point
        if floating:
            hit = ops.logical_or(hit, ops.isnan(value))
        sentinel = ops.constant(index_max, torch.int64)
        first = self.reduce_block_value(
            "amin", ops.where(hit, index, sentinel), torch.int64
        )
        if self.persistent_reduction:
            # The row is one block: its first index of the max is the argmax,
            # with no accumulators acc and acc1 to fold it into.
            return first
        acc = self.reduction_accumulator(reduction_type, dtype, dtype)
        acc_index = self.accumulator(index_max, torch.int64)
        larger = ops.gt(block, acc) if largest else ops.lt(block, acc)
        equal = ops.eq(block, acc)
        if floating:
            block_nan, acc_nan = ops.isnan(block), ops.isnan(acc)
            larger = ops.logical_or(
                larger, ops.logical_and(block_nan, ops.logical_not(acc_nan))
            )
            equal = ops.logical_or(equal, ops.logical_and(block_nan, acc_nan))
        take = ops.logical_or(larger, ops.logical_and(equal, ops.lt(first, acc_index)))
        new_index = ops.where(take, first, acc_index)
        new_value = ops.where(take, block, acc)
        self.compute.writeline(f"{acc_index} = {new_index}")
        self.compute.writeline(f"{acc} = {new_value}")
        return acc_index

    def online_softmax_reduce(
        self, values: Sequence[CSEVariable], dtype: torch.dtype
    ) -> tuple[CSEVariable, CSEVariable]:
        """The max m of x over tile_r and the sum of exp(x - m), which softmax
        and log_softmax lower to (prepare_softmax_online). `values` is x, or x
        and a weight w of each exp: a split reduction gives its first kernel
        (x, 1), and (-inf, 0) past the end of R, and its second the first's
        (max, sum) pairs. Each block of tile_r is reduced to its max and its sum
        of exps, and folded into the accumulators acc_max and acc_sum with
        V.ops. torch.softmax(x, -1), with the locals each line comes from:
            tmp3 = torch.amax(tmp0, -1)               # block_max
            ...
            tmp6 = torch.exp(tmp5)
            tmp7 = tmp3 == tmp1                       # block_max == -inf, per x
            tmp8 = tmp7.reshape([tile_x, 1])
            tmp9 = torch.where(tmp8, tmp2, tmp6)      # term
            tmp10 = torch.sum(tmp9, -1)               # block_sum
            tmp11 = torch.maximum(acc, tmp3)          # new_max
            ...
            tmp15 = torch.exp(tmp14)                  # scale: exp(-|acc - tmp3|)
            ...
            tmp21 = torch.where(tmp17, tmp2, tmp20)   # acc_part: acc == -inf ? 0 : ...
            ...
            tmp28 = torch.where(tmp25, tmp26, tmp27)  # new_sum: tmp11 == -inf ? nan : ...
            acc1 = tmp28
            acc = tmp11
        Of the two rescale factors exp(acc - new_max) and exp(block_max -
        new_max), one is 1 and the other scale, so one exp does. A -inf adds
        nothing: its term is 0, also in a block of only -inf (masked out, the
        padding past the end of R, or the -inf half of a split reduction), where
        x - block_max would make it exp(-inf - -inf) = nan; an accumulator whose
        max is -inf adds nothing either. The sum of a row of only -inf is nan,
        as in eager (exp(-inf - -inf)): so is the partial sum a split's first
        kernel writes for such a part of a row, which its second, whose term is
        0 for a max of -inf, ignores."""
        ops = V.ops
        if self.reduce_segments or (
            self.persistent_reduction
            and len(values) == 1
            and indexes_with_int32(list(self.numels.values()))
        ):
            # The rdim is one block, whole or in parts: its max and its sum of
            # exps are the result. An rdim of only -inf needs no guard: its
            # terms are exp(-inf - -inf) = nan, so its sum is nan, as in eager.
            # A whole one in a kernel that Helion indexes with Int64 keeps the
            # guards below: dropping them slowed one of the configs measured
            # there.
            block_max = self.reduce_parts("amax", values, dtype)
            exps = [ops.exp(ops.sub(value, block_max)) for value in values]
            return block_max, self.reduce_parts("sum", exps, dtype)
        value, *weight = values
        neg_inf = ops.constant(float("-inf"), dtype)
        zero = ops.constant(0.0, dtype)
        block_max = self.reduce_block_value("amax", value, dtype)
        exp = ops.exp(ops.sub(value, block_max))
        if weight:
            # A partial (max, sum) pair of a split: one of max -inf adds
            # nothing, also where its sum is nan (a part of an rdim of only -inf).
            term = ops.where(ops.eq(value, neg_inf), zero, ops.mul(weight[0], exp))
        else:
            # Only a block of only -inf needs the 0: elsewhere exp(-inf - m) is
            # 0 already. One comparison per x of the block, where x == -inf
            # would compare each element:
            #     tmp7 = tmp3 == tmp1                 # tmp3: block_max, [tile_x]
            #     tmp8 = tmp7.reshape([tile_x, 1])
            #     tmp9 = torch.where(tmp8, tmp2, tmp6)
            term = ops.where(ops.eq(block_max, neg_inf), zero, exp)
        block_sum = self.reduce_block_value("sum", term, dtype)
        if self.persistent_reduction:
            # One block holds the rdim of a kernel indexed with Int64, a
            # split's part of the rdim, or its partials: its max and sum are
            # the result, with the sum nan for an rdim of only -inf, as below.
            nan = ops.constant(float("nan"), dtype)
            return block_max, ops.where(ops.eq(block_max, neg_inf), nan, block_sum)
        acc_max = self.accumulator(float("-inf"), dtype)
        acc_sum = self.accumulator(0, dtype)
        new_max = ops.maximum(acc_max, block_max)
        scale = ops.exp(ops.neg(ops.abs(ops.sub(acc_max, block_max))))
        one = ops.constant(1.0, dtype)
        acc_part = ops.where(
            ops.eq(acc_max, neg_inf),
            zero,
            ops.mul(acc_sum, ops.where(ops.eq(acc_max, new_max), one, scale)),
        )
        block_part = ops.mul(
            block_sum, ops.where(ops.eq(block_max, new_max), one, scale)
        )
        new_sum = ops.where(
            ops.eq(new_max, neg_inf),
            ops.constant(float("nan"), dtype),
            ops.add(acc_part, block_part),
        )
        self.compute.writeline(f"{acc_sum} = {new_sum}")
        self.compute.writeline(f"{acc_max} = {new_max}")
        return acc_max, acc_sum

    def welford(
        self, reduction_type: str, values: Sequence[CSEVariable], dtype: torch.dtype
    ) -> tuple[CSEVariable, CSEVariable, CSEVariable]:
        """The mean, m2 (the sum of squared deviations from the mean) and weight
        (the count) of x over tile_r, which var_mean and layer_norm lower to.
        welford_reduce reduces x; welford_combine reduces the (mean, m2, weight)
        partials of a split reduction's first kernel. Each block of tile_r is
        reduced to its own weight, mean and m2, welford_reduce's in two sums
        over the block in registers (the mean, then the deviations' spread;
        three in a layout split's guarded first kernel, four in the corrected
        two-pass below),
        welford_combine's from its partials (their weights' sum, their weighted
        mean corrected by their deviations from it, their m2 plus the spread of
        their means), and folded into the accumulators acc_mean, acc_m2 and
        acc_weight as Triton's welford_combine does (Chan et al.), with V.ops.
        torch.var_mean(x, -1), with the locals each line comes from:
            tmp3 = tmp2 * (tile_r.end - tile_r.begin)   # weight
            tmp4 = tmp2 / tile_r.block_size             # scale
            tmp5 = tmp0 * tmp4
            tmp6 = torch.sum(tmp5, -1)
            tmp7 = hl.full([], tmp3, dtype=torch.float32)
            tmp8 = tmp7 * tmp4
            tmp9 = tmp6 / tmp8                          # mean
            tmp10 = tmp9.reshape([tile_x, 1])
            tmp11 = tmp0 - tmp10                        # dev
            tmp12 = tmp11 * tmp11
            tmp13 = torch.sum(tmp12, -1)                # m2
            tmp14 = acc2 + tmp3                         # new_weight
            ...
            tmp17 = torch.where(tmp15, tmp1, tmp16)     # delta
            ...
            tmp20 = torch.where(tmp18, tmp1, tmp19)     # share
            tmp21 = tmp17 * tmp20
            tmp22 = acc + tmp21                         # new_mean
            ...
            acc = tmp22
            acc1 = tmp27                                # new_m2
            acc2 = tmp14
        A row of inf gets the mean inf, as from Triton's persistent reductions
        (eager and Triton's looped ones give nan): the delta of two equal means
        is 0, where inf - inf would make it nan. An rdim of 2e19 in blocks of 64
        gets the variance 0: see the order of the products below. As in any
        float32 Welford, the merge takes each block's rounded mean, so on an rdim
        whose spread is below the float32 spacing of its mean the variance
        depends on the block size, and a block whose own mean rounds keeps the
        deviations' mean in its m2, as Inductor's persistent reductions do
        (welford_reduce_fallback())."""
        ops = V.ops
        zero = ops.constant(0.0, dtype)

        def block_sum(
            *terms: CSEVariable, empty: CSEVariable | None = None
        ) -> CSEVariable:
            total = self.reduce_parts("sum", terms, dtype)
            if self.runs is not None and self.persistent_reduction:
                # Over the runs too (rdim_runs()), tmp6 = torch.sum(tmp5, -1)
                # after tmp5 = torch.sum(tmp4, -1), which unroll_runs() reads
                # as one sum of the runs.
                total = self.reduce_runs("sum", total)
            return total if empty is None else ops.where(empty, zero, total)

        # Two sums over each block, as Inductor's welford_reduce_fallback()
        # reduces a persistent rdim: the mean, then m2, the deviations' spread
        # (three where a layout split's first kernel sums x beside x * s under
        # the guard below; four where the corrected two-pass below also sums
        # the squares of x * s, and the deviations from the mean before m2).
        # As there, a mean that rounds leaves the deviations a mean of their
        # own: of 100000000 and 100000008 in turn, the mean 100000004 rounds to
        # 100000000, and the deviations 0 and 8 give the variance 32, where
        # eager gives 16.
        # The accumulators of a loop: mean, m2 and weight, and the roundings the
        # last merge lost of the mean and of m2 (below).
        accumulators = (
            None
            if self.persistent_reduction
            else tuple(self.accumulator(0, dtype) for _ in range(5))
        )
        if reduction_type == "welford_reduce":
            # (`values` holds x, or its parts along a segmented rdim, whose sums
            # reduce_parts() takes together: the mean is one over the whole rdim,
            # as var(cat([zeros, ones])) is 0.25.)
            # A loop's block takes the mean sum(x * s) / (weight * s), s = 1 / B
            # for B the block size: both products are exact (where x * s stays
            # normal, as x * (1 / weight) has to), so the mean is
            # sum(x) / weight, and the scaled sum does not overflow where
            # sum(x) would (a block of 1e37 sums to inf over 4096 lanes).
            # sum(x * (1 / weight)) would round each term, and an rdim of 768
            # values of 100000 get the mean 100000.0078. A persistent rdim takes
            # Inductor's own sum(x) / weight, as Triton's persistent reductions
            # and hand-written kernels (torch.mean(x, -1)) do: the scale is one
            # more multiply per element, 6% of better-benchmark's
            # var_mean_sum_53c82 (a LayerNorm's statistics, rdims of 512) on
            # B200 in the CuTe backend, and an rdim whose sum overflows (4096
            # values of 1e37) gets the mean inf and the variance inf, as from
            # those, where eager's Welford keeps them finite.
            # A persistent rdim takes Inductor's own two-pass wherever stock
            # Inductor compiles its kernel persistent as well
            # (stock_persistent_variant(): inner rdims of up to 16384), as
            # Triton's persistent reductions compute it, also where the kernel
            # reads the rdim's runs flat (flat_runs), and so does a mix-order
            # reduction's, which Inductor makes persistent itself
            # (override_persistent_reduction). Its numerics are that stock
            # kernel's, the bar of these lowerings (no worse than stock
            # Inductor): an rdim of 3072 values of 0.7 may sum to a mean a
            # float32 spacing off, as stock's persistent kernel's does, and a
            # LayerNorm then normalizes it to +-1.9e-5 rather than 0. Past that
            # bound stock only loops, with Welford's
            # updates, and a persistent rdim there (the rereads_rdim() rule of
            # HelionChoices) keeps the loop's numerics: the scaled sum, so that
            # 4096 values of 1e37 get a finite mean, and the corrected
            # two-pass (below), which gives a constant rdim the variance 0, as
            # stock's loop does. A loop over flat runs (packet_runs()) keeps
            # it in every block too, unless its input is a float16 or
            # bfloat16 load whose values of one binade sum exactly
            # (exact_binade_sums()): each block then takes the plain
            # two-pass, as stock's persistent kernel takes the rdim. Its
            # constant channels still get the variance 0, and float32 inputs
            # keep the correction, which their blocks of a large mean and a
            # small spread need to stay within stock's errors.
            # A returned h = (a @ b).float() may store the FP32 accumulator
            # directly. Check the actual load even for a BF16 matmul.
            matmul_columns = (
                self.persistent_reduction
                and self.current_node is not None
                and isinstance(self.current_node.node, ComputedBuffer)
                and matmul_welford_stage(self.current_node.node, self.features)
            )
            corrected = not self.mix_order_reduction and (
                (
                    (
                        matmul_columns
                        or (self.flat_runs and not self.persistent_reduction)
                    )
                    and not all(map(self.exact_binade_sums, values))
                )
                or (self.persistent_reduction and not self.stock_persistent())
            )
            # The first kernel of a layout split (SPLIT_LAYOUT) reduces runs
            # or row groups of the input. Stock instead reduces the whole
            # rdim, or its own chunks of it, which past its persistent bound it
            # loops over with Welford's updates. Persistent, it keeps the plain
            # two-pass where the sum of a run is finite and takes the scaled
            # sum's mean where it overflows: an fp64 [8, 1024, 14, 14] of
            # 2**1018 over N, H and W summed its runs of 196 values to inf, its
            # mean was inf and its variance nan, where stock's and eager's mean
            # is finite. The scaled sum alone would round the values within a
            # factor next_power_of_2(R) of the subnormal range, whose x * s is
            # subnormal: runs of randn() * 2**-1018 got means 4.1 float64
            # spacings off on average, where the plain sum's are 0.53 off and
            # eager's torch.mean()'s 0.60.
            guarded = (
                self.persistent_reduction
                and not corrected
                and self.first_kernel_of_layout_split()
            )
            if self.persistent_reduction:
                # The rdim is one block of R values: the number 300.0,
                # rather than the sum of hl.full([], 1.0, ...).expand(rdim),
                # which would name the rdim (rdim_code()).
                rdim = int(self.numels["r0_"])
                weight = ops.constant(float(rdim), dtype)
                # 1 / B for B the power of two that holds R: the product x * s
                # is exact, as the loop's is.
                scale = (
                    ops.constant(1.0 / next_power_of_2(rdim), dtype)
                    if corrected or guarded
                    else None
                )
            else:
                # The block's lanes within R (Helion masks the others): a
                # scalar, where a sum of hl.full([], 1.0, ...).expand(tile_r)
                # would be one more block sum; B is the block size.
                one = ops.constant(1.0, dtype)
                line = f"{one} * (tile_r.end - tile_r.begin)"
                weight = self.cse.generate(self.compute, line, dtype=dtype, shape=())
                line = f"{one} / tile_r.block_size"
                scale = self.cse.generate(self.compute, line, dtype=dtype, shape=())
                # Where one is a Python number (number_constant(): float32),
                # both are, which HelionCSEProxy._default divides by a tensor
                # as 0-d tensors: the merge's share, weight / (acc_weight +
                # weight), written tmp3 / tmp13, would be Tensor.__rtruediv__,
                # a reciprocal times the weight, which rounds (1 / 41 * 41 is
                # 0.99999994): an rdim of 41 values of 3.0 in a block of 64 got
                # the mean 2.9999998. A float64 one is hl.full([], 1.0, ...),
                # a 0-d tensor, and so are they.
                if self.is_number(one):
                    self.numbers.update((weight.name, scale.name))
            squares = bound = None
            if scale is None:
                # A block sum of x that the rdim took before, as of
                # torch.mean(x, -1) beside torch.var(x, -1), is the Welford
                # block's too: the CSE hands block_sum(value) that sum's
                # variable, one sum of x for both, where there were two (and a
                # sum after it shares the Welford block's). A loop's sums
                # accumulate in acc lines, which the CSE does not hold: each
                # keeps its own.
                mean = ops.truediv(block_sum(*values), weight)
            else:
                scaled = [ops.mul(value, scale) for value in values]
                total = block_sum(*scaled)
                # Under the guard, the plain sum too, before either division:
                # a sum read after one would take a sweep of its own where a
                # config rolls r, one more pass and one more load slot
                # (load_eviction_policies), which would change the config spec.
                plain_total = block_sum(*values) if guarded else None
                mean = ops.truediv(total, ops.mul(weight, scale))
                if plain_total is not None:
                    # The plain mean wherever the sum of x is finite, as before;
                    # the scaled sum's where finite values overflow it, whose
                    # products x * s are exact at that size.
                    plain = ops.truediv(plain_total, weight)
                    overflows = ops.logical_or(ops.isinf(plain), ops.isnan(plain))
                    mean = ops.where(overflows, mean, plain)
                if corrected:
                    # The corrected two-pass's test (below): the sum of the
                    # squares of x * s, a fourth block sum beside the first, and
                    # its bound, 2 * sum(x * s) * mean(x * s).
                    squares = block_sum(*(ops.mul(value, value) for value in scaled))
                    scaled_mean = ops.truediv(total, weight)
                    bound = ops.mul(
                        ops.constant(2.0, dtype), ops.mul(total, scaled_mean)
                    )
            devs = [ops.sub(value, mean) for value in values]
            if corrected:
                # The corrected two-pass (Chan, Golub and LeVeque): the mean
                # plus the mean of the deviations d from it, then m2 over the
                # deviations from the corrected mean. An rdim of 2360:
                #     tmp10 = tmp0 - tmp9                      # d
                #     tmp11 = torch.sum(tmp10, -1)
                #     ...
                #     tmp16 = tmp11 / tmp2                     # tmp2 = 2360.0
                #     tmp17 = tmp8 + tmp16
                #     tmp18 = torch.where(tmp15, tmp17, tmp8)  # mean
                #     tmp19 = tmp18.reshape([tile_x, 1])
                #     tmp20 = tmp0 - tmp19
                #     tmp21 = tmp20 * tmp20
                #     tmp22 = torch.sum(tmp21, -1)             # m2
                # A constant rdim's deviations are one value d, a few ulp of
                # the constant at most, and the mean plus sum(d) / R, a
                # division within 2 ulp of d, rounds to the constant: every
                # deviation from it is 0, and so is m2, where the deviations d
                # leave 3072 values of 0.55 * 2**100 (a mean a spacing of
                # 2**76 off) the variance inf (d * d overflows). The corrected
                # two-pass's own m2, sum(d * d) - sum(d) ** 2 / R, is inf - inf
                # there, and sum((d - sum(d) / R) ** 2) keeps the division's
                # error (3072 values of 0.55 * 2**78: the variance 2.9e17)
                # unless it divides in float64, which cost up to 33% at the
                # same configs on GB300. A mean that rounds even corrected
                # leaves its rounding in m2: of 100000000 and 100000008 in
                # turn, the mean 100000004 rounds to 100000000, and the
                # variance is 32, as from the loop (eager's Welford gets the
                # exact 16); of 1024 of each, 32 as from eager. Subtracting
                # sum(x - mean) ** 2 / R as well gives 16 for both, at a fifth
                # block sum (as a fourth, before the squares' sum below, it
                # cost 1-4% at the same configs on GB300). A
                # sum of the deviations that is not finite
                # (deviations near 1e37 of both signs, or an inf or nan in the
                # rdim) leaves the mean as it is. (Scaled deviations, x * s -
                # mean * s, would not overflow but lose the bits of values
                # within B of the subnormal range.)
                shift = block_sum(*devs)
                finite = ops.logical_not(
                    ops.logical_or(ops.isinf(shift), ops.isnan(shift))
                )
                # The correction takes on the rounding of every deviation d,
                # which is far below the mean's own where the deviations are
                # small against the values (a constant rdim, 1000 + 0.01x), and
                # above it where the mean is small against their spread: on
                # log-uniform values of both signs over 19 decades, rdims of
                # 3072, the corrected mean is 6.1 ulp off and the plain one 1.2
                # (a float32 model of the block sums; normalized outputs 10.0
                # ulp against eager's 2.97 in the sweep). So it corrects only
                # where the values' spread is no more than their mean, as
                # mean((x * s) ** 2) <= 2 * mean(x * s) ** 2 tells (the mean
                # square is the spread plus the mean squared): the model's
                # normal, uniform, outlier and zero-sum rdims keep the plain
                # mean, its offset, mean-3 and constant ones the corrected one.
                # The squares are of x * s and need nothing of the first sum: a
                # test of the deviations' own spread, sum(d * d), would wait
                # for the mean. The test compares at the scale of the sums,
                # sum((x * s) ** 2) <= 2 * sum(x * s) * mean(x * s), so that a
                # constant rdim's two sides overflow together: its sum of
                # squares is half the bound, which reaches inf first (inf
                # against inf, or a finite sum against inf, pass), where the
                # means' form, sum((x * s) ** 2) / R, overflowed before
                # 2 * mean(x * s) ** 2 for constants between 2**70.2 and
                # 2**75.5 over rdims of 3072 and took them the plain mean. A
                # reduction whose squares and bound both overflow takes the
                # correction whatever its spread; a wide one's m2 is inf then
                # (sum(x ** 2) - R * mean ** 2 is past float32), so only its
                # mean can move, by the rounding of its deviations.
                assert squares is not None and bound is not None
                narrow = ops.le(squares, bound)
                corrected_mean = ops.add(mean, ops.truediv(shift, weight))
                mean = ops.where(ops.logical_and(finite, narrow), corrected_mean, mean)
                devs = [ops.sub(value, mean) for value in values]
            m2 = block_sum(*(ops.mul(dev, dev) for dev in devs))
        else:
            value, part_m2, part_weight = values
            weight = self.reduce_block_value("sum", part_weight, dtype)
            # A block of weight 0, the (0, 0, 0) partials past the end of R in a
            # masked split, gets m2 0 rather than 0 / 0, and the mean 0 or, in a
            # loop, acc_mean, which the merge below then keeps: its 0 against
            # an acc_mean of inf would make delta -inf, and -inf * 0 nan.
            empty = ops.eq(weight, zero)
            # The mean is the partials' means weighted by w[r] / weight, then
            # corrected by the weighted deviations from it, as the sum of each
            # mean times its share rounds. The deviations are of the halves,
            # m / 2 - first / 2, within float32 where m - first can overflow
            # (-3e38 from a first pass of 3e38), and their weighted sum s is
            # added doubled, first + (s + s): s + s is exact, so the mean rounds
            # once, where first + s + s rounded twice at the mean's magnitude
            # and lost a correction under one spacing of it (the normalize of a
            # BatchNorm over 1000 + 0.01 * randn() came out at 1.7x eager's
            # error). Where s + s overflows (means near 3e38 of both signs),
            # first + s + s, which can stay finite, is the mean. Where the first
            # pass is not finite (a rdim with an inf) it is the mean. Equal
            # means, as of a constant rdim's chunks, give that mean itself
            # (their max equals their min), as Triton's welford_combine gives
            # them (delta 0), where the weighted sum would round. (An anchor at
            # the largest mean would make every deviation as large as the spread
            # of the means, and their rounding with it: one value of 1e5 among
            # 1025 of randn() moved the mean by 7e-3.)
            valid = ops.gt(part_weight, zero)
            neg_inf = ops.constant(float("-inf"), dtype)
            pos_inf = ops.constant(float("inf"), dtype)
            top = self.reduce_block_value(
                "amax", ops.where(valid, value, neg_inf), dtype
            )
            bottom = self.reduce_block_value(
                "amin", ops.where(valid, value, pos_inf), dtype
            )
            fraction = ops.truediv(part_weight, weight)
            first = block_sum(ops.where(valid, ops.mul(value, fraction), zero))
            half = ops.constant(0.5, dtype)
            shift = ops.sub(ops.mul(value, half), ops.mul(first, half))
            shifts = block_sum(ops.where(valid, ops.mul(shift, fraction), zero))
            twice = ops.add(shifts, shifts)
            corrected = ops.where(
                ops.logical_or(ops.isinf(first), ops.isnan(first)),
                first,
                ops.where(
                    ops.isinf(twice),
                    ops.add(ops.add(first, shifts), shifts),
                    ops.add(first, twice),
                ),
            )
            combined = ops.where(ops.eq(top, bottom), top, corrected)
            empty_mean = zero if accumulators is None else accumulators[0]
            mean = ops.where(empty, empty_mean, combined)
            # m2[r] + w[r] * dev^2, the weight first: a partial of weight 0 adds
            # 0, where dev * dev could overflow to inf, and inf * 0 is nan.
            dev = ops.sub(value, mean)
            spread = ops.add(part_m2, ops.mul(ops.mul(part_weight, dev), dev))
            m2 = block_sum(spread, empty=empty)
        if accumulators is None:
            # The row is one block, so its mean, m2 and weight are the result, a
            # two-pass variance as in Triton's persistent reductions, with no
            # accumulators to combine them into.
            return mean, m2, weight
        acc_mean, acc_m2, acc_weight = accumulators[:3]
        # Triton's welford_combine of the accumulators and the block, with 0 for
        # the difference of two equal means, as inf - inf is nan, and for the
        # share of a new_weight of 0: a split's chunk past the end of R, as in
        # R = 9000 in 1024 chunks of 9 from a custom reduction_split_factor(),
        # holds only blocks of weight 0. The weights multiply delta before delta
        # does: on the first block acc_weight is 0 and delta the block's mean,
        # whose square overflows float32 for a mean of 2e19, and inf * 0 would
        # make m2 nan.
        new_weight = ops.add(acc_weight, weight)
        delta = ops.where(ops.eq(acc_mean, mean), zero, ops.sub(mean, acc_mean))
        share = ops.where(
            ops.eq(new_weight, zero), zero, ops.truediv(weight, new_weight)
        )
        # Each merge rounds acc_mean and acc_m2 once more, and over many blocks
        # the roundings add up to several times eager's error: a BatchNorm's
        # normalize, (x - mean) * rsqrt(var + 1e-5) over N, H and W of a
        # float32 [24, 1024, 7, 7] left whole, 74 merges of 16 at the default
        # config, came out at 795268 float32 spacings of 1000 + 0.01 * randn()
        # (eager 229360) and its variance 1.96 off on randn() (eager 0.68); the
        # variance of torch.var_mean(x, -1, correction=0) of a float32 randn()
        # [64, 12544] with triton.persistent_reductions off (on an H100, chunks
        # of 6272 merged in blocks of 32) 1.44 off (eager 0.38). So each merge
        # carries the rounding it lost into the next one (Kahan), the mean's in
        # acc3 and m2's in acc4, and delta is taken from the running mean
        # acc - acc3:
        #     tmp21 = tmp17 + acc3                     # delta
        #     tmp23 = tmp22 - acc3                     # the step, less what was lost
        #     tmp24 = acc + tmp23                      # new mean
        #     tmp30 = tmp29 - tmp23                    # its rounding
        #     tmp31 = torch.where(tmp28, tmp30, tmp1)  # 0 where tmp24 is not finite
        #     tmp36 = tmp35 - acc4                     # m2's step, less what was lost
        #     tmp37 = acc1 + tmp36                     # new m2
        #     tmp44 = torch.where(tmp41, tmp43, tmp1)  # its rounding
        #     acc3 = tmp31
        #     acc4 = tmp44
        # (118178, 0.45 and 0.34). A sum that is not finite carries nothing,
        # where inf - inf would make every later merge nan. The two more
        # accumulators cost occupancy where a searched config merges many small
        # blocks with few threads, each holding several tile_x elements'
        # accumulators in registers.
        mean_carry, m2_carry = accumulators[3:]
        delta = ops.add(delta, mean_carry)

        def carried(
            acc: CSEVariable, value: CSEVariable, carry: CSEVariable
        ) -> tuple[CSEVariable, CSEVariable]:
            value = ops.sub(value, carry)
            total = ops.add(acc, value)
            finite = ops.logical_not(ops.logical_or(ops.isinf(total), ops.isnan(total)))
            rounding = ops.sub(ops.sub(total, acc), value)
            return total, ops.where(finite, rounding, zero)

        new_mean, mean_lost = carried(acc_mean, ops.mul(delta, share), mean_carry)
        between = ops.mul(ops.mul(delta, ops.mul(acc_weight, share)), delta)
        new_m2, m2_lost = carried(acc_m2, ops.add(m2, between), m2_carry)
        self.compute.writeline(f"{acc_mean} = {new_mean}")
        self.compute.writeline(f"{acc_m2} = {new_m2}")
        self.compute.writeline(f"{acc_weight} = {new_weight}")
        self.compute.writeline(f"{mean_carry} = {mean_lost}")
        self.compute.writeline(f"{m2_carry} = {m2_lost}")
        return acc_mean, acc_m2, acc_weight

    def stock_persistent(self) -> bool:
        """Whether stock Inductor compiles this kernel persistent as well
        (stock_persistent_variant()), asked with its tiling scores."""
        return stock_persistent_variant(
            self.features.with_tiling_scores(self.tiling_scores),
            self.cooperative_reduction,
        )

    def note_exact_select(self, result: CSEVariable, a: object, b: object) -> None:
        """Keep `result`, a where() of `a` and `b`, among the 16-bit loads
        upcast to float32 (upcast_loads) where both are of one 16-bit dtype:
        the select of a cat's parts by channel,
            tmp23 = torch.where(tmp7, tmp8, tmp22)
        whose values are the parts' (exact_binade_sums())."""
        halves = {
            self.upcast_loads.get(value.name)
            if isinstance(value, CSEVariable)
            else None
            for value in (a, b)
        }
        if len(halves) == 1 and (half := halves.pop()) is not None:
            self.upcast_loads[result.name] = half

    def exact_binade_sums(self, value: CSEVariable) -> bool:
        """Whether values of `value` that share an exponent, a constant rdim
        among them, sum exactly over the rdim in float32 in any order: `value`
        is a float16 or bfloat16 load upcast to float32 (load()) whose sums
        binade_sums_exact() says are exact. Values spread over more binades
        can round (welford())."""
        dtype = self.upcast_loads.get(value.name)
        rdim = static_int(self.numels["r0_"])
        return dtype is not None and rdim is not None and binade_sums_exact(dtype, rdim)

    def rdim_reads_sum_exactly(self) -> bool:
        """Whether every tensor the kernel loads along its rdim (rdim_reads)
        holds values whose sums over the rdim are exact within a binade in
        float32 in any order (binade_sums_exact()): float16 or bfloat16, as
        the inputs of a bf16 model's BatchNorms are; and whether the values
        its sums and Welford means add are those values (rdim_sums_exact,
        reduction()). A product of them would not be: in a BatchNorm of
        x.float() * 0.7 over a bf16 x, a constant channel's values carry
        float32 significands, and a chain of their adds rounds."""
        rdim = static_int(self.numels["r0_"])
        names = OrderedSet(name for reads in self.rdim_reads.values() for name in reads)
        return (
            rdim is not None
            and bool(names)
            and all(binade_sums_exact(V.graph.get_dtype(name), rdim) for name in names)
            and self.rdim_sums_exact
        )

    def parts_kept_whole(self) -> bool:
        """Whether a node of the kernel lowers a BatchNorm over a cat of
        channels that HelionChoices.parts_stay_persistent() kept as one kernel
        (PARTS_KEPT_WHOLE): the lowering judged that its rdim is one
        persistent block, and HelionScheduling.rolls_factory_rdim() holds it
        so."""
        return any(
            kept_whole(node)
            for node in self.features.node_schedule
            if isinstance(node, SchedulerNode)
        )

    def first_kernel_of_layout_split(self) -> bool:
        """Whether the node being generated is the first kernel of a layout
        split: a reduction created while Inductor lowered an FX node that
        HelionChoices.reduction_split_factor() marked (SPLIT_LAYOUT), of the
        shape the mark holds, its numel and rdim. Inductor's run_node puts the
        FX node it lowers first among the origins of the IR nodes it creates
        (after an enclosing graph's node, in a subgraph), before the origins of
        the unrealized inputs it inlines: a later reduction that inlines the
        split's m2 / N, as one that reads its variance does, holds the split's
        FX node among its origins too, but its own FX node first."""
        node = self.current_node
        operation = None if node is None else node.node
        if operation is None:
            return False
        hint = V.graph.sizevars.optimization_hint
        numel = sympy_product(
            size
            for prefix, size in self.numels.items()
            if not prefix_is_reduction(prefix)
        )
        shape = (hint(numel), hint(self.numels["r0_"]))
        return any(
            origin.meta.get(SPLIT_LAYOUT) == shape
            for origin in first_origins(operation.get_origins())
        )
