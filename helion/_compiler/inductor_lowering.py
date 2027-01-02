from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
import math
import operator
from operator import getitem
import traceback
from typing import TYPE_CHECKING
from typing import ContextManager
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch._dynamo.convert_frame import compile_lock
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor.codegen.common import BackendFeature
from torch._inductor.codegen.common import get_scheduling_for_device
from torch._inductor.codegen.common import init_backend_registration
from torch._inductor.codegen.simd import SIMDKernelFeatures
from torch._inductor.codegen.simd import constant_repr
from torch._inductor.codegen.triton import TritonKernel
from torch._inductor.graph import GraphLowering
from torch._inductor.ir import ComputedBuffer
from torch._inductor.ir import FixedLayout
from torch._inductor.ir import InputBuffer
from torch._inductor.ir import Pointwise
from torch._inductor.ir import Reduction
from torch._inductor.ir import StorageBox
from torch._inductor.ir import TensorBox
from torch._inductor.lowering import lowerings
from torch._inductor.lowering import to_dtype
from torch._inductor.ops_handler import DefaultHandler
from torch._inductor.utils import triton_type
from torch._inductor.virtualized import OpsValue
from torch._inductor.virtualized import V
from torch._ops import OpOverload
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND
from torch._prims_common import elementwise_dtypes
from torch._prims_common import is_integer_dtype
from torch.fx._lazy_graph_module import _LazyGraphModule
from torch.fx.experimental import proxy_tensor
from torch.fx.experimental.sym_node import SymNode
from torch.fx.interpreter import Interpreter
from torch.fx.node import Argument
from torch.fx.node import Node
from torch.fx.node import map_arg
from torch.utils._sympy.functions import CeilToInt
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import FloorToInt
from torch.utils._sympy.functions import IntTrueDiv
from torch.utils._sympy.functions import PythonMod
from torch.utils._sympy.functions import RoundToInt
from torch.utils._sympy.functions import ToFloat
from torch.utils._sympy.functions import TruncToInt
from torch.utils._sympy.symbol import SymT
from torch.utils._sympy.symbol import symbol_is_type

from .. import exc
from ..exc import InductorLoweringError
from ..language._decorators import APIFunc
from ..language._decorators import is_api_func
from ..language.view_ops import subscript
from .ast_extension import ExtendedAST
from .ast_extension import create
from .ast_extension import expr_from_string
from .ast_extension import statement_from_string
from .aten_lowering import Lowering
from .aten_lowering import LoweringContext
from .aten_lowering import alias_lowering
from .aten_lowering import aten_lowering_dispatch
from .aten_lowering import is_full_slice
from .aten_lowering import sort_lowering
from .compile_environment import CompileEnvironment
from .compile_environment import ConfigValueExpression
from .compile_environment import FixedBlockSizeSource
from .compile_environment import _symint_expr
from .compile_environment import _symint_sympy_expr
from .device_function import DeviceFunction
from .device_function import VarInfo
from .device_function import contains_only_block_size_symbols
from .dtype_utils import WIDE_INTEGERS
from .dtype_utils import wrapped_integer
from .helper_function import HelperCodegen
from .helper_function import traced_on_vectors
from .host_function import HostFunction
from .host_function import float_rounding
from .inductor_lowering_extra import DEVICE_SCALE
from .inductor_lowering_extra import DEVICE_SCALE_CHECK
from .inductor_lowering_extra import HOST_SCALAR_CHECKS
from .inductor_lowering_extra import INDUCTOR_ALPHA
from .inductor_lowering_extra import DeviceScale
from .inductor_lowering_extra import HostScalarCheck
from .inductor_lowering_extra import ScaleExpression
from .inductor_lowering_extra import check_scalar_operand
from .inductor_lowering_extra import check_scale
from .inductor_lowering_extra import compound_sixteen_bit_dtype
from .inductor_lowering_extra import fp32_operands
from .inductor_lowering_extra import host_number_read_in
from .inductor_lowering_extra import int_past_a_double
from .inductor_lowering_extra import names_a_carried_value
from .inductor_lowering_extra import power_keeps_eagers_steps
from .inductor_lowering_extra import scaled_add
from .inductor_lowering_extra import settled_by_the_config
from .inductor_lowering_extra import wrapped_by_eagers_sub
from .node_masking import inductor_masked_value
from .node_masking import mask_node_inputs
from .scalar_expressions import OrderedFloat
from .tensor_utils import exact_tensor_factories

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from torch.utils._ordered_set import OrderedSet

    from .. import Config
    from .backend import HandlerOpOverrides
    from .backend import InductorOpOverrides
    from .device_ir import GraphInfo
    from .generate_ast import GenerateAST
    from .helper_function import CodegenInterface
    from .tile_dispatch import TileStrategyDispatch


def _patched_inductor_config() -> contextlib.AbstractContextManager[None]:
    settings = CompileEnvironment.current().settings
    patch: dict[str, object] = {
        # Lower as for Inductor's Triton backend, whatever cuda_backend the
        # caller set: with cuda_backend "helion" (helion.inductor) before
        # PyTorch 2.17, Inductor's upcast_compute_type() keeps bf16, and
        # x * 0.1 multiplies by tl.full([], 0.1, tl.bfloat16) rather than
        # tl.float32.
        "cuda_backend": "triton",
        # Allow implicit upcasts to FP32 for elementwise math correctness
        "triton.codegen_upcast_to_fp32": True,
        # Ensure Inductor preserves reductions (even tiny ones) as Reduction IR
        # so we can attach ReductionLowering instead of seeing pointwise fusions.
        "split_reductions": False,
        "unroll_reductions_threshold": 1,
        # The kernel's setting, not the process's: Inductor's fast forms
        # (``tl_math.exp``) would also apply under TORCHINDUCTOR_USE_FAST_MATH=1,
        # which a kernel without fast_math does not opt into, and which its
        # cache keys do not include.
        "use_fast_math": settings.fast_math,
    }
    return inductor_config.patch(patch)


class HelionGraphLowering(GraphLowering):
    """The ``GraphLowering`` Helion lowers its device graphs under."""

    def has_feature(
        self,
        device: ir.IRNode | torch.device | None,
        feature: BackendFeature,
    ) -> bool:
        """A device that Inductor has no scheduling for has no backend
        feature.  Inductor asks which features a device's scheduling has and
        asserts that the device has a scheduling.  Helion also lowers ops of
        tensors on a device Inductor generates no code for: a kernel bound
        on ``meta`` tensors, which have a shape and no storage.  Since
        https://github.com/pytorch/pytorch/pull/207500 the lowering of every
        reduction asks for a feature of its input's device
        (``LOGICAL_INDEX_ARGREDUCE``), where it asked by backend name
        before, so a ``sum`` on ``meta`` failed with "no scheduling
        registered for device meta".  No feature is the answer the name
        checks gave such a device."""
        device_type = ir.get_device_type(device)
        if device_type is not None:
            init_backend_registration()
            if get_scheduling_for_device(device_type) is None:
                return False
        return super().has_feature(device, feature)


def prepare_graph_lowerings(graph: torch.fx.Graph) -> None:
    with compile_lock:
        graph_lowering = HelionGraphLowering(
            _LazyGraphModule({}, graph),
            shape_env=CompileEnvironment.current().shape_env,
        )

        with V.set_graph_handler(graph_lowering):
            for node in graph.nodes:
                assert node.op in {
                    "call_function",
                    "placeholder",
                    "output",
                }, node.op
                if node.op == "call_function":
                    with node.meta["location"]:
                        prepare_node_lowering(graph_lowering, node)
                        lowering = node.meta.get("lowering")
                        if isinstance(lowering, PointwiseLowering):
                            # Catch the missing-keepdim broadcast bug at graph
                            # build time (backend- and config-independent) so it
                            # is rejected consistently on every backend, before
                            # any config-specific validation or codegen.
                            lowering._check_reduction_broadcast_keepdim(node)


def prepare_added_node_lowering(graph: torch.fx.Graph, node: Node) -> None:
    """``prepare_graph_lowerings`` for one node added to ``graph`` after the
    graph's lowerings were prepared (its inputs already carry ``meta["val"]``)."""
    with compile_lock:
        graph_lowering = HelionGraphLowering(
            _LazyGraphModule({}, graph),
            shape_env=CompileEnvironment.current().shape_env,
        )
        with V.set_graph_handler(graph_lowering), node.meta["location"]:
            prepare_node_lowering(graph_lowering, node)


@functools.cache
def _functional_twins() -> dict[OpOverload, OpOverload]:
    """In-place aten overloads Inductor lowers, mapped to the functional
    overloads they mutate with (``aten.mul_.Tensor`` -> ``aten.mul.Tensor``).

    A tensor mutated inside the device loop is an SSA value: ``make_fx`` rebinds
    it to the in-place node's output, so lowering that node as its functional
    twin keeps every later read correct.  Inductor's own in-place lowerings
    (``register_inplace`` -> ``mutate_to``) hand back the mutated *input*
    buffer, which fails the ``ComputedBuffer`` check in
    ``prepare_node_lowering`` since PyTorch nightly stopped swinging a realized
    buffer's data pointer onto the new value.  Only pairs Inductor can lower on
    both sides and with an SSA result are mapped. A void mutation has no
    result for the functional twin to replace.  The in-place overload of
    another pointwise op that Inductor lowers, with the same arguments, does
    not reach a graph: the trace decomposes it into the op
    (``device_ir._kept_in_the_tensor``).  One that Inductor does not lower
    and the trace does not decompose reaches a graph and is refused there
    (``aten.round_.decimals``, ``aten.ldexp_``).
    """
    from torch._inductor.lowering import lowerings

    by_name = {
        (op._schema.name, op._overloadname): op
        for op in lowerings
        if isinstance(op, OpOverload)
    }
    twins: dict[OpOverload, OpOverload] = {}
    for (name, overload), op in by_name.items():
        if op._schema.returns and name.endswith("_") and not name.endswith("__"):
            twin = by_name.get((name[:-1], overload))
            if twin is not None:
                twins[op] = twin
    return twins


# Torch computes these with a Python scalar operand at the op's opmath dtype
# (float32 for fp16/bf16 math) instead of rounding the scalar to the op's
# dtype first, as it does for comparisons, ``where``, ``pow`` and friends.
_OPMATH_SCALAR_TARGETS = {
    torch.ops.aten.add.Tensor,
    torch.ops.aten.sub.Tensor,
    torch.ops.aten.mul.Tensor,
    torch.ops.aten.div.Tensor,
}


def _value_input_occurrences(node: Node) -> list[Node]:
    """Current operand occurrences, without post-lowering scheduler edges."""
    inputs: list[Node] = []
    map_arg(
        (node.args, {**node.kwargs, "_extra_deps": None}),
        lambda source: inputs.append(source),
    )
    return inputs


def _is_a_number_of(node: Node, arg: Node) -> bool:
    """Whether ``arg`` stands where ``node``'s operator takes a number: a
    ``Tensor`` or ``Scalar`` parameter of its schema, which the operator
    converts to the dtype it computes in.  An ``int`` parameter (a dim, a
    shift, an index) is none."""
    if not isinstance(node.target, torch._ops.OpOverload):
        return False
    schema = node.target._schema
    parameters = {parameter.name: parameter for parameter in schema.arguments}
    bound = dict(zip(parameters, node.args, strict=False))
    bound.update(node.kwargs)
    for name, value in bound.items():
        if value is not arg or name not in parameters:
            continue
        kind = parameters[name].type
        if isinstance(kind, torch.OptionalType):
            kind = kind.getElementType()
        if not isinstance(kind, (torch.TensorType, torch.NumberType)):
            return False
    return any(value is arg for value in bound.values())


def float_rounding_dtype(node: Node, arg: Node) -> torch.dtype | None:
    """The float dtype in which ``node`` takes ``arg``, one rounding of
    float scalars to an integer (``host_function.float_rounding``), where
    it takes it as a float: as a number of its operator among float
    tensors, on a backend that rounds a float as a float.  Otherwise None.

    The operator converts such an integer to the float dtype of its
    tensors, so it takes the float rounding itself, in that dtype.  As an
    ``int`` parameter or among integer tensors the rounding stays the
    integer."""
    if (
        not CompileEnvironment.current().backend.rounds_floats_as_floats
        or float_rounding(arg.meta["val"]) is None
    ):
        return None
    return float_operand_dtype(node, arg)


def float_operand_dtype(node: Node, arg: Node) -> torch.dtype | None:
    """The dtype of a scalar taken as a floating operand, if any."""
    if not _is_a_number_of(node, arg):
        return None
    dtypes = [
        value.dtype
        for source in _value_input_occurrences(node)
        if isinstance(value := source.meta["val"], torch.Tensor)
    ]
    if (
        dtypes
        and (dtype := functools.reduce(torch.promote_types, dtypes)).is_floating_point
    ):
        return dtype
    # Integer operands with a float result: a true division.  A
    # comparison's result is no float.
    result = node.meta["val"]
    if isinstance(result, torch.Tensor) and result.dtype.is_floating_point:
        return result.dtype
    return None


def lowering_input_nodes(node: Node) -> list[Node]:
    """Inductor input slots, or unique value operands for other lowerings.

    Prepared slots remain distinct after CSE merges their source nodes.
    Nodes without an InductorLowering have no named slots, including unprepared
    nodes and AtenLowering/APIFuncLowering nodes; each source is listed once.
    """
    if isinstance(lowering := node.meta.get("lowering"), InductorLowering):
        return lowering.input_nodes(node)
    return list(dict.fromkeys(_value_input_occurrences(node)))


def opmath_scalar_dtype(node: Node) -> torch.dtype | None:
    """The fp16/bf16 dtype of ``node`` when it combines a SymFloat or SymInt
    (a Python host scalar) with 16-bit tensors and torch computes it at
    float32 opmath, otherwise None.  So does a float or an int a scalar node
    holds: a value computed from a reduction dim's extent
    (``resolve_reduction_sizes``).

    Such a node keeps the scalar at float32 and rounds its result to this
    dtype, as a static-shape literal scalar does.
    """
    if node.target not in _OPMATH_SCALAR_TARGETS or not any(
        isinstance(arg, Node)
        and isinstance(arg.meta["val"], (torch.SymFloat, torch.SymInt, float, int))
        and not isinstance(arg.meta["val"], bool)
        for arg in node.args
    ):
        return None
    # Preparation may replace a stale lowering after an operand rewrite.
    # Dtype promotion uses the current operands, never the previous slots.
    tensors = [
        value
        for source in _value_input_occurrences(node)
        if isinstance(value := source.meta["val"], torch.Tensor)
    ]
    if not tensors:
        return None
    dtype = functools.reduce(torch.promote_types, [t.dtype for t in tensors])
    if dtype not in (torch.float16, torch.bfloat16):
        return None
    return dtype


def computes_in_fp32(node: Node) -> bool:
    """Whether ``node`` is a compound operation of 16-bit floats, which its
    lowering computes in fp32 and rounds once
    (``InductorLowering.computes_in_fp32``)."""
    lowering = node.meta.get("lowering")
    return isinstance(lowering, InductorLowering) and lowering.computes_in_fp32


def _keeps_inductors_subtraction(node: Node) -> bool:
    """Whether ``node`` is a 16-bit ``torch.sub`` whose lowering leaves it
    to Inductor's as it stands, an ``alpha`` past 2**63
    (``wrapped_by_eagers_sub``): eager wraps that scalar, so its fp32 form
    is not eager's either."""
    if functional_target(node) not in (
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.sub.Scalar,
    ):
        return False
    alpha = node.kwargs.get("alpha", node.args[2] if len(node.args) > 2 else 1)
    return wrapped_by_eagers_sub(alpha)


def _truncates_a_host_scalar_division(node: Node) -> bool:
    """Whether ``node`` is a truncating division by a host scalar: a Python
    number, a scalar kernel argument or a tunable.  On a CUDA device eager's
    kernel reads the scalar as a float32, truncates a float32 value and
    returns it in the tensor's dtype: for 16-bit tensors the division is
    computed in float32 and rounded once (``compound_sixteen_bit_dtype``).
    In the dtype, the value is rounded before it is truncated, Triton's
    ``trunc`` takes no 16-bit value, and a scalar kernel argument or a
    tunable is read in the tensor's dtype.

    Eager's float32 value is the product with the scalar's reciprocal.
    Inductor lowers a Python number to that product; a scalar kernel
    argument or a tunable keeps the correctly rounded quotient
    (``GenerateASTFromInductor.truediv``), which is the documented one and
    not eager's where the product truncates to another whole number."""
    if (
        functional_target(node) not in _MODE_DIVISION_TARGETS
        or _division_rounding_mode(node) != "trunc"
    ):
        return False
    divisor = node.args[1]
    if isinstance(divisor, Node):
        divisor = divisor.meta["val"]
    return isinstance(divisor, (int, float, torch.SymInt, torch.SymFloat))


# The keyword of the Python number that a sum's second term is scaled by.
# (``aten.add.Scalar`` carries its alpha positionally, which Inductor's
# ``add`` does not take: that overload does not lower.)
_SCALE_KEYWORDS: dict[object, str] = {
    torch.ops.aten.add.Tensor: "alpha",
    torch.ops.aten.addcmul.default: "value",
    torch.ops.aten.addcdiv.default: "value",
}


def _with_the_scale_eager_reads(
    node: Node, arguments: tuple[object, ...]
) -> tuple[object, ...]:
    """The positional and keyword ``arguments`` of ``node``'s lowering, with
    the int scale of a ``torch.add`` (its ``alpha``), ``torch.addcmul`` or
    ``torch.addcdiv`` (their ``value``) that a double does not hold replaced
    by the float32 eager's kernel reads (``host_number_read_in``), where
    the sum is computed in float32 or in a 16-bit dtype: Inductor's
    lowerings build the constant from the int, which the backends print
    from its double.  The dtype is the one the operands promote to
    (``division_dtype``): ``x.add_(y, alpha=n)`` with a float32 ``x`` and a
    float64 ``y`` is computed in float64, with the int's double.
    ``torch.sub`` reads its ``alpha`` in its own lowering.

    The sum of booleans is their ``or``, and eager reads its scale as a boolean
    too.  Inductor's lowering takes the ``or`` of the one term and the product of
    the other, which is an int64 for an int: 2 for ``alpha=2``."""
    keyword = _SCALE_KEYWORDS.get(functional_target(node))
    if keyword is None or keyword not in node.kwargs:
        return arguments
    dtype = division_dtype(node)
    if (
        dtype is not None
        and CompileEnvironment.current().backend.lowers_symbolic_scales
    ):
        check_scale(node, node.kwargs[keyword], dtype)
        if (
            node.target is torch.ops.aten.addcmul.default
            and is_integer_dtype(dtype)
            and isinstance(value := node.kwargs[keyword], (float, int))
        ):
            # Build a representable literal even when the checked value
            # fits only the accumulator. A nonfinite value fails the check
            # unless the operation is skipped.
            args, kwargs = arguments
            assert isinstance(kwargs, dict)
            factor = int(value) if math.isfinite(value) else 0
            return args, {**kwargs, keyword: wrapped_integer(factor, dtype)}
    args, kwargs = arguments
    assert isinstance(kwargs, dict)
    if dtype is torch.bool and isinstance(kwargs.get(keyword), int):
        return args, {**kwargs, keyword: bool(kwargs[keyword])}
    if dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ) or not int_past_a_double(kwargs.get(keyword)):
        return arguments
    scale = host_number_read_in(kwargs[keyword], torch.float32)
    return args, {**kwargs, keyword: scale}


def _with_the_destination_of_a_copy(
    node: Node, arguments: tuple[object, ...]
) -> tuple[object, ...]:
    """The positional and keyword ``arguments`` of ``node``'s lowering, with
    the destination of a ``copy`` that is prepared a second time.

    The lowering of ``x.copy_(y)`` reads the destination's dtype and size and
    none of its values, so the first preparation takes it out of the node
    (``strip_unused_inputs``).  A backend that rewrites the node prepares it
    again (Pallas's pre-broadcast) and has no destination to give: the node's
    own value has its dtype and its size."""
    args, kwargs = arguments
    assert isinstance(args, tuple)
    if node.target is not torch.ops.aten.copy.default or args[0] is not None:
        return arguments
    value = node.meta["val"]
    destination = TensorBox.create(
        InputBuffer(
            name=f"{node.name}_destination",
            layout=FixedLayout(
                value.device,
                value.dtype,
                [*map(_unpack_symint, value.size())],
                [*map(_unpack_symint, value.stride())],
            ),
        )
    )
    return (destination, *args[1:]), kwargs


def _readers_round_quotient(node: Node, dtype: torch.dtype) -> bool:
    """Whether every use already rounds the quotient to its tensor dtype."""
    from ..language.creation_ops import full
    from ..language.memory_ops import store

    triton = CompileEnvironment.current().backend.codegen_name == "triton"
    for user in node.users:
        if user.target is store and user.args[2] is node:
            destination = user.args[0]
            if (
                isinstance(destination, Node)
                and isinstance(tensor := destination.meta["val"], torch.Tensor)
                and tensor.dtype == dtype
            ):
                continue
        # Triton's fills and float tests cast their input to the traced
        # dtype even when they use a wider dtype for the result or test.
        if triton and user.target in (
            full,
            torch.ops.aten.isinf.default,
            torch.ops.aten.isnan.default,
            torch.ops.aten.signbit.default,
        ):
            continue
        return False
    return bool(node.users)


def _rounded_result_dtype(node: Node) -> torch.dtype | None:
    """The 16-bit dtype ``node``'s float32 result is rounded to, as eager
    rounds it before the next op, or None to leave it as computed."""
    if computes_in_fp32(node):
        # The inner function rounds its fp32 result itself.
        return None
    if (dtype := opmath_scalar_dtype(node)) is not None:
        # The float32 scalar promoted the math to float32.
        return dtype
    if node.target is torch.ops.aten.reciprocal.default or (
        node.target in _OPMATH_SCALAR_TARGETS
        and any(
            isinstance(arg, (int, float)) for arg in (*node.args, *node.kwargs.values())
        )
    ):
        # A literal can promote the backend's arithmetic to fp32, including
        # reciprocal's 1.0 / x. Round the completed FX op, not its inner math.
        dtype = node.meta["val"].dtype
        if dtype in (torch.float16, torch.bfloat16):
            return dtype
    if _is_plain_true_division(node):
        # A tensor / tensor quotient can still be in fp32. For example,
        # 65504 / 0.5 in fp16 must overflow before an isfinite or a sum.
        dtype = node.meta["val"].dtype
        if dtype in (torch.float16, torch.bfloat16) and not _readers_round_quotient(
            node, dtype
        ):
            return dtype
    return None


# The ops that always lower as a selection along a dim. A stable sort does
# when a backend takes it to ``sort_lowering``; elsewhere it is Inductor's,
# which returns a 0-dim value itself, at index 0.
_SELECTIONS = frozenset({torch.ops.aten.topk.default, torch.ops.aten.sort.default})


def _refuse_a_0dim_selection(node: Node) -> None:
    """A selection (``torch.topk``, ``torch.sort``) runs along a dim, which a
    0-dim source lacks: refuse it before loop pinning, reduction rolling or
    a backend's codegen fails on it, as a scalar ``torch.gather`` source is
    refused."""
    source = node.args[0]
    assert isinstance(source, Node)
    if source.meta["val"].ndim == 0:
        op = "topk" if node.target is torch.ops.aten.topk.default else "sort"
        raise exc.BackendUnsupported(
            CompileEnvironment.current().backend_name, f"torch.{op} of a 0-dim value"
        )


def _write_elsewhere(buffer: ComputedBuffer) -> tuple[str, str] | None:
    """Where ``buffer`` writes and what a kernel can do instead, when it is
    a write into another buffer at other positions than its own, else None.

    Beside the buffers that hold values, a lowering can register a write
    into one of them.  ``index_put`` and ``scatter`` clone their operand and
    add an ``ir.Scatter``, a ``Pointwise`` by class, that ranges over the
    index: its ``output_indexer`` says where each value goes and its
    ``scatter_mode`` whether the value is added there.  ``diagonal_scatter``
    and ``as_strided_scatter`` add a copy whose mutation layout has a view
    of the clone for its target.  ``prepare_node_lowering`` makes of every
    buffer a value at the loop's own positions, of the last one the node's,
    so such a write would hand its values back where the loop stands.  (A
    write over the whole of its target, position for position, would be the
    target's new value and is left alone.  No lowering registers one today:
    for a fresh value ``mutate_to`` swings the buffer instead, and the
    in-place operations are lowered as their functional twins.)
    """
    if isinstance(buffer.data, ir.Scatter):
        return (
            "at the positions that an index gives (Inductor's Scatter)",
            (
                "Store the values through the index into a tensor of the "
                "kernel instead: out[index[tile]] = values, or "
                "hl.atomic_add(out, [index[tile]], values) to accumulate"
            ),
        )
    layout = buffer.layout
    if isinstance(layout, ir.MutationLayoutSHOULDREMOVE):
        target = layout.target
        while isinstance(target, ir.MutableBox):
            target = target.data
        if isinstance(target, ir.BaseView):
            return (
                "into a view of another value",
                (
                    "Select between the old and the new values with "
                    "torch.where over a mask of the view's positions instead, "
                    "or store the values into those positions of a tensor of "
                    "the kernel"
                ),
            )
    return None


def _asked_for_the_eager_kernel(error: BaseException) -> bool:
    """Whether a lowering failed where it asked Inductor for a call of the
    operation's eager kernel (``ir.FallbackKernel.create``).

    Inductor has no element-wise lowering for such an operation, or none
    for these arguments: ``index_reduce``, whose whole lowering is the
    fallback handler, and with a CPU device ``masked_scatter`` (the same)
    and ``torch.isin`` (the lowering of ``searchsorted`` asks for the
    kernel itself).  The call fails as it enters Inductor's fake mode,
    which no Helion compile sets, and the ``LoweringException`` carries the
    traceback of that failure.
    """
    create = ir.FallbackKernel.create.__func__.__code__
    return any(
        frame.f_code is create for frame, _ in traceback.walk_tb(error.__traceback__)
    )


def _has_no_lowering(target: object) -> bool:
    """Whether Inductor has no lowering at all for the overload ``target``.

    ``GraphLowering.call_function`` then registers its fallback handler for
    the overload at the call (``make_fallback``) and lowers through it: a
    call of the eager kernel as well.  Where the environment sets ``CI``
    and the overload has a decomposition, ``make_fallback`` raises an
    ``AssertionError`` instead ("a decomposition exists, we should switch
    to it"), ahead of the lowering and so outside the ``LoweringException``
    that ``_asked_for_the_eager_kernel`` reads.  The answer is taken ahead
    of the call: it is the same with and without that variable, and
    Inductor's table of lowerings stays as it was.
    """
    return isinstance(target, OpOverload) and target not in lowerings


def _eager_kernel_refusal(target: object) -> InductorLoweringError:
    """The refusal of a lowering that is a call of the eager kernel.  It
    says what was asked for, not how the call ended."""
    return InductorLoweringError(
        f"Lowering {target} calls the operation's eager "
        "kernel (Inductor's fallback: it has no element-wise "
        "lowering of the operation for these arguments), which "
        "Helion device loops do not support.  Call the "
        "operation on whole tensors outside the device loop, "
        "or write it with element-wise operations, reductions, "
        "and loads and stores through an index."
    )


# The dtype of the tensor that an in-place method updates, on the node whose
# target ``prepare_node_lowering`` swapped for the functional one.
_IN_PLACE_DTYPE = "in_place_dtype"


def prepare_node_lowering(
    graph_lowering: GraphLowering,
    node: Node,
) -> None:
    if is_api_func(api := node.target):
        APIFuncLowering.normalize_args_kwargs(api, node)
        node.meta["lowering"] = APIFuncLowering(api)
        return

    if node.target in _SELECTIONS:
        _refuse_a_0dim_selection(node)
    if (twin := _functional_twins().get(node.target)) is not None:  # pyrefly: ignore [bad-argument-type]
        # ``x.mul_(y)`` lowers as ``aten.mul``; the in-place result keeps the
        # dtype of ``x`` where the functional op would promote.  The update
        # reaches only the receiver's later uses, not other views of its
        # storage: a backend that aliases a view to its source reads that
        # the kernel updated a tensor here.  The dtype stays on the node: a
        # node is prepared a second time where a backend rewrites it
        # (Pallas's pre-broadcast), with the functional target then.
        node.target = twin
        node.meta["lowered_from_inplace"] = True
        node.meta[_IN_PLACE_DTYPE] = node.meta["val"].dtype
    inplace_dtype: torch.dtype | None = node.meta.get(_IN_PLACE_DTYPE)

    if node.target in (torch.ops.aten.pow.Tensor_Scalar, torch.ops.aten.pow.Scalar):
        check_scalar_operand(node)

    backend_lowering = CompileEnvironment.current().backend.pre_inductor_lowering(node)
    if backend_lowering is sort_lowering:
        # A backend that takes a stable sort as a selection (``sort.stable``).
        _refuse_a_0dim_selection(node)
    if backend_lowering is not None:
        node.meta["lowering"] = backend_lowering
        return

    if is_full_slice(node):
        # A no-op view (``aten_lowering.is_full_slice``) passes its input through.
        node.meta["lowering"] = alias_lowering
        return

    if node.target in aten_lowering_dispatch:
        if node.target in {
            torch.ops.aten.argmax.default,
            torch.ops.aten.argmin.default,
        } and not CompileEnvironment.current().backend.argreduce_uses_aten_lowering(
            node
        ):
            pass
        else:
            node.meta["lowering"] = aten_lowering_dispatch[node.target](node)
            return

    if (
        isinstance(node.target, torch._ops.OpOverload)
        and not node.target._schema.returns
    ):
        # Helion's Inductor path below needs result metadata and an output buffer.
        raise CompileEnvironment.current().backend.unsupported(
            f"{node.target} in device code"
        )

    if isinstance(
        val := node.meta["val"],
        (torch.SymInt, torch.SymFloat, torch.SymBool, int, float, bool),
    ):
        # A constant is a value computed from a reduction dim's extent
        # (``resolve_reduction_sizes``).  ``sympify`` takes a Sym value's
        # `_sympy_()`, for a SymBool a boolean rather than the Expr the field
        # holds.
        node.meta["lowering"] = SympyExprLowering(
            # pyrefly: ignore [bad-argument-type]
            sympy.sympify(val),
            isinstance(val, torch.SymFloat) and settled_by_the_config(node),
        )
        return

    # Track arguments to reuse names for duplicates
    arg_to_name: dict[Node, str] = {}
    opmath_dtype = opmath_scalar_dtype(node)

    def convert_arg(arg: Node) -> TensorBox:
        example = arg.meta["val"]

        # Reuse existing name for duplicate arguments
        if arg in arg_to_name:
            name = arg_to_name[arg]
        else:
            name = f"{node.name}_input{len(input_names)}"
            arg_to_name[arg] = name
            input_names.append(name)

        if isinstance(
            example, (int, float, bool, torch.SymInt, torch.SymFloat, torch.SymBool)
        ):
            if isinstance(example, (bool, torch.SymBool)):
                dtype = torch.bool
            elif (rounding_dtype := float_rounding_dtype(node, arg)) is not None:
                # A float's rounding among float tensors is a float to the
                # operation.
                dtype = rounding_dtype
            elif isinstance(example, (int, torch.SymInt)):
                dtype = torch.int64
            else:
                dtype = torch.float32
            if dtype != torch.bool and opmath_dtype is not None:
                # Typed as the op's dtype, promotion leaves it unrounded; the
                # kernel value is float32 (see opmath_scalar_dtype).
                dtype = opmath_dtype
            input_layouts[name] = ([], [])
            result = TensorBox.create(
                InputBuffer(
                    name=name,
                    layout=FixedLayout(
                        CompileEnvironment.current().device,
                        dtype,
                        [],
                        [],
                    ),
                )
            )
            host_scalars.append(result)
        else:
            assert isinstance(example, torch.Tensor), (
                f"Expected Tensor, got {type(example)}: {node.target}"
            )
            size = [*map(_unpack_symint, example.size())]
            stride = [*map(_unpack_symint, example.stride())]
            input_layouts[name] = (size, stride)
            result = TensorBox.create(
                InputBuffer(
                    name=name,
                    layout=FixedLayout(example.device, example.dtype, size, stride),
                )
            )
        assert isinstance(result, TensorBox)
        return result

    prior_buffers = len(graph_lowering.buffers)
    input_names: list[str] = []
    input_layouts: dict[str, tuple[list[sympy.Expr], list[sympy.Expr]]] = {}
    # The 0-dim inputs that stand for scalar kernel arguments.
    host_scalars: list[object] = []
    in_fp32 = False
    with _patched_inductor_config():
        with node.meta["location"], graph_lowering.set_current_node(node):
            # Build IR operands on the kernel's device. The scale that
            # eager reads is rounded on the CPU regardless of the default
            # device (``host_number_read_in``).
            arguments = cast(
                "tuple[object, ...]",
                # pyrefly: ignore [bad-argument-type]
                map_arg((node.args, node.kwargs), convert_arg),
            )
            arguments = _with_the_scale_eager_reads(node, arguments)
            arguments = _with_the_destination_of_a_copy(node, arguments)
            if _has_no_lowering(node.target):
                raise _eager_kernel_refusal(node.target)
            try:
                args, kwargs = arguments
                assert isinstance(args, tuple) and isinstance(kwargs, dict)
                keyword = _SCALE_KEYWORDS.get(node.target)
                if (
                    keyword is not None
                    and INDUCTOR_ALPHA not in node.meta
                    and isinstance(scale := kwargs.get(keyword), TensorBox)
                    and CompileEnvironment.current().backend.lowers_symbolic_scales
                ):
                    dtype = division_dtype(node)
                    assert dtype is not None
                    result = scaled_add(node.target, args, scale, dtype)
                    in_fp32 = dtype in (torch.float16, torch.bfloat16)
                else:
                    # pyrefly: ignore [bad-argument-type]
                    result = graph_lowering.call_function(node.target, *arguments)
                # A compound operation of 16-bit floats is lowered again, on
                # operands widened to fp32, and its fp32 result rounded once
                # (``compound_sixteen_bit_dtype``).  A lowering that has
                # realized a buffer (a reduction) is none, and the powers
                # that eager's kernel computes by several steps in the
                # tensor's dtype are excepted (``power_keeps_eagers_steps``):
                # ``x ** 3`` is ``base * base * base`` there, which the
                # lowering's two 16-bit products equal bit for bit, and
                # ``x ** -2`` is ``1 / (base * base)``.  So is a floor
                # division, whose lowering is eager's kernel step for step
                # (``_floor_divide_float``): that kernel rounds to the dtype
                # twice before its result, the floored quotient and the
                # whole number above it.  A subtraction scaled by an int
                # past 2**63 keeps Inductor's lowering as it stands.  A
                # truncating division by a host scalar is compound with its
                # one step (``_truncates_a_host_scalar_division``).
                if (
                    not in_fp32
                    and len(graph_lowering.buffers) == prior_buffers
                    and not power_keeps_eagers_steps(node)
                    # A decimal scale and its first product must round
                    # to the operand dtype before nearbyint.
                    and node.target is not torch.ops.aten.round.decimals
                    and not _is_floor_division(node)
                    and not _keeps_inductors_subtraction(node)
                    and (
                        dtype := compound_sixteen_bit_dtype(
                            result,
                            truncated=division_dtype(node)
                            if _truncates_a_host_scalar_division(node)
                            else None,
                        )
                    )
                    is not None
                ):
                    operands = fp32_operands(arguments, dtype, host_scalars)
                    result = to_dtype(
                        # pyrefly: ignore [bad-argument-type]
                        graph_lowering.call_function(node.target, *operands),
                        dtype,
                    )
                    in_fp32 = True
            # pyrefly: ignore [implicit-import]
            except torch._inductor.exc.LoweringException as e:
                if _asked_for_the_eager_kernel(e):
                    raise _eager_kernel_refusal(node.target) from e
                # Wrap in Helion exception to get location automatically
                raise InductorLoweringError(str(e)) from e
            if inplace_dtype is not None and result.get_dtype() != inplace_dtype:
                result = to_dtype(result, inplace_dtype)
        if not isinstance(result, tuple):
            result = (result,)
        buffer_name_to_output_index = {}
        for i, r in enumerate(result):
            r.realize()
            if not isinstance(r, TensorBox) or not isinstance(r.data, StorageBox):
                raise InductorLoweringError(
                    f"Lowering {node.target} returned {type(r)}, expected TensorBox(StorageBox(...)): {r}"
                )
            if not isinstance(buffer := r.data.data, ComputedBuffer):
                raise InductorLoweringError(
                    f"Lowering {node.target} returned buffer type {type(buffer)}, expected ComputedBuffer: {buffer}"
                )
            buffer_name_to_output_index[buffer.get_name()] = i

    new_buffers = graph_lowering.buffers[prior_buffers:]
    # pyrefly: ignore [unbound-name]
    assert buffer in new_buffers
    nodes = []
    extra_input_names = []
    new_node: torch.fx.Node

    # Explicitly track the mapping from node to Inductor buffer name.
    # First, map the original input nodes to their names.
    node_to_buf_name_mapping: dict[torch.fx.Node, str] = dict(
        zip(node._input_nodes, input_names, strict=True)
    )

    for i, buffer in enumerate(new_buffers):
        if not isinstance(buffer, ComputedBuffer) or not isinstance(
            buffer.data, (Pointwise, Reduction)
        ):
            raise InductorLoweringError(
                f"Lowering {node.target} returned buffer type {type(buffer)}, expected ComputedBuffer(Pointwise|Reduction): {buffer}"
            )
        if (elsewhere := _write_elsewhere(buffer)) is not None:
            where, instead = elsewhere
            raise InductorLoweringError(
                f"Lowering {node.target} writes its values {where}, which "
                "Helion device loops do not support: element-wise ops are "
                f"lowered position by position.  {instead}."
            )
        if i == len(new_buffers) - 1:
            new_node = node
            if nodes:
                new_node.kwargs = {**new_node.kwargs, "_extra_args": [*nodes]}
        else:
            new_node = create_extra_node(node, buffer, [*node._input_nodes, *nodes])

        # Store output index if this buffer corresponds to an output
        if buffer.get_name() in buffer_name_to_output_index:
            new_node.meta["output_index"] = buffer_name_to_output_index[
                buffer.get_name()
            ]

        lowering_cls = (
            PointwiseLowering
            if isinstance(buffer.data, Pointwise)
            else ReductionLowering
        )
        buffer.freeze_layout()

        current_input_nodes = new_node._input_nodes
        current_input_names = []
        for inp_node in current_input_nodes:
            current_input_names.append(node_to_buf_name_mapping[inp_node])

        used_input_names, input_slots = strip_unused_inputs(
            new_node,
            buffer.get_read_names(),
            dict(zip(current_input_nodes, current_input_names, strict=True)),
        )
        new_node.meta["lowering"] = lowering = lowering_cls(
            buffer, used_input_names, input_slots
        )
        lowering.input_layouts = input_layouts
        lowering.computes_in_fp32 = in_fp32
        new_node.meta["orig_node"] = node
        if isinstance(lowering, ReductionLowering):
            lowering.add_input_mask(new_node)
        nodes.append(new_node)
        extra_input_names.append(buffer.get_name())

        # Add this node to our mapping for future nodes to reference
        node_to_buf_name_mapping[new_node] = buffer.get_name()

    # After all nodes are created, build the output_nodes mapping for multi-output operations
    if len(result) > 1 and nodes:
        last_node = nodes[-1]  # The last node is the main node
        output_nodes = {}
        extra_deps = []
        for n in nodes:
            if "output_index" in n.meta:
                output_nodes[n.meta["output_index"]] = n.name
                if n is not last_node and n not in last_node._input_nodes:
                    extra_deps.append(n)
        last_node.meta["output_nodes"] = output_nodes
        if extra_deps:
            # Need to ensure that the last node depends on all output nodes to prevent DCE issues
            last_node.kwargs = {**last_node.kwargs, "_extra_deps": extra_deps}


def strip_unused_inputs(
    node: torch.fx.Node,
    used_input_names: OrderedSet[str],
    input_names: dict[torch.fx.Node, str],
) -> tuple[list[str], tuple[int, ...]]:
    """
    Replace unused inputs with None, retaining repeated used operands.

    The FX arguments also describe the operation to semantic matchers. Their
    multiplicity must survive even though Inductor names each input only once.

    Args:
        node: Node to mutate args of
        used_input_names: Set of input names that are used in the node's lowering.
        input_names: Mapping of node inputs to their names.

    Returns:
        Used names and a lowering slot for each occurrence. Slots preserve the
        input-name association if CSE later merges distinct nodes.
    """

    def mask_unused_inputs(n: torch.fx.Node) -> torch.fx.Node | None:
        if (name := input_names[n]) in used_input_names:
            slot = seen_names.setdefault(name, len(seen_names))
            input_slots.append(slot)
            return n
        return None

    assert len(input_names) == len(node._input_nodes)
    seen_names: dict[str, int] = {}
    input_slots: list[int] = []
    node.args = map_arg(node.args, mask_unused_inputs)
    node.kwargs = map_arg(node.kwargs, mask_unused_inputs)
    assert len(seen_names) == len(used_input_names)
    return [*seen_names], tuple(input_slots)


def create_extra_node(
    original_node: torch.fx.Node,
    buffer: ComputedBuffer,
    input_nodes: list[torch.fx.Node],
) -> torch.fx.Node:
    """When inductor lowerings produce multiple buffers,
    we add extra nodes to maintain a 1:1 mapping between fx nodes and buffers."""
    from ..language._tracing_ops import _inductor_lowering_extra

    graph = original_node.graph
    with graph.inserting_before(original_node):
        node = graph.create_node(
            "call_function",
            _inductor_lowering_extra,
            (input_nodes,),
            {},
            name=f"{original_node.name}_extra",
        )
    # Keep the logical sizes of intermediate results, including repeated
    # extents. Rounding even one of them to the physical lane count loses
    # its reduction mask (e.g. for a variance's squared deviations).
    sizes = [*map(to_symint, buffer.get_size())]
    with proxy_tensor.disable_proxy_modes_tracing(), exact_tensor_factories():
        node.meta["val"] = torch.empty(
            # pyrefly: ignore [no-matching-overload]
            sizes,
            dtype=buffer.get_dtype(),
            device=buffer.get_device(),
        )
    for key in ("stack_trace", "original_aten", "location"):
        node.meta[key] = original_node.meta.get(key, None)
    return node


def to_symint(x: object) -> torch.SymInt | int:
    if isinstance(x, (int, sympy.Integer)):
        return int(x)
    assert isinstance(x, sympy.Expr)
    return torch.SymInt(
        SymNode(x, CompileEnvironment.current().shape_env, int, hint=None)
    )


def _unpack_symint(x: torch.SymInt | int) -> sympy.Expr:
    if isinstance(x, torch.SymInt):
        return _symint_sympy_expr(x)
    if isinstance(x, int):
        # type: ignore [bad-return]
        return sympy.sympify(x)
    raise TypeError(f"Expected SymInt or int, got {type(x)}")


@dataclasses.dataclass
class InductorLowering(Lowering):
    buffer: ComputedBuffer
    input_names: list[str]
    # Each occurrence retains its original lowering slot. Slots are numbered
    # in first-seen order; CSE may merge them, but a repeated group cannot split.
    input_slots: tuple[int, ...]
    # Size and stride of each node input the inner function loads, by name.
    input_layouts: dict[str, tuple[list[sympy.Expr], list[sympy.Expr]]] = (
        dataclasses.field(default_factory=dict)
    )
    # A compound operation of 16-bit floats: the inner function widens its
    # 16-bit operands to fp32, computes in fp32 and rounds its result to the
    # node's dtype (``compound_sixteen_bit_dtype``).
    computes_in_fp32: bool = False

    def input_nodes(self, node: torch.fx.Node) -> list[torch.fx.Node]:
        """Value inputs aligned with lowering names, excluding scheduler edges."""
        if node.op != "call_function":
            # Rolled graph-boundary values can inherit a producer's metadata;
            # they do not call that producer or consume its operand slots.
            return []
        inputs = _value_input_occurrences(node)
        if len(inputs) != len(self.input_slots):
            raise exc.InternalError(
                AssertionError(
                    f"{node.name}: lowered value inputs changed "
                    f"({len(self.input_slots)} occurrences expected, {len(inputs)} found)"
                )
            )
        values: list[torch.fx.Node] = []
        for source, slot in zip(inputs, self.input_slots, strict=True):
            if slot == len(values):
                values.append(source)
            elif source is not values[slot]:
                raise exc.InternalError(
                    AssertionError(f"{node.name}: repeated lowered value input changed")
                )
        return values

    def host_scalar_operand(
        self,
        ctx: LoweringContext,
        node: torch.fx.Node,
        source: torch.fx.Node,
        value: ast.AST,
    ) -> ast.AST:
        """``value``, the code of the host scalar ``source``, in the type in which
        ``node`` computes with it."""
        backend = CompileEnvironment.current().backend
        fake_val = source.meta["val"]
        opmath_dtype = opmath_scalar_dtype(node)
        if (
            scale := scale_operand(
                ctx.cg,
                node,
                source,
                ctx.cg.device_function.user_sympy_expr,
                value,
            )
        ) is not None:
            return scale
        if (dtype := float_rounding_dtype(node, source)) is not None:
            # ``math.floor(s)`` of a float scalar among float tensors:
            # the float rounding, in the dtype the operator converts an
            # integer to (float32 for the opmath of 16-bit tensors, as
            # below).  The rounding of float32 scalars is a float32.
            text = ctx.cg.device_function.float_rounding_expr(fake_val, value)
            assert text is not None
            if opmath_dtype is not None:
                dtype = torch.float32
            return backend.cast_ast(expr_from_string(text), dtype)
        if isinstance(fake_val, (torch.SymFloat, float)):
            # Or a float a scalar node holds: a value computed from a
            # reduction dim's extent (``resolve_reduction_sizes``).
            # A SymFloat input is a float32 0-d tensor (see ``convert_arg``),
            # which promotes to float64 alongside a float64 tensor.
            computes_in_float64 = any(
                isinstance(val, torch.Tensor) and val.dtype == torch.float64
                for val in (node.meta["val"], *self.input_fake_tensors(node))
            )
            return backend.scalar_float_operand_ast(
                value, fake_val, computes_in_float64=computes_in_float64
            )
        if (
            isinstance(fake_val, (torch.SymInt, int))
            and not isinstance(fake_val, bool)
            and opmath_dtype is not None
        ):
            # An integer would take the 16-bit operand's type.
            return backend.scalar_integer_operand_ast(value)
        return value

    def input_asts(self, ctx: LoweringContext, node: torch.fx.Node) -> list[ast.AST]:
        def visit(n: torch.fx.Node) -> None:
            ast_val = cast("ast.AST", ctx.env[n])
            if isinstance(fake_val := n.meta["val"], torch.Tensor):
                if scan_inputs:
                    ast_val = scan_inputs.get(n, ast_val)
                if selected_inputs and fake_val.ndim:
                    from .triton.tracing_ops import broadcast_selected_singletons

                    ast_val = broadcast_selected_singletons(ctx.cg, n, ast_val, node)
                ast_val = backend.numeric_pointwise_operand(
                    ast_val, fake_val.dtype, node.target, device_function
                )
                # Keep the selected bf16 bits for a direct store. Only
                # materialize their exact numeric value when widening:
                # Triton's interpreter loses subnormals on a plain cast.
                if (
                    fake_val.dtype is torch.bfloat16
                    and node.target
                    in (
                        torch.ops.prims.convert_element_type.default,
                        torch.ops.aten.sum.default,
                        torch.ops.aten.sum.dim_IntList,
                    )
                    and ctx.where_components.get(n)
                ):
                    ast_val = backend.cast_where_arm(
                        ast_val, torch.bfloat16, torch.float32
                    )
                # Don't expand scalars (0-D tensors) - let Triton handle broadcasting naturally
                # Expanding scalars with [None, None] creates incorrect broadcast shapes
                # The expands_broadcast_dims() check lets FlyDSL skip the
                # Triton-style [None, :] expand its per-thread vectors don't need.
                if (
                    0 < fake_val.ndim <= ndim
                    and isinstance(self, PointwiseLowering)
                    and backend.flattened_tile_shares_one_index()
                    and (
                        compact := tile_strategy.flattened_broadcast_shape(
                            fake_val.shape, output_shape
                        )
                    )
                    is not None
                ):
                    ast_val = expr_from_string(
                        backend.reshape_expr("{tensor}", compact), tensor=ast_val
                    )
                elif (
                    fake_val.ndim < ndim
                    and fake_val.ndim > 0
                    and backend.expands_broadcast_dims()
                ):
                    expand = tile_strategy.broadcast_expand_dims(
                        tuple(fake_val.shape), output_shape
                    )
                    if expand:
                        ast_val = expr_from_string(
                            "{tensor}[" + ", ".join(expand) + "]",
                            tensor=ast_val,
                        )
            else:
                ast_val = self.host_scalar_operand(ctx, node, n, ast_val)
            if (
                isinstance(ast_val, ast.Name)
                and ast_val.id in device_function._constexpr_args
            ):
                # introduce a copy so triton doesn't complain about `id.to(...)` calls
                assert isinstance(ast_val, ExtendedAST)
                with ast_val:
                    copy_var = device_function.new_var(f"{ast_val.id}_", dce=True)
                    ctx.cg.add_statement(
                        statement_from_string(f"{copy_var} = {ast_val.id}")
                    )
                    input_asts.append(expr_from_string(f"{copy_var}"))
            else:
                input_asts.append(ast_val)

        device_function: DeviceFunction = ctx.cg.device_function
        tile_strategy = device_function.tile_strategy
        env = CompileEnvironment.current()
        backend = env.backend
        output_shape: tuple[int | torch.SymInt, ...] = tuple(
            map(to_symint, self.buffer.get_size())
        )
        ndim: int = len(output_shape)
        input_asts: list[ast.AST] = []
        selected_inputs = bool(env.logical_widths) and env.has_padded_factories
        broadcast = (
            (env.has_scan_or_gather or selected_inputs)
            and env.codegen_name == "triton"
            and isinstance(self, PointwiseLowering)
            and len(self.input_names) > 1
            and torch.Tag.pointwise in getattr(node.target, "tags", ())
        )
        selected_inputs = selected_inputs and broadcast
        scan_inputs = None
        if broadcast and env.has_scan_or_gather:
            from .triton.tracing_ops import broadcast_scan_inputs

            scan_inputs = broadcast_scan_inputs(ctx, node)
        for source in self.input_nodes(node):
            visit(source)
        assert len(input_asts) == len(self.input_names)
        return input_asts

    def input_fake_tensors(self, node: torch.fx.Node) -> list[torch.Tensor]:
        return [
            val
            for source in self.input_nodes(node)
            if isinstance(val := source.meta["val"], torch.Tensor)
        ]

    def codegen(self, ctx: LoweringContext, node: torch.fx.Node) -> object:
        raise NotImplementedError(
            f"codegen not implemented for {type(self).__name__}: {self.buffer}"
        )

    def install_kernel_handlers(
        self, ctx: LoweringContext, node: torch.fx.Node
    ) -> ContextManager[None]:
        return install_inductor_kernel_handlers(
            ctx.cg,
            dict(zip(self.input_names, self.input_asts(ctx, node), strict=True)),
        )


@contextlib.contextmanager
def install_inductor_kernel_handlers(
    cg: CodegenInterface,
    args: dict[str, ast.AST],
    load_check: Callable[[str, sympy.Expr], None] | None = None,
) -> Iterator[None]:
    with (
        _patched_inductor_config(),
        V.set_graph_handler(FakeGraphLowering()),
        V.set_ops_handler(GenerateASTFromInductor(cg, args, load_check)),
        V.set_kernel_handler(
            TritonKernel({}, features=SIMDKernelFeatures([], sympy.S.One))
        ),
    ):
        yield


@functools.cache
def dummy_gm() -> torch.fx.GraphModule:
    # (``symbolic_trace`` replaces ``nn.Module.__call__`` for its time.  A module that
    # another thread calls then raises: "module is not installed as a submodule".)
    graph = torch.fx.Graph()
    graph.output(None)
    return torch.fx.GraphModule({}, graph)


class FakeGraphLowering(HelionGraphLowering):
    def __init__(self) -> None:
        env = CompileEnvironment.current()
        super().__init__(dummy_gm(), shape_env=env.shape_env)
        # Ensure Inductor helpers see a valid current device
        self.current_device = env.device


def size1_reduction_positions(
    value_sizes: Sequence[int | torch.SymInt],
    result_sizes: Sequence[int | torch.SymInt],
) -> list[int] | None:
    """The result dim each dim of a size-1 reduction's input meets, or
    ``None`` when ``value_sizes`` are no such input's.

    Inductor lowers a reduction whose reduced dims all have extent 1
    element-wise (``Reduction.create``; ``PointwiseLowering`` then reshapes
    the result, ``_reshape_for_size1_reduction``), which is how a pointwise
    operand gets more dims than the result: ``x[tile][:, :, None].sum(-1)``
    reads a ``[tile0, tile1, 1]`` input for a ``[tile0, tile1]`` result.  The
    result drops the reduced dims and keeps the others in order, so the
    input's dims wider than 1 meet the result's in order, where
    right-aligning would pair ``tile1`` with ``tile0``.  A dim of extent 1,
    reduced or kept, binds nothing and meets none (-1).  Dims wider than 1
    that do not pair up, in order and with known-equal extents (a size-1
    reduction keeps its kept dims' very sizes), make no such input.  The
    backends' dim analyses place such an operand by it (CuTe's
    ``operand_positions``, Metal's ``positional_rebind``).
    """
    env = CompileEnvironment.current()

    def wide(sizes: Sequence[int | torch.SymInt]) -> list[int]:
        return [dim for dim, size in enumerate(sizes) if not env.known_equal(size, 1)]

    value_dims = wide(value_sizes)
    result_dims = wide(result_sizes)
    if len(value_dims) != len(result_dims) or not all(
        env.known_equal(value_sizes[dim], result_sizes[position])
        for dim, position in zip(value_dims, result_dims, strict=True)
    ):
        return None
    positions = [-1] * len(value_sizes)
    for dim, position in zip(value_dims, result_dims, strict=True):
        positions[dim] = position
    return positions


def _device_scale_operand(
    cg: CodegenInterface,
    node: Node,
    check: DeviceScale,
    value: ast.AST | None,
    source: Node,
    symbol: Callable[[sympy.Expr], str],
) -> ast.AST:
    """Check the scale before narrowing it, in the branch that uses it.

    Evaluating the original expression in fp32 can produce infinity, which
    eager accepts as a literal, even when the finite double overflows. An
    integer product can likewise wrap in a tile coordinate's int32.
    """
    backend = CompileEnvironment.current().backend
    overflow: str | None = None

    def wide(text: str, as_float: bool) -> str:
        if as_float:
            # A cast can already have read a Python literal in fp32.
            return backend.full_expr([], text, torch.float64)
        return backend.cast_expr(text, backend.dtype_str(torch.int64))

    def operand(arg: ScaleExpression | sympy.Expr | float, as_float: bool) -> str:
        if isinstance(arg, ScaleExpression):
            name = render(arg)
            return name if arg.floating == as_float else wide(name, as_float)
        if isinstance(arg, sympy.Expr):
            if (
                as_float
                and isinstance(arg, sympy.Symbol)
                and symbol_is_type(arg, (SymT.FLOAT, SymT.UNBACKED_FLOAT))
                and (info := HostFunction.current().expr_to_origin.get(arg)) is not None
                and info.origin.is_host()
            ):
                return cg.device_function.scalar_double(info.origin.host_str())
            name = symbol(arg)
            if (
                not as_float
                and node.target is not torch.ops.aten.add.Tensor
                and backend.codegen_name == "triton"
            ):
                # Triton can specialize an integer argument as uint64.
                # An int64 cast would wrap before the overflow check.
                # Materialize constexpr arguments too, as in loop_starts.
                cg.add_statement(
                    statement_from_string(
                        f"tl.static_assert(tl.where(True, {name}, {name}).dtype != "
                        "tl.uint64, 'scale operand must fit int64')"
                    )
                )
            return wide(name, as_float)
        return wide(constant_repr(arg), as_float)

    @functools.cache
    def render(expr: ScaleExpression) -> str:
        nonlocal overflow
        args = [operand(part, expr.floating or expr.rounding) for part in expr.operands]
        if expr.target in (operator.floordiv, operator.truediv, operator.mod):
            error = backend.device_error_stmt("division by zero in scale")
            cg.add_statement(statement_from_string(f"if {args[1]} == 0:\n    {error}"))
        if expr.rounding:
            limit = wide("float('inf')", True)
            error = backend.device_error_stmt("cannot round a nonfinite scale")
            cg.add_statement(
                statement_from_string(
                    f"if ~(({args[0]} < {limit}) & ({args[0]} > -{limit})):\n    {error}"
                )
            )
            text = backend.float_rounding_expr(expr.operation, args[0])
            if expr is not check.expression:
                text = wide(text, False)
        elif expr.target is operator.abs:
            text = backend.sympy_printer_expr(
                cast("sympy.Expr", sympy.Abs(sympy.Symbol(args[0])))
            )
        elif expr.target in (operator.floordiv, operator.mod) and not expr.floating:
            # Keep Python's sign corrections for integer division.
            operation = FloorDiv if expr.target is operator.floordiv else PythonMod
            parts = (sympy.Symbol(a, integer=True) for a in args)
            text = backend.sympy_printer_expr(cast("sympy.Expr", operation(*parts)))
        elif expr.target is operator.mod:
            # A device remainder takes the dividend's sign. Python
            # corrects the sign to the divisor's, even for a zero.
            a, b = args
            rem = cg.lift(expr_from_string(f"{a} % {b}"), prefix="scale_rem").id
            zero = backend.where_expr(
                f"{b} < 0",
                wide(backend.scalar_literal_expr(-0.0), True),
                wide("0.0", True),
            )
            corrected = backend.where_expr(
                f"({rem} < 0) != ({b} < 0)", f"{rem} + {b}", rem
            )
            text = backend.where_expr(f"{rem} == 0", zero, corrected)
        elif expr.target is operator.pow:
            exponent = expr.operands[1]
            assert isinstance(exponent, int)
            text = backend.sympy_printer_expr(
                sympy.Pow(sympy.Symbol(args[0]), exponent)
            )
        elif expr.target in (torch.sym_float, operator.pos):
            text = args[0]
        else:
            text = expr.operation.format(*args)
        result = cg.lift(expr_from_string(text), prefix="scale").id
        if (
            expr is check.expression
            and not expr.floating
            and is_integer_dtype(check.dtype)
        ):
            # Comparing the already wrapped result with int64 bounds
            # cannot detect an overflowing integer scale. Test the last
            # operation as well, before the accumulator takes the value.
            a = args[0]
            if expr.target is operator.add:
                overflow = f"(({a} ^ {result}) & ({args[1]} ^ {result})) < 0"
            elif expr.target is operator.sub:
                overflow = f"(({a} ^ {result}) & ({a} ^ {args[1]})) < 0"
            elif expr.target in (operator.abs, operator.neg):
                overflow = f"{a} == {-(2**63)}"
            elif expr.target is operator.mul:
                b = args[1]
                # Exact division recovers a factor iff the product fit.
                # Never divide by zero or INT64_MIN by -1.
                special = f"(({b} == 0) | ({b} == -1))"
                divisor = backend.where_expr(special, wide("1", False), b)
                overflow = (
                    f"(({b} == -1) & ({a} == {-(2**63)})) | "
                    f"(~{special} & (({result} // ({divisor})) != {a}))"
                )
        return result

    if check.expression is None:
        fake = source.meta["val"]
        floating = isinstance(fake, (float, torch.SymFloat))
        if value is not None:
            text = ast.unparse(value)
        elif isinstance(fake, (int, float)):
            text = constant_repr(fake)
        else:
            text = symbol(fake._sympy_())
        scalar = cg.lift(expr_from_string(wide(text, floating)), prefix="scale").id
    else:
        scalar = render(check.expression)
        # Keep the last rounding as a double until after the range check.
        floating = check.expression.floating or check.expression.rounding
    dtype = check.dtype
    if dtype is torch.float64 or (
        dtype.is_floating_point and not floating and torch.finfo(dtype).max >= 2**64
    ):
        return expr_from_string(scalar)
    if dtype.is_floating_point:
        limit = torch.finfo(dtype).max
        bound = wide(repr(limit), True)
        infinity = wide("float('inf')", True)
        condition = (
            f"(({scalar} > {bound}) & ({scalar} < {infinity})) | "
            f"(({scalar} < -{bound}) & ({scalar} > -{infinity}))"
        )
    else:
        bounds = torch.iinfo(dtype)
        if floating:
            low = wide(repr(float(bounds.min)), True)
            high = wide(repr(float(bounds.max + 1)), True)
            condition = f"~(({scalar} >= {low}) & ({scalar} < {high}))"
        elif dtype is torch.int64:
            if overflow is None:
                return expr_from_string(scalar)
            condition = overflow
        else:
            low = bounds.min if dtype.is_signed else -bounds.max
            condition = f"({scalar} < {low}) | ({scalar} > {bounds.max})"
            if overflow is not None:
                condition = f"({overflow}) | ({condition})"
    error = backend.device_error_stmt(check.message)
    cg.add_statement(statement_from_string(f"if {condition}:\n    {error}"))
    if (
        is_integer_dtype(dtype)
        and check.expression is not None
        and check.expression.rounding
    ):
        # Restore the integer after the check. Narrowing the double
        # directly to int8 need not wrap like narrowing the accumulator.
        return expr_from_string(wide(scalar, False))
    return expr_from_string(scalar)


def scale_check(node: Node, source: Node) -> HostScalarCheck | DeviceScale | None:
    """The check that supplies a replacement for this operand, if any."""
    keyword = _SCALE_KEYWORDS.get(node.target)
    if keyword is None or node.kwargs.get(keyword) is not source:
        return None
    if (device := node.meta.get(DEVICE_SCALE)) is not None:
        return device
    check = node.meta.get(DEVICE_SCALE_CHECK)
    if check is None and (checks := node.meta.get(HOST_SCALAR_CHECKS)):
        check = checks[0]
    if check is not None and (
        is_integer_dtype(check.scale_dtype) or isinstance(check.scalar, ScaleExpression)
    ):
        return check
    return None


def scale_operand(
    cg: CodegenInterface,
    node: Node,
    source: Node,
    symbol: Callable[[sympy.Expr], str],
    value: ast.AST | None = None,
) -> ast.AST | None:
    """Give the operation the same number whose conversion we checked."""
    check = scale_check(node, source)
    if isinstance(check, DeviceScale):
        return _device_scale_operand(cg, node, check, value, source, symbol)
    if check is not None:
        return cg.device_function.checked_scale(
            check, on_device=DEVICE_SCALE_CHECK in node.meta
        )
    return None


def emit_scale_check(cg: CodegenInterface, node: Node) -> None:
    if (check := node.meta.get(DEVICE_SCALE_CHECK)) is not None:
        # Only the device can decide whether this branch or iteration
        # executes. Specialize on the overflow bit, so valid scales
        # share the normal kernel and pay no device-side check.
        fn = cg.device_function
        overflow = fn.new_var("scale_overflow")
        fn.constexpr_arg(overflow, fn.scale_failure(check))
        error = CompileEnvironment.current().backend.device_error_stmt(check.message)
        cg.add_statement(statement_from_string(f"if {overflow}:\n    {error}"))


class PointwiseLowering(InductorLowering):
    def codegen(self, ctx: LoweringContext, node: torch.fx.Node) -> object:
        emit_scale_check(ctx.cg, node)
        if node.target is torch.ops.aten.clone.default:
            result = CompileEnvironment.current().backend.emit_virtual_clone(ctx, node)
            if result is not None:
                return result
        return self.codegen_from_input_asts(ctx, node, self.input_asts(ctx, node))

    def codegen_from_input_asts(
        self,
        ctx: LoweringContext,
        node: torch.fx.Node,
        input_asts: list[ast.AST],
        *,
        kernel_handlers: ContextManager[None] | None = None,
    ) -> object:
        """Lower this pointwise node with explicitly supplied tensor values."""
        # Validate broadcasting of tile block dimensions to catch shape mismatches
        self._check_block_broadcast_compatibility(ctx, node)
        assert len(input_asts) == len(self.input_names)
        indices = [sympy.Symbol(f"i{n}") for n in range(len(self.buffer.data.ranges))]
        with (
            install_inductor_kernel_handlers(
                ctx.cg,
                dict(zip(self.input_names, input_asts, strict=True)),
                load_check=functools.partial(
                    self._check_position_preserving_load, node, indices
                ),
            )
            if kernel_handlers is None
            else kernel_handlers
        ):
            output_name = _unpack_opsvalue(self.buffer.data.inner_fn(indices))
            result = expr_from_string(output_name)
        backend = CompileEnvironment.current().backend
        if (dtype := _rounded_result_dtype(node)) is not None:
            result = backend.cast_ast(result, dtype)
        result = backend.pointwise_result_ast(node, result)

        result = self._reshape_for_size1_reduction(ctx, node, result, input_asts)
        # A singleton reduction became a pointwise load in Inductor,
        # bypassing the backend's reduction_expr. It still adds +0.0.
        if node.target in (
            torch.ops.aten.sum.default,
            torch.ops.aten.sum.dim_IntList,
            torch.ops.aten.mean.default,
            torch.ops.aten.mean.dim,
        ):
            output = node.meta["val"]
            source = node.args[0]
            if (
                isinstance(output, torch.Tensor)
                and output.dtype.is_floating_point
                and isinstance(source, torch.fx.Node)
                and size1_reduction_positions(source.meta["val"].shape, output.shape)
                is not None
            ):
                result = expr_from_string(
                    backend.float_sum_with_identity("{value}"), value=result
                )
        return result

    def _check_position_preserving_load(
        self,
        node: torch.fx.Node,
        indices: list[sympy.Symbol],
        name: str,
        index: sympy.Expr,
    ) -> None:
        """Refuse a load of a node input at another position than the output's.

        Every backend lowers an element-wise node from the values its inputs
        hold at the output element's position (``GenerateASTFromInductor.load``
        returns the input's value whatever the index).  That is right when the
        index walks the input's own dims in order: ``sum(stride[d] * i[k])``
        over its dims of extent > 1, each with its own output variable and in
        the same order (broadcasting right-aligns them, a size-1 reduction
        turned element-wise keeps the other dims), with no offset.  An
        index-remapping decomposition (``torch.flip`` reads ``n - 1 - i``,
        ``torch.rot90``, a padded or shifted read, a gather) would silently
        compute the identity.  Loads of buffers produced inside the same
        lowering are inductor's own and not checked.
        """
        if name not in self.input_layouts:
            return
        size, stride = self.input_layouts[name]
        ranges = self.buffer.data.ranges
        variables = set(indices)
        unit = {
            var: 0 for var, extent in zip(indices, ranges, strict=True) if extent == 1
        }
        constant: sympy.Expr = sympy.S.Zero
        coefficients: dict[sympy.Symbol, sympy.Expr] = {}
        linear = True
        for term in sympy.Add.make_args(sympy.expand(index.xreplace(unit))):
            # The terms of an index expression are expressions.
            term = cast("sympy.Expr", term)
            used = term.free_symbols & variables
            if not used:
                constant = sympy.Add(constant, term)
                continue
            if len(used) != 1:
                linear = False
                break
            var = cast("sympy.Symbol", next(iter(used)))
            coefficient = sympy.Mul(term, sympy.Pow(var, -1))
            if coefficient.free_symbols & variables:
                linear = False
                break
            coefficients[var] = sympy.Add(
                coefficients.get(var, sympy.S.Zero), coefficient
            )
        walked = [
            coefficient
            for var in indices
            if (coefficient := coefficients.get(var, sympy.S.Zero)) != 0
        ]
        dims = [
            step
            for extent, step in zip(size, stride, strict=True)
            if extent != 1 and step != 0
        ]
        shape_env = CompileEnvironment.current().shape_env
        if not (
            linear
            and len(walked) == len(dims)
            and shape_env.simplify(constant) == 0
            and all(
                shape_env.simplify(sympy.Add(coefficient, sympy.Mul(-1, step))) == 0
                for coefficient, step in zip(walked, dims, strict=True)
            )
        ):
            raise exc.UnsupportedIndexRemapping(
                op=node.meta.get("orig_node", node).target, index=index
            )

    def _reshape_for_size1_reduction(
        self,
        ctx: LoweringContext,
        node: torch.fx.Node,
        result: ast.AST,
        input_asts: list[ast.AST] | None = None,
    ) -> ast.AST:
        # When Inductor converts a size-1 reduction to a Pointwise op, the
        # buffer has fewer ranges than the inputs.  This happens when the
        # literal 1 comes from ops like unsqueeze or keepdim=True (e.g.,
        # val.unsqueeze(0).sum(0) where val is [D] — the unsqueeze creates
        # [1, D], Inductor sees sum over literal-1 dim, converts to Pointwise
        # with ranges [D], but the inner_fn still produces a 2-D value).
        # Reshape the result to match the expected output shape.
        output_val = node.meta.get("val")
        if (
            not ctx.cg.device_function.tile_strategy.supports_index_rank_expansion()
            and isinstance(output_val, torch.Tensor)
            and output_val.ndim > len(self.buffer.data.ranges)
        ):
            # Cute lowers one element per thread, so synthetic size-1 view dims
            # (from unsqueeze/keepdim paths rewritten to pointwise) must collapse
            # back to the underlying scalar expression.
            inputs = (
                input_asts if input_asts is not None else self.input_asts(ctx, node)
            )
            if len(inputs) == 1:
                return inputs[0]

        max_input_ndim = max(
            (inp.ndim for inp in self.input_fake_tensors(node)), default=0
        )
        if max_input_ndim > len(self.buffer.data.ranges) and isinstance(
            output_val, torch.Tensor
        ):
            shape_str = ctx.cg.device_function.tile_strategy.shape_str(
                [*output_val.size()]
            )
            result = expr_from_string(
                CompileEnvironment.current().backend.reshape_expr(
                    "{result}", shape_str
                ),
                result=result,
            )
        return result

    def get_masked_value(self, node: torch.fx.Node) -> float | bool | None:
        return inductor_masked_value(self, node)

    def _check_block_broadcast_compatibility(
        self, ctx: LoweringContext, node: torch.fx.Node
    ) -> None:
        """Detect invalid broadcasting between tile-related dimensions in pointwise ops.

        This guards against patterns like subtracting a reduced tensor without
        keepdim from a 2D tile, which would otherwise silently broadcast along
        the wrong axis (e.g., [M, N] - [M] -> [M, N] by aligning on N).

        We right-align shapes and then, per-dimension, verify that there aren't
        two distinct non-1 symbolic sizes that are not known-equal. This is more
        robust than relying solely on block-id provenance and works even if
        upstream rewrites introduced fresh symbolic expressions.
        """
        env = CompileEnvironment.current()
        inputs = self.input_fake_tensors(node)
        if len(inputs) < 2:
            return

        # Right-align shapes for broadcasting comparison
        shapes: list[list[int | torch.SymInt]] = [[*t.size()] for t in inputs]
        max_rank = max((len(s) for s in shapes), default=0)
        for i, s in enumerate(shapes):
            pad = max_rank - len(s)
            if pad > 0:
                shapes[i] = [1] * pad + s

        def is_one(x: int | torch.SymInt) -> bool:
            if isinstance(x, int):
                return x == 1
            if isinstance(x, torch.SymInt):
                expr = _symint_expr(x)
                if isinstance(expr, sympy.Integer):
                    return int(expr) == 1
                # Treat tiles with a fixed block size of 1 as broadcastable-1
                block_id = env.get_block_id(x)
                if block_id is not None:
                    bs = env.block_sizes[block_id]
                    if isinstance(bs.block_size_source, FixedBlockSizeSource):
                        val = bs.block_size_source.value
                        if isinstance(val, int):
                            return val == 1
                        if isinstance(val, torch.SymInt):
                            vexpr = _symint_expr(val)
                            return isinstance(vexpr, sympy.Integer) and int(vexpr) == 1
                return False
            return False

        def block_sizes_proven_equal(block_ids: set[int]) -> bool:
            block_infos = [env.block_sizes[bid] for bid in block_ids]
            block_symbols = [info.symbol() for info in block_infos]
            base_symbol = block_symbols[0]
            if all(base_symbol == symbol for symbol in block_symbols[1:]):
                return True

            known_config_sizes = [
                size
                for info in block_infos
                if isinstance(
                    size := info.from_config(ctx.cg.device_function.config),
                    (int, torch.SymInt),
                )
            ]
            if len(known_config_sizes) == len(block_infos):
                base_config_size = known_config_sizes[0]
                if all(
                    env.known_equal(base_config_size, size)
                    for size in known_config_sizes[1:]
                ):
                    return True

            known_sizes = [
                info.size
                for info in block_infos
                if isinstance(info.size, (int, torch.SymInt))
            ]
            if len(known_sizes) != len(block_infos):
                return False
            base_size = known_sizes[0]
            return all(env.known_equal(base_size, size) for size in known_sizes[1:])

        # Check each dimension independently
        for dim in range(max_rank):
            non_one_sizes = [s[dim] for s in shapes if not is_one(s[dim])]
            if non_one_sizes:
                base_size = non_one_sizes[0]
                if all(
                    isinstance(size_i, (int, torch.SymInt))
                    and env.known_equal(base_size, size_i)
                    for size_i in non_one_sizes[1:]
                ):
                    continue

            # First, see if multiple distinct block-ids appear in this dim
            block_ids: set[int] = set()
            for s in shapes:
                size_i = s[dim]
                if is_one(size_i):
                    continue
                block_id = env.resolve_block_id(size_i)
                if block_id is not None:
                    block_ids.add(env.canonical_block_id(block_id))
            if len(block_ids) >= 2:
                if not block_sizes_proven_equal(block_ids):
                    raise exc.ShapeMismatch(
                        str(shapes[0]),
                        ", ".join(map(str, shapes[1:])),
                    )
                continue

            # Otherwise, fall back to strict symbolic inequality among non-1 sizes
            exprs: set[object] = set()
            for s in shapes:
                size_i = s[dim]
                if is_one(size_i):
                    continue
                block_id = env.resolve_block_id(size_i)
                if block_id is not None:
                    exprs.add(
                        env.block_sizes[env.canonical_block_id(block_id)].symbol()
                    )
                    continue
                if isinstance(size_i, torch.SymInt):
                    expr = _symint_expr(size_i)
                    exprs.add(env.specialize_expr(expr) if expr is not None else size_i)
                else:
                    exprs.add(size_i)
            if len(exprs) >= 2:
                raise exc.ShapeMismatch(
                    str(shapes[0]),
                    ", ".join(map(str, shapes[1:])),
                )

    def _check_reduction_broadcast_keepdim(self, node: torch.fx.Node) -> None:
        """Reject a reduction result broadcast against a *different* tile axis.

        This is the missing-``keepdim`` bug: e.g.
        ``x[tile_m, :] - torch.amax(x[tile_m, :], dim=1)`` drops the reduced N
        axis, then the surviving M axis is right-aligned onto N (``[M, N] - [M]``).
        It is rejected on **every** backend at graph-build time (so the error is
        config- and backend-independent), unlike the size-coincidence leniency in
        :meth:`_check_block_broadcast_compatibility` which would otherwise let
        ``[M, N] - [M]`` through whenever the M and N block sizes happen to match.

        The check is gated on an operand actually being a reduction result, so it
        does **not** touch structurally-identical but legitimately-handled
        patterns such as matmul-epilogue column-vector / aux-tensor broadcasts
        (``acc + colvec[tile_m]``), which the backend's epilogue classifier owns
        and rejects with its own actionable diagnostics.
        """
        env = CompileEnvironment.current()
        if not any(
            isinstance(inp.meta.get("lowering"), ReductionLowering)
            for inp in node.all_input_nodes
        ):
            return
        inputs = self.input_fake_tensors(node)
        if len(inputs) < 2:
            return

        shapes: list[list[int | torch.SymInt]] = [[*t.size()] for t in inputs]
        max_rank = max((len(s) for s in shapes), default=0)
        for i, s in enumerate(shapes):
            pad = max_rank - len(s)
            if pad > 0:
                shapes[i] = [1] * pad + s

        def is_one(x: int | torch.SymInt) -> bool:
            if isinstance(x, int):
                return x == 1
            expr = _symint_expr(x)
            if isinstance(expr, sympy.Integer):
                return int(expr) == 1
            block_id = env.get_block_id(x)
            if block_id is not None:
                bs = env.block_sizes[block_id]
                if isinstance(bs.block_size_source, FixedBlockSizeSource):
                    val = bs.block_size_source.value
                    if isinstance(val, int):
                        return val == 1
                    vexpr = _symint_expr(val) if isinstance(val, torch.SymInt) else None
                    return isinstance(vexpr, sympy.Integer) and int(vexpr) == 1
            return False

        for dim in range(max_rank):
            symbols: set[object] = set()
            for s in shapes:
                size_i = s[dim]
                if is_one(size_i):
                    continue
                block_id = env.resolve_block_id(size_i)
                if block_id is not None:
                    symbols.add(
                        env.block_sizes[env.canonical_block_id(block_id)].symbol()
                    )
            # Two *distinct* tile axes aligned in the same broadcast position is a
            # wrong-axis (missing-keepdim) reduction broadcast, even when their
            # current sizes coincide.
            if len(symbols) >= 2:
                raise exc.ShapeMismatch(
                    str(shapes[0]),
                    ", ".join(map(str, shapes[1:])),
                )


@dataclasses.dataclass
class ReductionLowering(InductorLowering):
    def __init__(
        self,
        buffer: ComputedBuffer,
        input_names: list[str],
        input_slots: tuple[int, ...],
    ) -> None:
        super().__init__(buffer, input_names, input_slots)
        reduction = self.buffer.data
        assert isinstance(reduction, Reduction)
        reduction_ranges = reduction.reduction_ranges
        if len(reduction_ranges) != 1:
            raise exc.MultipleReductionDims
        # In Inductor IR, reduction_ranges holds sizes, not loop vars.
        # Support both symbolic and constant sizes by allocating/looking up
        # a matching reduction dimension in the current environment.
        reduction_size = reduction_ranges[0]

        env = CompileEnvironment.current()
        if isinstance(reduction_size, sympy.Symbol):
            block_index: int | None = env.get_block_id(reduction_size)
            if block_index is None:
                # A tile whose block size is a host value: the dim reads as
                # that value's symbol (``CompileEnvironment.fixed_block_id``).
                block_index = env.fixed_block_id(reduction_size)
            if block_index is not None:
                env.record_reduction_over(block_index)
                # A registered extent is a config value, not a tile coordinate.
                # Its reduction alias carries the full symbolic domain and can
                # own lanes independently in a materialized consumer stage.
                if env.registered_extent_owner(block_index) is not None:
                    block_index = env.allocate_reduction_dimension(
                        to_symint(reduction_size)
                    ).block_id
        elif isinstance(reduction_size, (int, sympy.Integer)):
            # Allocate or find a reduction dimension matching this size.
            # Convert to a SymInt when needed.
            size_symint_or_int = to_symint(reduction_size)
            block_index = env.allocate_reduction_dimension(size_symint_or_int).block_id
        elif isinstance(reduction_size, sympy.Expr):
            # Handle symbolic expressions (including those with only block size symbols)
            if contains_only_block_size_symbols(reduction_size):
                size_symint = to_symint(reduction_size)
                block_index = env.allocate_reduction_dimension(size_symint).block_id
            else:
                block_index = None
        else:
            raise exc.ReductionOnNonTile(reduction_size)
        if block_index is None:
            # A dim no block covers: a bare symbol that is not a block size
            # (a runtime int), or one a config value sizes
            # (``hl.zeros([tile, helion.next_power_of_2(foo)])``).
            size: object = reduction_size
            config_size = (
                env.config_value_expression(reduction_size)
                if isinstance(reduction_size, sympy.Expr)
                else None
            )
            if isinstance(config_size, ConfigValueExpression):
                size = (
                    f"{config_size}, a size the config sets (size a tunable "
                    "reduction dim with hl.register_block_size)"
                )
            raise exc.ReductionOnNonTile(size)
        self.block_index: int = block_index

    @property
    def reduction_type(self) -> str:
        reduction = self.buffer.data
        assert isinstance(reduction, Reduction)
        return reduction.reduction_type

    def add_input_mask(self, node: torch.fx.Node) -> None:
        """Modify the node to apply masking for the reduction if needed."""
        reduction_type = self.reduction_type
        input_dtype = None
        for inp in node.all_input_nodes:
            if isinstance(inp.meta["val"], torch.Tensor):
                input_dtype = inp.meta["val"].dtype
                break
        assert input_dtype is not None
        default = ir.Reduction.default_accumulator(reduction_type, input_dtype)
        assert isinstance(default, (float, int, bool))
        mask_node_inputs(node, default)

    def codegen(self, ctx: LoweringContext, node: torch.fx.Node) -> object:
        completed = CompileEnvironment.current().backend.emit_completed_matmul_sum(
            ctx, node
        )
        if completed is not None:
            return completed
        reduction = self.buffer.data
        assert isinstance(reduction, Reduction)
        indices = [sympy.Symbol(f"i{n}") for n in range(len(reduction.ranges))]
        reduction_indices = [
            sympy.Symbol(f"i{n}")
            for n in range(len(indices), len(indices) + len(reduction.reduction_ranges))
        ]
        with self.install_kernel_handlers(ctx, node):
            # codegen the pointwise part before reduction
            output_name = _unpack_opsvalue(
                self.buffer.data.inner_fn(indices, reduction_indices)
            )

        from .generate_ast import GenerateAST

        if not isinstance(ctx.cg, GenerateAST):
            raise exc.NotAllowedInHelperFunction

        state = CodegenState(
            ctx.cg,
            fx_node=node,
        )
        inputs = self.input_fake_tensors(node)

        if len(inputs) == 1:
            repr_input = inputs[0]
        else:
            # TODO(jansel): combine multiple inputs into a single fake value
            raise NotImplementedError("reductions with >1 input")

        dims = self.reduced_dims(node, repr_input)
        if len(dims) != 1:
            raise exc.MultipleReductionDims

        env = CompileEnvironment.current()

        active_block_id = env.backend.reduction_active_block_id(
            state, node, dims[0], repr_input.size(dims[0])
        )
        if active_block_id is not None:
            strategy = env.backend.create_block_reduction_strategy(
                state, active_block_id
            )
        elif env.block_sizes[self.block_index].reduction:
            strategy = ctx.cg.device_function.tile_strategy.get_reduction_strategy(
                self.block_index
            )
        else:
            strategy = env.backend.create_block_reduction_strategy(
                state, self.block_index
            )

        env.backend.validate_reduction_input(
            state, strategy.block_index, repr_input, dims[0]
        )
        if (emitter := strategy.emitter) is not None:
            emitter.record_reduction(state)
        from .reduction_strategy import PersistentReductionStrategy

        # The bound of BLOCK + c - n can simplify to BLOCK itself. A
        # tile mask still doesn't cover the independently selected size.
        if isinstance(strategy, PersistentReductionStrategy) or (
            env.logical_widths
            and not env.block_sizes[strategy.block_index].reduction
            and isinstance(width := repr_input.size(dims[0]), torch.SymInt)
            and width._sympy_() in env.logical_widths.values()
        ):
            output_name = self._mask_padded_range_lanes(
                ctx,
                node,
                output_name,
                reduction,
                dims[0],
                repr_input,
                env.block_sizes[strategy.block_index].size,
            )
        result_ast = strategy.codegen_reduction(
            state,
            env.backend.numeric_reduction_operand(
                output_name, reduction.src_dtype, ctx.cg.device_function
            ),
            reduction.reduction_type,
            dims[0],
            repr_input,
            node.meta["val"],
        )
        # For looped reductions, the actual value is assigned after the loop in
        # the strategy's outer_suffix. Casting at this point would reference the
        # result before it is defined. The strategy is responsible for casting
        # to the final dtype in that case.
        from .reduction_strategy import (
            LoopedReductionStrategy,
        )  # local import to avoid cycles

        if isinstance(strategy, LoopedReductionStrategy):
            # Mark this node as having a delayed result so downstream codegen can
            # avoid emitting an early assignment or dtype assert.
            node.meta["delayed_result"] = True
            return result_ast

        # Non-looped reductions compute the value inline; cast now to ensure the
        # result dtype matches torch.* semantics reflected in meta["val"].dtype.
        desired_dtype = node.meta["val"].dtype
        if (
            desired_dtype is torch.bfloat16
            and reduction.reduction_type == "sum"
            and isinstance(operand := node.args[0], torch.fx.Node)
            and ctx.where_components.get(operand)
        ):
            # Use the matching rounding operation for the sum's fp32
            # accumulator. A plain interpreter cast can drop a subnormal.
            return env.backend.cast_where_arm(result_ast, torch.float32, desired_dtype)
        return env.backend.cast_ast(result_ast, desired_dtype)

    def reduced_dims(self, node: torch.fx.Node, fake_input: torch.Tensor) -> list[int]:
        """The dims of ``fake_input``, the operand of ``node``, that it reduces."""
        return self._get_reduction_dims(node.meta["orig_node"], fake_input)

    def get_masked_value(self, node: torch.fx.Node) -> float | bool | None:
        # reduction types that preserve zeroness
        if self.reduction_type in {"sum", "prod", "min", "max"}:
            value = inductor_masked_value(self, node)
            if value == 0:
                return value
        return None

    @staticmethod
    def _mask_padded_range_lanes(
        ctx: LoweringContext,
        node: torch.fx.Node,
        input_name: str,
        reduction: Reduction,
        dim: int,
        fake_input: torch.Tensor,
        block_size: object,
    ) -> str:
        """The reduction's input with the lanes of a padded ``hl.arange``
        past its length set to the reduction's identity.

        ``hl.load(x, [i, hl.arange(200)])`` has 256 lanes, and an op between
        the load and the reduction makes the 56 past the range nonzero
        (``row + 1.0``, an ``amax`` of a negative row): reduced, they would
        count as elements, also in a mean that divides by 200.  A reduction
        dim of the range's own length (a tile kernel's) masks them already, and
        a backend that masks them itself leaves the input alone
        (``Backend.mask_padded_range_lanes``).  ``codegen`` takes reductions
        of one tensor input, whose fake value ``fake_input`` is.
        """
        from .indexing_strategy import codegen_padding
        from .inductor_lowering_extra import padded_range_lengths

        (value,) = [
            arg
            for arg in node.all_input_nodes
            if isinstance(arg.meta["val"], torch.Tensor)
        ]
        physical_dims = None
        if CompileEnvironment.current().codegen_name == "triton":
            fn = ctx.cg.device_function
            physical_dims = fn.tile_strategy.physical_dims(fake_input.shape)
            lengths = codegen_padding(value, fn, physical_dims=physical_dims)
        else:
            lengths = padded_range_lengths(value, fake_input.ndim)
        if (
            lengths is None
            or len(lengths) != fake_input.ndim
            or (length := lengths[dim]) is None
            or block_size == length
        ):
            return input_name
        identity = Reduction.default_accumulator(
            reduction.reduction_type, reduction.src_dtype
        )
        # A scalar, as ``add_input_mask`` asserts of every reduction.
        assert isinstance(identity, (bool, int, float))
        backend = CompileEnvironment.current().backend
        # The reduction strategy works on physical axes. A mask with the
        # logical rank would broadcast the operand back out before reducing.
        rank = fake_input.ndim
        if physical_dims is not None:
            dim = next(i for i, axes in enumerate(physical_dims) if dim in axes)
            rank = len(physical_dims)
        masked = (
            backend.where_expr(length, input_name, constant_repr(identity))
            if isinstance(length, str)
            else backend.mask_padded_range_lanes(
                input_name, length, dim, rank, constant_repr(identity)
            )
        )
        if masked is None:
            return input_name
        return ctx.cg.lift(expr_from_string(masked), prefix="padded_range_masked").id

    @staticmethod
    def _get_reduction_dims(node: torch.fx.Node, fake_input: torch.Tensor) -> list[int]:
        if fake_input.ndim == 1:
            return [0]

        dims = node.kwargs.get("dim", node.kwargs.get("dims"))
        if dims is None:
            # Decomposition may change the overload (e.g. any.default into
            # amax.default). Positional arguments belong to the actual FX target,
            # while original_aten describes the user operation for diagnostics.
            target = node.target
            assert isinstance(target, torch._ops.OpOverload)
            schema = target._schema
            assert isinstance(schema, torch._C.FunctionSchema)
            for index, arg in enumerate(schema.arguments):
                if arg.name in {"dim", "dims"}:
                    dims = (
                        node.args[index]
                        if index < len(node.args)
                        else arg.default_value
                    )
                    break
            if dims is None:
                dims = [*range(fake_input.ndim)]

        if not isinstance(dims, (list, tuple)):
            dims = [dims]

        result = []
        for dim in dims:
            if not isinstance(dim, (int, sympy.Integer)):
                raise exc.InvalidReductionDim(dim)
            dim = int(dim)
            if dim < 0:
                dim = fake_input.ndim + dim
            if not (0 <= dim < fake_input.ndim):
                raise exc.ReductionDimInvalidForShape(dim, fake_input.shape)
            result.append(dim)
        return result


class APIFuncLowering(Lowering):
    def __init__(self, api_func: object) -> None:
        super().__init__()
        assert is_api_func(api_func)
        self.api_func: APIFunc = api_func

    def codegen(self, ctx: LoweringContext, node: torch.fx.Node) -> object:
        assert not node.kwargs
        ast_args = [*map_arg(node.args, lambda arg: ctx.env[arg])]
        proxy_args = [*map_arg(node.args, lambda arg: arg.meta["val"])]

        env = CompileEnvironment.current()
        codegen_fn = self.api_func._codegen.lookup(
            env.codegen_name,
            backend_name=env.backend_name,
            what=f"codegen for API function {self.api_func.__qualname__}",
        )
        from .generate_ast import GenerateAST

        if not isinstance(ctx.cg, GenerateAST):
            raise exc.NotAllowedInHelperFunction

        return codegen_fn(
            CodegenState(
                ctx.cg,
                fx_node=node,
                env=ctx.env,
                # pyrefly: ignore [bad-argument-type]
                proxy_args=proxy_args,
                # pyrefly: ignore [bad-argument-type]
                ast_args=ast_args,
            ),
        )

    @staticmethod
    def normalize_args_kwargs(
        api_func: APIFunc,
        node: torch.fx.Node,
    ) -> None:
        bound = api_func._signature.bind(*node.args, **node.kwargs)
        bound.apply_defaults()
        node.args = (*bound.arguments.values(),)
        node.kwargs = {}

    def get_masked_value(self, node: torch.fx.Node) -> float | bool | None:
        if self.api_func._get_masked_value is not None:
            return self.api_func._get_masked_value(node)
        return None


class _NoConfigScalar(Exception):
    """A scalar that the config does not settle (``config_scalar_value``)."""


# Python's operations on scalars as a device graph records them.  Each takes
# Python numbers and returns what Python computes for it.  ``//`` of floats
# is none of them: the graph has the floor of the quotient in its place
# (PyTorch's ``SymFloat.__floordiv__``). Backends with _lift_host_division
# preserve host operands' // before that rewrite.
_SCALAR_OPERATIONS: frozenset[object] = frozenset(
    {
        operator.add,
        operator.sub,
        operator.mul,
        operator.truediv,
        operator.neg,
        operator.pos,
        operator.abs,
        operator.mod,
        operator.pow,
        math.floor,
        math.ceil,
        round,
        torch.sym_float,
    }
)


def _is_of_tunables_exactly(node: Node) -> bool:
    """Whether an integer's expression keeps the operations that produced it.

    A nested loop captures an outer integer by expression alone. A rounding
    of ordered arithmetic on tunables, like ``math.floor(n * 0.29 * 100)``,
    can be replayed there, as can a quotient of integers.

    Each loop reads its own copy of a tunable, which counts as the tunable here.  If a
    loop assigns the copy again, ``config_scalar_value`` has no number for the integer
    (``names_a_carried_value``).
    """
    from .compile_environment import CompileEnvironment

    value = node.meta.get("val")
    if not isinstance(value, torch.SymInt):
        return False
    host = HostFunction.current()
    expression = host.compiler_state.float_source_expr(value._sympy_())
    origins = host.expr_to_origin
    declared = {
        symbol
        for tunable in CompileEnvironment.current().tunable_values.values()
        if isinstance(tunable, (torch.SymInt, torch.SymFloat))
        and (symbol := tunable._sympy_()) not in origins
    }

    def exact(part: sympy.Basic) -> bool:
        if part in declared or isinstance(part, sympy.Float):
            return True
        if isinstance(
            part,
            (
                OrderedFloat,
                ToFloat,
                IntTrueDiv,
                CeilToInt,
                FloorToInt,
                RoundToInt,
                TruncToInt,
            ),
        ):
            return all(map(exact, part.args))
        # pyrefly: ignore [missing-attribute]
        return bool(part.is_integer) and all(map(exact, part.args))

    return (
        bool(expression.free_symbols)
        and expression.free_symbols <= declared
        and exact(expression)
    )


def replays_a_config_scalar(node: Node) -> bool:
    """Whether ``config_scalar_value`` knows the operation of ``node``."""
    from ..language import _tracing_ops
    from ..language.tunable_ops import _get_tunable

    return (
        node.op == "call_function"
        and not node.kwargs
        and (
            node.target in _SCALAR_OPERATIONS
            or node.target in (_get_tunable, _tracing_ops._new_var)
            or _is_of_tunables_exactly(node)
        )
    )


def config_scalar_value(
    node: object, config: Config, graph_infos: Sequence[GraphInfo]
) -> object:
    """The value under ``config`` of ``node``, a scalar of device code that
    the config settles: a number, a tunable that the device loop declares, a
    copy of either (``_new_var``, an argument of a nested graph of
    ``graph_infos``), or Python's arithmetic on such values.  It is computed
    by that arithmetic on the config's numbers, operation by operation in
    the order of the kernel's source, as the statements compute it outside a
    kernel (but for ``//``: ``_SCALAR_OPERATIONS``).  None for any other
    scalar, and where a statement raises for the config (a division by a
    tunable that is zero).

    The FX operations also preserve literal signs, including -0.0 which
    SymPy cannot distinguish from +0.0.

    Whether a loop carries a copied name is not asked here: the caller
    knows that the scalar is a value of the config
    (``settled_by_the_config``)."""
    from ..language import _tracing_ops
    from ..language.tunable_ops import _get_tunable
    from .device_ir import NodeArgsGraphInfo

    def value(node: object) -> object:
        if node is None or isinstance(node, (int, float, bool)):
            return node
        if not isinstance(node, Node):
            raise _NoConfigScalar
        while node.op == "placeholder":
            graph = node.graph
            info = next((info for info in graph_infos if info.graph is graph), None)
            if not isinstance(info, NodeArgsGraphInfo):
                raise _NoConfigScalar
            node = info.placeholder_to_outer_arg(node)
        if not replays_a_config_scalar(node):
            raise _NoConfigScalar
        if node.target is _get_tunable:
            (name,) = node.args
            assert isinstance(name, str)
            return config[name]
        if node.target is _tracing_ops._new_var:
            (copied,) = node.args
            return value(copied)
        if node.target not in _SCALAR_OPERATIONS:
            expression = node.meta["val"]._sympy_()
            if names_a_carried_value(expression, graph_infos):
                raise _NoConfigScalar
            host = HostFunction.current()
            expression = host.compiler_state.float_source_expr(expression)
            assert isinstance(expression, sympy.Expr)
            return host.resolve_tunable_expr(expression, config)
        operation = cast("Callable[..., object]", node.target)
        return operation(*map(value, node.args))

    try:
        return value(node)
    except (_NoConfigScalar, ArithmeticError, ValueError, KeyError):
        return None


def _reads_by_name(user: Node) -> bool:
    """Whether ``user`` reads its operand by the name of its variable: the
    ``_phi`` behind a loop or a branch, which makes one name of the value
    ahead of it and the one that it assigns, the output of a loop's or a
    branch's graph, which that ``_phi`` reads, and a branch, which names
    what its arms read.  A number has no name."""
    from ..language import _tracing_ops

    return user.op == "output" or user.target in (
        _tracing_ops._phi,
        _tracing_ops._if,
    )


@dataclasses.dataclass
class SympyExprLowering(Lowering):
    expr: sympy.Expr
    # Whether the node is a float that device code computes from the config
    # alone (``settled_by_the_config``).
    of_the_config: bool = False

    def codegen(self, ctx: LoweringContext, node: torch.fx.Node) -> object:
        device_function = ctx.cg.device_function
        if self.of_the_config:
            # The number that the statements compute.  The expression's value
            # can be a double beside it (``config_scalar_value``), and a power
            # selects eager's kernel by the double.
            value = config_scalar_value(
                node, device_function.config, device_function.graph_infos()
            )
            if isinstance(value, float):
                backend = CompileEnvironment.current().backend
                return expr_from_string(backend.scalar_literal_expr(value))
        return expr_from_string(device_function.user_sympy_expr(self.expr))

    def get_masked_value(self, node: torch.fx.Node) -> float | bool | None:
        if isinstance(self.expr, sympy.Integer):
            return int(self.expr)
        if isinstance(self.expr, sympy.Float):
            return float(self.expr)
        return None


_PLAIN_TRUE_DIVISION_TARGETS: frozenset[object] = frozenset(
    {
        torch.ops.aten.div.Tensor,
        torch.ops.aten.div.Scalar,
        torch.ops.aten.true_divide.Tensor,
        torch.ops.aten.true_divide.Scalar,
    }
)
_MODE_DIVISION_TARGETS: frozenset[object] = frozenset(
    {torch.ops.aten.div.Tensor_mode, torch.ops.aten.div.Scalar_mode}
)


def functional_target(node: torch.fx.Node) -> object:
    """``node``'s target, or for an in-place aten op the functional overload
    it lowers as (``_functional_twins``): ``x.div_(y)`` is ``aten.div.Tensor``
    to a table keyed by target."""
    return _functional_twins().get(node.target, node.target)  # pyrefly: ignore [no-matching-overload]


def _is_plain_true_division(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a true division whose quotient is the node's result.

    ``div(..., rounding_mode=None)`` counts; ``trunc``/``floor`` modes, floor
    division and remainder lower their quotient into a rounding step inside the
    same node, so an approximate quotient would change the integer result.
    """
    target = functional_target(node)
    if target in _PLAIN_TRUE_DIVISION_TARGETS:
        return True
    if target in _MODE_DIVISION_TARGETS:
        return _division_rounding_mode(node) is None
    return False


def _division_rounding_mode(node: torch.fx.Node) -> object:
    """The ``rounding_mode`` of ``node``, an ``aten.div`` with one."""
    if len(node.args) > 2:
        return node.args[2]
    return node.kwargs.get("rounding_mode")


def _is_floor_division(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a floor division: ``//``, ``floor_divide`` and
    ``div`` with ``rounding_mode="floor"`` all trace to that ``aten.div``."""
    return (
        functional_target(node) in _MODE_DIVISION_TARGETS
        and _division_rounding_mode(node) == "floor"
    )


# Quotient dtypes the GPU backends divide in fp32 (16-bit operands widened).
_FP32_DIVIDED_DTYPES = (torch.float32, torch.float16, torch.bfloat16)


def libdevice_import(name: str, alternate: str) -> str:
    """``name``, a libdevice function that the Triton backend imports by name
    (``fast_expf``, ``fast_dividef``), as the device code calls it: imported
    under ``alternate`` when the kernel's host or device function or an
    ``hl.triton_kernel`` source mentions the name, and in a kernel with
    ``hl.inline_triton`` code, whose locals
    could take it.  The alias is reserved against the inline Triton code's
    names, as ``interpreter_hasattr`` reserves its helper."""
    from .triton.inline_triton_ops import inline_module_names

    fn = DeviceFunction.current()
    # Record the compiler's own calls, including ones that will be
    # outlined and those lowered on a temporary helper DeviceFunction.
    fn.codegen.device_function.reads_fast_libdevice = True
    names = inline_module_names(fn)
    if (
        name not in names
        and not fn.codegen.device_function._has_raw_inline
        and fn.module_helper_name(name, alternate) == name
    ):
        return name
    alias = fn.reserve_module_helper_name(
        alternate, f"{alternate}_", libdevice_import, source_names=names, libdevice=name
    )
    fn.codegen.ensure_module_statements(
        f"from triton.language.extra.libdevice import {name} as {alias}",
        generated_helpers=True,
    )
    return alias


def rounds_its_quotient(node: torch.fx.Node) -> bool:
    """Whether ``node`` is a truncating or a floor division: ``div`` with a
    rounding mode, which ``//`` and ``floor_divide`` decompose to.  One wrong
    last bit in a quotient that is truncated is a whole unit in the result
    (an approximate 33 / 33 truncates to 0), and eager's floor division
    divides exactly (``inductor_lowering_extra._floor_divide_float``), so
    its divisions are the correctly rounded one."""
    return node.target in _MODE_DIVISION_TARGETS and not _is_plain_true_division(node)


def _rounds_before_truncating(
    node: torch.fx.Node, dtype: torch.dtype, device: torch.device
) -> bool:
    """Whether eager on ``device`` rounds the quotient of ``node``, a
    truncating division computed in ``dtype``, to that dtype before it
    truncates it.  Its tensor-by-tensor kernel divides in the dtype, so a
    16-bit quotient of 2.9998 is 3 by then; with a host scalar for a divisor
    it multiplies by the scalar's fp32 reciprocal and truncates that product.
    XPU's fp16 kernel truncates the unrounded quotient (2144 / 65 is 32
    there and 33 on CUDA); its bf16 kernel rounds first."""
    if dtype == torch.float16 and device.type == "xpu":
        return False
    divisor = node.args[1]
    return (
        dtype in (torch.float16, torch.bfloat16)
        and isinstance(divisor, torch.fx.Node)
        and isinstance(divisor.meta["val"], torch.Tensor)
    )


def division_dtype(node: torch.fx.Node) -> torch.dtype | None:
    """The dtype ``node`` divides in: its result dtype, or the wider one its
    tensor operands promote to.  ``x.div_(y)`` with a float32 ``x`` and a
    float64 ``y`` lowers as ``aten.div`` on operands Inductor has promoted to
    float64, and only the result is cast back to the dtype of ``x``
    (``prepare_node_lowering``).  None when the result is not a tensor."""
    result = node.meta.get("val")
    if not isinstance(result, torch.Tensor):
        return None
    operands = [
        value
        for source in _value_input_occurrences(node)
        if isinstance(value := source.meta["val"], torch.Tensor)
    ]
    if not operands:
        return result.dtype
    _, promoted = elementwise_dtypes(
        *operands, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )
    return torch.promote_types(result.dtype, promoted)


class GenerateASTFromInductor(DefaultHandler):
    def __init__(
        self,
        cg: CodegenInterface,
        input_name_lookup: dict[str, ast.AST],
        load_check: Callable[[str, sympy.Expr], None] | None = None,
    ) -> None:
        super().__init__()
        backend = CompileEnvironment.current().backend
        self.parent_handler: InductorOpOverrides = backend.inductor_op_overrides()
        self.handler_overrides: HandlerOpOverrides = backend.handler_op_overrides()
        self.cg = cg
        self.input_name_lookup = input_name_lookup
        self.load_check = load_check
        # The backends whose lowerings call module helpers they reserve
        # against inline Triton code (``libdevice_import``, the fast_math
        # exp's wrapper).
        self._marks_helper_calls = backend.uses_triton_compiler

    def _cast_ast(self, x: ast.AST, target_dtype: torch.dtype) -> ast.AST:
        backend = CompileEnvironment.current().backend
        return backend.cast_ast(x, target_dtype)

    def _cast_scalar_ast(self, x: ast.AST, target_dtype: torch.dtype) -> ast.AST:
        # Cast a bare scalar (e.g. lifted from an index expr). Backends whose
        # cast syntax needs a runtime object override cast_scalar_ast; the base
        # default uses cast_ast.
        backend = CompileEnvironment.current().backend
        return backend.cast_scalar_ast(x, target_dtype)

    def _to_ast(self, x: object) -> ast.AST:
        if isinstance(x, ast.AST):
            return x
        return self._parse_op(x)

    def _parse_op(self, x: object) -> ast.AST:
        """The AST of an expression the parent handler returned (or one of
        its operands), which is written in the backend's device language."""
        backend = CompileEnvironment.current().backend
        return backend.parse_op_expression(_unpack_opsvalue(x))

    def _lift(self, expr: ast.AST) -> str:
        if self._marks_helper_calls:
            # The lowerings call the module helpers they reserve by name (the
            # fast_math exp's wrapper, the libdevice aliases): mark the calls,
            # so that a raw inline snippet's name renames them with the
            # helpers.
            marked = ast.Expr(cast("ast.expr", expr))
            self.cg.device_function.mark_generated_module_statement(marked)
        return self.cg.lift_pointwise(expr).id

    def _expected_tensor_dtype(self) -> torch.dtype | None:
        """Best-effort retrieval of the current FX node's tensor dtype."""
        current_node = V.current_node
        if current_node is None:
            return None
        val = current_node.meta.get("val")
        if isinstance(val, torch.Tensor):
            return val.dtype
        return None

    def _create_cast_expr(self, x: object, target_dtype: torch.dtype) -> ast.AST:
        """Create a backend cast expression from AST or string input.

        Args:
            x: Input value (AST node or string/OpsValue)
            target_dtype: Target dtype

        Returns:
            AST expression for the cast operation
        """
        x_ast = self._to_ast(x)
        return self._cast_ast(x_ast, target_dtype)

    def _maybe_cast_to_expected_dtype(self, expr: ast.AST) -> ast.AST:
        """Cast expression to expected dtype if needed.

        Args:
            expr: Input expression to potentially cast

        Returns:
            Original or casted expression
        """
        expected_dtype = self._expected_tensor_dtype()
        if expected_dtype is None:
            return expr
        return self._create_cast_expr(expr, expected_dtype)

    def _default(
        self, name: str, args: tuple[object, ...], kwargs: dict[str, object]
    ) -> str:
        return self._lift(
            self._parse_op(getattr(self.parent_handler, name)(*args, **kwargs))
        )

    def to_dtype(
        self,
        x: object,
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> str:
        """Emit explicit backend cast to enforce final dtype conversion.

        We avoid delegating to the parent handler to prevent reliance on global
        device context during compute-type selection, and to guarantee a visible
        cast in generated code that matches PyTorch's dtype semantics.
        """
        override = self.handler_overrides.to_dtype(self, x, dtype, src_dtype)
        if override is not None:
            return override
        cast_expr = self._create_cast_expr(x, dtype)
        return self._lift(cast_expr)

    def sigmoid(self, x: object) -> str:  # type: ignore[override]
        if CompileEnvironment.current().backend.codegen_name != "triton":
            return self._default("sigmoid", (x,), {})

        # Triton sigmoid expects fp32/fp64 inputs; enforce fp32 compute, then cast back.
        inner_name = self._lift(self._create_cast_expr(x, torch.float32))

        env = CompileEnvironment.current()
        if env.settings.fast_math and env.backend.uses_triton_compiler:
            # libdevice's fast_dividef / fast_expf exist on the Triton backend
            # only; TileIR shares the Triton codegen and keeps the exact form.
            # The exponent is of -|x| so it never overflows (``fast_expf`` of a
            # large argument gave inf, and 1 / inf NaN on XPU): for x >= 0
            # sigmoid is 1 / (1 + e), for x < 0 it is e / (1 + e) = e * r.
            fast_expf = libdevice_import("fast_expf", "_helion_libdevice_fast_expf")
            fast_dividef = libdevice_import(
                "fast_dividef", "_helion_libdevice_fast_dividef"
            )
            exponential = self._lift(
                expr_from_string(f"{fast_expf}(-tl.abs({inner_name}))")
            )
            reciprocal = self._lift(
                expr_from_string(f"{fast_dividef}(1.0, 1.0 + {exponential})")
            )
            result = expr_from_string(
                f"tl.where({inner_name} >= 0, {reciprocal}, {exponential} * {reciprocal})"
            )
        else:
            result = self._parse_op(self.parent_handler.sigmoid(inner_name))

        expected_dtype = self._expected_tensor_dtype()
        if expected_dtype is not None and expected_dtype != torch.float32:
            result = self._maybe_cast_to_expected_dtype(result)
        return self._lift(result)

    def _division_dtype(self) -> torch.dtype | None:
        """The dtype the current FX node divides in (``division_dtype``)."""
        node = V.current_node
        return None if node is None else division_dtype(node)

    def _div_rn(self, a: object, b: object, dtype: torch.dtype | None) -> str | None:
        """The correctly rounded fp32 quotient of a division computed in
        ``dtype`` when that is done in fp32 (32-bit and 16-bit floats) and the
        backend's ``/`` is not correctly rounded
        (``HandlerOpOverrides.div_rn``), else None."""
        if dtype not in _FP32_DIVIDED_DTYPES:
            return None
        return self.handler_overrides.div_rn(self, a, b)

    def div_rn(self, a: object, b: object) -> str:  # type: ignore[override]
        """The round-to-nearest quotient a lowering asks for (floor division,
        ``addcdiv``, a statistic's sum over its count).

        Inductor's Triton ``div_rn`` picks ``tl.div_rn`` by the dtype its
        operands carry, and the names this handler passes carry none, so it
        fell back to ``/``: floor division then floored the approximate
        quotient (``div.full`` gives 33 / 33 just below 1, so ``33 // 33``
        was 0).

        ``addcdiv`` and the statistics (``torch.mean``, ``torch.var``) ask
        so that their quotient rounds as eager's, not because an integer
        comes out of it: under ``fast_math`` they keep ``/``.

        A quotient that keeps ``/`` (those, a float64 one, any on a backend
        without a rounded division) is this handler's ``truediv``, which is
        what Inductor's own ``div_rn`` comes to for operands without a
        dtype.  It is not asked: PyTorch before 2.12 has no ``div_rn`` among
        its op overrides.
        """
        node = V.current_node
        if (
            CompileEnvironment.current().settings.fast_math
            and node is not None
            and not rounds_its_quotient(node)
        ):
            return self.truediv(a, b)
        dtype = self._division_dtype()
        if dtype is None and node is not None:
            # ``torch.var_mean`` divides its variance's sum at a node of two
            # tensors: in their dtype.
            results = node.meta.get("val")
            if isinstance(results, (tuple, list)) and all(
                isinstance(result, torch.Tensor) for result in results
            ):
                dtypes = {result.dtype for result in results}
                dtype = dtypes.pop() if len(dtypes) == 1 else None
        exact = self._div_rn(a, b, dtype)
        return self.truediv(a, b) if exact is None else exact

    def mul_rn(self, a: object, b: object) -> str:  # type: ignore[override]
        """The product a lowering rounds before it uses it: the backend's
        (``HandlerOpOverrides.mul_rn``), else Inductor's."""
        rounded = self.handler_overrides.mul_rn(self, a, b)
        return self._default("mul_rn", (a, b), {}) if rounded is None else rounded

    def truediv(self, a: object, b: object) -> str:  # type: ignore[override]
        """Divide; under ``fast_math`` the Triton backend takes the approximate divide.

        Triton's ``/`` on fp32 is ``div.full.f32`` (2 ulp over the full range,
        a reciprocal and a multiply), and so is the CuTe backend's
        (``HelionCuteDSLOpOverrides.truediv``).  ``fast_dividef`` is
        ``div.approx.ftz.f32``: cheaper at the same 2 ulp, but a subnormal
        divisor gives +-inf, a subnormal quotient flushes to zero and a
        divisor above 2**126 gives 0, so it is only emitted when the
        ``fast_math`` setting opts the kernel into approximations.  Like
        Triton's ``/``, the result stays fp32 (half-precision and integer
        operands are promoted to fp32 first). A 16-bit true division rounds
        at the node boundary (``_rounded_result_dtype``). TileIR
        shares the Triton codegen but has no libdevice ``fast_dividef``, so
        it keeps ``/`` under the setting.

        A quotient its node truncates (``div`` with ``rounding_mode="trunc"``;
        the floor mode's comes through ``div_rn``) is the correctly rounded
        one where the backend has it (``HandlerOpOverrides.div_rn``),
        with or without ``fast_math``: one wrong last bit there is a whole
        unit in the result.  Inductor's lowering truncates ``/``, which gave
        ``torch.div(33., 33., rounding_mode="trunc")`` as 0.  That quotient
        is then rounded to a 16-bit dtype where eager's is
        (``_rounds_before_truncating``) and widened again, for a backend's
        ``trunc`` that takes no 16-bit value.  The quotient by a scalar
        kernel argument is this correctly rounded one as well, where eager
        multiplies by the scalar's reciprocal (41 * RN(1 / 41) truncates to
        0): for 16-bit tensors on a CUDA device it is computed from the
        scalar as a float32 and rounded once it is truncated
        (``_truncates_a_host_scalar_division``).
        """
        env = CompileEnvironment.current()
        node = V.current_node
        if node is not None and rounds_its_quotient(node):
            dtype = division_dtype(node)
            exact = self._div_rn(a, b, dtype)
            if exact is None:
                return self._default("truediv", (a, b), {})
            if dtype is not None and _rounds_before_truncating(node, dtype, env.device):
                rounded = self._cast_ast(self._to_ast(exact), dtype)
                return self._lift(self._cast_ast(rounded, torch.float32))
            return exact
        if not env.backend.uses_triton_compiler or not env.settings.fast_math:
            return self._default("truediv", (a, b), {})
        if node is None or not _is_plain_true_division(node):
            return self._default("truediv", (a, b), {})
        if self._division_dtype() not in _FP32_DIVIDED_DTYPES:
            return self._default("truediv", (a, b), {})
        fast_dividef = libdevice_import(
            "fast_dividef", "_helion_libdevice_fast_dividef"
        )
        return self._lift(
            expr_from_string(
                f"{fast_dividef}({{a}}, {{b}})",
                a=self._create_cast_expr(a, torch.float32),
                b=self._create_cast_expr(b, torch.float32),
            )
        )

    def rsqrt(self, x: object) -> str:  # type: ignore[override]
        override = self.handler_overrides.rsqrt(self, x)
        if override is not None:
            return override
        backend_name = CompileEnvironment.current().backend_name
        if backend_name == "pallas":
            return self._lift(expr_from_string("lax.rsqrt({x})", x=self._to_ast(x)))
        try:
            return self._default("rsqrt", (x,), {})
        except NotImplementedError:
            # Some backend op handlers do not implement rsqrt directly.
            # Fall back to reciprocal(sqrt(x)) so lowering remains backend-agnostic.
            return self.reciprocal(self.sqrt(x))

    def _integer_binary(self, name: str, x: object, y: object) -> str:
        override = self.handler_overrides.integer_binary(self, name, x, y)
        if override is not None:
            return override
        return self._default(name, (x, y), {})

    def _integer_shift(self, name: str, x: object, y: object) -> str:
        """``x << y`` or ``x >> y`` of a shift node.

        Eager converts the count to the dtype that it shifts in, which wraps
        a literal, and shifts every bit out when the converted count is
        negative or at least the width of that dtype: the result is zero,
        and the sign of each element for the right shift of a signed dtype.
        The backends' shift by such a count is undefined.  LLVM folds it
        into an arbitrary value wherever it can evaluate the count (a
        literal, a constant tensor such as ``torch.full_like(x, 9)``, a
        block size), and at run time PTX's shift takes the low 32 bits of a
        64-bit count.

        - A literal count that is out of range states the result without
          shifting by it, and one in range is shifted by as it is.
        - Any other count (a tensor, a host scalar, a block size) is tested
          in the generated code as eager's kernels test it: not negative
          and below the width.  The test selects zero in place of a left
          shift or of the right shift of an unsigned dtype, and the last
          bit as the count of the right shift of a signed dtype.  A count
          that its own ops keep in range (``x << (y & 7)``,
          ``_integer_bounds``) is not tested.

        A shift that the lowering of another op emits is left as it is.
        """
        node = V.current_node
        if node is None or not _is_shift_node(node):
            return self._shift(name, x, y, self._expected_tensor_dtype())
        # The dtype that the lowering has promoted the operands to, in
        # which eager shifts too.  The node's own dtype is narrower for an
        # in-place shift by a count of a wider dtype.
        dtype = _shift_dtype(node)
        if dtype is None or dtype.is_floating_point or dtype == torch.bool:
            return self._shift(name, x, y, dtype)
        count = node.args[1]
        bits = torch.iinfo(dtype).bits
        keeps_sign = name == "bitwise_right_shift" and dtype.is_signed
        if isinstance(count, int):
            # A negative converted count is at least 2 ** (bits - 1) unsigned.
            if count & ((1 << bits) - 1) < bits:
                return self._shift(name, x, y, dtype)
            if keeps_sign:
                last_bit = self._default("constant", (bits - 1, dtype), {})
                return self._shift(name, x, last_bit, dtype)
            zero = self._default("constant", (0, dtype), {})
            return self._default("bitwise_and", (x, zero), {})
        bounds = _integer_bounds(count)
        if bounds is not None and bounds[0] >= 0 and bounds[1] < bits:
            # A count that its own ops keep in range, such as ``y & 7``.
            return self._shift(name, x, y, dtype)
        # Eager's test of the count, in the count's own type: not negative
        # (no unsigned count is; a backend that holds one in a signed type
        # reads the upper half of its range as negative) and below the width.
        zero = self._select_arm(0, dtype)
        width = self._default("constant", (bits, dtype), {})
        in_range = self._default(
            "bitwise_and",
            (
                self._default("ge", (y, zero), {}),
                self._default("lt", (y, width), {}),
            ),
            {},
        )
        if keeps_sign:
            last_bit = self._select_arm(bits - 1, dtype)
            taken = self._default(
                "where", (in_range, self._select_arm(y, dtype), last_bit), {}
            )
            return self._shift(name, x, taken, dtype)
        shifted = self._shift(name, x, y, dtype, selected=True)
        joined = self.handler_overrides.join_arm(self, zero, shifted, dtype)
        return self._default(
            "where", (in_range, shifted, zero if joined is None else joined), {}
        )

    def _select_arm(self, value: object, dtype: torch.dtype) -> object:
        """``value``, an integer literal or an operand, as an arm of a
        select whose other arm has ``dtype``."""
        override = self.handler_overrides.select_arm(self, value, dtype)
        if override is not None:
            return override
        if isinstance(value, int):
            return self._default("constant", (value, dtype), {})
        return value

    def _shift(
        self,
        name: str,
        x: object,
        y: object,
        dtype: torch.dtype | None,
        *,
        selected: bool = False,
    ) -> str:
        """The backend's shift of ``x`` by ``y``, computed in ``dtype``.
        ``selected``: the result is used where ``y`` is in range only,
        behind a select on it."""
        override = self.handler_overrides.integer_shift(
            self, name, x, y, dtype, selected=selected
        )
        if override is not None:
            return override
        return self._default(name, (x, y), {})

    def floordiv(self, x0: object, x1: object) -> str:
        return self._integer_binary("floordiv", x0, x1)

    def truncdiv(self, x0: object, x1: object) -> str:
        return self._integer_binary("truncdiv", x0, x1)

    def mod(self, x0: object, x1: object) -> str:
        return self._integer_binary("mod", x0, x1)

    def remainder(self, x0: object, x1: object) -> str:
        return self._integer_binary("remainder", x0, x1)

    def bitwise_left_shift(self, x0: object, x1: object) -> str:
        return self._integer_shift("bitwise_left_shift", x0, x1)

    def bitwise_right_shift(self, x0: object, x1: object) -> str:
        return self._integer_shift("bitwise_right_shift", x0, x1)

    def neg(self, x: object) -> str:  # type: ignore[override]
        override = self.handler_overrides.neg(self, x)
        if override is not None:
            return override
        return self._default("neg", (x,), {})

    def abs(self, x: object) -> str:  # type: ignore[override]
        override = self.handler_overrides.abs(self, x)
        if override is not None:
            return override
        return self._default("abs", (x,), {})

    def isnan(self, x: object) -> str:  # type: ignore[override]
        return self._float_test("isnan", x)

    def isinf(self, x: object) -> str:  # type: ignore[override]
        return self._float_test("isinf", x)

    def signbit(self, x: object) -> str:  # type: ignore[override]
        return self._float_test("signbit", x)

    def eq(self, a: object, b: object) -> str:  # type: ignore[override]
        return self._compare("eq", a, b)

    def ne(self, a: object, b: object) -> str:  # type: ignore[override]
        return self._compare("ne", a, b)

    def lt(self, a: object, b: object) -> str:  # type: ignore[override]
        return self._compare("lt", a, b)

    def le(self, a: object, b: object) -> str:  # type: ignore[override]
        return self._compare("le", a, b)

    def gt(self, a: object, b: object) -> str:  # type: ignore[override]
        return self._compare("gt", a, b)

    def ge(self, a: object, b: object) -> str:  # type: ignore[override]
        return self._compare("ge", a, b)

    def _compare(self, name: str, a: object, b: object) -> str:
        dtypes = self.compared_dtypes(name)
        override = self.handler_overrides.compare(self, name, a, b, dtypes)
        if override is not None:
            return override
        return self._default(name, (a, b), {})

    @staticmethod
    def compared_dtypes(name: str) -> frozenset[torch.dtype]:
        """The dtypes of the tensors that the node being lowered compares,
        when that node is the compare ``name`` itself (``torch.eq``, ``ne``,
        ``lt``, ``le``, ``gt``, ``ge`` of two tensors or of a tensor and a
        number): the values it compares are then elements of those tensors,
        and a number in their dtype.  Empty when the node being lowered is
        another operation, whose lowering compares values of its own."""
        node = V.current_node
        packet = getattr(torch.ops.aten, name)
        if not isinstance(node, torch.fx.Node) or node.target not in (
            packet.Tensor,
            packet.Scalar,
        ):
            return frozenset()
        values = (
            operand.meta.get("val")
            for operand in node.args
            if isinstance(operand, torch.fx.Node)
        )
        return frozenset(
            value.dtype for value in values if isinstance(value, torch.Tensor)
        )

    def _float_test(self, name: str, x: object) -> str:
        dtype = self.tested_dtype(name)
        override = self.handler_overrides.float_test(self, name, x, dtype)
        if override is not None:
            return override
        return self._default(name, (x,), {})

    @staticmethod
    def tested_dtype(name: str) -> torch.dtype | None:
        """The dtype of the tensor that the node being lowered tests, when
        that node is ``torch.<name>`` itself (``isnan``, ``isinf``,
        ``signbit``): the value it tests is then an element of that tensor.

        None when the node being lowered is another operation, whose
        lowering asks for the test of a value of its own:
        ``torch.remainder`` for the signs of a remainder and a divisor that
        it holds in fp32, floor division for its operands.  The dtypes of
        such a node's tensors do not say what the tested value is.  None
        also when what the node tests is no tensor."""
        node = V.current_node
        target = getattr(torch.ops.aten, name).default
        if not isinstance(node, torch.fx.Node) or node.target is not target:
            return None
        operand = node.args[0]
        value = operand.meta.get("val") if isinstance(operand, torch.fx.Node) else None
        return value.dtype if isinstance(value, torch.Tensor) else None

    def maximum(self, a: object, b: object) -> str:  # type: ignore[override]
        override = self.handler_overrides.maximum(self, a, b)
        if override is not None:
            return override
        return self._default("maximum", (a, b), {})

    def minimum(self, a: object, b: object) -> str:  # type: ignore[override]
        override = self.handler_overrides.minimum(self, a, b)
        if override is not None:
            return override
        return self._default("minimum", (a, b), {})

    def pow(self, a: object, b: object) -> str:  # type: ignore[override]
        override = self.handler_overrides.pow(self, a, b)
        if override is not None:
            return override
        return self._default("pow", (a, b), {})

    def mul(self, a: object, b: object) -> str:  # type: ignore[override]
        # Retain the legacy dtype correction for non-opmath Triton products.
        # Opmath products round once at the FX node boundary instead, including
        # fused inner math such as the scalar multiplication in add(alpha=...).
        if not CompileEnvironment.current().backend.uses_triton_compiler:
            return self._default("mul", (a, b), {})

        result_expr = self._parse_op(self.parent_handler.mul(a, b))

        expected_dtype = self._expected_tensor_dtype()
        current_node = V.current_node
        # Keep the legacy args-only scope; kwargs must not newly enable this
        # inner-operation cast for unrelated FX operators.
        if (
            current_node is not None
            and any(isinstance(arg, (int, float, bool)) for arg in current_node.args)
            and expected_dtype is not None
            and expected_dtype != torch.float32
            and _rounded_result_dtype(current_node) != expected_dtype
            # Eager's floor division by a host scalar keeps its quotient, a
            # product with the scalar's reciprocal, in float32.
            and not _is_floor_division(current_node)
            and not computes_in_fp32(current_node)
        ):
            result_expr = self._maybe_cast_to_expected_dtype(result_expr)

        return self._lift(result_expr)

    def load(self, name: str, index: sympy.Expr) -> str:
        # The input's value is the one at the output element's position;
        # ``load_check`` refuses an index that names another.
        if self.load_check is not None:
            self.load_check(name, index)
        return self.cg.lift(self.input_name_lookup[name]).id

    def index_expr(self, expr: sympy.Expr, dtype: torch.dtype) -> str:
        name = self.cg.lift(
            expr_from_string(self.cg.device_function.user_sympy_expr(expr))
        ).id

        # If the lifted symbol refers to a `tl.constexpr` kernel
        # argument (for example a tile/block size constant such as
        # `_BLOCK_SIZE_1`) the resulting value is not a tensor and
        # does not need casting.
        if name in self.cg.device_function._constexpr_args:
            return name

        return self._lift(self._cast_scalar_ast(expr_from_string(name), dtype))


_SHIFT_PACKETS = frozenset(
    {
        torch.ops.aten.bitwise_left_shift,
        torch.ops.aten.bitwise_right_shift,
        torch.ops.aten.__lshift__,
        torch.ops.aten.__rshift__,
    }
)


# The ops whose result holds the elements of their first argument.
_SAME_ELEMENTS = frozenset(
    {
        subscript,
        torch.ops.aten.unsqueeze.default,
        torch.ops.aten.squeeze.default,
        torch.ops.aten.squeeze.dim,
        torch.ops.aten.squeeze.dims,
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten.expand.default,
        torch.ops.aten.permute.default,
        torch.ops.aten.alias.default,
        torch.ops.aten.clone.default,
    }
)


def integer_rounds_before_bf16(
    src_dtype: torch.dtype | None, dtype: torch.dtype, node: object = None
) -> bool:
    """Whether to keep the fp32 rounding of an integer on its way to bf16.

    Eager rounds 16842753 to 16842752 in fp32, then to 16777216 in bf16.
    MLIR folds even an explicit pair of casts to one that gives 16908288.
    Add positive zero at the integer's conversion to fp32. This is exact
    (an integer cannot give negative zero), prevents the fold and disappears
    in LLVM. Adding it at an arbitrary fp32 user's cast could lose -0.0.
    Preserve an explicit first conversion to double in its own precision
    too, or integer -> double -> fp32 -> bf16 can contract the same way.
    """
    if src_dtype not in WIDE_INTEGERS:
        return False
    if dtype is torch.bfloat16:
        return True
    if dtype not in (torch.float32, torch.float64):
        return False

    node = V.current_node if node is None else node
    if not isinstance(node, Node):
        return False

    if not DeviceFunction.has_current():
        return node in _bf16_ancestors(node.graph)
    device = DeviceFunction.current()
    # A capture or loop carry only needs protection if another graph
    # can consume it as bf16. Skip the walk in fp32-only kernels.
    if device.holds_bfloat16 is None:
        device.holds_bfloat16 = any(
            _is_bfloat16(n) for info in device.graph_infos() for n in info.graph.nodes
        )
    if not device.holds_bfloat16:
        return False
    if node.graph not in device.bf16_ancestors:
        device.bf16_ancestors[node.graph] = _bf16_ancestors(node.graph)
    return node in device.bf16_ancestors[node.graph]


def _is_bfloat16(node: Node) -> bool:
    value = node.meta.get("val")
    return isinstance(value, torch.Tensor) and value.dtype is torch.bfloat16


def _bf16_ancestors(graph: torch.fx.Graph) -> set[Node]:
    """Find all conversions that could reach bf16 in one reverse pass.

    Even arithmetic (x ** 1) or a view through an integer dtype can
    disappear between casts. Include every input of a bf16 result, a
    control-flow call or a graph output, transitively.
    """
    from .device_ir import control_flow_child_graph_ids

    ancestors: set[Node] = set()
    for node in reversed(graph.nodes):
        if (
            _is_bfloat16(node)
            or node.op == "output"
            or control_flow_child_graph_ids(node)
            or not ancestors.isdisjoint(node.users)
        ):
            ancestors.add(node)
    return ancestors


def _is_shift_node(node: Node) -> bool:
    """Whether ``node`` is a shift of ``args[0]`` by the count ``args[1]``
    (the in-place forms reach the device graph as these)."""
    target = node.target
    return isinstance(target, OpOverload) and target.overloadpacket in _SHIFT_PACKETS


def _shift_dtype(node: Node) -> torch.dtype | None:
    """The dtype that the shift ``node`` is computed in: its result dtype,
    or the wider one that its tensor operands promote to.  An in-place
    shift by a count of a wider dtype is computed in the count's dtype, on
    operands that Inductor has promoted, and only its result is converted
    to the dtype of the value.  A 0-dim operand does not widen a
    dimensioned one, in eager as in the lowering.  None when the result is
    not a tensor."""
    result = node.meta.get("val")
    if not isinstance(result, torch.Tensor):
        return None
    operands = [
        value
        for arg in node.args[:2]
        if isinstance(arg, Node)
        and isinstance(value := arg.meta.get("val"), torch.Tensor)
    ]
    if not operands:
        return result.dtype
    _, promoted = elementwise_dtypes(
        *operands, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
    )
    return torch.promote_types(result.dtype, promoted)


def _integer_bounds(value: object) -> tuple[int, int] | None:
    """Bounds that the ops of the integer FX value ``value`` give its
    elements, else None: a literal; a remainder by, or a mask with, a
    positive literal; such a value times or plus a literal; a view or a
    copy of one.  A literal that the op's dtype does not hold, or a result
    that could wrap in it, has no bounds."""
    if isinstance(value, bool) or not isinstance(value, (int, Node)):
        return None
    if isinstance(value, int):
        return value, value
    traced = value.meta.get("val")
    if (
        value.op != "call_function"
        or not isinstance(traced, torch.Tensor)
        or traced.dtype.is_floating_point
        or traced.dtype.is_complex
        or traced.dtype == torch.bool
        or value.kwargs
    ):
        return None
    info = torch.iinfo(traced.dtype)
    target, args = value.target, value.args
    if target in _SAME_ELEMENTS or is_full_slice(value):
        # A full slice is the no-op view that ``x[None, :]`` traces to in a
        # helper function, where the kernel's body has a ``subscript``.
        return _integer_bounds(args[0])
    if len(args) != 2 or isinstance(args[1], bool) or not isinstance(args[1], int):
        return None
    literal = args[1]
    if not 0 <= literal <= info.max:
        return None
    if target is torch.ops.aten.remainder.Scalar:
        return (0, literal - 1) if literal > 0 else None
    if target in (torch.ops.aten.bitwise_and.Scalar, torch.ops.aten.__and__.Scalar):
        return 0, literal
    operand = _integer_bounds(args[0])
    if operand is None:
        return None
    if target is torch.ops.aten.mul.Tensor:
        low, high = operand[0] * literal, operand[1] * literal
    elif target is torch.ops.aten.add.Tensor:
        low, high = operand[0] + literal, operand[1] + literal
    else:
        return None
    return (low, high) if info.min <= low and high <= info.max else None


def _unpack_opsvalue(value: object) -> str:
    if isinstance(value, OpsValue):
        return str(value)
    assert isinstance(value, str)
    return value


CONDITIONAL_ALIAS = "conditional_alias"


class AliasName:
    """The name assigned to a holder or to one of its local copies."""

    name: str

    def emit(self, ctx: GraphInterpreter, node: Node, result: object) -> None:
        assert isinstance(result, ast.Name)
        self.name = result.id


class AliasHolder(AliasName):
    """One tensor binding in the kernel. Views with their own layout
    have a separate holder, even when they share storage."""

    def __init__(self, graph: torch.fx.Graph) -> None:
        self.graph = graph
        # A plain link (None) connects two names in the same layout.
        self.links: dict[AliasHolder, ConditionalAlias | AliasView | None] = {}

    def copied(self, node: Node, *, update: bool) -> AliasHolder:
        """Keep two names for one tensor and replay any in-place
        update to the names already bound ahead of the reduction."""
        other = AliasHolder(node.graph)
        self.links[other] = other.links[self] = None
        receiver = node.all_input_nodes[0]
        receiver.meta.setdefault(CONDITIONAL_ALIAS, []).append(self)
        if update:
            other.record_write(node, {})
        else:
            node.meta.setdefault(CONDITIONAL_ALIAS, []).append(other)
        return other

    def view(self, node: Node) -> AliasHolder:
        # Only no-op views and the tracer's copies can share a holder.
        # The caller has already ruled out a kernel's own clone by storage.
        from ..language._tracing_ops import _new_var

        if node.target in (
            _new_var,
            torch.ops.aten.alias.default,
            torch.ops.aten.clone.default,
            torch.ops.aten.detach.default,
        ) or is_full_slice(node):
            return self
        if node.target not in (
            torch.ops.aten.unsqueeze.default,
            torch.ops.aten.squeeze.default,
            torch.ops.aten.squeeze.dim,
            torch.ops.aten.squeeze.dims,
            torch.ops.aten.permute.default,
            torch.ops.aten.view.default,
            torch.ops.aten.reshape.default,
            torch.ops.aten.expand.default,
            torch.ops.aten.view.dtype,
        ):
            # Sharing storage alone does not establish a mapping between
            # elements. Never broadcast a write across an unknown view.
            return AliasHolder(node.graph)
        other = AliasHolder(node.graph)
        self.links[other] = other.links[self] = AliasView(node, self, other)
        return other

    def record_write(
        self, node: Node, captures: dict[AliasHolder, tuple[AliasName, ...]]
    ) -> None:
        # Two holders still share a tensor exactly when every conditional
        # binding on the unique path between them was skipped. On a view
        # edge, convert the written value to the next holder's layout.
        if node.graph is self.graph:
            node.meta.setdefault(CONDITIONAL_ALIAS, []).append(self)
        pending: list[tuple[AliasHolder, Node, tuple[ConditionalAlias, ...]]] = [
            (self, node, ())
        ]
        visited: set[AliasHolder] = {self}
        while pending:
            source, value, path = pending.pop()
            for target, edge in source.links.items():
                if target in visited:
                    continue
                visited.add(target)
                if edge is None:
                    converted, edges = value, path
                elif isinstance(edge, AliasView):
                    converted = edge.convert(value, target)
                    if converted is None:
                        continue
                    edges = path
                else:
                    edge.track()
                    converted = value
                    edges = (*path, edge)
                pending.append((target, converted, edges))
                converted.meta.setdefault(CONDITIONAL_ALIAS, []).append(
                    AliasWrite(target, edges, captures.get(target, ()))
                )


@dataclasses.dataclass(eq=False)
class AliasView:
    """Replay a view or its inverse with the backend's normal lowering.
    In particular a permutation is a relabel on a scalar-per-thread
    backend, but moves elements on a backend with block tensors."""

    node: Node
    base: AliasHolder
    view: AliasHolder

    def convert(self, value: Node, target: AliasHolder) -> Node | None:
        forward = target is self.view
        view = self.node
        base = cast("Node", view.args[0])
        val = (view if forward else base).meta["val"]
        op = torch.ops.aten
        arg: object
        if view.target is op.permute.default:
            dims = cast("list[int]", view.args[1])
            fn, arg = (
                op.permute.default,
                dims if forward else sorted(range(len(dims)), key=dims.__getitem__),
            )
        elif view.target is op.view.dtype:
            fn, arg = op.view.dtype, val.dtype
        elif view.target is op.expand.default and forward:
            fn, arg = op.expand.default, list(val.shape)
        elif (
            view.target in (op.squeeze.dim, op.unsqueeze.default)
            and view.meta["val"].ndim != base.meta["val"].ndim
        ):
            insert = (view.target is op.unsqueeze.default) == forward
            fn, arg = (op.unsqueeze.default if insert else op.squeeze.dim), view.args[1]
        else:
            # A squeeze can leave the shape unchanged. A writable expand
            # can keep it too, or add leading singleton dimensions.
            if (
                view.target is op.expand.default
                and not CompileEnvironment.current().known_equal(
                    view.meta["val"].numel(), val.numel()
                )
            ):
                # An expansion that repeats elements isn't writable.
                return None
            fn, arg = op.reshape.default, list(val.shape)
        with value.graph.inserting_after(value):
            converted = value.graph.call_function(fn, (value, arg))
        converted.meta.update(
            val=val,
            location=value.meta["location"],
            lowering=aten_lowering_dispatch[fn](converted),
        )
        events = view.meta.setdefault(CONDITIONAL_ALIAS, [])
        if self not in events:
            events.append(self)
        return converted

    def emit(self, ctx: GraphInterpreter, node: Node, result: object) -> None:
        if self.base.graph is node.graph:
            self.base.emit(ctx, node, ctx.env[cast("Node", node.args[0])])
        self.view.emit(ctx, node, result)


@dataclasses.dataclass(eq=False)
class ConditionalAlias:
    """An edge between two holders until the assignment runs. Set the
    flag in the body itself: testing the condition a second time would
    repeat its effects and could give a different answer."""

    start: Node
    outputs: tuple[Node, ...]
    original: AliasHolder
    fresh: AliasHolder
    flag: str = ""

    def track(self) -> None:
        # No flag in kernels that merely read a saved value.
        events = self.start.meta.setdefault(CONDITIONAL_ALIAS, [])
        if self not in events:
            events.append(self)
            for output in self.outputs:
                output.meta.setdefault(CONDITIONAL_ALIAS, []).append(self)

    def emit(self, ctx: GraphInterpreter, node: Node, result: object) -> None:
        if node is self.start:
            initial = ctx.env[cast("Node", node.args[0])]
            assert isinstance(initial, ast.Name) and isinstance(result, ast.Name)
            self.original.name = initial.id
            self.fresh.name = result.id
            self.flag = ctx.cg.device_function.new_var("rebound")
        value = CompileEnvironment.current().backend.full_expr(
            [], "0" if node is self.start else "1", torch.int32
        )
        ctx.cg.add_statement(statement_from_string(f"{self.flag} = {value}"))


@dataclasses.dataclass
class AliasWrite:
    target: AliasHolder
    path: tuple[ConditionalAlias, ...]
    captures: tuple[AliasName, ...]

    def emit(self, ctx: GraphInterpreter, node: Node, result: object) -> None:
        assert isinstance(result, ast.Name)
        # A local can already have changed in this iteration. Where the
        # holders no longer alias, preserve each local's own current value.
        rebound = " | ".join(f"({edge.flag} != 0)" for edge in self.path)
        for target in (self.target, *self.captures):
            other = target.name
            value = result.id
            if other != value:
                if rebound:
                    value = CompileEnvironment.current().backend.where_expr(
                        rebound, other, value
                    )
                ctx.cg.add_statement(statement_from_string(f"{other} = {value}"))


class GraphInterpreter(LoweringContext, Interpreter):
    def __init__(self, graph: torch.fx.Graph, cg: CodegenInterface) -> None:
        from ..language._tracing_ops import TUNABLE_INTEGER

        super().__init__(_LazyGraphModule({}, graph), garbage_collect_values=False)
        self.cg = cg
        self.env = self.env
        # The first node with each expression, which names it in the code.
        self.names: dict[object, Node] = {}
        for node in graph.nodes:
            value = node.meta.get("val")
            if isinstance(value, (torch.SymInt, torch.SymFloat, torch.SymBool)):
                self.names.setdefault((type(value), value.node.expr), node)
        # An expression used only by a checked scale is evaluated at
        # that use or by the wrapper. Printing its old value as well can
        # execute invalid arithmetic and require a backend to implement
        # operations that no longer run on the device (e.g. math.floor).
        self.replayed_scales: set[Node] = set()
        for node in reversed(graph.nodes):
            if TUNABLE_INTEGER not in node.meta and not isinstance(
                node.meta.get("lowering"), SympyExprLowering
            ):
                continue
            if node.users and all(
                user in self.replayed_scales
                or isinstance(check := scale_check(user, node), HostScalarCheck)
                or isinstance(check, DeviceScale)
                and check.expression is not None
                for user in node.users
            ):
                self.replayed_scales.add(node)

    def to_ast(self, value: object) -> ast.AST:
        """
        Convert a value to an AST expression.
        """
        if isinstance(value, torch.fx.Node):
            result = self.env[value]
            assert isinstance(result, ast.AST)
            return result
        if isinstance(value, (int, float, bool)):
            return create(ast.Constant, value=value)
        if isinstance(value, ast.AST):
            return value
        raise TypeError(f"Unsupported value type for AST conversion: {type(value)}")

    def _create_named_result(self, node: Node, result: ast.expr) -> str:
        """Create a named variable for a node result, handling block-size-only expressions as constexpr."""
        val = node.meta.get("val")
        expr = getattr(getattr(val, "node", None), "_expr", None)
        if not isinstance(expr, sympy.Expr) and isinstance(val, torch.SymInt):
            with contextlib.suppress(Exception):
                expr = val._sympy_()

        # Check if we should create a constexpr for block-size-only expressions used in tl.arange
        if (
            isinstance(val, torch.SymInt)
            and isinstance(expr, sympy.Expr)
            and contains_only_block_size_symbols(expr)
            and any(
                user.op == "call_function"
                and user.target == torch.ops.prims.iota.default
                for user in node.users
            )
        ):
            # This expression is used in tl.arange, make it a constexpr
            name = self.cg.device_function.new_var(node.name)
            self.cg.device_function.constexpr_arg(name, expr)
            return name

        # If the lowering produced a named value that is already defined elsewhere
        # (e.g., looped reduction assigned in an outer suffix), avoid emitting a
        # premature assignment that could reference it before definition.
        delayed_result = bool(node.meta.get("delayed_result", False))
        if isinstance(result, ast.Name):
            name = result.id
        else:
            # Regular variable assignment
            name = self.cg.device_function.new_var(node.name)
            self.cg.add_statement(
                statement_from_string(f"{name} = {{result}}", result=result)
            )
        # Optionally enforce and assert dtype after each device node
        settings = CompileEnvironment.current().settings
        if (
            settings.debug_dtype_asserts
            and isinstance(val, torch.Tensor)
            and not delayed_result
            and not (
                isinstance(self.cg, HelperCodegen) and traced_on_vectors(node.graph)
            )
        ):
            # Skip pure view ops; their dtype matches their input, which we've likely asserted already
            if node.op == "call_function" and node.target in (
                torch.ops.aten.unsqueeze.default,
                torch.ops.aten.view.default,
                torch.ops.aten.reshape.default,
                torch.ops.aten.expand.default,
                torch.ops.aten.permute.default,
            ):
                return name
            expected_dtype = val.dtype
            # First, enforce the expected dtype to mirror PyTorch semantics
            self.cg.add_statement(
                statement_from_string(
                    f"{name} = tl.cast({name}, {triton_type(expected_dtype)})"
                )
            )
            self.cg.add_statement(
                statement_from_string(
                    f"tl.static_assert({name}.dtype == {triton_type(expected_dtype)})"
                )
            )
        return name

    def _collect_multi_outputs(
        self, node: Node, last_node_result: object
    ) -> tuple[object, ...]:
        """
        Collect outputs for multi-output operations using metadata.
        """
        # Check if this operation has multiple outputs using the new metadata
        assert "output_nodes" in node.meta
        output_nodes = node.meta["output_nodes"]
        outputs: list[object | None] = [None] * len(output_nodes)
        all_nodes = {
            n.name: n
            # pyrefly: ignore [missing-attribute]
            for n in self.module.graph.nodes
        }

        for idx, node_name in output_nodes.items():
            if node_name == node.name:
                # This is the last node
                outputs[idx] = last_node_result
            else:
                # This is an extra node - get its result from env
                if node_name in all_nodes:
                    extra_node = all_nodes[node_name]
                    if extra_node in self.env:
                        outputs[idx] = self.env[extra_node]

        # Ensure all outputs are found and are ast.Name nodes
        final_outputs = []
        for i, result in enumerate(outputs):
            assert result is not None
            if not isinstance(result, ast.Name):
                var_name = self.cg.device_function.new_var(f"{node.name}_output{i}")
                assert isinstance(result, ast.AST)
                self.cg.add_statement(
                    statement_from_string(f"{var_name} = {{result}}", result=result)
                )
                result = create(ast.Name, id=var_name, ctx=ast.Load())
            final_outputs.append(result)

        return tuple(final_outputs)

    def _shares_a_rebound_variable(self, node: Node, result: ast.Name) -> bool:
        """Whether ``node`` needs a variable of its own, where its ``result`` is
        the variable of other values: a loop or a branch behind ``node`` rebinds
        one of them, and another is read there or later.

        ``b = a.clone()`` generates no statement, its result is ``a``.  With
        ``b = b + 1`` in a loop, the merge behind it makes one variable of ``b``
        and of the sum, and ``a * 100 + b`` reads the sum twice:

            for t in range(3):
                b_copy = a
                a = b_copy + 1
            v = a * 100 + a

        Two cases stay as they are.  A tile's index: the loads of the tile read
        its variable (KNOWN_GAPS.md, tile-index-written-by-a-loop-or-branch).
        And a kernel that updates a value in place, except for ``clone``, which
        sees no update: it may have to reach the other names, which takes their
        variable (second-holder-reads-the-rebound-value).

        In the loop over the chunks of a row, CuTe has no statement for a range of the
        row's columns either: its result is the loop's index, which the loads and the
        stores in the loop read.  With ``c = c + 1`` in a loop behind
        ``c = hl.arange(row.size(0))`` they would be three columns too far:

            for roffset_1 in range(0, 65, _REDUCTION_BLOCK_1):
                rindex_1 = roffset_1 + thread
                for t in range(3):
                    rindex_1 = rindex_1 + 1
                load = x[row, rindex_1]

        So the range needs a variable where a statement rebinds it, and wherever the
        kernel updates a value in place: that value can be a view of the range, which
        has the variable of the range."""
        from ..language import tile_index
        from .device_ir import statements_that_part
        from .device_ir import statements_that_rebind
        from .generate_ast import GenerateAST

        codegen = self.cg
        if not isinstance(codegen, GenerateAST):
            # A helper function, which has no loop and no branch.
            return False

        def is_result(value: object) -> bool:
            return isinstance(value, ast.Name) and value.id == result.id

        state = HostFunction.current().compiler_state
        if CONDITIONAL_ALIAS in node.meta and state.is_kernels_clone(node):
            return True
        updates_in_place = state.updates_in_place
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor) and any(
            codegen.rolled_reduction_index_var(size) == result.id for size in val.shape
        ):
            return updates_in_place or any(
                statements_that_rebind(node, codegen.get_graph)
            )
        if not any(is_result(self.env[arg]) for arg in node.all_input_nodes):
            return False
        others = [other for other, value in self.env.items() if is_result(value)]
        return (
            any(
                statement > node
                for other in others
                for statement in statements_that_part(node, other, codegen.get_graph)
            )
            and (not updates_in_place or state.is_kernels_clone(node))
            and all(value.target is not tile_index for value in (node, *others))
        )

    def _record_final_codegen_result(self, node: Node, result: object) -> None:
        """Expose normalized results to late CuTe rewrites without changing FX metadata."""

        from .generate_ast import GenerateAST

        for alias in node.meta.get(CONDITIONAL_ALIAS, ()):
            alias.emit(self, node, result)
        if isinstance(self.cg, GenerateAST) and self.cg._track_statement_owners:
            self.cg.record_codegen_result(node, result)

    def run_node(self, n: Node) -> object:
        from ..language import _tracing_ops

        if n in self.replayed_scales:
            return None
        if self.cg.device_function.inband_polls:
            from .triton.distributed_ops import flush_inband_polls

            flush_inband_polls(self.cg, n)
        if n.op == "call_function":
            with (
                self.cg.statement_owner_node(n),
                self._set_current_node(n),
                n.meta["location"],
                V.set_current_node(n),
            ):
                try:
                    # Operand substitutions for this node only.
                    exchanged: dict[torch.fx.Node, ast.AST] = {}
                    # ``has_current``: test_cute_fx_replay replays ``run_node``
                    # with no CompileEnvironment.
                    if CompileEnvironment.has_current():
                        backend = CompileEnvironment.current().backend
                        deferred = backend.deferred_node_codegen(self.cg, n, self.env)
                        if deferred is not None:
                            n.meta["codegen"] = deferred
                            return deferred
                        exchanged = backend.exchanged_node_operands(
                            self.cg, n, self.env
                        )
                        self.cg.device_function.exchanged_operands[n] = exchanged
                    lowering: Lowering = n.meta["lowering"]
                    own_values = {operand: self.env[operand] for operand in exchanged}
                    # pyrefly: ignore [no-matching-overload]
                    self.env.update(exchanged)
                    try:
                        result = (
                            CompileEnvironment.current().backend.codegen_node(self, n)
                            if CompileEnvironment.has_current()
                            else NotImplemented
                        )
                        if result is NotImplemented:
                            result = lowering.codegen(self, n)
                    finally:
                        self.env.update(own_values)
                    n.meta["codegen"] = result

                    # Generic handling for operations with multiple outputs
                    if n.kwargs.get("_extra_args"):
                        # Check if this node has getitem users, indicating multiple outputs
                        getitem_users = [
                            user for user in n.users if user.target == getitem
                        ]
                        if len(getitem_users) > 0:
                            result = self._collect_multi_outputs(n, result)
                            self._record_final_codegen_result(n, result)
                            return result

                    if result is None:
                        self._record_final_codegen_result(n, None)
                        return None
                    if not isinstance(result, ast.AST):
                        self._record_final_codegen_result(n, result)
                        return result
                    assert isinstance(result, ast.expr)
                    if len(n.users) > 0 or CONDITIONAL_ALIAS in n.meta:
                        val = n.meta["val"]
                        named_float = isinstance(val, torch.SymFloat) and any(
                            _reads_by_name(user) for user in n.users
                        )
                        if (
                            named_float
                            and n.target is not getitem
                            and n.target is not _tracing_ops._new_var
                            and val.node.expr
                            in HostFunction.current().compiler_state.double_joins
                        ):
                            # Give both definitions the join's type, including
                            # the initial value of a loop. A getitem only names
                            # an output already defined in the child graph.
                            backend = CompileEnvironment.current().backend
                            result = expr_from_string(
                                backend.full_expr([], "{x}", torch.float64), x=result
                            )
                            assert isinstance(result, ast.expr)
                        if not isinstance(result, (ast.Name, ast.Constant)):
                            name = self._create_named_result(n, result)
                            result = create(ast.Name, id=name, ctx=ast.Load())
                        elif isinstance(result, ast.Constant) and named_float:
                            # Branches and joins refer to the variable by
                            # name, including when a config settled the
                            # expression to a literal after tracing.
                            result = self.cg.lift(result, prefix=n.name)
                        elif isinstance(result, ast.Name) and (
                            self._shares_a_rebound_variable(n, result)
                            or (
                                named_float
                                and isinstance(lowering, SympyExprLowering)
                                and lowering.expr.has(OrderedFloat)
                            )
                        ):
                            # A host-computed sum can be a launch argument.
                            # A phi may rename a local, never that argument.
                            name = self.cg.device_function.new_var(n.name)
                            self.cg.add_statement(
                                statement_from_string(
                                    f"{name} = {{value}}", value=result
                                )
                            )
                            result = create(ast.Name, id=name, ctx=ast.Load())
                        expr = getattr(getattr(val, "node", None), "_expr", None)
                        if not isinstance(expr, sympy.Expr) and isinstance(
                            val, torch.SymInt
                        ):
                            expr = val._sympy_()
                        # The first of the nodes that ``_dedupe_symints`` keeps
                        # apart names their expression, as the only one would.  With
                        # a later one's number ``n + (h + -0.0)`` in a nested loop
                        # is ``2.0 + 0.7 + g``, and not ``2.0 + g + h_0``: the text
                        # of an expression sorts its terms.
                        if (
                            isinstance(expr, sympy.Expr)
                            and len(expr.free_symbols) > 0
                            and self.names.get((type(val), val.node.expr), n) is n
                        ):
                            env = CompileEnvironment.current()
                            # Keep track of what variable symints are stored in to support DeviceFunction.sympy_expr()
                            with contextlib.suppress(Exception):
                                expr = env.shape_env.simplify(expr)
                            # A value that is exactly a reduction dim's block
                            # size symbol may lower to the dim's extent: the reduction
                            # lowering inlines the extent where the dim's size
                            # is read (``resolve_reduction_sizes``), but the
                            # read's users (an iota's sub and floordiv) keep
                            # the symbol in their fake values and lower to the
                            # extent, a constant or with dynamic shapes the
                            # size's name.  Recorded, that would print wherever
                            # the symbol means the block size (a tensor
                            # descriptor's block shape).  A value computed from
                            # the symbol is recorded under its own expression,
                            # which a nested graph's capture of it prints.
                            block_id = env.get_block_id(expr)
                            if (
                                block_id is None
                                or not env.block_sizes[block_id].reduction
                            ):
                                if isinstance(result, ast.Name):
                                    self.cg.device_function.expr_to_var_info[expr] = (
                                        VarInfo(result.id, n)
                                    )
                                else:
                                    assert isinstance(result, ast.Constant)
                                    self.cg.device_function.expr_to_var_info[expr] = (
                                        VarInfo(repr(result.value), n)
                                    )
                        self._record_final_codegen_result(n, result)
                        return result
                    if not isinstance(result, (ast.Name, ast.Constant)):
                        self.cg.add_statement(create(ast.Expr, value=result))
                    self._record_final_codegen_result(n, None)
                    return None
                except exc.Base:
                    raise
                except Exception as e:
                    raise InductorLoweringError(
                        f"Error in codegen for node {n.name} ({n.target}): {e}"
                    ) from e
        result = super().run_node(n)
        if n.op == "placeholder":
            for alias in n.meta.get(CONDITIONAL_ALIAS, ()):
                alias.emit(self, n, result)
        return result


def codegen_call_with_graph(
    cg: GenerateAST,
    graph: torch.fx.Graph,
    args: list[ast.AST],
    *,
    copy_named_args: bool = True,
    copies: dict[str, str] | None = None,
) -> list[object]:
    """Emit the statements of ``graph`` with ``args`` for its inputs, and return its
    outputs.  ``copies`` receives the variable that each copy is of."""
    from .device_ir import uses_input

    with compile_lock:
        CompileEnvironment.current().backend.prepare_graph_codegen(cg, graph)
        new_args = []
        placeholders = graph.find_nodes(op="placeholder")
        for arg, placeholder in zip(args, placeholders, strict=True):
            if not uses_input(placeholder, cg.get_graph):
                # TODO(jansel): we should remove these sym_size-only args from the graph
                new_args.append(arg)
            elif copy_named_args and isinstance(arg, ast.Name):
                # We need to copy the inputs to a loop so that phi nodes are handled properly.
                # Phi nodes will merge variable names from outside the loop, but the old value
                # of those variables could have usages.
                copy_name = cg.device_function.new_var(arg.id + "_copy")
                with cg.statement_owner_node(placeholder):
                    cg.add_statement(
                        statement_from_string(f"{copy_name} = {{arg}}", arg=arg)
                    )
                new_args.append(expr_from_string(copy_name))
                if copies is not None:
                    copies[copy_name] = arg.id
            else:
                with cg.statement_owner_node(placeholder):
                    new_args.append(cg.lift(arg))
        return GraphInterpreter(graph, cg).run(*new_args)


class CodegenState(NamedTuple):
    codegen: GenerateAST
    fx_node: torch.fx.Node | None
    env: dict[torch.fx.Node, Argument] = dataclasses.field(default_factory=dict)
    proxy_args: list[object] = dataclasses.field(default_factory=list)
    ast_args: list[object] = dataclasses.field(default_factory=list)

    def proxy_arg(self, i: int) -> object:
        return self.proxy_args[i]

    def proxy_tensor_arg(self, i: int) -> torch.Tensor:
        """``proxy_arg(i)``, a tensor or a tuple of them (the input of
        ``hl.reduce`` or ``hl.associative_scan``): the first tensor."""
        value = self.proxy_args[i]
        if isinstance(value, (tuple, list)):
            value = value[0]
        assert isinstance(value, torch.Tensor)
        return value

    def ast_arg(self, i: int) -> ast.AST:
        rv = self.ast_args[i]
        if isinstance(rv, int | float | bool | None):
            rv = ast.Constant(value=rv)
        assert isinstance(rv, ast.AST), "TODO: convert nested/defaults"
        return rv

    @property
    def fake_value(self) -> object:
        assert self.fx_node is not None
        return self.fx_node.meta["val"]

    def get_graph(self, graph_id: int | object) -> GraphInfo:
        assert isinstance(graph_id, int)
        return self.codegen.get_graph(graph_id)

    @property
    def device_function(self) -> DeviceFunction:
        return self.codegen.device_function

    @property
    def tile_strategy(self) -> TileStrategyDispatch:
        return self.codegen.device_function.tile_strategy

    @property
    def config(self) -> Config:
        return self.codegen.device_function.config

    def add_statement(self, statement: ast.AST | str) -> None:
        return self.codegen.add_statement(statement)

    def tuple_results(
        self, expr: ast.AST, count: int, *, prefix: str, dce: bool = True
    ) -> list[ast.AST]:
        """``expr[0] .. expr[count - 1]`` over ``expr`` bound to a name once: each
        result indexing the expression itself would emit the call once per
        result (MLIR CSE does not merge region ops such as ``tt.reduce``)."""
        result = self.codegen.lift(expr, dce=dce, prefix=prefix)
        return [
            expr_from_string("{result}[{index}]", result=result, index=ast.Constant(i))
            for i in range(count)
        ]

    def sympy_expr(self, expr: sympy.Expr) -> str:
        return self.codegen.device_function.sympy_expr(expr)
