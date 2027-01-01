from __future__ import annotations

import ast
import builtins
from collections import Counter
import contextlib
import copy
import dataclasses
import functools
import itertools
import logging
import math
import operator
import re
import textwrap
import threading
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Iterator
from typing import NamedTuple
from typing import Protocol
from typing import TypeAlias
from typing import TypeGuard
from typing import cast

import sympy
import torch
from torch._dispatch.python import enable_python_dispatcher
from torch._dynamo.convert_frame import compile_lock
from torch._inductor import inductor_prims
from torch._inductor.codegen.wrapper import pexpr
from torch._inductor.decomposition import select_decomp_table
from torch._inductor.fx_passes import dedupe_symint_uses
from torch._inductor.lowering import lowerings
from torch._prims_common import ELEMENTWISE_TYPE_PROMOTION_KIND
from torch._prims_common import canonicalize_dim
from torch._prims_common import elementwise_dtypes
from torch.fx._lazy_graph_module import _LazyGraphModule
from torch.fx.experimental import proxy_tensor
from torch.fx.experimental.symbolic_shapes import free_unbacked_symbols
from torch.fx.node import map_arg
from torch.utils import _pytree as pytree
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.symbol import SymT
from torch.utils._sympy.symbol import symbol_is_type

from .. import Config
from .. import exc
from .. import language as hl
from .._utils import next_power_of_2
from ..autotuner.config_fragment import _BUILTIN_TUNABLE_FRAGMENTS
from ..autotuner.config_fragment import ConfigSpecFragment
from ..autotuner.config_fragment import EnumFragment
from ..autotuner.config_fragment import ListOfChoices
from ..autotuner.config_spec import EPILOGUE_SUBTILE_EXTENDED_CHOICES
from ..autotuner.config_spec import FULL_EXTENT_CATEGORIES
from ..autotuner.config_spec import SIZED_REDUCTION_CATEGORIES
from ..autotuner.config_spec import TRANSPORTS
from ..autotuner.config_spec import VALID_CROSS_LOOP_PIPELINES
from ..autotuner.config_spec import CrossLoopTmemPrefetchSpec
from ..autotuner.config_spec import MatmulWithReductionEpilogueFact
from ..autotuner.config_spec import ReductionCategory
from ..autotuner.config_spec import ReductionDescriptor
from ..autotuner.config_spec import ReductionKernelFact
from ..autotuner.config_spec import ReductionLoopSpec
from ..language import _tracing_ops
from ..language._decorators import _TENSOR_METHOD_REPLACEMENTS
from ..language._decorators import args_to_proxies
from ..language._decorators import bind_compiler_api_call
from ..language._decorators import get_device_func_replacement
from ..language._decorators import is_api_func
from ..language._tracing_ops import _new_var
from ..language.tile_proxy import Tile
from ..language.tile_proxy import _CheckForIndexCalls
from .ast_extension import ExtendedAST
from .ast_extension import LoopType
from .ast_extension import NodeVisitor
from .ast_extension import checked_call_keyword
from .ast_extension import create
from .ast_extension import expr_from_string
from .ast_extension import statement_from_string
from .ast_read_writes import Liveness
from .ast_read_writes import ReadWrites
from .ast_read_writes import target_names
from .aten_lowering import alias_lowering
from .aten_lowering import resolve_reduction_sizes
from .aten_lowering import restate_reduction_extents
from .backend import DeviceIRStage
from .clamp_bounds import drop_written_bounds
from .clamp_bounds import mark_written_bounds
from .clamp_bounds import written_clamp_bounds
from .compile_environment import DESCRIPTOR_BASE_ALIGNMENT
from .compile_environment import CompileEnvironment
from .compile_environment import FixedBlockSizeSource
from .compile_environment import _symint_expr
from .compile_environment import _symint_sympy_symbol
from .compile_environment import warn_dropped
from .compile_environment import warning
from .container_identity import compare_container_identity
from .container_identity import record_opaque_container_result
from .cross_loop_dsmem import dsmem_slab_facts
from .device_assertion import device_assertion_context
from .epilogue_subtiling import trace_pointwise_chain
from .fragment_call import guard_fragment_call_input
from .fragment_comparison import guard_fragment_comparison
from .fx_side_effects import is_impure_node
from .host_function import HostFunction
from .host_function import SymbolOrigin
from .host_function import named_symbol
from .indexing_strategy import SubscriptIndexing
from .inductor_lowering import CONDITIONAL_ALIAS
from .inductor_lowering import AliasHolder
from .inductor_lowering import AliasName
from .inductor_lowering import APIFuncLowering
from .inductor_lowering import CodegenState
from .inductor_lowering import ConditionalAlias
from .inductor_lowering import ReductionLowering
from .inductor_lowering import codegen_call_with_graph
from .inductor_lowering import float_operand_dtype
from .inductor_lowering import prepare_graph_lowerings
from .inductor_lowering import replays_a_config_scalar
from .inductor_lowering import to_symint
from .inductor_lowering_extra import DEVICE_SCALE_CHECK
from .inductor_lowering_extra import HOST_SCALAR_CHECKS
from .inductor_lowering_extra import INTEGER_POWER_SCALAR
from .inductor_lowering_extra import HostScalarCheck
from .inductor_lowering_extra import host_number_read_in
from .inductor_lowering_extra import in_place_overload
from .inductor_lowering_extra import scale_expression
from .infinity_comparisons import drop_ruled_out_infinities
from .logical_reduction_dims import install_logical_reduction_decompositions
from .loop_dependency_checker import memory_write_target
from .matmul_utils import tensor_matmul_replacement
from .matmul_utils import torch_matmul_replacement
from .merge_reduction_dims import _MERGE_OPS
from .merge_reduction_dims import chain_reduction_dims
from .merge_reduction_dims import merge_reduction_dims
from .mxfp8 import find_packed_mxfp8
from .mxfp8 import native_packed_mxfp8_target
from .node_masking import METADATA_TARGETS
from .node_masking import defer_pallas_load_masks
from .node_masking import mask_loop_carries
from .node_masking import remove_unnecessary_masking
from .roll_reduction import EffectfulReductionReplay
from .roll_reduction import ReductionRoller
from .scalar_expressions import OrderedFloat
from .scalar_expressions import preserve_float_operations
from .scalar_expressions import propagate_float_joins
from .scalar_expressions import record_float_join
from .source_location import current_location
from .source_location import nodes_have_locations
from .static_loop_unroller import static_step
from .symbolic_method_checks import replaced_in_this_thread
from .tensor_utils import SHAPE_ATTRIBUTES
from .tensor_utils import shape_attribute
from .tensor_utils import tensor_for_shape_read
from .type_info import BlockSizeType
from .type_info import CallableType
from .type_info import ClassType
from .type_info import CollectionType
from .type_info import ConfigFragmentType
from .type_info import DictType
from .type_info import GridIndexType
from .type_info import IterType
from .type_info import JaggedTileIndexType
from .type_info import LiteralType
from .type_info import LogicalShapeReads
from .type_info import NestedFunctionType
from .type_info import NumericType
from .type_info import SequenceType
from .type_info import StackTensorType
from .type_info import SymIntType
from .type_info import TensorAttributeType
from .type_info import TensorType
from .type_info import TileIndexType
from .type_info import TypeInfo
from .type_info import _eval_binary
from .type_info import _eval_compare
from .type_info import _eval_unary
from .type_info import _GeneratorIdentity
from .type_info import _GeneratorTuple
from .type_info import _host_number
from .type_info import device_scalar_conversion
from .type_info import helper_zero_guards
from .type_info import host_tensor_stride
from .type_info import specialize_quotient
from .type_info import storage_offset_receiver
from .type_info import tensor_may_have_many_elements
from .type_info import tile_spanned_by_slice
from .unflattened_loops import pin_unflattened_loops
from .variable_origin import AttributeOrigin
from .variable_origin import BlockSizeOrigin
from .variable_origin import CollectionLengthOrigin
from .variable_origin import DeviceOrigin
from .variable_origin import GetItemOrigin
from .variable_origin import NameOrigin
from .variable_origin import Origin
from .variable_origin import ScalarArithmeticOrigin
from .variable_origin import TileBeginOrigin
from .variable_origin import guarded_arithmetic
from .variable_origin import integer_arithmetic
from .view_order import order_of_views

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from collections.abc import Sized
    from types import BuiltinMethodType
    from types import NotImplementedType

    from ..autotuner.config_spec import AccumulatorFact
    from ..autotuner.config_spec import MemoryOpFact
    from .aten_lowering import Lowering
    from .backend import Backend
    from .compile_environment import BlockSizeInfo
    from .cute.execution_plans import CuTeGridExecutionPlan
    from .device_function import DeviceFunction
    from .device_ir_analysis import DeviceIRAnalysis
    from .indexing_strategy import Padding
    from .tile_dependency import TaskFamily
    from .tile_dependency import TileDependencyGraph

    class _TLS(Protocol):
        device_irs: list[DeviceIR]

    class _TensorView(Protocol):
        def _view_func(self, base: torch.Tensor) -> torch.Tensor: ...


tls: _TLS = cast("_TLS", threading.local())

log = logging.getLogger(__name__)


def _lerp_decomp(
    start: torch.Tensor, end: torch.Tensor, weight: torch.Tensor | float
) -> torch.Tensor:
    """``torch.lerp`` as eager's kernels compute it (``Lerp.h``):
    ``start + weight * (end - start)`` for a weight below one half and
    ``end - (end - start) * (1 - weight)`` from there on, each one fma.

    Inductor's decompositions state the same formulas, but its scalar one
    branches on the weight, which a scalar kernel argument (an unbacked
    symfloat) cannot decide while the kernel is traced
    (GuardOnDataDependentSymNode), and takes ``1 - weight`` of the unrounded
    Python number, and its tensor one is an ``addcmul`` whose shape inference
    does not broadcast a weight of fewer elements over a tile.  Here:

    * a Python number is rounded to the dtype eager computes the operation
      in first, fp32 for 16-bit tensors on every device, as eager's kernel
      reads it (0.99999999 is 1 in fp32, and its complement 0; an int is
      rounded once, not from its double: ``host_number_read_in``), and
      selects its formula when the kernel is traced;
    * a tensor of weights, and a scalar kernel argument as a tensor of its
      value, select the formula per element.  Next to 16-bit operands that
      are not widened (a device other than CUDA, ``_computed_as_eager``)
      such a tensor would round the scalar to the dtype: the scalar keeps
      the formula of a small weight there, in which it stays an fp32
      factor.
    """
    difference = end - start
    narrow = difference.dtype in (torch.float16, torch.bfloat16)
    if isinstance(weight, (int, float)):
        weight = host_number_read_in(
            weight, torch.float32 if narrow else difference.dtype
        )
        if abs(weight) >= 0.5:
            return torch.add(end, difference, alpha=-(1.0 - weight))
        return torch.add(start, difference, alpha=weight)
    if not isinstance(weight, torch.Tensor):
        if narrow:
            return start + weight * difference
        weight = torch.full_like(difference, weight)
    far = weight.abs() >= 0.5
    return inductor_prims.fma(
        torch.where(far, -(1.0 - weight), weight),
        difference,
        torch.where(far, end, start),
    )


# The node meta that marks the argreduce of a ``torch.max`` or ``torch.min``
# over a dim (``_extremum_with_index``).
EXTREMUM_WITH_INDEX_META = "extremum_with_index"


def _extremum_with_index(
    x: torch.Tensor, dim: int, keepdim: bool = False, *, largest: bool
) -> tuple[torch.Tensor, torch.Tensor] | NotImplementedType:
    """``torch.max(x, dim)`` (``largest``) or ``torch.min(x, dim)`` as eager
    computes it: the index of the first extremum, or of the first NaN, and
    the element at that index.  The index is the backend's argreduce, and a
    backend whose argreduce can return another of equal extrema
    (``Backend.argreduce_returns_first_extremum``) refuses the pair
    where device code keeps it (``_note_extrema_with_index``).

    Inductor lowers the pair as one node with two outputs, which Helion's
    reduction lowering does not take (the pair stopped with an internal
    error): where its Triton branch applies (a CUDA tensor of a dtype other
    than bool) an arg-reduction that carries the value, ``argmax_with_value``
    (or ``argmax_value`` beside ``argmax`` when one output is used), and
    elsewhere (a CPU tensor, bool) an ``amax`` beside an ``argmax``.  That
    ``amax`` would not be the element at the index where a row's extremum is
    a zero of both signs: eager returns the zero that comes first, IEEE's
    maximum +0.0 and its minimum -0.0.  Here the value is a second reduction
    of the row, in which every element but the one at the index is the
    reduction's identity: it is that element in any order of combines, a
    zero with its sign, a NaN as a NaN (whose payload the backend's maximum
    need not keep).
    """
    dim = canonicalize_dim(x.ndim, dim)
    if x.ndim == 0 or (isinstance(x.size(dim), int) and x.size(dim) == 1):
        # Inductor lowers a reduction of one element element-wise, value and
        # index both, as Helion has always compiled it.
        return NotImplemented
    argreduce = torch.ops.aten.argmax if largest else torch.ops.aten.argmin
    # The index of a bool row is that of its int32 image, as Inductor's
    # argreduce lowering takes it: a backend would otherwise accumulate and
    # compare the argreduce in a one-bit type (Triton's rolled reduction
    # carries an int1 accumulator that its loop reassigns an int64).
    operand = x
    if x.dtype == torch.bool:
        operand = x.to(torch.int32)
    indices = argreduce.default(operand, dim, True)
    # The argreduce's node carries the pair for ``_note_extrema_with_index``:
    # its ``original_aten`` names the outermost decomposed operation, which
    # can be another one whose decomposition calls this one.
    mode = proxy_tensor.get_proxy_mode()
    assert mode is not None
    proxy = proxy_tensor.get_proxy_slot(indices, mode.tracer).proxy
    proxy.node.meta[EXTREMUM_WITH_INDEX_META] = True
    shape = [1] * x.ndim
    shape[dim] = x.size(dim)
    positions = torch.arange(x.size(dim), device=x.device)
    if x.dtype.is_floating_point:
        identity: float | int | bool = -math.inf if largest else math.inf
    elif x.dtype == torch.bool:
        identity = not largest
    else:
        info = torch.iinfo(x.dtype)
        identity = info.min if largest else info.max
    picked = torch.where(positions.view(shape) == indices, x, identity)
    extremum = torch.ops.aten.amax if largest else torch.ops.aten.amin
    values = extremum.default(picked, [dim], keepdim)
    return values, indices if keepdim else indices.squeeze(dim)


def _note_extrema_with_index(graph: torch.fx.Graph) -> None:
    """The ``torch.max`` and ``torch.min`` over a dim of more than one element
    that ``graph`` keeps once its dead code is removed: the argreduces of
    their decomposition, which ``_extremum_with_index`` marks
    (``EXTREMUM_WITH_INDEX_META``).  A backend whose argreduce can return
    another of equal extrema (``Backend.argreduce_returns_first_extremum``)
    refuses them, and any other records them (``has_extremum_with_index``).
    A call whose result is unused, which compiled before the decomposition,
    is neither."""
    for node in graph.nodes:
        if not node.meta.get(EXTREMUM_WITH_INDEX_META):
            continue
        env = CompileEnvironment.current()
        if not env.backend.argreduce_returns_first_extremum:
            with node.meta["location"]:
                raise env.backend.unsupported(
                    "torch.max/torch.min over a dim of more than one element, "
                    "since its argmax/argmin can return the last of equal "
                    "extrema where eager returns the first"
                )
        env.has_extremum_with_index = True


def _computed_as_eager(
    decomposition: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """``decomposition`` of a compound elementwise operation, on operands
    converted as eager's CUDA kernel reads them.

    Eager converts every tensor operand to the common dtype (a 0-dim fp32
    weight next to bf16 tensors is rounded to bf16), computes a 16-bit
    operation in fp32 and rounds the result once.  A decomposition makes
    several nodes of the operation, each of which rounds a 16-bit result,
    unless its operands are converted first; a node of several steps is
    covered where it is lowered (``compound_sixteen_bit_dtype``).  PyTorch's
    ``pw_cast_for_opmath`` is this conversion without the first step: it
    widens a tensor of another dtype as it is.  As for a node, the
    conversion to fp32 is for a CUDA device.
    """

    @functools.wraps(decomposition)
    def as_eager(*args: object) -> torch.Tensor:
        tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
        _, dtype = elementwise_dtypes(
            *tensors, type_promotion_kind=ELEMENTWISE_TYPE_PROMOTION_KIND.DEFAULT
        )
        widen = (
            dtype in (torch.float16, torch.bfloat16)
            and tensors[0].device.type == "cuda"
        )

        def convert(arg: object) -> object:
            if not isinstance(arg, torch.Tensor):
                return arg
            arg = arg.to(dtype)
            return arg.to(torch.float32) if widen else arg

        return decomposition(*map(convert, args)).to(dtype)

    return as_eager


def _ldexp_decomp(
    x: torch.Tensor, n: torch.Tensor
) -> torch.Tensor | NotImplementedType:
    """ATen's product form of ldexp (BinaryOps.cpp, _pow2).

    Keep the scaling kernel for a float and an integer exponent. Otherwise
    give the power its own node so that it is rounded before multiplication
    and the two operations promote independently. A tensor base also keeps
    Inductor from replacing pow with exp2.
    """
    if (
        x.is_complex()
        or n.is_complex()
        or (x.is_floating_point() and not n.is_floating_point())
    ):
        return NotImplemented
    if not n.is_floating_point():
        n = n.to(torch.get_default_dtype())
    elif n.ndim == 0 and x.is_floating_point() and x.dtype != torch.float32:
        # ATen uses a zero-dimensional base in x's dtype here. Only
        # another zero-dimensional tensor promotes with that base.
        n = n.to(torch.promote_types(x.dtype, n.dtype))
    scale = torch.pow(torch.full_like(n, 2.0), n)
    if (
        x.device.type == "cpu"
        and x.ndim > 0
        and scale.ndim == 0
        and x.dtype in (torch.float16, torch.bfloat16)
        and scale.dtype != x.dtype
    ):
        # ATen's mul_cpu_reduced_float reads a scalar multiplier in fp32.
        # Narrowing 2**16 first would overflow even for an fp16 x of 0.5.
        return (x.float() * scale.float()).to(x.dtype)
    return x * scale


def _floor_divide_in_place_decomp(
    x: torch.Tensor, divisor: torch.Tensor | float
) -> torch.Tensor:
    # ``x.floor_divide_(y)`` is ``x.div_(y, rounding_mode="floor")`` in eager,
    # the form that lowers: Inductor, which sees the method functionalized,
    # has neither a lowering nor a decomposition for it.
    return x.div_(divisor, rounding_mode="floor")


def _kept_in_the_tensor(
    functional: Callable[..., torch.Tensor],
) -> Callable[..., torch.Tensor]:
    """The decomposition of an in-place method as its functional form's
    result kept in the tensor: ``x.abs_()`` is ``x.copy_(torch.abs(x))`` and
    ``x.eq_(y)`` is ``x.copy_(torch.eq(x, y))``.

    For a method that Inductor neither lowers nor decomposes: it sees every
    program functionalized.  The trace then holds the functional form's own
    nodes, and a ``copy_`` that converts the result to the tensor's dtype (a
    compare's bool as well), so every rule that reads a node, in a pass over
    the traced graph or in a lowering, finds what it finds for the op: a
    clamp's written bound, a power's exponent, a compare's bool.  No node
    has a method as its target.  What tells the two forms apart is a node's
    ``original_aten``, which names the method.

    Eager refuses a result that the tensor's dtype cannot hold
    (``int_tensor.exp_()``, ``int_tensor.pow_(0.5)``), which a plain
    ``copy_`` would convert."""

    def decomposition(x: torch.Tensor, *args: object, **kwargs: object) -> torch.Tensor:
        result = functional(x, *args, **kwargs)
        if not torch.can_cast(result.dtype, x.dtype):
            raise RuntimeError(
                f"result type {result.dtype} can't be cast to the desired "
                f"output type {x.dtype}"
            )
        return x.copy_(result)

    return decomposition


# In-place methods that are decomposed so and that the rule of
# ``_in_place_pairs`` does not find, with their functional forms:
# the form is decomposed itself (``torch.lerp``, ``torch.square``,
# ``torch.conj_physical``) or has another overload (``aten.pow.Tensor_Scalar``
# for ``aten.pow_.Scalar``); the clamps are listed for their Python form, which
# takes either bound as a keyword.
_KEPT_IN_THE_TENSOR: dict[torch._ops.OpOverloadPacket, Callable[..., torch.Tensor]] = {
    torch.ops.aten.clamp_: torch.clamp,
    torch.ops.aten.clamp_max_: torch.clamp_max,
    torch.ops.aten.conj_physical_: torch.conj_physical,
    torch.ops.aten.lerp_: torch.lerp,
    torch.ops.aten.pow_: torch.pow,
    torch.ops.aten.square_: torch.square,
}


@functools.cache
def _in_place_pairs() -> tuple[
    dict[torch._ops.OpOverload, Callable[..., torch.Tensor]],
    dict[torch._ops.OpOverload, Callable[..., torch.Tensor]],
]:
    """The decompositions (``_kept_in_the_tensor``) of the in-place overloads
    that are listed, and of the in-place overload of every pointwise op
    (``torch.Tag.pointwise``) that Inductor lowers, where the overload of the
    same name takes the same arguments and Inductor does not lower it too
    (``aten.mul_.Tensor``, which ``inductor_lowering._functional_twins``
    maps).

    Computed once: the pairs are those of Inductor's lowerings, which a
    process registers when it imports them, and the lookup of an in-place
    overload that an op does not have is not cheap."""
    listed: dict[torch._ops.OpOverload, Callable[..., torch.Tensor]] = {}
    for packet, functional in _KEPT_IN_THE_TENSOR.items():
        for name in packet.overloads():
            listed[getattr(packet, name)] = _kept_in_the_tensor(functional)
    found: dict[torch._ops.OpOverload, Callable[..., torch.Tensor]] = {}
    for op in lowerings:
        # Helion temporarily registers the functional decimal lowering
        # while compiling. Its presence on the first lookup must not
        # decide which in-place operations the trace supports.
        if op is torch.ops.aten.round.decimals:
            continue
        if isinstance(op, torch._ops.OpOverload) and torch.Tag.pointwise in op.tags:
            in_place = in_place_overload(op)
            if (
                in_place is not None
                and in_place not in lowerings
                and in_place not in listed
            ):
                found[in_place] = _kept_in_the_tensor(op)
    return listed, found


def _in_place_decompositions(
    decomp_table: dict[torch._ops.OpOverload, Callable[..., object]],
) -> dict[torch._ops.OpOverload, Callable[..., torch.Tensor]]:
    """The in-place overloads that are decomposed into their functional form
    (``_in_place_pairs``): those listed, and those found that ``decomp_table``
    does not decompose already (``aten.clamp_min_``, ``aten.floor_divide_``
    keep their way).  ``aten.round_.decimals`` is not among them and stays
    refused: the decimal lowering covers the functional overload only."""
    listed, found = _in_place_pairs()
    table = {
        in_place: decomposition
        for in_place, decomposition in found.items()
        if in_place not in decomp_table
    }
    table.update(listed)
    return table


_STANDARD_FLOAT_DTYPES = (torch.float16, torch.bfloat16, torch.float32, torch.float64)


def _keep_decimal_rounding(table: dict[Any, Callable[..., object]]) -> None:
    """Keep floating-point rounds for our dtype-aware lowering."""
    op = torch.ops.aten.round.decimals
    decompose = table.get(op)
    if decompose is None:
        return

    def round_to_places(x: torch.Tensor, decimals: int = 0) -> object:
        if type(decimals) is int and x.dtype in _STANDARD_FLOAT_DTYPES:
            return NotImplemented
        return decompose(x, decimals=decimals)

    table[op] = round_to_places


def keep_integer_masked_fill(
    table: dict[torch._ops.OpOverload, Callable[..., object]],
) -> None:
    """Keep an integer fill as an integer until the scalar tensor is built.

    The standard decomposition converts the number to Python float before
    calling where. A double can lose the bit that breaks a tie in fp32.
    A floating tensor already determines where's dtype for an int scalar.
    """
    op = torch.ops.aten.masked_fill.Scalar
    decompose = table.get(op)
    if decompose is None:
        return

    def masked_fill(a: torch.Tensor, mask: torch.Tensor, value: object) -> object:
        if a.dtype in _STANDARD_FLOAT_DTYPES and (
            (type(value) is int and abs(value) > 2**24)
            or (
                isinstance(value, torch.SymInt)
                and CompileEnvironment.current().config_may_fix(value)
            )
        ):
            return torch.where(mask, value, a).contiguous()
        return decompose(a, mask, value)

    table[op] = masked_fill


def _base_decomp_table() -> dict[torch._ops.OpOverload, Callable[..., object]]:
    # Inductor also keys the table by higher-order operators. Keep those
    # entries when copying it for FX, which expects OpOverload on older torch.
    table: dict[Any, Callable[..., object]] = select_decomp_table().copy()
    _keep_decimal_rounding(table)
    if (
        CompileEnvironment.has_current()
        and CompileEnvironment.current().backend.lowers_ldexp_product
    ):
        table[torch.ops.aten.ldexp.Tensor] = _ldexp_decomp
    return table


def combine_decomp_table() -> dict[torch._ops.OpOverload, Callable[..., object]]:
    def reject_assertion(*args: object, **kwargs: object) -> None:
        # Combine calls have no effect contract: an unused result can discard
        # the entire callback, even when the backend lowers ordinary assertions.
        raise CompileEnvironment.current().backend.unsupported(
            "device assertions in hl.reduce or hl.associative_scan combine functions"
        )

    table = _base_decomp_table()
    table[torch.ops.aten._assert_async.default] = reject_assertion
    table[torch.ops.aten._assert_async.msg] = reject_assertion
    return table


def _get_custom_decomp_table() -> dict[torch._ops.OpOverload, Callable[..., object]]:
    from ..language._gelu_tanh_approx import install_gelu_decomp

    decomp_table = _base_decomp_table()
    # An inherited no-op for the message overload would erase both checks.
    # Keep FX's effectful message form unless the backend explicitly overrides it.
    decomp_table.pop(torch.ops.aten._assert_async.msg, None)
    decomp_table[torch.ops.aten._assert_async.default] = lambda predicate: (
        torch.ops.aten._assert_async.msg(predicate, "")
    )
    if CompileEnvironment.has_current():
        CompileEnvironment.current().backend.decomp_table_overrides(decomp_table)
    # Normally, aten.stack is decomposed to aten.unsqueeze + aten.cat, but it's difficult to
    # figure out the right Triton implementation for aten.cat. As a workaround, we disable
    # the decomp for aten.stack and implement aten.stack in Triton (codegen_stack) instead.
    decomp_table.pop(torch.ops.aten.stack.default, None)
    # Every backend lowers aten.topk itself (topk_lowering). Inductor's table
    # can decompose a small-k topk into argmax rounds and an aten.cat, which
    # would bypass that lowering.
    decomp_table.pop(torch.ops.aten.topk.default, None)
    # ``torch.max(x, dim)`` and ``torch.min(x, dim)`` as eager computes them.
    decomp_table[torch.ops.aten.max.dim] = functools.partial(
        _extremum_with_index, largest=True
    )
    decomp_table[torch.ops.aten.min.dim] = functools.partial(
        _extremum_with_index, largest=False
    )
    # ``torch.lerp`` as eager computes it.
    for overload in (torch.ops.aten.lerp.Scalar, torch.ops.aten.lerp.Tensor):
        decomp_table[overload] = _computed_as_eager(_lerp_decomp)
    for overload in torch.ops.aten.floor_divide_.overloads():
        decomp_table[getattr(torch.ops.aten.floor_divide_, overload)] = (
            _floor_divide_in_place_decomp
        )
    decomp_table.update(_in_place_decompositions(decomp_table))
    # Map F.gelu(x, approximate="tanh") to a single _gelu_tanh_approx FX
    # node so the cute epilogue chain analyzer can fuse it; the inductor
    # default decomp expands the polynomial form and breaks the chain.
    install_gelu_decomp(decomp_table)
    install_logical_reduction_decompositions(decomp_table)
    for op in _MERGE_OPS.values():
        decomp_table[op] = chain_reduction_dims(op, decomp_table.get(op))
    return decomp_table


def _slot_itself(slot: object) -> object:
    """What the proxy slot hook of ``_make_fx`` does for a caller without a transform."""
    return slot


def _captured_tunable_integer(value: object) -> bool:
    """A compound integer computed solely from device-declared tunables."""
    if not isinstance(value, torch.SymInt) or isinstance(value.node.expr, sympy.Symbol):
        return False
    host = HostFunction.current()
    env = CompileEnvironment.current()
    expr = host.compiler_state.float_source_expr(value.node.expr)
    return env.is_tunable_expr(expr) and expr.free_symbols.isdisjoint(
        host.expr_to_origin
    )


def _has_float_symbol(expr: sympy.Basic) -> bool:
    return any(
        symbol_is_type(symbol, (SymT.FLOAT, SymT.UNBACKED_FLOAT))
        for symbol in expr.free_symbols
    )


def _can_feed_scale(value: torch.fx.Node) -> bool:
    """Keep scalar computations that can reach a scale or another graph.

    A tensor operand ends the scalar chain. The alpha and value of
    scaled operations are keyword operands, including for in-place calls.
    """
    pending = [value]
    seen = set()
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        for user in node.users:
            if user.kwargs.get("value") is node or user.kwargs.get("alpha") is node:
                return True
            result = user.meta.get("val")
            if isinstance(result, proxy_tensor.py_sym_types):
                pending.append(user)
            elif not isinstance(result, torch.Tensor):
                return True
    return False


def _dedupe_symints(graph: torch.fx.Graph) -> None:
    """PyTorch's ``dedupe_symints``, but two numbers computed from config
    or argument floats merge only for the same operation and operands.

    OrderedFloat distinguishes sums of tunables, but other operations
    can still share a SymPy expression, e.g. a sum of runtime arguments
    and literals. A nested loop can capture an integer by expression
    alone. Match it to a parent value only once we have the parent's FX
    operands (``_reuse_outer_scalars``).

    Of several nodes with one expression the first names it in the code
    (``GraphInterpreter.names``).
    """
    first: dict[object, torch.fx.Node] = {}
    from_inputs: set[torch.fx.Node] = set()
    from_floats: set[torch.fx.Node] = set()
    replayed: set[torch.fx.Node] = set()
    # Track the integer feeding a float expression when it cannot be
    # replayed. None means it can be replayed or has distinct sources.
    from_captures: dict[torch.fx.Node, torch.fx.Node | None] = {}
    for node in graph.nodes:
        value = node.meta.get("val")
        if not isinstance(value, proxy_tensor.py_sym_types):
            continue
        inputs = node.all_input_nodes
        expression = (type(value), value.node.expr)
        if node.op == "placeholder":
            first[expression] = node
            from_inputs.add(node)
            replayed.add(node)
        if isinstance(value, torch.SymFloat) or not from_floats.isdisjoint(inputs):
            from_floats.add(node)
        if node.op == "placeholder":
            continue
        key: tuple[object, ...] = expression
        # Keep runtime inputs (including captured expressions like m - block_size)
        # in the replay so (q + 1e18) - 1e18 stays distinct from q. A compound
        # capture of device tunables needs the exactness check below instead.
        scalar_input = node.target is _tracing_ops._get_symnode
        captured_integer = scalar_input and _captured_tunable_integer(value)
        if (scalar_input and not captured_integer) or (
            replays_a_config_scalar(node) and replayed.issuperset(inputs)
        ):
            replayed.add(node)
            if node in from_floats:
                # The operands are merged already.  Their text tells -0.0 from 0.0.
                key = (*expression, node.target, repr(node.args))
        if captured_integer and _has_float_symbol(value.node.expr):
            # _record_tunable_integers still needs each capture's parent
            # proxy. Two different roundings can have the same expression
            # and debug name. Keep their uses distinct through arithmetic too.
            key = (*expression, node)
            from_floats.add(node)
            from_captures[node] = None if node in replayed else node
        elif from_captures and (
            sources := {from_captures[arg] for arg in inputs if arg in from_captures}
        ):
            # Scale replay can follow more operations than config replay
            # (e.g. math.trunc). Keep the operands through those steps too.
            if isinstance(value, torch.SymInt):
                from_captures[node] = None if node in replayed else node
            else:
                from_captures[node] = sources.pop() if len(sources) == 1 else None
            # A sum like n + (g - n) can name a local copy of g. Keep
            # that fallback when the integer has a single source, even
            # when n is itself a truncation of a captured number.
            previous = first.get(expression)
            if not (
                from_captures[node] is not None
                and isinstance(value, torch.SymFloat)
                and previous is not None
                and previous.target is _new_var
                and not _can_feed_scale(node)
                and CompileEnvironment.current().is_tunable_expr(
                    HostFunction.current().compiler_state.float_source_expr(
                        value.node.expr
                    )
                )
            ):
                key = (*expression, node.target, repr(node.args), repr(node.kwargs))
        if key in first:
            node.replace_all_uses_with(first[key])
            graph.erase_node(node)
        elif from_inputs.issuperset(inputs):
            first[key] = node
            # An expression-only lookup later must not pick a capture either.
            if node not in from_captures:
                first.setdefault(expression, node)
            from_inputs.add(node)


def _reuse_outer_scalars(
    graph: torch.fx.Graph,
    inputs: LiftGraphArgs,
    node_args: list[torch.fx.Node],
    captures: dict[torch.fx.Node, torch.fx.Node],
) -> None:
    """Reuse a loop argument computed from the same captured integers.

    The argument alone may have the right value for a config. Its SymPy
    expression can also match a different computation, even one that uses
    the same integer. Compare the operations back to the parent proxies.
    """
    # A carried float may have the same initial value, then change.
    # Reuse only a name bound once, as for named copies in _trace_graph.
    counts = HostFunction.current().binding_counts
    names = inputs.get_graph_arg_names()
    if inputs.leading_tensor is not None:
        names.insert(0, "")
    by_expr: dict[sympy.Basic, list[tuple[torch.fx.Node, torch.fx.Node]]] = {}
    for arg, source, name in zip(
        graph.find_nodes(op="placeholder"), node_args, names, strict=True
    ):
        if isinstance(value := arg.meta["val"], torch.SymFloat) and counts[name] == 1:
            by_expr.setdefault(value.node.expr, []).append((arg, source))
    if not by_expr:
        return

    @functools.cache
    def matches(inner: torch.fx.Node, outer: torch.fx.Node) -> bool:
        if inner in captures:
            return captures[inner] is outer
        if (
            inner.target is not outer.target
            or not inner.all_input_nodes
            or inner.kwargs
            or outer.kwargs
            or len(inner.args) != len(outer.args)
        ):
            return False
        return all(
            matches(a, b)
            if isinstance(a, torch.fx.Node) and isinstance(b, torch.fx.Node)
            else type(a) is type(b) and repr(a) == repr(b)
            for a, b in zip(inner.args, outer.args, strict=True)
        )

    # Match uses before replacing their operands with placeholders.
    for node in reversed(graph.nodes):
        if node.op == "call_function" and isinstance(
            value := node.meta.get("val"), torch.SymFloat
        ):
            for arg, source in by_expr.get(value.node.expr, ()):
                if matches(node, source):
                    node.replace_all_uses_with(arg)
                    break


def _make_fx(fn: Callable[..., object], *args: object) -> torch.fx.Graph:
    """
    We monkey patch get_proxy_slot to support Tensor/SymInt/SymFloat/SymBool in the
    graph without any origin for them.  We instead insert _host_tensor(), _get_symnode()
    in the graph to originate them.
    """

    state = HostFunction.current().compiler_state

    def _get_proxy_slot(
        obj: object,
        tracer: proxy_tensor.PythonKeyTracer,
        default: object = proxy_tensor.no_default,
        transform: Callable[[object], object] = _slot_itself,
    ) -> object:
        if isinstance(obj, torch.Tensor) and not isinstance(obj, Tile):
            if state.capture_operand is not None:
                obj = state.capture_operand(obj)
            if state.pending_capture_guards:
                for cell in state.pending_capture_guards.pop(obj, ()):
                    CompileEnvironment.current().guard_shared_cell(
                        obj, cell.to_source()
                    )
            tracker = tracer.tensor_tracker
            if obj not in tracker:
                host_function = HostFunction.current()
                origin = host_function.tensor_to_origin.get(obj)
                if origin is not None:
                    assert origin.is_host()
                    # pyrefly: ignore [unsupported-operation]
                    tracker[obj] = proxy = tracer.create_proxy(
                        "call_function",
                        _tracing_ops._host_tensor,
                        (origin.host_str(),),
                        {},
                        name=origin.suggest_var_name(),
                    )
                    proxy.node.meta["val"] = obj
                    proxy.node.meta["lowering"] = APIFuncLowering(
                        _tracing_ops._host_tensor
                    )
                elif obj.numel() == 1 and not isinstance(
                    obj, torch._subclasses.FakeTensor
                ):
                    # Handle constant scalar tensors created inside the kernel
                    # (e.g., torch.tensor(val, dtype=...))
                    # These are real tensors (not FakeTensors) that contain constant values
                    from torch.utils._python_dispatch import _disable_current_modes

                    # Need to exit dispatch modes temporarily to access the real tensor value
                    with _disable_current_modes():
                        value = obj.detach().cpu().item()
                    # pyrefly: ignore [unsupported-operation]
                    tracker[obj] = proxy = tracer.create_proxy(
                        "call_function",
                        _tracing_ops._constant_tensor,
                        (value, obj.dtype),
                        {},
                        name="constant",
                    )
                    proxy.node.meta["val"] = obj
                    proxy.node.meta["lowering"] = APIFuncLowering(
                        _tracing_ops._constant_tensor
                    )
                else:
                    raise KeyError(
                        f"Tensor {obj} not found in tensor_to_origin and is not a scalar constant"
                    )
            slot = tracker[obj]
            if isinstance(slot, torch.fx.Proxy) and transform is not _slot_itself:
                # A tensor originated above (a host tensor, a scalar constant)
                # has the proxy itself for its slot, where the slots torch
                # makes hold one in their ``proxy`` field. A caller's
                # transform is written for those: the tracer takes ``.proxy``
                # from the slot of every tensor a traced body returns, and on
                # the proxy itself that traces an attribute access. Give the
                # transform a slot of torch's form.
                slot = proxy_tensor._ProxyTensor(slot, None)
            return transform(slot)
        if isinstance(obj, proxy_tensor.py_sym_types):
            tracker = tracer.symnode_tracker
            if obj not in tracker:
                debug_name = CompileEnvironment.current().sympy_debug(obj._sympy_())
                # pyrefly: ignore [unsupported-operation]
                tracker[obj] = proxy = tracer.create_proxy(
                    "call_function",
                    _tracing_ops._get_symnode,
                    (debug_name,),
                    {},
                    name=debug_name if debug_name.isidentifier() else "symnode",
                )
                proxy.node.meta["val"] = obj
                proxy.node.meta["lowering"] = APIFuncLowering(_tracing_ops._get_symnode)
                # Epilogue classification also runs outside HostFunction's
                # context. Preserve the proof that a scalar can be lifted as
                # a uniform runtime argument, rather than a device coordinate.
                if isinstance(obj, (torch.SymInt, torch.SymFloat)):
                    proxy.node.meta["helion_host_scalar"] = (
                        HostFunction.current().is_host_scalar_expr(obj.node.expr)
                    )
                # pyrefly: ignore [missing-attribute]
                proxy.force = lambda: proxy
            return transform(tracker[obj])
        return get_proxy_slot(obj, tracer, default, transform)

    get_proxy_slot: Callable[..., object] = proxy_tensor.get_proxy_slot

    with (
        nodes_have_locations(),
        replaced_in_this_thread(proxy_tensor, "get_proxy_slot", _get_proxy_slot),
        replaced_in_this_thread(dedupe_symint_uses, "dedupe_symints", _dedupe_symints),
        replaced_in_this_thread(torch, "matmul", torch_matmul_replacement),
        replaced_in_this_thread(torch.Tensor, "matmul", tensor_matmul_replacement),
        # As type propagation evaluates the same operations.  PyTorch infers
        # the result of some of them (``addcmul``, ``addcdiv``, the shifts)
        # with a Python function that expands the operands itself, and
        # without the Python dispatcher ``Tensor.expand`` reaches a kernel
        # that takes no symbolic size.
        enable_python_dispatcher(),
    ):
        return proxy_tensor.make_fx(fn, decomposition_table=_get_custom_decomp_table())(
            *args
        ).graph


@dataclasses.dataclass
class GraphInfo:
    graph_id: int
    graph: torch.fx.Graph

    @property
    def name(self) -> str:
        raise NotImplementedError

    def kwargs(self) -> dict[str, object]:
        """Return a dictionary of keyword needed to copy this graph."""
        return {}

    def __str__(self) -> str:
        output = (
            _LazyGraphModule({}, self.graph).print_readable(print_output=False).strip()
        )
        return textwrap.dedent(
            re.sub(
                r"forward\(self,? ?([^)]*)\)",
                rf"{self.name}(\1)",
                # remove `class <lambda>():` from the output
                re.sub("^[^\n]+\n", "", output),
            )
        )

    def copy(self) -> GraphInfo:
        """Deep-copy the graph using node_copy, preserving metadata."""
        new_graph = torch.fx.Graph()
        node_map: dict[torch.fx.Node, torch.fx.Node] = {}
        for node in self.graph.nodes:
            new_node = new_graph.node_copy(node, lambda n: node_map[n])
            node_map[node] = new_node
        return type(self)(graph_id=self.graph_id, graph=new_graph, **self.kwargs())

    def codegen(self, state: CodegenState) -> list[object]:
        raise NotImplementedError


@dataclasses.dataclass
class RootGraphInfo(GraphInfo):
    phase_index: int = 0
    cute_grid_execution_plans: tuple[CuTeGridExecutionPlan, ...] = ()

    def kwargs(self) -> dict[str, object]:
        return {
            field.name: getattr(self, field.name)
            for field in dataclasses.fields(type(self))
            if field.name not in {"graph_id", "graph"}
        }

    @property
    def name(self) -> str:
        return f"root_graph_{self.graph_id}"


@dataclasses.dataclass
class NodeArgsGraphInfo(GraphInfo):
    """Common base class for graphs that have arguments from another graph."""

    node_args: list[torch.fx.Node]

    def placeholder_to_outer_arg(self, node: torch.fx.Node) -> torch.fx.Node:
        assert node.op == "placeholder"
        for placeholder, outer_node in zip(
            node.graph.find_nodes(op="placeholder"),
            self.node_args,
            strict=True,
        ):
            if placeholder is node:
                return outer_node
        raise KeyError("Placeholder not found in node_args")

    def kwargs(self) -> dict[str, object]:
        # A single graph copy cannot remap its external captures. Collection
        # copies rebind these once all parent and child graphs exist.
        return {
            "node_args": [*self.node_args],
        }

    def _carried_initials(self, state: CodegenState) -> dict[int, str]:
        """The initial variable of each loop output, per output index, that
        the phi after the loop merges the output with (the carried values)."""
        return {index: name for index, name, _ in self._carried(state)}

    def _carried_values(self, state: CodegenState) -> dict[str, object]:
        """The FX value of each variable of ``_carried_initials``."""
        return {name: phi.meta.get("val") for _, name, phi in self._carried(state)}

    @staticmethod
    def _carried(state: CodegenState) -> Iterator[tuple[int, str, torch.fx.Node]]:
        if state.fx_node is None:
            return
        for user in state.fx_node.users:
            if user.target is not operator.getitem:
                continue
            for phi in user.users:
                if phi.target is not _tracing_ops._phi or phi.args[1] is not user:
                    continue
                initial = state.env.get(cast("torch.fx.Node", phi.args[0]))
                if isinstance(initial, ast.Name):
                    yield cast("int", user.args[1]), initial.id, phi


def _name_lengths(state: CodegenState) -> None:
    """Make the names available to both arms and the enclosing graph."""
    from .device_function import VarInfo

    if (node := state.fx_node) is not None:
        fn = state.device_function
        for length in node.meta.get("length_changes", ()):
            fn.expr_to_var_info[length.expr] = VarInfo(fn.new_var("live_length"), node)


def _emit_lengths(state: CodegenState, side: int) -> None:
    """Assign only extents that differ at a join, in parallel for a swap.

    The two sides are the two arms of an if, or the value before a loop
    and its update. The symbol also names the live count in a statistic.
    """
    node = state.fx_node
    if node is None or not (changes := node.meta.get("length_changes")):
        return
    from .indexing_strategy import TileFlags

    fn = state.device_function
    targets, values = [], []
    for length, alternatives in changes.items():
        targets.append(fn.expr_to_var_info[length.expr].name)
        source = alternatives[side]
        if isinstance(source, TileFlags):
            values.append(source.codegen(fn))
            continue
        values.append(
            CompileEnvironment.current().backend.full_expr([], str(source), torch.int32)
            if isinstance(source, int)
            else fn.sympy_expr(source.expr)
        )
    state.add_statement(
        statement_from_string(f"{', '.join(targets)} = {', '.join(values)}")
    )


@dataclasses.dataclass
class ForLoopGraphInfo(NodeArgsGraphInfo):
    block_ids: list[int]
    # Precomputed by mark_intra_loop_raw_barriers: True iff a
    # tl.debug_barrier() must be emitted immediately before this for-loop's
    # outer prefix to order the accesses of the previous sibling for-loops in
    # this scope before its own.  Not copied across graph copies; recomputed.
    needs_barrier_before: bool = False

    @property
    def name(self) -> str:
        return f"for_loop_{self.graph_id}"

    def kwargs(self) -> dict[str, object]:
        return {
            **super().kwargs(),
            "block_ids": [*self.block_ids],
        }

    def codegen(self, state: CodegenState) -> list[object]:
        args = state.ast_args[3]
        assert isinstance(args, list)
        assert all(isinstance(x, ast.AST) for x in args)
        # Make the active graph reachable by the strategy so it can pick
        # different lane-loop shapes for the reduce vs consume sweeps.
        # pyrefly: ignore [missing-attribute]
        previous_active_graph_info = getattr(
            state.codegen, "_cute_active_graph_info", None
        )
        # pyrefly: ignore [missing-attribute]
        state.codegen._cute_active_graph_info = self
        try:
            device_loop = state.device_function.tile_strategy.codegen_device_loop(
                state, self.block_ids
            )
            if state.fx_node is not None:
                from .tile_dependency import TILE_DEPENDENCY_SITE_ID_ATTR
                from .tile_dependency import TILE_DEPENDENCY_SITE_IDS_META

                site_ids = dict(
                    state.fx_node.meta.get(TILE_DEPENDENCY_SITE_IDS_META, ())
                )
                if (site_id := site_ids.get(0)) is not None:
                    setattr(device_loop.for_node, TILE_DEPENDENCY_SITE_ID_ATTR, site_id)
            CompileEnvironment.current().backend.prepare_device_loop(
                self, state, device_loop
            )
            initials = self._carried_initials(state)
            _name_lengths(state)
            _emit_lengths(state, 0)
            with (
                state.codegen.carrying(initials.values()),
                state.codegen.add_device_loop(
                    device_loop,
                    needs_barrier_before=self.needs_barrier_before,
                ),
                state.codegen.carried_values(self._carried_values(state)),
            ):
                outputs = [
                    *codegen_call_with_graph(
                        state.codegen,
                        self.graph,
                        args,
                    )
                ]
                _emit_lengths(state, 1)
                CompileEnvironment.current().backend.finish_device_loop_body(
                    state, device_loop, outputs, initials
                )
                _results_apart(state, outputs, _output_nodes(self.graph), initials)
                # The phi after the loop merges each carried output with its
                # initial value; the lane loop nest check reads the body's
                # carries through them (``check_lane_loop_nest``).
                device_loop.carried_names = {
                    value.id: initials[index]
                    for index, value in enumerate(outputs)
                    if index in initials and isinstance(value, ast.Name)
                }
                return outputs
        finally:
            # pyrefly: ignore [missing-attribute]
            state.codegen._cute_active_graph_info = previous_active_graph_info


# The targets that call child graphs: ``_control_flow_graph_entries`` gives
# entries to these alone, and ``control_flow_calls`` finds their nodes.
_CONTROL_FLOW_TARGETS = (
    _tracing_ops._for_loop,
    _tracing_ops._for_loop_step,
    _tracing_ops._if,
    _tracing_ops._while_loop,
)


def statements_that_rebind(
    start: torch.fx.Node, get_graph: Callable[[int], GraphInfo]
) -> Iterator[torch.fx.Node]:
    """The loops and branches whose merge makes one variable of ``start``'s and
    of a value that they compute: behind them it holds that value."""
    for user in start.users:
        if user.target is _tracing_ops._if:
            # The value of a variable that one branch assigns, for the other.
            graph_id = user.args[1]
            assert isinstance(graph_id, int)
            info = get_graph(graph_id)
            assert isinstance(info, IfGraphInfo)
            results = range(2 * len(info.branches_outputs or ()))
            if any(info.result_source(user, index) is start for index in results):
                yield user
        elif user.target is _tracing_ops._phi and user.args[0] is start:
            statement = merged_statement(user)
            if statement is not None:
                yield statement


def merged_statement(phi: torch.fx.Node) -> torch.fx.Node | None:
    """The loop whose result the merge ``phi`` joins with the value from ahead of it."""
    result = phi.args[1]
    if not isinstance(result, torch.fx.Node) or result.target is not operator.getitem:
        return None
    statement = result.args[0]
    assert isinstance(statement, torch.fx.Node)
    return None if statement.target is _tracing_ops._if else statement


def statements_that_part(
    first: torch.fx.Node, second: torch.fx.Node, get_graph: Callable[[int], GraphInfo]
) -> Iterator[torch.fx.Node]:
    """The loops and branches for which two equal values need two variables: one of the
    values is assigned there, and the other is read there or later."""
    for start, kept in ((first, second), (second, first)):
        for statement in statements_that_rebind(start, get_graph):
            # A branch reads what it takes ahead of its merge, a loop in every
            # pass.  Two values that one statement rebinds need two variables.
            is_loop = statement.target is not _tracing_ops._if
            if statement in statements_that_rebind(kept, get_graph) or any(
                user > statement or (is_loop and user is statement)
                for user in kept.users
            ):
                yield statement


def copy_ahead_of(
    node: torch.fx.Node, value: torch.fx.Node, *, fresh: bool = False
) -> torch.fx.Node:
    """A variable with what ``value`` is ahead of ``node``."""
    copy: Callable[..., object] = _new_var
    lowering: Lowering = APIFuncLowering(_new_var)
    if not fresh and isinstance(value.meta["val"], torch.Tensor):
        # The code generator gives a clone a variable where a loop or a branch assigns
        # that of ``value`` and the clone is read there or later, except for the
        # variable of a tile's index (``GraphInterpreter._shares_a_rebound_variable``).
        copy, lowering = torch.ops.aten.clone.default, alias_lowering
    with node.graph.inserting_before(node):
        kept = node.graph.call_function(copy, (value,))
    for key in ("val", "location", "stack_trace"):
        if key in value.meta:
            kept.meta[key] = value.meta[key]
    kept.meta["lowering"] = lowering
    kept.meta["value_snapshot"] = True
    return kept


def copied_tensor(node: torch.fx.Node) -> torch.fx.Node | None:
    """The tensor that ``node`` holds, where it is a copy of ``copy_ahead_of``: its fake
    tensor is that of the value, and a ``clone`` of the kernel has one of its own."""
    if node.target is not torch.ops.aten.clone.default:
        return None
    value = cast("torch.fx.Node", node.args[0])
    return value if node.meta.get("val") is value.meta.get("val") else None


def _changes_a_value_with_two_names(
    node: torch.fx.Node, get_graph: Callable[[int], GraphInfo]
) -> bool:
    """Whether ``node`` is a ``while`` loop that takes a value twice and changes it.  The
    tracer leaves two names of a tensor that the body reads on one node, and both then
    read what the loop makes of either."""
    if node.target is not _tracing_ops._while_loop:
        return False
    inputs = cast("Sequence[object]", node.args[2])
    times = Counter(value for value in inputs if isinstance(value, torch.fx.Node))
    return any(
        count > 1 and node in statements_that_rebind(value, get_graph)
        for value, count in times.items()
    )


def merge_equal_values(
    value: torch.fx.Node, other: torch.fx.Node, get_graph: Callable[[int], GraphInfo]
) -> torch.fx.Node | None:
    """Let all that reads ``other`` read the equal ``value``, which is ahead of it, or a
    copy from where the two need two variables. Returns that copy.

        p = v.sum(-1)              p = v.sum(-1)              p = v.sum(-1)
        top = v.amax(-1)           top = v.amax(-1)           top = v.amax(-1)
        q = v.sum(-1)                                         p_copy = p
        for t in range(2):         for t in range(2):         for t in range(2):
            p = p * 2                  p = p * 2                  p = p * 2
        out = p + q                out = p + p   # wrong      out = p + p_copy

    Right behind ``p`` the copy would end the sweep that has both sums.  There is none in
    a kernel whose names share variables (``CompilerState.names_share_variables``)."""
    copy = None
    statement = min(statements_that_part(value, other, get_graph), default=None)
    if (
        statement is not None
        and not HostFunction.current().compiler_state.names_share_variables
    ):
        copy = copy_ahead_of(statement, value)
        for user in [*other.users]:
            if not user < statement:
                user.replace_input_with(other, copy)
    other.replace_all_uses_with(value)
    other.graph.erase_node(other)
    return copy


def _results_apart(
    state: CodegenState,
    results: list[object],
    nodes: Sequence[object],
    merged_with: Mapping[int, str],
) -> None:
    """Give each of the ``results`` of a loop's body or a branch's arm a variable
    of its own, where the merge behind the statement joins two that share one with
    different variables: ``merged_with``, by their place in ``results``.

    ``v, w = t, t.clone()`` is one variable, and would become one with both that
    the other arm assigns.  Call inside the body's ``set_statements``:

        if flag > 0:              if flag > 0:
            t = x + 1                 t = x + 1
                                      t_copy = t
        else:                     else:
            t = x + 2                 t = x + 2
            t = x + 3                 t_copy = x + 3

    In a kernel that updates a tensor in place only a ``clone`` gets a variable of
    its own, by the ``nodes`` that give the results, and only if no other result
    with its variable is a view of it, also through a merge: ``v += 1`` behind the
    statement may have to change ``t.detach()`` as well."""
    compiler_state = HostFunction.current().compiler_state

    def is_seen_by(clone: int, index: int) -> bool:
        node, other = nodes[clone], nodes[index]
        assert isinstance(node, torch.fx.Node)
        value = other.meta["val"] if isinstance(other, torch.fx.Node) else None
        variables = {
            result.id if isinstance(result := results[at], ast.Name) else at
            for at in (clone, index)
        }
        return (
            len(variables) == 1
            and isinstance(value, torch.Tensor)
            and node.meta["val"].untyped_storage() in compiler_state.ssa_storages(value)
        )

    apart = {
        index
        for index in merged_with
        if not compiler_state.updates_in_place
        or compiler_state.is_kernels_clone(nodes[index])
        and not any(is_seen_by(index, other) for other in merged_with if other != index)
    }
    joined: dict[str, str] = {}
    for index, other in sorted(merged_with.items(), key=lambda item: item[0] in apart):
        result = results[index]
        if not isinstance(result, ast.Name):
            continue
        shared = joined.setdefault(result.id, other) != other and index in apart
        # A reduction may end in a removable temporary. Make the transfer
        # into the carried variable explicit: its reads use the other name
        # until after dead code elimination.
        temporary = result.id in state.device_function.dce_vars and _reduction_result(
            state.get_graph, nodes[index]
        )
        if shared or temporary:
            copy_name = state.device_function.new_var(f"{result.id}_copy")
            state.codegen.add_statement(
                statement_from_string(f"{copy_name} = {result.id}")
            )
            results[index] = expr_from_string(copy_name)


def _reduction_result(get_graph: Callable[[int], GraphInfo], node: object) -> bool:
    if not isinstance(node, torch.fx.Node):
        return False
    if isinstance(node.meta.get("lowering"), ReductionLowering):
        return True
    if node.target is operator.getitem:
        call = node.args[0]
        return (
            isinstance(call, torch.fx.Node)
            and _tracing_ops.is_for_loop_target(call.target)
            and isinstance(get_graph(cast("int", call.args[0])), ReductionLoopGraphInfo)
        )
    return False


def _output_nodes(graph: torch.fx.Graph) -> Sequence[object]:
    (outputs,) = graph.output_node().args
    assert isinstance(outputs, (list, tuple))
    return outputs


def control_flow_merges(
    statement: torch.fx.Node,
    graphs: Sequence[GraphInfo],
    *,
    include_updates: bool = False,
) -> list[tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node]]:
    """The results of ``statement``, a loop or a branch, that replace a value from
    ahead of it, each with the merge of the two and that value."""
    merges = []
    for result in statement.users:
        if result.target is not operator.getitem:
            continue
        for merge in result.users:
            if merge.target is not _tracing_ops._phi or merge.args[1] is not result:
                continue
            ahead: object = merge.args[0]
            if isinstance(ahead, torch.fx.Node) and ahead in statement.users:
                # A branch returns the value for the arm that leaves it as it is.
                graph_id, index = statement.args[1], ahead.args[1]
                assert isinstance(graph_id, int) and isinstance(index, int)
                info = graphs[graph_id]
                assert isinstance(info, IfGraphInfo)
                ahead = info.result_source(statement, index)
                if include_updates and isinstance(ahead, tuple):
                    # Neither arm passes the value through, but an in-place
                    # update can still leave the variable aliasing its input.
                    assert info.output_variables is not None
                    ahead = info.outer_input(statement, info.output_variables[index])
                    value = merge.meta.get("val")
                    if not (
                        isinstance(ahead, torch.fx.Node)
                        and isinstance(value, torch.Tensor)
                        and isinstance(before := ahead.meta.get("val"), torch.Tensor)
                        and before.untyped_storage()
                        in HostFunction.current().compiler_state.ssa_storages(
                            value, through_updates=True
                        )
                    ):
                        continue
            if isinstance(ahead, torch.fx.Node):
                merges.append((result, merge, ahead))
    return merges


def _merge_output(
    graphs: list[GraphInfo], call: torch.fx.Node, result: torch.fx.Node
) -> torch.fx.Node | None:
    index = cast("int", result.args[1])
    if call.target is _tracing_ops._if:
        info = graphs[cast("int", call.args[1])]
        assert isinstance(info, IfGraphInfo)
        source = info.result_source(call, index)
        if not isinstance(source, tuple):
            return source
        graph_id, index = source
    else:
        body = 1 if call.target is _tracing_ops._while_loop else 0
        graph_id = cast("int", call.args[body])
    output = _output_nodes(graphs[graph_id].graph)[index]
    return output if isinstance(output, torch.fx.Node) else None


def _in_place_update(node: torch.fx.Node) -> bool:
    return bool(
        node.meta.get("augmented_assignment") or node.meta.get("lowered_from_inplace")
    )


def _writes_through_merge(node: torch.fx.Node) -> bool:
    """An otherwise unused += behind a merge may still update a live view.
    Keep it through FX dead code elimination, before the reductions have
    lowerings and _separate_conditional_bindings can see the alias.
    """
    if node.users or not _in_place_update(node):
        return False
    receiver = node
    while _in_place_update(receiver) and receiver.all_input_nodes:
        receiver = receiver.all_input_nodes[0]
    if not isinstance(tensor := receiver.meta.get("val"), torch.Tensor):
        return False
    state = HostFunction.current().compiler_state
    sources = state.ssa_storages(tensor, through_updates=True)
    # A later read can refer to the result of a previous +=, or to
    # another view of it. Follow both sides to the merge, even when
    # neither FX operand is the phi itself.

    def merged(storages: set[torch.UntypedStorage]) -> bool:
        return any(len(state.ssa_inputs.get(key, ())) > 1 for key in storages)

    writes_merged = receiver.target is _tracing_ops._phi or merged(sources)
    for user in node.graph.nodes:
        if user <= node:
            continue
        for arg in user.all_input_nodes:
            if arg < node and isinstance(value := arg.meta.get("val"), torch.Tensor):
                reads = state.ssa_storages(value, through_updates=True)
                if not sources.isdisjoint(reads) and (
                    writes_merged or arg.target is _tracing_ops._phi or merged(reads)
                ):
                    return True
    return False


def eliminate_dead_code(graph: torch.fx.Graph) -> None:
    """Keep writes visible through an alias until bindings are separated."""
    graph.eliminate_dead_code(
        is_impure_node=lambda node: is_impure_node(node) or _writes_through_merge(node)
    )


def _separate_conditional_bindings(graphs: list[GraphInfo]) -> None:
    """A direct reduction or functional counter increment binds a fresh
    tensor. Preserve the previous holder and mirror subsequent writes until
    the assignment runs. Work after rolling so a reduction binds its
    completed result, including when its chunk loop has no trips.
    """
    state = HostFunction.current().compiler_state

    def storage(node: torch.fx.Node) -> torch.UntypedStorage | None:
        if not isinstance(value := node.meta.get("val"), torch.Tensor):
            return None
        if node.meta.get("value_snapshot"):
            # copy_ahead_of saves a value, e.g. a row's operands before sinking.
            return None
        # _new_var and _start_apart copy one value. A join can
        # have several, and a kernel's own clone has new storage.
        while True:
            key = value.untyped_storage()
            if len(sources := state.ssa_inputs.get(key, ())) == 1:
                (value,) = sources
            elif key in state.augmented_receivers:
                value = state.augmented_receivers[key]
            else:
                return key

    def separate(
        call: torch.fx.Node, phi: torch.fx.Node, initial: torch.fx.Node
    ) -> torch.fx.Node:
        start = copy_ahead_of(call, initial, fresh=True)
        call.replace_input_with(initial, start)
        phi.replace_input_with(initial, start)
        return start

    def saved_holders(
        initial: torch.fx.Node, start: torch.fx.Node, phi: torch.fx.Node
    ) -> dict[torch.fx.Node, AliasHolder]:
        # Find live names of the old tensor, then walk back to the common
        # base. A view can have its own name even though it shares storage.
        old = storage(initial)
        assert old is not None
        pending = [
            value
            for value in phi.graph.nodes
            if value < start
            and storage(value) == old
            and any(user > phi for user in value.users)
        ]
        if not pending:
            return {}
        pending.append(initial)
        aliases = set(pending)
        while pending:
            for arg in pending.pop().all_input_nodes:
                if arg not in aliases and storage(arg) == old:
                    aliases.add(arg)
                    pending.append(arg)
        base = AliasHolder(phi.graph)
        result: dict[torch.fx.Node, AliasHolder] = {}
        for alias in sorted(aliases):
            source = next(
                (result[arg] for arg in alias.all_input_nodes if arg in result), None
            )
            if source is None:
                result[alias] = base
                if state.is_kernels_clone(alias):
                    # A mirrored write can reach the clone via a view.
                    # Keep its name independent of the source.
                    alias.meta.setdefault(CONDITIONAL_ALIAS, []).append(base)
            elif alias.target is _new_var or _in_place_update(alias):
                # An assignment can give a second live name to
                # the same tensor before the conditional binding.
                result[alias] = source.copied(alias, update=_in_place_update(alias))
            else:
                result[alias] = source.view(alias)
        return result

    def merged_values(phi: torch.fx.Node) -> Iterator[torch.fx.Node]:
        """The values a merge takes, including the actual outputs of
        both arms when neither passes through its input."""
        result = cast("torch.fx.Node", phi.args[1])
        call = cast("torch.fx.Node", result.args[0])
        for arg in phi.all_input_nodes:
            if arg not in call.users:
                yield arg
            elif (after := _merge_output(graphs, call, arg)) is not None:
                yield after

    def rebindings(
        initial: torch.fx.Node, output: torch.fx.Node
    ) -> Iterator[torch.fx.Node]:
        # A later assignment of a fresh tensor breaks the link as well.
        # Find the assignments themselves, not a merge or an in-place
        # update that can also run on paths that skipped the assignment.
        pending = [output]
        seen = set()
        while pending:
            value = pending.pop()
            if value is initial or value in seen or value.op != "call_function":
                continue
            seen.add(value)
            if value.target is _tracing_ops._phi:
                # Either arm can update the original in place, even
                # when both assign.
                pending.extend(merged_values(value))
                continue
            if value.all_input_nodes:
                receiver = value.all_input_nodes[0]
                if (
                    value.target is _new_var
                    or _in_place_update(value)
                    or storage(value) == storage(receiver)
                ):
                    # A source assignment to a different tensor breaks
                    # the link here. Its RHS may already have been copied
                    # at entry, before a write through the old binding.
                    # Follow a copy of a possible alias to its merge.
                    if not state.ssa_storages(
                        initial.meta["val"], through_updates=True
                    ).isdisjoint(
                        state.ssa_storages(receiver.meta["val"], through_updates=True)
                    ):
                        pending.append(receiver)
                        continue
            # An arm can return another input as-is. Its entry
            # copy predates every update in the arm. Only break
            # the link when that arm returns the new binding.
            if (
                value.target is _new_var
                and value.all_input_nodes[0].op == "placeholder"
            ):
                # Return through a private name as well. Otherwise
                # loop codegen can give the input copy the carried
                # variable that a write through a saved view updates.
                exit_node = value.graph.output_node()
                copied = copy_ahead_of(exit_node, value, fresh=True)
                exit_node.replace_input_with(value, copied)
                yield copied
            else:
                yield value

    def link(
        left: AliasHolder, start: torch.fx.Node, outputs: tuple[torch.fx.Node, ...]
    ) -> AliasHolder:
        right = AliasHolder(start.graph)
        binding = ConditionalAlias(start, outputs, left, right)
        left.links[right] = right.links[left] = binding
        return right

    def follow(
        graph: torch.fx.Graph,
        holders: dict[torch.fx.Node, AliasHolder],
        bindings: dict[torch.fx.Node, tuple[torch.fx.Node, torch.fx.Node]],
        captures: dict[AliasHolder, tuple[AliasName, ...]],
    ) -> None:
        # Follow the kernel's bindings, not just storage. A saved view and
        # its base can have distinct names and different layouts.
        def capture(holder: AliasHolder, node: torch.fx.Node) -> None:
            local = AliasName()
            node.meta.setdefault(CONDITIONAL_ALIAS, []).append(local)
            captures[holder] = (*captures.get(holder, ()), local)

        # record_write can insert layout conversions after the update.
        for node in list(graph.nodes):
            if node in bindings:
                initial, phi = bindings[node]
                if initial not in holders:
                    holders.update(saved_holders(initial, node, phi))
                if initial in holders:
                    # The other arm can already write through the alias.
                    holders[node] = holders[phi] = link(
                        holders[initial], node, tuple(rebindings(initial, phi))
                    )
            elif not holders:
                continue
            elif node.target is _tracing_ops._phi and node in holders:
                # A two-arm merge has its own result name. A later write
                # through the saved alias needs to reach that name too.
                holder = holders[node]
                if holder.graph is graph:
                    node.meta.setdefault(CONDITIONAL_ALIAS, []).append(holder)
                else:
                    capture(holder, node)
            elif node.op == "placeholder":
                # codegen_call_with_graph copies named inputs. The body of a
                # while reads these directly, a for usually reads _new_var.
                if node in holders and any(
                    user.target is not _new_var for user in node.users
                ):
                    capture(holders[node], node)
            elif node.target in _CONTROL_FLOW_TARGETS:
                for _, phi, initial in control_flow_merges(
                    node, graphs, include_updates=True
                ):
                    if phi in holders or initial not in holders:
                        continue
                    holder = holders[initial]
                    if bindings and (writes := tuple(rebindings(initial, phi))):
                        # Set up the flag outside a loop. An update that
                        # precedes the rebind can still reach the old
                        # holder on the first trip, but not later ones.
                        start = separate(node, phi, initial)
                        holder = holders[start] = link(holder, start, writes)
                    holders[phi] = holder
                for child, slot in _control_flow_graph_entries(node):
                    inputs = cast(
                        "Sequence[object]", node.args[2 if slot is None else slot]
                    )
                    body = graphs[child].graph
                    args = {
                        arg: holders[outer]
                        for outer, arg in zip(
                            inputs, body.find_nodes(op="placeholder"), strict=True
                        )
                        if isinstance(outer, torch.fx.Node) and outer in holders
                    }
                    if args:
                        # Local captures in every enclosing body see a write,
                        # even when it is inside another loop or branch.
                        outer = set(args.values())
                        follow(body, args, {}, captures.copy())
                        # A view defined inside the body has no name on
                        # paths that skip it. Do not write it in the caller.
                        for holder in outer:
                            for target in list(holder.links):
                                if target.graph is body:
                                    del holder.links[target]
            elif node.all_input_nodes and storage(node) is not None:
                receiver = node.all_input_nodes[0]
                if receiver not in holders:
                    continue
                current = holders[receiver]
                if node.target is _new_var and receiver.op == "placeholder":
                    holders[node] = current
                    capture(current, node)
                elif _in_place_update(node):
                    holders[node] = current
                    current.record_write(node, captures)
                    if current.graph is not graph:
                        capture(current, node)
                elif storage(node) == storage(receiver):
                    holders[node] = current.view(node)

    seen: set[torch.fx.Graph] = set()
    for info in reachable_graphs(graphs):
        graph = info.graph
        if graph in seen:
            continue
        seen.add(graph)
        bindings = {}
        for call in control_flow_calls(graph):
            for _, phi, initial in control_flow_merges(
                call, graphs, include_updates=True
            ):
                if initial.target is _new_var and initial.meta.get("counter_input"):
                    # The tracer already separated this loop input. A
                    # zero-trip loop leaves its two names on one tensor.
                    bindings[initial] = (initial.all_input_nodes[0], phi)
                    continue
                for output in merged_values(phi):
                    if output is not initial and _reduction_result(
                        graphs.__getitem__, output
                    ):
                        bindings[separate(call, phi, initial)] = (initial, phi)
                        break
        if bindings:
            follow(graph, {}, bindings, {})


def _control_flow_graph_entries(
    node: torch.fx.Node,
) -> tuple[tuple[int, int | None], ...]:
    """Child IDs and direct capture slots, excluding mutable while state."""
    if node.op != "call_function" or node.target not in _CONTROL_FLOW_TARGETS:
        return ()
    if _tracing_ops.is_for_loop_target(node.target):
        if len(node.args) >= 4 and isinstance(node.args[0], int):
            return ((node.args[0], 3),)
    elif node.target is _tracing_ops._if:
        if (
            len(node.args) >= 5
            and isinstance(node.args[1], int)
            and isinstance(node.args[2], int)
        ):
            return ((node.args[1], 3), (node.args[2], 4))
    elif node.target is _tracing_ops._while_loop and len(node.args) >= 3:
        if not isinstance(node.args[0], int) or not isinstance(node.args[1], int):
            return ()
        # While inputs are loop-carried state, not invariant captures. Graph
        # ownership follows these edges, but value-origin proofs must stop here.
        result = ((node.args[0], None), (node.args[1], None))
        if len(node.args) > 3 and isinstance(node.args[3], int):
            result = (*result, (node.args[3], None))
        return result
    return ()


def control_flow_child_graph_ids(node: torch.fx.Node) -> tuple[int, ...]:
    return tuple(graph_id for graph_id, _slot in _control_flow_graph_entries(node))


# What reads the shape of a value, and none of its elements.
_SHAPE_READS = (*METADATA_TARGETS, torch.ops.aten.sym_numel.default)


def uses_input(
    placeholder: torch.fx.Node, get_graph: Callable[[int], GraphInfo]
) -> bool:
    """Whether a graph may use the elements of its input ``placeholder``: always, but for
    reads of its shape, and for loops and branches that only hand it on to a graph that
    does not use it.  They take every value that their source names, so ``row`` as well
    for ``step = step + row.ndim``.

    A loop uses its bounds and a branch its test.  And a branch hands on the value of a
    variable that one of its arms does not assign, as ``a`` here where ``step`` is 0::

        if step > 0:
            a = x[tile] + 1
        a, b = b, a
    """
    for user in placeholder.users:
        if user.target in _SHAPE_READS:
            continue
        # (a ``while`` loop takes its inputs third)
        captures = {
            graph_id: 2 if slot is None else slot
            for graph_id, slot in _control_flow_graph_entries(user)
        }
        if not captures:
            return True
        others = [
            arg for at, arg in enumerate(user.args) if at not in captures.values()
        ]
        read: list[torch.fx.Node] = []
        map_arg(others, read.append)
        if placeholder in read or any(
            source is placeholder and uses_input(inner, get_graph)
            for graph_id, slot in captures.items()
            for source, inner in zip(
                cast("Sequence[object]", user.args[slot]),
                get_graph(graph_id).graph.find_nodes(op="placeholder"),
                strict=True,
            )
        ):
            return True
    return any(
        statement.target is _tracing_ops._if
        for statement in statements_that_rebind(placeholder, get_graph)
    )


def find_calls(
    graph: torch.fx.Graph, targets: Iterable[Callable[..., object]]
) -> list[torch.fx.Node]:
    """The calls of ``graph`` to any of ``targets``, in graph order.

    They come from FX's index of a graph's nodes by target, which every
    insertion, removal and change of target keeps current, so a query costs
    the calls it finds, not a walk of the whole graph: per-load proofs of a
    large kernel ask for them once per load."""
    return sorted(
        node
        for target in targets
        for node in graph.find_nodes(op="call_function", target=target, sort=False)
    )


def control_flow_calls(graph: torch.fx.Graph) -> list[torch.fx.Node]:
    """The nodes of ``graph`` that can call child graphs, in graph order
    (``find_calls``)."""
    return find_calls(graph, _CONTROL_FLOW_TARGETS)


def codegen_node_order(
    graphs: Sequence[GraphInfo],
    root_ids: Sequence[int],
    *,
    repeat_conditions: bool | None = None,
    unreached: bool = True,
    live_graph_ids: frozenset[int] | None = None,
) -> Iterator[tuple[int, torch.fx.Node]]:
    """The nodes of ``graphs``, with their graph ids, in the order code
    generation lowers them, which is the order loads and stores take their
    config slots (``indexing``, ``load_eviction_policies``): the roots in
    turn, each control-flow call followed by the graphs it runs (an ``if``
    branch before the ``else``, a ``while`` condition before its body).
    Code generation lowers a graph at every call of it (reduction rolling
    copies an ``if`` into each loop it makes, every copy calling the same
    branches) and lowers a ``while`` condition again at the end of the body
    (``WhileLoopGraphInfo.codegen``).  With ``repeat_conditions`` the walk
    does the same, by default where the current backend's loads and stores
    take new slots each time they are lowered
    (``Backend.relowered_memory_ops_take_new_slots``); otherwise it walks
    each graph once. With ``live_graph_ids``, the walk omits branches the
    config does not lower. With ``unreached``, the graphs no root runs follow in
    list order, each called graph once: the loop graphs reduction rolling
    registers, whose loads and stores take the slots the configs that roll
    can use (a config that rolls has its own order,
    ``codegen_memory_op_fact_pairs``).
    """
    if repeat_conditions is None:
        repeat_conditions = (
            CompileEnvironment.current().backend.relowered_memory_ops_take_new_slots
        )
    by_id = {info.graph_id: info for info in graphs}
    # Rolling replaces a graph's payload and appends the new payload under
    # an id of its own, which no call runs: a payload a call reached is not
    # walked again among the unreached graphs.
    walked: set[torch.fx.Graph] = set()

    def walk(info: GraphInfo, every_call: bool) -> Iterator[tuple[int, torch.fx.Node]]:
        if live_graph_ids is not None and info.graph_id not in live_graph_ids:
            return
        walked.add(info.graph)
        for node in info.graph.nodes:
            yield info.graph_id, node
            children = control_flow_child_graph_ids(node)
            for child_id in children:
                child = by_id[child_id]
                if every_call or child.graph not in walked:
                    yield from walk(child, every_call)
            if repeat_conditions and node.target is _tracing_ops._while_loop:
                yield from walk(by_id[children[0]], every_call=True)

    for root_id in root_ids:
        if by_id[root_id].graph not in walked:
            yield from walk(by_id[root_id], every_call=repeat_conditions)
    if unreached:
        for info in graphs:
            if info.graph not in walked:
                yield from walk(info, every_call=False)


# On each load and store node ``DeviceIRAnalysis.memory_op_facts`` describes:
# its facts, one per set of slots it takes (two for one in a ``while``
# condition on a backend that slots each lowering).  Node copies keep their
# meta (``GraphInfo.copy``, reduction rolling), so the loads and stores of a
# config's codegen graphs carry the facts of the nodes they copy.
MEMORY_OP_FACT_META = "memory_op_fact"


def takes_indexing_slot(node: torch.fx.Node) -> bool:
    """Whether code generation gives a load or store an ``indexing`` slot.
    A load of a ``tile.index`` value (``_maybe_materialize_tile_index_load``)
    or of a stack tensor takes none: the Triton lowering gives it only its
    ``load_eviction_policies`` slot, and the Pallas one neither."""
    from ..language import memory_ops
    from ..language import tile_index

    if node.target is not memory_ops.load:
        return True
    tensor = node.args[0]
    if isinstance(tensor, torch.fx.Node):
        return tensor.target is not tile_index
    return not isinstance(tensor, (tuple, list))


def memory_op_slots(
    graphs: Sequence[GraphInfo],
    root_ids: Sequence[int],
    *,
    repeat_conditions: bool | None = None,
    unreached: bool = True,
    live_graph_ids: frozenset[int] | None = None,
) -> list[tuple[int, torch.fx.Node, int]]:
    """The loads, stores and atomics of ``graphs`` in ``codegen_node_order``,
    each with its graph id and the config slot code generation numbers it:
    the loads and stores count up the ``indexing`` slots together, the
    atomics the ``atomic_indexing`` ones.  The loads that take no
    ``indexing`` slot (``takes_indexing_slot``) get the slots after the
    others, which code generation never reads, so the ``indexing`` list
    keeps one slot for each load and store.  The pieces of a subtiled
    epilogue store or atomic share their primary's slot, so only the
    primary is listed. Copies of one captured load in separate arms also
    take just one set of slots, at the first copy lowered."""
    from ..language import memory_ops
    from ..language.atomic_ops import ATOMIC_OPS

    captured: set[torch.fx.Node] = set()

    def first_copy(node: torch.fx.Node) -> bool:
        original = node.meta.get(memory_ops.CAPTURED_LOAD_META)
        if original is None:
            return True
        if original in captured:
            return False
        captured.add(original)
        return True

    ops = [
        (graph_id, node)
        for graph_id, node in codegen_node_order(
            graphs,
            root_ids,
            repeat_conditions=repeat_conditions,
            unreached=unreached,
            live_graph_ids=live_graph_ids,
        )
        if node.op == "call_function"
        and (
            node.target in (memory_ops.load, memory_ops.store)
            or node.target in ATOMIC_OPS
        )
        and (
            "epilogue_subtile_group_id" not in node.meta
            or node.meta.get("epilogue_subtile_primary_output", False)
        )
        and first_copy(node)
    ]
    indexed = [
        node.target not in ATOMIC_OPS and takes_indexing_slot(node)
        for _graph_id, node in ops
    ]
    atomic_slots = itertools.count()
    indexing_slots = itertools.count()
    unread_slots = itertools.count(sum(indexed))
    return [
        (
            graph_id,
            node,
            next(
                indexing_slots
                if takes_slot
                else atomic_slots
                if node.target in ATOMIC_OPS
                else unread_slots
            ),
        )
        for (graph_id, node), takes_slot in zip(ops, indexed, strict=True)
    ]


def codegen_memory_op_fact_pairs(
    graphs: Sequence[GraphInfo],
    root_ids: Sequence[int],
    *,
    live_graph_ids: frozenset[int] | None = None,
) -> list[tuple[MemoryOpFact, MemoryOpFact]]:
    """``DeviceIR.config_memory_op_fact_pairs`` of the config whose codegen
    graphs are ``graphs``: the loads and stores of ``memory_op_slots`` with
    the facts of the nodes they copy (``MEMORY_OP_FACT_META``, one per set of
    slots the node takes), renumbered to their slots."""
    from ..language import memory_ops

    pairs: list[tuple[MemoryOpFact, MemoryOpFact]] = []
    times: dict[torch.fx.Node, int] = {}
    eviction_slots = itertools.count()
    for _graph_id, node, slot in memory_op_slots(
        graphs, root_ids, unreached=False, live_graph_ids=live_graph_ids
    ):
        if node.target not in (memory_ops.load, memory_ops.store):
            continue
        # A pass that splits a load copies its meta to the split nodes too.
        facts = node.meta.get(MEMORY_OP_FACT_META)
        assert facts is not None, f"{node.name} has no memory-op facts"
        # The node's facts, one per set of slots it takes, in turn.
        times[node] = times.get(node, 0) + 1
        fact = facts[min(times[node], len(facts)) - 1]
        eviction = None if fact.eviction_index is None else next(eviction_slots)
        pairs.append(
            (fact, fact._replace(indexing_index=slot, eviction_index=eviction))
        )
    return pairs


def control_flow_parent_entries(
    graphs: Sequence[GraphInfo],
) -> dict[int, tuple[torch.fx.Node, int]]:
    """Map child graph IDs to their parent call and captured-argument slot."""
    result: dict[int, tuple[torch.fx.Node, int]] = {}
    for info in graphs:
        for node in control_flow_calls(info.graph):
            for child_id, slot in _control_flow_graph_entries(node):
                if slot is not None:
                    # As in control_flow_parent_ids, an analysis copy appended
                    # by the roller must not hide the original call or its phis.
                    result.setdefault(child_id, (node, slot))
    return result


def control_flow_parent_ids(graphs: Sequence[GraphInfo]) -> dict[int, int]:
    result: dict[int, int] = {}
    for info in graphs:
        for node in info.graph.nodes:
            for child_id in control_flow_child_graph_ids(node):
                # Rolling appends graph aliases; the original owner is the one
                # reachable from the root, not a later bookkeeping copy.
                result.setdefault(child_id, info.graph_id)
    return result


def reachable_graphs(graphs: Sequence[GraphInfo]) -> list[GraphInfo]:
    """The graphs of ``graphs`` that a root runs.  Rolling leaves others behind:
    the loops that the reduction analysis tried."""
    by_id = {info.graph_id: info for info in graphs}
    pending: list[GraphInfo] = [
        info for info in graphs if isinstance(info, RootGraphInfo)
    ]
    result: dict[int, GraphInfo] = {}
    while pending:
        info = pending.pop()
        if info.graph_id in result:
            continue
        result[info.graph_id] = info
        for node in control_flow_calls(info.graph):
            pending.extend(
                by_id[graph_id] for graph_id in control_flow_child_graph_ids(node)
            )
    return list(result.values())


def device_loop_bounds(
    info: GraphInfo,
    parents: Mapping[int, torch.fx.Node],
    block_id: int,
) -> tuple[object, object] | None:
    """Return one device loop's traced begin/end values for ``block_id``."""
    parent = parents.get(info.graph_id)
    if (
        not isinstance(info, ForLoopGraphInfo)
        or parent is None
        or block_id not in info.block_ids
    ):
        return None
    begins, ends = parent.args[1:3]
    if not isinstance(begins, (list, tuple)) or not isinstance(ends, (list, tuple)):
        return None
    position = info.block_ids.index(block_id)

    def value(item: object) -> object:
        return item.meta.get("val") if isinstance(item, torch.fx.Node) else item

    return value(begins[position]), value(ends[position])


def _iter_loop_graphs(
    device_ir: DeviceIR, graphs: Sequence[GraphInfo], block_ids: list[int]
) -> Iterator[GraphInfo]:
    grids = dict(zip(device_ir.root_ids, device_ir.grid_block_ids, strict=True))
    for info in graphs:
        if (isinstance(info, ForLoopGraphInfo) and info.block_ids == block_ids) or (
            isinstance(info, RootGraphInfo) and grids.get(info.graph_id) == block_ids
        ):
            yield info


def iter_loop_graph_nodes(
    fn: DeviceFunction, block_ids: list[int]
) -> Iterator[torch.fx.Node]:
    """The nodes of the device loop over ``block_ids``, in pre-order.

    Every codegen graph of the loop contributes its nodes; a ``_for_loop`` /
    ``_for_loop_step`` node is followed by the nodes of the nested for-loop
    graph it names (other nested graphs are not descended).  A graph belongs
    to the loop when it is the for-loop graph over ``block_ids`` or the root
    graph whose grid block ids are ``block_ids``.
    """
    from ..language._decorators import is_api_func

    graphs = fn.codegen.codegen_graphs
    graph_by_id = {graph_info.graph_id: graph_info for graph_info in graphs}

    def walk(graph: torch.fx.Graph) -> Iterator[torch.fx.Node]:
        for node in graph.nodes:
            yield node
            if is_api_func(node.target) and node.target.__name__ in (
                "_for_loop",
                "_for_loop_step",
            ):
                graph_id = node.args[0] if node.args else None
                if isinstance(graph_id, int):
                    nested = graph_by_id.get(graph_id)
                    if nested is not None:
                        yield from walk(nested.graph)

    for graph_info in _iter_loop_graphs(
        HostFunction.current().device_ir, graphs, block_ids
    ):
        yield from walk(graph_info.graph)


class ReductionLoopGraphInfo(ForLoopGraphInfo):
    @property
    def name(self) -> str:
        return f"reduction_loop_{self.graph_id}"


@dataclasses.dataclass
class IfGraphInfo(NodeArgsGraphInfo):
    predicate_is_tensor: bool = False
    else_branch: int | None = None

    if_arg_names: list[str] | None = None
    else_arg_names: list[str] | None = None

    # list of outputs of the branches,
    # [(if_out_0, else_out_0), (if_out_1, else_out_1), ...]
    # where each output is represented either as an index into the graph output,
    # or as a name of a non-local variable that is written to
    branches_outputs: list[tuple[int | str, ...]] | None = None
    # The variable each entry of ``branches_outputs`` is the merge of.
    output_variables: list[str] | None = None

    @property
    def name(self) -> str:
        return f"if_graph_{self.graph_id}"

    def kwargs(self) -> dict[str, object]:
        return {
            **super().kwargs(),
            "predicate_is_tensor": self.predicate_is_tensor,
            "else_branch": self.else_branch,
            "if_arg_names": self.if_arg_names,
            "else_arg_names": self.else_arg_names,
            "branches_outputs": self.branches_outputs,
            "output_variables": self.output_variables,
        }

    def result_source(
        self, if_node: torch.fx.Node, index: int
    ) -> tuple[int, int] | torch.fx.Node | None:
        """Where result ``index`` of ``if_node``, the ``_if`` this graph is
        the if branch of, comes from: a branch output, as ``(graph_id,
        output_index)``, or for a variable this branch does not assign, the
        outer value it passes through (an input of either branch), or None
        when that value is not a node.

        ``WalkDeviceAST._create_if_subgraph`` lays the results out as the if
        branch's slot of each of ``branches_outputs``, then the else branch's.
        """
        assert self.branches_outputs is not None
        side, entry = divmod(index, len(self.branches_outputs))
        slot = self.branches_outputs[entry][side]
        if isinstance(slot, int):
            graph_id = if_node.args[1 + side]
            assert isinstance(graph_id, int)
            return graph_id, slot
        return self.outer_input(if_node, slot)

    def outer_input(self, if_node: torch.fx.Node, name: str) -> torch.fx.Node | None:
        """The input a branch receives for a variable, if it has one."""
        assert self.if_arg_names is not None and self.else_arg_names is not None
        if_args, else_args = if_node.args[3:5]
        assert isinstance(if_args, (list, tuple))
        assert isinstance(else_args, (list, tuple))
        inputs = dict(zip(self.if_arg_names, if_args, strict=True)) | dict(
            zip(self.else_arg_names, else_args, strict=True)
        )
        value = inputs.get(name)
        return value if isinstance(value, torch.fx.Node) else None

    def result_nodes(
        self, if_node: torch.fx.Node, get_graph: Callable[[int], GraphInfo]
    ) -> list[object]:
        """The node that computes each result of ``if_node``, the ``_if`` this
        graph is the if branch of (``result_source``)."""
        nodes: list[object] = []
        for index in range(2 * len(self.branches_outputs or ())):
            source = self.result_source(if_node, index)
            if isinstance(source, tuple):
                graph_id, output = source
                source = _output_nodes(get_graph(graph_id).graph)[output]
            nodes.append(source)
        return nodes

    def copy_outer_outputs(
        self, state: CodegenState, outputs: list[object], branch: int
    ) -> list[object]:
        """Copy branch outputs that name a variable the branch did not assign.

        The phi after the if merges each output name with the other branch's
        output, so an outer name (for example ``tile.index``) would otherwise
        be overwritten by the other branch and every later use of it would see
        that value.  Call inside the branch's ``set_statements``.
        """
        assert self.branches_outputs is not None
        assigned = {
            node.id
            for statement in state.codegen.statements_stack[-1]
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        outputs = [*outputs]
        for entry in self.branches_outputs:
            index = entry[branch]
            if not isinstance(index, int):
                continue
            output = outputs[index]
            if isinstance(output, ast.Name) and output.id not in assigned:
                copy_name = state.device_function.new_var(f"{output.id}_copy")
                state.codegen.add_statement(
                    statement_from_string(f"{copy_name} = {output.id}")
                )
                outputs[index] = expr_from_string(copy_name)
        return outputs

    def join_reassigned_live_ins(
        self,
        state: CodegenState,
        outputs: list[object],
        branch: int,
        graph: torch.fx.Graph,
    ) -> list[object]:
        """Cast a variable a branch reassigns to the type it had before the if.

        The variable must keep one type where the branches join, but the
        branch's new value may carry another (``Backend.join_cast_template``).
        The branch first aliases the old value, which it has not overwritten
        yet.  Call inside the branch's ``set_statements``.
        """
        assert self.branches_outputs is not None
        template = CompileEnvironment.current().backend.join_cast_template()
        if template is None:
            return outputs
        graph_outputs = cast(
            "tuple[object, ...]", graph.find_nodes(op="output")[0].args[0]
        )
        live_in_names = self._outer_arg_names(state)
        statements = state.codegen.statements_stack[-1]
        outputs = [*outputs]
        for entry in self.branches_outputs:
            index, other = entry[branch], entry[1 - branch]
            if not isinstance(index, int) or isinstance(other, int):
                continue
            live_in = live_in_names[other]
            fx_out = graph_outputs[index]
            val = fx_out.meta.get("val") if isinstance(fx_out, torch.fx.Node) else None
            if not isinstance(val, torch.Tensor):
                continue
            before = state.device_function.new_var(f"{live_in}_before_if")
            statements.insert(0, statement_from_string(f"{before} = {live_in}"))
            joined = state.device_function.new_var(live_in)
            value = expr_from_string(
                template,
                x=cast("ast.AST", outputs[index]),
                like=expr_from_string(before),
            )
            state.codegen.add_statement(
                statement_from_string(f"{joined} = {{value}}", value=value)
            )
            outputs[index] = expr_from_string(joined)
        return outputs

    def get_branches_return_names(
        self, state: CodegenState, if_outputs: list[object], else_outputs: list[object]
    ) -> tuple[list[str], list[str]]:
        return (
            self.get_branch_return_names(state, if_outputs, 0),
            self.get_branch_return_names(state, else_outputs, 1),
        )

    def _outer_arg_names(self, state: CodegenState) -> dict[str, str]:
        """The outer variable each branch argument (by FX name) reads."""
        if_args = state.ast_args[3]
        assert isinstance(if_args, list)
        assert all(isinstance(x, ast.AST) for x in if_args)
        else_args = state.ast_args[4]
        assert isinstance(else_args, list)
        assert all(isinstance(x, ast.AST) for x in else_args)

        assert self.if_arg_names is not None
        assert self.else_arg_names is not None

        return {self.if_arg_names[i]: if_args[i].id for i in range(len(if_args))} | {
            self.else_arg_names[i]: else_args[i].id for i in range(len(else_args))
        }

    def outer_float_names(self, state: CodegenState) -> dict[str, str]:
        """The outer variable of each branch argument (by the name of its
        Python variable) whose value ahead of the branch is a float (a
        ``SymFloat``).  An argument of another kind (a tensor that both arms
        replace by a float) is left out."""
        assert self.if_arg_names is not None
        assert self.else_arg_names is not None
        if_values = state.proxy_args[3]
        else_values = state.proxy_args[4]
        assert isinstance(if_values, list)
        assert isinstance(else_values, list)
        values = dict(zip(self.if_arg_names, if_values, strict=True)) | dict(
            zip(self.else_arg_names, else_values, strict=True)
        )
        names = self._outer_arg_names(state)
        return {
            name: names[name]
            for name, value in values.items()
            if isinstance(value, torch.SymFloat)
        }

    def get_branch_return_names(
        self, state: CodegenState, outputs: list[object], side: int
    ) -> list[str]:
        """The names one branch (0 = if, 1 = else) leaves its merged outputs in."""
        assert self.branches_outputs is not None
        arg_node_name_to_ast_name = self._outer_arg_names(state)
        return [
            cast("ast.Name", outputs[o]).id
            if isinstance(o, int)
            else arg_node_name_to_ast_name[o]
            for o in (entry[side] for entry in self.branches_outputs)
        ]

    def codegen(self, state: CodegenState) -> list[object]:
        from .generate_ast import GenerateAST

        if_args = state.ast_args[3]
        assert isinstance(if_args, list)
        assert all(isinstance(x, ast.AST) for x in if_args)
        else_args = state.ast_args[4]
        assert isinstance(else_args, list)
        assert all(isinstance(x, ast.AST) for x in else_args)

        assert isinstance(state.codegen, GenerateAST)

        test = state.ast_arg(0)
        # A branch condition that depends only on block sizes is a compile-time
        # constant for this config, even though it stayed symbolic during the
        # single frontend pass.  evaluate_constexpr_condition resolves it to a
        # concrete bool, or None if it is a genuine runtime condition.  When it is
        # constant, emit it as a literal ``True``/``False`` so Triton drops the
        # dead branch entirely and only the live branch is compiled; when it is
        # None, leave it as a runtime condition.
        constexpr_test = state.device_function.evaluate_constexpr_condition(
            state.proxy_arg(0)
        )
        if constexpr_test is not None:
            test = expr_from_string(repr(constexpr_test))

        body_stmts: list[ast.AST] = []
        orelse_stmts: list[ast.AST] = []
        if_ast_node = create(ast.If, test=test, body=body_stmts, orelse=orelse_stmts)
        state.add_statement(if_ast_node)

        # A constant condition is one branch for every thread.  A context
        # manager instance cannot be entered twice, so build one per branch.
        def divergent() -> contextlib.AbstractContextManager[None]:
            if constexpr_test is None:
                return state.codegen.divergent_control_flow()
            return contextlib.nullcontext()

        _name_lengths(state)
        with divergent(), state.codegen.set_statements(body_stmts):
            if_outputs = codegen_call_with_graph(state.codegen, self.graph, if_args)
            if_outputs = self.copy_outer_outputs(state, if_outputs, 0)
            if_outputs = self.join_reassigned_live_ins(state, if_outputs, 0, self.graph)
            _emit_lengths(state, 0)

        else_outputs = []
        if self.else_branch is not None:
            else_graph = state.get_graph(self.else_branch)
            assert isinstance(else_graph, ElseGraphInfo)
            with divergent(), state.codegen.set_statements(orelse_stmts):
                else_outputs = codegen_call_with_graph(
                    state.codegen, else_graph.graph, else_args
                )
                else_outputs = self.copy_outer_outputs(state, else_outputs, 1)
                else_outputs = self.join_reassigned_live_ins(
                    state, else_outputs, 1, else_graph.graph
                )
                _emit_lengths(state, 1)

        graph_info = state.get_graph(state.proxy_arg(1))
        assert isinstance(graph_info, IfGraphInfo)

        if_return_names, else_return_names = graph_info.get_branches_return_names(
            state, if_outputs, else_outputs
        )
        if_results: list[object] = [expr_from_string(n) for n in if_return_names]
        else_results: list[object] = [expr_from_string(n) for n in else_return_names]
        assert state.fx_node is not None
        nodes = graph_info.result_nodes(state.fx_node, state.get_graph)
        with state.codegen.set_statements(body_stmts):
            _results_apart(
                state,
                if_results,
                nodes[: len(if_results)],
                dict(enumerate(else_return_names)),
            )
        with state.codegen.set_statements(orelse_stmts):
            joined = [cast("ast.Name", result).id for result in if_results]
            _results_apart(
                state, else_results, nodes[len(if_results) :], dict(enumerate(joined))
            )

        if len(body_stmts) == 0:
            body_stmts.append(ast.Pass())
        if len(orelse_stmts) == 0:
            orelse_stmts.append(ast.Pass())

        return if_results + else_results


@dataclasses.dataclass
class ElseGraphInfo(NodeArgsGraphInfo):
    @property
    def name(self) -> str:
        return f"else_graph_{self.graph_id}"

    def codegen(self, state: CodegenState) -> list[object]:
        raise exc.InternalError(
            RuntimeError("ElseGraphInfo should not be codegenned directly")
        )


@dataclasses.dataclass
class WhileConditionGraphInfo(NodeArgsGraphInfo):
    @property
    def name(self) -> str:
        return f"while_condition_{self.graph_id}"

    def codegen(self, state: CodegenState) -> list[object]:
        raise exc.InternalError(
            RuntimeError("WhileConditionGraphInfo should not be codegenned directly")
        )


@dataclasses.dataclass
class WhileLoopGraphInfo(NodeArgsGraphInfo):
    cond_graph_id: int

    @property
    def name(self) -> str:
        return f"while_loop_{self.graph_id}"

    def kwargs(self) -> dict[str, object]:
        return {
            **super().kwargs(),
            "cond_graph_id": self.cond_graph_id,
        }

    @staticmethod
    def _move_results(
        state: CodegenState,
        results: list[object],
        copies: Mapping[str, str],
        initials: Mapping[int, str],
    ) -> None:
        """Move each of the ``results`` that the body leaves in its copy of another
        input to a new variable.

        The body starts with a copy of each input. A branch or a loop in it merges
        what it assigns with these copies, and with ``a, b = b, a`` behind that, the
        next ``a`` is in the copy of ``b``. The merge behind the ``while`` would name
        that copy ``a``, and the copy of ``a`` would be ``b``:

            while while_cond:             while while_cond:
                b = a                         a_copy = a
                a = b                         b_copy = b
                if flag > 0:                  if flag > 0:
                    b = b + 1                     a_copy = a_copy + 1
                    a = a + 1                     b_copy = b_copy + 1
                                              a = b_copy
                                              b = a_copy

        Not in a kernel that updates a tensor in place, where the swap stays wrong
        (KNOWN_GAPS.md, second-holder-reads-the-rebound-value): with ``a = b.detach()``
        in its place, ``b += 1`` behind the loop has to change both.

        A ``for`` loop needs none of this: its graph copies the inputs once more."""
        if HostFunction.current().compiler_state.updates_in_place:
            return
        for index, name in initials.items():
            if not isinstance(result := results[index], ast.Name):
                continue
            aliases = state.device_function.variable_aliases(result.id)
            inputs = {copies[alias] for alias in aliases if alias in copies}
            if inputs and name not in inputs:
                moved = state.device_function.new_var(f"{name}_moved")
                state.codegen.add_statement(
                    statement_from_string(f"{moved} = {result.id}")
                )
                results[index] = expr_from_string(moved)

    def codegen(self, state: CodegenState) -> list[object]:
        cond_info = state.get_graph(self.cond_graph_id)

        args = state.ast_args[2]
        assert isinstance(args, list)
        assert all(isinstance(x, ast.AST) for x in args)

        def emit_condition(
            target_statements: list[ast.AST],
            cond_args: list[ast.AST] | None = None,
        ) -> ast.expr:
            with state.codegen.set_statements(target_statements):
                cond_outputs = codegen_call_with_graph(
                    state.codegen,
                    cond_info.graph,
                    # pyrefly: ignore [bad-argument-type]
                    cond_args or args,
                    copy_named_args=False,
                )
            if len(cond_outputs) != 1:
                raise exc.InternalError(
                    RuntimeError("While loop condition must produce a single value")
                )
            cond_output = cond_outputs[0]
            if isinstance(cond_output, (bool, int, float)):
                cond_output = expr_from_string(repr(cond_output))
            if isinstance(cond_output, ast.AST):
                return CompileEnvironment.current().backend.while_loop_condition(
                    state, cast("ast.expr", cond_output)
                )
            raise exc.InternalError(
                RuntimeError(
                    f"While loop condition produced unsupported value: {cond_output!r}"
                )
            )

        _name_lengths(state)
        _emit_lengths(state, 0)
        condition_statements: list[ast.AST] = []
        cond_expr = emit_condition(condition_statements)
        cond_var = state.device_function.new_var("while_cond")
        for stmt in condition_statements:
            state.codegen.add_statement(stmt)
        state.codegen.add_statement(
            create(
                ast.Assign,
                targets=[create(ast.Name, id=cond_var, ctx=ast.Store())],
                value=cond_expr,
            )
        )

        body_statements: list[ast.AST] = []
        initials = self._carried_initials(state)
        with (
            state.codegen.divergent_control_flow(),
            state.codegen.set_statements(body_statements),
            state.codegen.carrying(initials.values()),
            state.codegen.carried_values(self._carried_values(state)),
        ):
            # The body reads copies of its inputs, as a for loop's body does:
            # the merges after the loop give an input's name to its updated
            # value, which the body may compute before its last read of the
            # input.
            copies: dict[str, str] = {}
            outputs = [
                *codegen_call_with_graph(state.codegen, self.graph, args, copies=copies)
            ]
            CompileEnvironment.current().backend.finish_while_loop_body(
                state, outputs, initials
            )
            self._move_results(state, outputs, copies, initials)
            _results_apart(state, outputs, _output_nodes(self.graph), initials)
            _emit_lengths(state, 1)
            loop_condition_update: list[ast.AST] = []
            cond_expr_loop = emit_condition(loop_condition_update)
        body_statements.extend(loop_condition_update)
        body_statements.append(
            create(
                ast.Assign,
                targets=[create(ast.Name, id=cond_var, ctx=ast.Store())],
                value=cond_expr_loop,
            )
        )

        state.codegen.add_statement(
            create(
                ast.While,
                test=create(ast.Name, id=cond_var, ctx=ast.Load()),
                body=body_statements,
                orelse=[],
            )
        )
        return outputs


class RolledReductionInfo(NamedTuple):
    rolled_block_ids: list[int]
    original_graph_id: int
    used_rdim: bool
    can_be_rolled_by_caller: bool
    returns_reduction: bool = False
    child_owns_sweep: bool = False


# Tensor methods that read the layout of the object they are called on, and
# whose answer for a copy that the tracer makes of a strided view is another
# than the view's.
_LAYOUT_READS = frozenset({"stride", "is_contiguous", "storage_offset"})


# Why a dim older versions rolled, and no loop computes, keeps its saved slot.
_RETIRED_LOOP_REASON = "no loop over this reduction computes it correctly"


def _rolled_reduction_info(
    roller: ReductionRoller, graph_id: int
) -> RolledReductionInfo:
    """What ``roller`` made of the original graph ``graph_id``."""
    return RolledReductionInfo(
        rolled_block_ids=[roller.rdim.block_id],
        original_graph_id=graph_id,
        used_rdim=len(roller.graphs_added) > 0,
        can_be_rolled_by_caller=roller.outer_count == 0
        and len(roller.graphs_added) == 1,
        returns_reduction=roller.returns_reduction,
        child_owns_sweep=roller.child_owns_sweep,
    )


class _RdimRollAnalysis(NamedTuple):
    """What ``register_rollable_reductions``'s first pass found for a dim."""

    rdim: BlockSizeInfo
    # A config may roll the dim: some original graph reduces over it.
    allow_loop: bool
    # The original graphs whose reductions over the dim roll.
    used_graphs: set[int]
    # Some graph reduces over the dim twice (``reduction_fusion``).
    fusible: bool
    # Why the dim stays persistent in a slot of its own
    # (``ReductionLoopSpec.persistent_reason``), else None.
    persistent_reason: str | None


_REGROUPED_REASON = "a view splits or merges a literal dim of this length"
_PLACES_REASON = (
    "a loop over the reduction dim takes a sort's or a stack's result from outside it"
)
_ANOTHER_DIMS_LOOP_REASON = (
    "a store or an atomic along one reduction dim stands beside a loop over another one"
)
_OTHER_VALUES_REASON = "a loop over the reduction dim may compute other values"


def _reduction_loop_spec(
    block_id: int, size_hint: int, *, persistent_reason: str | None = None
) -> ReductionLoopSpec:
    backend = CompileEnvironment.current().backend
    return ReductionLoopSpec(
        block_id=block_id,
        size_hint=size_hint,
        allow_non_power_of_two=backend.reduction_loops_allow_non_power_of_two,
        allow_full_extent=backend.reduction_loops_allow_full_extent,
        persistent_reason=persistent_reason,
    )


@dataclasses.dataclass
class KernelPhase:
    roots: list[int]  # store root indices
    root_nodes: list[ast.For]


class DeviceIR:
    def __init__(self) -> None:
        super().__init__()
        self.graphs: list[GraphInfo] = []
        # (traced extent, mask extent). None marks an axis ahead of
        # the declared view, which must be singleton in this config.
        self._coordinate_mask_extents: list[
            tuple[int | torch.SymInt | None, int | torch.SymInt]
        ] = []
        self.root_ids: list[int] = []
        # A rounded result can feed a floating store outside a branch
        # and signed arithmetic inside it. Only the latter needs to fit.
        self.scalar_extents: dict[sympy.Basic, tuple[sympy.Expr, ...] | None] = {}
        self.integer_scalar_extents: dict[
            sympy.Basic, tuple[sympy.Expr, ...] | None
        ] = {}
        self.rolled_reductions: list[RolledReductionInfo] = []
        # The dims that some graph reduces over twice (``_RdimRollAnalysis.fusible``)
        self.fusible_reduction_block_ids: set[int] = set()
        # The rows that roll beside a wider one (``_pin_unplaced_followers``).
        self.rows_beside_wider_ones: set[int] = set()
        self.phases: list[KernelPhase] = []
        self.implicit_dependency_starts: frozenset[int] = frozenset()
        self.tile_dependency_graph: TileDependencyGraph | None = None
        self.task_families: list[TaskFamily] = []
        self.grid_block_ids: list[list[int]] = []
        self.noncanonical_task_origin_block_ids: set[int] = set()
        # Root-loop axes among those whose begin and step are integer literals
        # in the int32 range: their indices, ``begin + pid * step``, are int32.
        self.int32_literal_task_origin_block_ids: set[int] = set()
        # A CuTe codegen view can restrict reduction strategies to one launch.
        # Axis identities and configuration slots remain owned by the full IR.
        self.codegen_active_block_ids: frozenset[int] | None = None
        # Such a view can start from graphs whose reductions are already rolled;
        # these are the same graphs before that (``source_graphs``).
        self.unrolled_graphs: list[GraphInfo] | None = None
        # Reduction dims a backend rewrite removed reductions over (CuTe folds
        # the sum of a one-hot row); the unused ones retire with merged dims.
        self.retirable_reduction_block_ids: set[int] = set()
        # The sums of a one-hot row CuTe folded into closed form, which leave
        # the row's loads and stores as the kernel's traffic.
        self.folded_one_hot_sums: int = 0
        # Owning HostFunction (captured in ``lower_to_device_ir``).
        self.host_function: HostFunction | None = None
        # Root ``for`` statements in source order (captured in ``lower_to_device_ir``).
        self.root_nodes: list[ast.For] = []
        # Source unrolling can repeat the same declaration with no
        # enclosing loop left in the AST.
        self.traced_tiles: set[ast.Call] = set()
        self._has_atomic_ops: bool | None = None

    @property
    def has_assertions(self) -> bool:
        """Whether device code checks a value (``torch._assert_async``)."""
        target = torch.ops.aten._assert_async.msg
        return any(
            info.graph.find_nodes(op="call_function", target=target, sort=False)
            for info in self.graphs
        )

    @property
    def source_graphs(self) -> list[GraphInfo]:
        """The graphs with every reduction over its whole axis, as traced."""
        return self.graphs if self.unrolled_graphs is None else self.unrolled_graphs

    def has_atomic_ops(self) -> bool:
        """True when any FX graph contains an ``hl.atomic_*`` call.

        Used to gate optimizations that would replay side effects — e.g.
        the CuTe cluster row-split executes every non-rolled statement once
        per cluster CTA, which would repeat an atomic update ``cluster_n``
        times (that split checks plain loads and stores separately).
        """
        if self._has_atomic_ops is None:
            from helion.language.atomic_ops import ATOMIC_OPS

            self._has_atomic_ops = any(
                node.op == "call_function" and node.target in ATOMIC_OPS
                for info in self.graphs
                for node in info.graph.nodes
            )
        return self._has_atomic_ops

    def __str__(self) -> str:
        return "\n\n".join(map(str, self.graphs))

    def debug_str(self) -> str:
        result = str(self)
        # Normalize indentation to 4 spaces to handle both PyTorch 2.9 and nightly formatting
        return re.sub(r" *(# File:\s+).*/([^/:]+:\d+)", r"    \1.../\2", result)

    def semantic_debug_str(self) -> str:
        """Render graph operations without layout-dependent FX metadata."""
        # Unit tests may call semantic_debug_str() outside `with self.env:`.
        env = CompileEnvironment.current() if CompileEnvironment.has_current() else None
        parts: list[str] = []
        for graph_info in self.graphs:
            names = {node: f"%{i}" for i, node in enumerate(graph_info.graph.nodes)}
            lines = [f"{type(graph_info).__name__} {graph_info.name}"]
            for node in graph_info.graph.nodes:
                if (
                    env is not None
                    and node.target is _tracing_ops._get_symnode
                    and isinstance(
                        val := node.meta.get("val"), proxy_tensor.py_sym_types
                    )
                ):
                    args: object = (env.sympy_debug(val._sympy_()),)
                else:
                    args = torch.fx.node.map_arg(node.args, names.__getitem__)
                kwargs = torch.fx.node.map_arg(node.kwargs, names.__getitem__)
                target = (
                    node.target
                    if isinstance(node.target, str)
                    else torch.fx.node._get_qualified_name(node.target)
                )
                lines.append(
                    f"{names[node]} = {node.op}[{target}]({args!r}, {kwargs!r})"
                )
            parts.append("\n".join(lines))
        return "\n\n".join(parts)

    def _record_coordinate_masks(self, graph: torch.fx.Graph) -> None:
        # Even a load whose value is dead can supply an extent to a
        # shape-only consumer. Preserve that extent's config constraint,
        # without keeping the FX node or the load alive.
        from ..language.memory_ops import is_tile_index_load
        from ..language.memory_ops import load

        for node in graph.find_nodes(op="call_function", target=load):
            if len(node.args) < 3 or not is_tile_index_load(node):
                continue
            index, predicate = node.args[1:3]
            if not isinstance(predicate, torch.fx.Node) or not isinstance(
                index, (list, tuple)
            ):
                continue
            mask = predicate.meta.get("val")
            result = node.meta.get("val")
            if not isinstance(mask, torch.Tensor) or not isinstance(
                result, torch.Tensor
            ):
                continue
            for leading in range(mask.ndim - len(index)):
                self._coordinate_mask_extents.append((None, mask.shape[leading]))
            for axis, key in enumerate(index):
                if not isinstance(key, slice):
                    continue
                aligned = 0 if mask.ndim == 1 else axis + mask.ndim - len(index)
                if 0 <= aligned < mask.ndim:
                    self._coordinate_mask_extents.append(
                        (result.shape[axis], mask.shape[aligned])
                    )

    def _check_coordinate_masks(self, config: Config) -> None:
        from .compile_environment import _to_sympy
        from .device_function import substitute_configured_block_sizes

        def one(size: int | torch.SymInt) -> bool:
            if isinstance(size, int):
                return size == 1
            return substitute_configured_block_sizes(_to_sympy(size), config) == 1

        for extent, masked in self._coordinate_mask_extents:
            if extent is None:
                if not one(masked):
                    raise exc.InvalidConfig(
                        "A tile.index mask extends beyond the view. Add None axes "
                        "to the load index for independent mask dimensions."
                    )
            elif one(extent) and not one(masked):
                raise exc.InvalidConfig(
                    "The tile.index mask would expand a singleton coordinate "
                    "beyond the traced load shape"
                )

    def add_graph(
        self,
        graph: torch.fx.Graph,
        graph_info_cls: type[GraphInfo] = GraphInfo,
        **kwargs: object,
    ) -> int:
        if graph_info_cls is HelperFunctionGraphInfo:
            # A discarded combine never reaches helper codegen. Reject its
            # effectful Helion API calls here; unused pure calls can disappear.
            if any(
                node.op == "call_function"
                and is_api_func(node.target)
                and is_impure_node(node)
                for node in graph.nodes
            ):
                raise exc.NotAllowedInHelperFunction
        resolve_scalar_index_aliases(graph)
        if CompileEnvironment.has_current():
            env = CompileEnvironment.current()
            if env.codegen_name == "triton":
                self._record_coordinate_masks(graph)
            if (
                self.host_function is not None
                and env.backend._scalar_integer_range[1] < 2**63
            ):
                _lift_rounded_integer_operands(graph)
        eliminate_dead_code(graph)
        _note_extrema_with_index(graph)
        graph_id = len(self.graphs)
        self.graphs.append(graph_info_cls(graph_id=graph_id, graph=graph, **kwargs))
        return graph_id

    def add_reduction_loop_graph(
        self,
        graph: torch.fx.Graph,
        block_index: int,
        node_args: list[torch.fx.Node],
    ) -> int:
        return self.add_graph(
            graph,
            graph_info_cls=ReductionLoopGraphInfo,
            block_ids=[block_index],
            node_args=node_args,
        )

    def add_root_graph(self, graph: torch.fx.Graph) -> None:
        self.root_ids.append(self.add_graph(graph, graph_info_cls=RootGraphInfo))

    def phase_for_root(self, root_id: int) -> int:
        graph_info = self.graphs[self.root_ids[root_id]]
        assert isinstance(graph_info, RootGraphInfo)
        return graph_info.phase_index

    @staticmethod
    def branch_paths_mutually_exclusive(
        path_a: list[tuple[int, int]] | None,
        path_b: list[tuple[int, int]] | None,
    ) -> bool:
        """True when two control-flow branch paths can never both execute.

        Paths are mutually exclusive when some dynamic ``_if`` appears in both
        with different branch sides (one took the ``if`` body, the other the
        ``else`` body). Each entry is ``(if_node_key, side)``.
        """
        if path_a is None or path_b is None:
            return False
        sides_b = dict(path_b)
        return any(
            node_id in sides_b and sides_b[node_id] != side for node_id, side in path_a
        )

    def reduction_block_id_branch_paths(
        self,
        fn: DeviceFunction,
    ) -> dict[int, list[list[tuple[int, int]]]]:
        """Map each reduction block id to the control-flow branch path(s) it runs in.

        Walks the graph tree from each root, tracking ``(if_graph_id, side)``
        decisions (side 0 = ``if`` body, 1 = ``else`` body) made by dynamic
        ``_if`` nodes. For every reduction node it records the branch path of
        the enclosing graph, keyed by the reduction's ``block_index``.

        Two reductions whose paths diverge at a common ``_if`` (one took the
        ``if`` body, the other the ``else`` body) are mutually exclusive in time
        and may therefore share a CUDA thread axis. Returns ``{}`` when no
        reduction lives under a dynamic branch (the common, non-branching case),
        so callers leave the default thread-axis assignment untouched.

        A branch whose test is a constant for ``fn``'s config
        (``DeviceFunction.evaluate_constexpr_condition``) is no decision: only
        its taken side runs, and it is walked without extending the path.
        """
        result: dict[int, list[list[tuple[int, int]]]] = {}

        def walk(graph_id: int, path: list[tuple[int, int]]) -> None:
            if not 0 <= graph_id < len(self.graphs):
                return
            graph = self.graphs[graph_id].graph
            for node in graph.nodes:
                if node.op != "call_function":
                    continue
                lowering = node.meta.get("lowering")
                if isinstance(lowering, ReductionLowering) and isinstance(
                    lowering.block_index, int
                ):
                    result.setdefault(lowering.block_index, [])
                    if path not in result[lowering.block_index]:
                        result[lowering.block_index].append(list(path))
                if node.target is _tracing_ops._if and len(node.args) >= 3:
                    live_graph_id = fn.constexpr_taken_graph_id(node)
                    if live_graph_id is not None:
                        walk(live_graph_id, path)
                        continue
                    _test, if_graph_id, else_graph_id, *_rest = node.args
                    if_node_key = id(node)
                    if isinstance(if_graph_id, int):
                        walk(if_graph_id, [*path, (if_node_key, 0)])
                    if isinstance(else_graph_id, int):
                        walk(else_graph_id, [*path, (if_node_key, 1)])
                elif (
                    _tracing_ops.is_for_loop_target(node.target)
                    and node.args
                    and isinstance(node.args[0], int)
                ):
                    # For/reduction loops do not introduce mutual exclusivity;
                    # descend without extending the path.
                    walk(node.args[0], path)

        for root_id in self.root_ids:
            walk(root_id, [])
        return result

    def register_rollable_reductions(self) -> None:
        """Analyze graphs for rollable reductions and register ReductionLoopSpec entries.

        This is analysis-only: it runs the roller to determine which graphs can
        be rolled, records lightweight RolledReductionInfo entries, and registers
        config_spec entries for the autotuner. Subgraphs created by the roller
        (e.g. ReductionLoopGraphInfo) are kept so the analysis layer can account
        for their loads/stores in the indexing config; those of a reduction dim
        the roller refuses are dropped.
        """
        from .literal_dims import tile_reductions

        env = CompileEnvironment.current()
        env.backend.rewrite_device_ir(
            DeviceIRStage.REDUCTION_ROLLING_BEGIN, self.host_function, self
        )
        rdims = [bs for bs in env.block_sizes if bs.reduction]
        env.backend.rewrite_device_ir(
            DeviceIRStage.REDUCTION_DIMS_COLLECTED, self.host_function, self
        )
        env.config_spec.reduction_block_ids.update(rdim.block_id for rdim in rdims)
        env.backend.rewrite_device_ir(
            DeviceIRStage.REDUCTION_BLOCK_IDS_REGISTERED, self.host_function, self
        )
        if not rdims and not env.factory_reduction_positions:
            return
        num_original_graphs = len(self.graphs)

        # First pass: run roller analysis for all reduction dims and
        # record which original graphs use each rdim.
        rdim_results: list[_RdimRollAnalysis] = []
        newly_rolled: set[int] = set()
        # The dims older versions rolled that the roller now refuses for a
        # free range, a tie or the elements of a tile (``_legacy_loop_graphs``),
        # with the original graphs of their loops.
        retired: dict[int, set[int]] = {}
        # No loop over such a dim indexes the elements that it reduces.
        tile_dims = {
            node.meta["lowering"].block_index for node in tile_reductions(self.graphs)
        }

        widened: set[int] = set()
        if env.widened_block_ids:
            widened = {
                rdim.block_id
                for rdim in rdims
                if isinstance(rdim.size, torch.SymInt)
                and env.widened_block_ids.get(rdim.size._sympy_()) is not None
            }
        factory_positions: dict[int, int] = {}
        if widened or env.factory_reduction_positions:
            factory_positions = self._legacy_factory_loops(widened, retired)
        for rdim in rdims:
            if rdim.block_id in widened:
                # A widened backing is materialized as a whole.
                continue
            graph_to_info: dict[int, RolledReductionInfo] = {}
            allow_loop = False

            # Check if any graph contains matmul, fixed indexing or dev_prts
            # stacking with rdim, or uses rdim along a non-tile (hl.arange)
            # axis that cannot be sliced inside the reduction loop.
            can_roll_graphs = rdim.block_id not in tile_dims and not any(
                ReductionRoller(
                    self, rdim, {}, allow_unbound_alias_facts=True
                ).cannot_roll_graph(graph_info.graph)
                for graph_info in self.graphs[:num_original_graphs]
            )

            roller = ReductionRoller(self, rdim, {}, allow_unbound_alias_facts=True)
            # Registered aliases still load through their owner's symbol.
            # Rolling just the alias would leave full-domain loads unsliced.
            if (
                roller.has_pinned_rdim()
                or roller.tied_rdims()
                or (
                    isinstance(rdim.size, torch.SymInt)
                    and env.registered_extent_owner(rdim.block_id) is not None
                )
            ):
                can_roll_graphs = False

            if not can_roll_graphs:
                rdim_results.append(_RdimRollAnalysis(rdim, False, set(), False, None))
                if env.backend_name != "pallas" and (
                    graphs := self._legacy_loop_graphs(
                        rdim.block_id, num_original_graphs
                    )
                ):
                    retired[rdim.block_id] = graphs
                continue

            # Such a dim stays persistent; its slot stays, pinned, for the configs
            # older versions saved.
            reasons = [
                roller.persistent_reason(graph_info.graph)
                for graph_info in self.graphs[:num_original_graphs]
            ]
            pinned = next((reason for reason in reasons if reason is not None), None)

            used_graphs: set[int] = set()
            nested_sweep = False
            all_graphs_processed = True
            persistent_reason = None
            fusible = False
            num_graphs = len(self.graphs)
            num_rolled = len(self.rolled_reductions)
            for graph_id in range(num_original_graphs):
                graph_info = self.graphs[graph_id]
                assert graph_id == graph_info.graph_id
                roller = ReductionRoller(
                    self, rdim, graph_to_info, allow_unbound_alias_facts=True
                )
                try:
                    roller.process(graph_info.graph)
                except NotImplementedError as error:
                    all_graphs_processed = False
                    if not isinstance(error, EffectfulReductionReplay):
                        persistent_reason = None
                        break
                    # Analysis finished even though replay is unsafe.
                    # Keep the child's placement for its caller and for
                    # the config layout, including a split scalar arm.
                    reason = str(error)
                    persistent_reason = (
                        reason
                        if persistent_reason is None
                        else min(persistent_reason, reason)
                    )
                reduction_info = _rolled_reduction_info(roller, graph_id)
                allow_loop = allow_loop or reduction_info.used_rdim
                # A sweep moved into a loop or branch still claims the caller
                # for config layout. Otherwise a second axis can take a slot
                # ahead of the next one in a saved reduction_loops list.
                if roller.child_owns_sweep or roller.split_arm:
                    used_graphs.add(graph_id)
                    nested_sweep |= graph_id not in self.root_ids
                if reduction_info.used_rdim:
                    used_graphs.add(graph_id)
                    reduction_count = sum(
                        1
                        for n in graph_info.graph.nodes
                        if n.op == "call_function"
                        and isinstance(n.meta.get("lowering"), ReductionLowering)
                        and n.meta["lowering"].block_index == rdim.block_id
                    )
                    if reduction_count >= 2 and env.config_spec.supports_config_key(
                        "reduction_fusion"
                    ):
                        fusible = True
                self.rolled_reductions.append(reduction_info)
                graph_to_info[graph_id] = reduction_info
            if not all_graphs_processed:
                allow_loop = False
                if persistent_reason is None:
                    # The dim stays persistent, so no config emits the loops
                    # its rollers registered: those of the graphs that rolled,
                    # and any a roller registered in the graph it then
                    # refused.  Drop them and their entries, or their loads
                    # would take config slots.  (An effectful replay keeps
                    # its analysis graphs, and with them its slots.)
                    del self.graphs[num_graphs:]
                    del self.rolled_reductions[num_rolled:]
            elif pinned is not None and allow_loop:
                persistent_reason = pinned
            if nested_sweep and (len(rdims) > 1 or not all_graphs_processed):
                # A sweep moved into a nested branch may let its enclosing
                # loop roll for the first time. Don't let the new slot
                # displace a later axis in an existing config.
                previous = self._old_loop_graphs(rdim.block_id, num_original_graphs)
                if previous and not allow_loop and persistent_reason is None:
                    # Splitting off a scalar arm or moving a sweep into
                    # a child can also make a formerly all-row body mixed.
                    # Retain its old slot and the graphs it used to claim.
                    retired[rdim.block_id] = previous
                elif previous:
                    used_graphs.update(previous)
                else:
                    newly_rolled.add(rdim.block_id)
            rdim_results.append(
                _RdimRollAnalysis(
                    rdim, allow_loop, used_graphs, fusible, persistent_reason
                )
            )

        env.backend.rewrite_device_ir(
            DeviceIRStage.REDUCTION_ROLLING_ANALYZED, self.host_function, self
        )

        # Second pass: register reduction loop specs, ensuring that each
        # original graph is only rolled for one reduction dim at a time.
        if newly_rolled:
            rdim_results.sort(key=lambda result: result.rdim.block_id in newly_rolled)
        graphs_with_rolled_rdim: set[int] = set()
        for rdim, allow_loop, used_graphs, fusible, persistent_reason in rdim_results:
            if not allow_loop and persistent_reason is None:
                continue
            if used_graphs & graphs_with_rolled_rdim:
                continue
            if env.backend_name != "pallas":
                env.config_spec.reduction_loops.append(
                    _reduction_loop_spec(
                        rdim.block_id,
                        rdim.size_hint(),
                        persistent_reason=persistent_reason,
                    )
                )
                if allow_loop:
                    env.backend.register_reduction_loop_config_slots(
                        env, rdim.block_id, rdim.size_hint()
                    )
                    # Only a dim whose loops a config can emit fuses them:
                    # not one that stays persistent.
                    if fusible and persistent_reason is None:
                        env.config_spec.reduction_fusion_available = True
            graphs_with_rolled_rdim |= used_graphs
        if env.backend_name != "pallas":
            # The dims with a loop, and those an effectful replay keeps in a
            # pinned slot: older versions rolled both.
            rolled = {
                rdim.block_id: used_graphs
                for rdim, allow_loop, used_graphs, _, reason in rdim_results
                if (allow_loop or reason is not None)
                and rdim.block_id not in newly_rolled
            }
            self._record_legacy_reduction_loops(
                rolled, retired, num_original_graphs, factory_positions
            )
            if (
                env.backend.gives_rolled_stores_loops()
                or env.backend.runs_rolled_stores_by_lane()
            ):
                self._pin_unplaced_followers(rdim_results)
                self.fusible_reduction_block_ids = {
                    rdim.block_id for rdim, _, _, fusible, _ in rdim_results if fusible
                }
                self._offer_reduction_fusion()
            # The override's entries name the slots by these positions, which
            # the legacy layout above can reorder.
            env.config_spec.mark_override_persistent_reductions(
                env.settings.autotune_config_overrides or {}
            )

        env.backend.rewrite_device_ir(
            DeviceIRStage.REDUCTION_LOOPS_REGISTERED, self.host_function, self
        )

    def _offer_reduction_fusion(self) -> None:
        """Offer ``reduction_fusion`` if a config can roll a dim that a graph reduces over
        twice: not if all of them are pinned."""
        config_spec = CompileEnvironment.current().config_spec
        config_spec.reduction_fusion_available = any(
            spec.block_id in self.fusible_reduction_block_ids and not spec.pinned
            for spec in config_spec.reduction_loops
        )

    def _rolled_infos(self, block_id: int) -> dict[int, RolledReductionInfo]:
        """What the analysis made of each original graph for the dim ``block_id``."""
        return {
            info.original_graph_id: info
            for info in self.rolled_reductions
            if info.rolled_block_ids == [block_id]
        }

    def _followers(self, roller: ReductionRoller) -> dict[int, list[torch.fx.Node]]:
        """The stores and atomics that need a loop over the dim of ``roller`` of their
        own (``ReductionRoller.is_follower``), by their graph.  Not those in the body of a
        branch or a loop that runs in a loop over the dim: they cover the elements of that
        loop."""
        infos = roller.graph_id_to_info
        swept: set[int] = set()
        for graph_id in reversed(self._callees_first()):
            for call in control_flow_calls(self.graphs[graph_id].graph):
                if graph_id in swept or roller.should_go_in_inner_graph(call):
                    swept.update(control_flow_child_graph_ids(call))
        found = {
            graph_id: [*filter(roller.is_follower, self.graphs[graph_id].graph.nodes)]
            for graph_id in sorted(infos.keys() - swept)
        }
        return {graph_id: nodes for graph_id, nodes in found.items() if nodes}

    def _pin_unplaced_followers(self, analyses: list[_RdimRollAnalysis]) -> None:
        """Pin the reduction_loops slot of each dim with a store or an atomic that needs
        a loop over it and that no loop can run (``ReductionRoller.follower_refusal``),
        and of each dim whose loop takes places of a sort from outside it
        (``ReductionRoller.takes_places``).

        Where such a store gets a loop in a graph that the loop over another dim
        changes, pin one of the two: the narrower, which may have no such store.  Unless
        no config compiles with it whole (``_no_tile_holds_the_rows``): then each of the
        kernel's rows rolls whose loop surely computes the same
        (``ReductionRoller.computes_the_same_rolled``)."""
        env = CompileEnvironment.current()
        rdims_by_block = {result.rdim.block_id: result.rdim for result in analyses}
        slots = [spec for spec in env.config_spec.reduction_loops if not spec.pinned]
        # Include the callers claimed by a sweep that moved into a branch.
        # Looking only at used_rdim would let a previously whole row roll
        # beside a store in its caller without checking for overlapping chunks.
        rolled = {
            result.rdim.block_id: result.used_graphs.copy() for result in analyses
        }
        for spec in slots:
            if spec.pinned:
                continue
            rdim = rdims_by_block[spec.block_id]
            infos = self._rolled_infos(spec.block_id)
            roller = ReductionRoller(self, rdim, infos, allow_unbound_alias_facts=True)
            followers = self._followers(roller)
            changed = set(followers)
            for graph_id in sorted(infos):
                if any(
                    not changed.isdisjoint(control_flow_child_graph_ids(call))
                    for call in control_flow_calls(self.graphs[graph_id].graph)
                ):
                    changed.add(graph_id)
            refusal = self._loop_refusal(roller, rolled[spec.block_id], followers)
            clashes = [
                other
                for other in slots
                if env.backend.gives_rolled_stores_loops()
                and other is not spec
                and not other.pinned
                and not changed.isdisjoint(rolled[other.block_id])
            ]
            if refusal is not None:
                spec.persistent_reason = refusal
            elif any(other.size_hint >= spec.size_hint for other in clashes):
                spec.persistent_reason = _ANOTHER_DIMS_LOOP_REASON
            else:
                for other in clashes:
                    other.persistent_reason = _ANOTHER_DIMS_LOOP_REASON
                rolled[spec.block_id] |= changed
        narrower = [
            spec
            for spec in slots
            if spec.persistent_reason == _ANOTHER_DIMS_LOOP_REASON
        ]
        if not narrower or not self._no_tile_holds_the_rows():
            return

        def computes_the_same(spec: ReductionLoopSpec) -> bool:
            roller = ReductionRoller(
                self,
                rdims_by_block[spec.block_id],
                self._rolled_infos(spec.block_id),
                allow_unbound_alias_facts=True,
            )
            followers = self._followers(roller)
            return (
                self._loop_refusal(roller, rolled[spec.block_id], followers) is None
                and roller.computes_the_same_rolled()
            )

        for spec in filter(computes_the_same, narrower):
            spec.persistent_reason = None
            self.rows_beside_wider_ones.add(spec.block_id)
        if not self.rows_beside_wider_ones:
            return
        # Nor may a wider row's loop give this kernel, which did not compile, wrong values.
        for spec in slots:
            if not (
                spec.pinned
                or spec.block_id in self.rows_beside_wider_ones
                or computes_the_same(spec)
            ):
                spec.persistent_reason = _OTHER_VALUES_REASON

    def _no_tile_holds_the_rows(self) -> bool:
        """Whether Triton refuses each config with the pinned rows whole: a tile that the
        code always has (``_tiles_of_every_config``) takes more than
        ``Backend.max_tensor_numel`` elements at the least block sizes and chunks, too.

        A size that only a tunable or a call tells counts as 1: with dynamic shapes the
        binding also serves calls with shorter rows."""
        env = CompileEnvironment.current()
        limit = env.backend.max_tensor_numel
        if limit is None:
            return False
        spec = env.config_spec
        config = Config.from_dict(
            {
                "block_sizes": [block.shrink_minimum for block in spec.block_sizes],
                "reduction_loops": [
                    None if loop.pinned else 2 for loop in spec.reduction_loops
                ],
            }
        )
        least: dict[int, object] = {}
        for block in env.block_sizes:
            source = block.block_size_source
            if isinstance(source, FixedBlockSizeSource):
                least[block.block_id] = source.value
            elif isinstance(block.size, int):
                least[block.block_id] = block.from_config(config)

        def length(size: object) -> int:
            # (Code generation takes the 8192 of ``.expand(-1, 8192)`` for the dim of a row
            # of that length, too, which can have a chunk: ``compact_shape``.)
            block_id = env.resolve_block_id(size)
            known = size if block_id is None else least.get(block_id)
            return known if isinstance(known, int) else 1

        pieces = max(filter(None, EPILOGUE_SUBTILE_EXTENDED_CHOICES))
        return any(
            math.prod(map(length, shape)) > limit * (pieces if may_be_cut else 1)
            for shape, may_be_cut in self._tiles_of_every_config()
        )

    def _tiles_of_every_config(
        self,
    ) -> Iterator[tuple[Sequence[int | torch.SymInt], bool]]:
        """The shapes of the tiles that the code has at any config, and whether
        ``Config.epilogue_subtile`` may cut each of them."""

        def always_runs(call: torch.fx.Node) -> bool:
            """Not if a block size or a tunable decides, and no loop without a trip:
            ``tl.static_range`` leaves it out (``Config.static_ranges``)."""
            if call.target is _tracing_ops._if:
                test = call.args[0]
                return isinstance(test, torch.fx.Node) and isinstance(
                    test.meta.get("val"), torch.Tensor
                )
            if not _tracing_ops.is_for_loop_target(call.target):
                return True
            begins, ends = cast("list[list[object]]", call.args[1:3])
            steps = (
                cast("list[int | None]", call.args[4])
                if call.target is _tracing_ops._for_loop_step
                else [None] * len(begins)
            )
            return all(
                isinstance(begin, int)
                and isinstance(end, int)
                and (step is None or isinstance(step, int))
                and bool(range(begin, end, 1 if step is None else step))
                for begin, end, step in zip(begins, ends, steps, strict=True)
            )

        pending = [*self.root_ids]
        while pending:
            graph = self.graphs[pending.pop()].graph
            used: set[torch.fx.Node] = set()
            cut: set[torch.fx.Node] = set()
            for node in reversed(graph.nodes):
                if node.op == "output" or is_impure_node(node) or node in used:
                    used.update(node.all_input_nodes)
                if (
                    memory_write_target(node) is not None
                    and isinstance(value := node.args[2], torch.fx.Node)
                    and (chain := trace_pointwise_chain(value)) is not None
                ):
                    cut.update((node, *chain[1]))
            for node in graph.nodes:
                tile = node.meta.get("val")
                if (
                    node in used
                    and node.target is not _tracing_ops._host_tensor
                    and isinstance(tile, torch.Tensor)
                ):
                    yield tile.shape, node in cut
                if memory_write_target(node) is not None and isinstance(
                    target := node.args[0], torch.fx.Node
                ):
                    # It has an address for each element, also where all get one value.
                    index = torch.fx.node.map_arg(node.args[1], lambda n: n.meta["val"])
                    shape = SubscriptIndexing.compute_shape(
                        target.meta["val"], [*cast("Sequence[object]", index)]
                    )
                    yield shape, node in cut
            for call in filter(always_runs, control_flow_calls(graph)):
                pending.extend(control_flow_child_graph_ids(call))

    def _loop_refusal(
        self,
        roller: ReductionRoller,
        rolled: set[int],
        followers: dict[int, list[torch.fx.Node]],
    ) -> str | None:
        """Why no loop over the dim of ``roller`` can run its ``followers``, or what it runs
        in the graphs ``rolled``, or None."""
        refusals = [
            reason
            for nodes in followers.values()
            for node in nodes
            if (reason := roller.follower_refusal(node)) is not None
        ]
        in_loop = {
            node
            for graph_id in rolled
            for node in self.graphs[graph_id].graph.nodes
            if roller.should_go_in_inner_graph(node)
        }
        if roller.takes_places(in_loop, itertools.chain(*followers.values())):
            refusals.append(_PLACES_REASON)
        return refusals[0] if refusals else None

    def _legacy_factory_loops(
        self, widened: set[int], retired: dict[int, set[int]]
    ) -> dict[int, int]:
        """Recover the original dimensions of reductions sharing a backing.

        BLOCK + 6 - n for n in (6, 8) used to have a separate BLOCK - 2
        dimension. Rolling the tile itself would pick up unrelated uses
        such as a gather along BLOCK. Only the reductions that used the
        original dimension belong to its loop.
        """
        from .indexing_strategy import legacy_reduction_size

        env = CompileEnvironment.current()
        positions = {
            block: block for block in widened
        } | env.factory_reduction_positions
        reductions: dict[int, set[torch.fx.Node]] = {}
        slot_positions: dict[int, int] = {}
        first_new = len(env.block_sizes)
        for info in self.graphs:
            for node in info.graph.nodes:
                if not (
                    isinstance(lowering := node.meta.get("lowering"), ReductionLowering)
                    and lowering.block_index in positions
                    and (size := legacy_reduction_size(node)) is not None
                ):
                    continue
                old = env.allocate_reduction_dimension(
                    to_symint(size), guard=False
                ).block_id
                if old < first_new and old not in widened:
                    # An unchanged reduction already owns this dimension.
                    continue
                reductions.setdefault(old, set()).add(node)
                position = positions[lowering.block_index]
                slot_positions[old] = min(position, slot_positions.get(old, position))
        for block_id, nodes in reductions.items():
            if block_id >= first_new:
                # A dimension created only for saved configs has an ID
                # but must never acquire a codegen strategy.
                env.block_sizes[block_id].retire_reduction()
            if graphs := self._old_loop_graphs(
                block_id, len(self.graphs), factory_reductions=nodes
            ):
                retired[block_id] = graphs
        return slot_positions

    def _legacy_loop_graphs(self, block_id: int, num_original_graphs: int) -> set[int]:
        """The original graphs of the loop an older version offered the
        reduction dim ``block_id``, which the roller now refuses.

        Older versions rolled a dim beside a free ``hl.arange`` that only
        pointwise ops, loads and stores read inside the loop (the free-range
        half of ``has_unrollable_rdim_use``, which they lacked), a dim a guard
        ties to another reduction dim (``tied_rdims``) and a literal dim that
        holds a tile's elements (``tile_reductions``), and the configs
        they saved have a reduction_loops entry for its loop.  Empty when they
        refused the dim too, or did not have it: a subscript extent's dim was
        a power of two then (``subscript_extent_block_ids``), and a full
        slice meeting it got pinned to that power of two, as a tie with one
        shows now.
        """
        env = CompileEnvironment.current()
        subscript_dims = env.subscript_extent_block_ids
        if block_id in subscript_dims:
            return set()
        rdim = env.block_sizes[block_id]
        roller = ReductionRoller(self, rdim, {})
        if (
            roller.has_pinned_rdim()
            or not subscript_dims.isdisjoint(roller.tied_rdims())
            # A registered extent's alias: older versions reduced over the
            # registered block itself, which takes no reduction_loops slot.
            or (
                isinstance(rdim.size, torch.SymInt)
                and env.registered_extent_owner(block_id) is not None
            )
        ):
            return set()
        # The first pass refused the dim, which past these checks, and those
        # of ``_old_loop_graphs``, only a tie, a free range read inside the
        # loop or a tile's elements do.
        return self._old_loop_graphs(block_id, num_original_graphs)

    def _old_loop_graphs(
        self,
        block_id: int,
        num_original_graphs: int,
        *,
        subscript_extent: bool = False,
        factory_reductions: set[torch.fx.Node] | None = None,
    ) -> set[int]:
        """The original graphs of the loop older versions offered the reduction
        dim ``block_id``, rolling it as they did: replaying in a later loop
        whatever it reads, which the roller now refuses where that is unsafe
        (``EffectfulReductionReplay``), and with ``subscript_extent``, using
        the dim once on a value that has it on several axes
        (``ReductionRoller``).  Empty when they refused the dim: for a use
        no loop can take (``cannot_roll_graph``, less its free-range half,
        which they lacked, and for a subscript extent less its other half
        too: they offered the padded dim a loop beside the range the
        reduction read), or in the roll itself."""
        rdim = CompileEnvironment.current().block_sizes[block_id]
        if any(
            ReductionRoller(
                self,
                rdim,
                {},
                subscript_extent=subscript_extent,
                factory_reductions=factory_reductions,
            ).cannot_roll_graph(
                graph_info.graph, free_ranges=False, reductions=not subscript_extent
            )
            for graph_info in self.graphs[:num_original_graphs]
        ):
            return set()
        num_graphs = len(self.graphs)
        graph_to_info: dict[int, RolledReductionInfo] = {}
        try:
            for graph_id in range(num_original_graphs):
                roller = ReductionRoller(
                    self,
                    rdim,
                    graph_to_info,
                    subscript_extent=subscript_extent,
                    legacy_control_flow=True,
                    factory_reductions=factory_reductions,
                )
                # The roller finishes the graph before refusing a replay,
                # which older versions rolled.
                with contextlib.suppress(EffectfulReductionReplay):
                    roller.process(self.graphs[graph_id].graph)
                graph_to_info[graph_id] = _rolled_reduction_info(roller, graph_id)
        except NotImplementedError:
            return set()
        finally:
            # No config rolls the dim: drop the loop graphs the rollers made.
            del self.graphs[num_graphs:]
        return {i for i, info in graph_to_info.items() if info.used_rdim}

    def _record_legacy_reduction_loops(
        self,
        rolled: dict[int, set[int]],
        retired: dict[int, set[int]],
        num_original_graphs: int,
        factory_positions: dict[int, int],
    ) -> None:
        """Lay out the reduction_loops slots as older versions did when they
        offered a loop to dims this one keeps persistent: each such dim keeps
        a slot at its old position, pinned to None
        (``ReductionLoopSpec.pinned``), so the entries of the configs they
        saved, also with trailing ones left off, line up with this version's
        by position.

        Besides the dims ``rolled`` now or kept in a slot pinned for an
        effectful replay, by block id with the original graphs of their loops,
        older versions offered a loop to the dims in ``retired`` and to the
        power-of-two dims that reductions over a subscript extent's dim
        allocated (``_padded_range_dims``), at the block ids
        ``CompileEnvironment.subscript_extent_reductions`` records.  Such a
        reduction joined a dim of that power of two when one existed, or a
        later one joined it; that dim, at the earliest position either had,
        then carried the range's reads too, and had a loop only when they
        rolled as well.  Their second pass, like this one, gave each
        original graph to the first of those dims that rolls it.  A dim with
        a slot that older versions did not offer a loop keeps it, after
        theirs.
        """
        env = CompileEnvironment.current()
        if not retired and not env.subscript_extent_reductions:
            return
        slots = env.config_spec.reduction_loops
        # (block id or position, later-allocated, graphs, block id)
        # (sort key, graphs, block id).  A key is the block id older versions
        # allocated the dim at, then whether this version allocated it, then,
        # for the power-of-two dims of reductions recorded at the same block
        # count, the order of those reductions (each allocated one then).
        candidates: list[tuple[tuple[int, bool, int], set[int], int]] = []
        order = {
            block_id: i for i, block_id in enumerate(env.subscript_extent_reductions)
        }
        # The dims of the powers of two a range's reads kept from rolling, and
        # the original graphs older versions rolled them in for the others,
        # with the earliest key older versions allocated them at.
        refused: set[int] = set()
        joined_graphs: dict[int, set[int]] = {}
        joined_keys: dict[int, tuple[int, bool, int]] = {
            block_id: (position, False, i)
            for i, (block_id, position) in enumerate(factory_positions.items())
        }
        for size, block_ids in self._padded_range_dims(num_original_graphs).items():
            old_graphs = [
                self._old_loop_graphs(
                    block_id, num_original_graphs, subscript_extent=True
                )
                for block_id in block_ids
            ]
            rolls = all(old_graphs)
            graphs = set().union(*old_graphs)
            key = min(
                (env.subscript_extent_reductions[block_id], False, order[block_id])
                for block_id in block_ids
            )
            joined = [
                info.block_id
                for info in env.block_sizes
                if info.reduction
                and isinstance(info.size, (int, torch.SymInt))
                and env.known_equal(info.size, size)
            ]
            if joined:
                # Older versions' reduction joined that dim, or it joined theirs.
                for block_id in joined:
                    if rolls:
                        joined_graphs.setdefault(block_id, set()).update(graphs)
                        joined_keys[block_id] = min(
                            key, joined_keys.get(block_id, (block_id, True, 0))
                        )
                    else:
                        refused.add(block_id)
            elif rolls:
                candidates.append((key, graphs, min(block_ids)))
        for block_id, graphs in (*rolled.items(), *retired.items()):
            if block_id in env.subscript_extent_block_ids or block_id in refused:
                continue
            candidates.append(
                (
                    joined_keys.get(block_id, (block_id, True, 0)),
                    graphs | joined_graphs.get(block_id, set()),
                    block_id,
                )
            )
        legacy: list[ReductionLoopSpec] = []
        claimed: set[int] = set()
        for _key, graphs, block_id in sorted(candidates, key=operator.itemgetter(0)):
            if graphs & claimed:
                continue
            claimed |= graphs
            if block_id in slots.valid_block_ids():
                legacy.append(slots.block_id_lookup(block_id))
            else:
                hint = env.block_sizes[block_id].size_hint()
                legacy.append(
                    _reduction_loop_spec(
                        block_id, hint, persistent_reason=_RETIRED_LOOP_REASON
                    )
                )
        legacy_ids = [spec.block_id for spec in legacy]
        if [spec.block_id for spec in slots][: len(legacy)] == legacy_ids:
            return
        added = [spec for spec in slots if spec.block_id not in legacy_ids]
        slots.clear()
        slots.extend([*legacy, *added])

    def _padded_range_dims(self, num_original_graphs: int) -> dict[int, list[int]]:
        """The subscript extents' dims that reductions are lowered over and
        whose ranges older versions padded, by that power of two
        (``CompileEnvironment.subscript_extent_reductions``).

        A range typed beside a full slice of its extent read the slice's dim
        then, unless an op between the two had guarded that dim to the power
        of two (``ReductionRoller.range_meets_full_slice``).  The slice joins
        the range's dim now (``subscript_extents_joined_by_slice``).
        """
        env = CompileEnvironment.current()
        padded: dict[int, list[int]] = {}
        for block_id in env.subscript_extent_reductions:
            info = env.block_sizes[block_id]
            if (
                block_id in env.subscript_extents_joined_by_slice
                and block_id not in env.subscript_extents_joined_in_loop
                and not any(
                    ReductionRoller(self, info, {}).range_meets_full_slice(
                        graph_info.graph
                    )
                    for graph_info in self.graphs[:num_original_graphs]
                )
            ):
                continue
            padded.setdefault(next_power_of_2(info.size_hint()), []).append(block_id)
        return padded

    def _categorize_reduction(
        self, block_id: int, grid_ids: set[int]
    ) -> ReductionCategory:
        """Classify one reduction occurrence into the §2.1 taxonomy from FAITHFUL structure:
        ``(block_size_source kind, on the grid?, cdiv==1?)``. The single categorization rule
        the kernel-fact builder keys every reduction descriptor on.

        - no static extent -> DECLINED (jagged).
        - on the grid + fully resident (cdiv==1) -> FULL_GRID; on the grid + partial -> GRID_TILE.
        - a tunable ``block_sizes`` entry, not on the grid -> USER_TILE.
        - an off-grid fixed block different from the full extent -> FIXED_TILE.
        - otherwise (rolled ``reduction_loops`` OR materialized full-width) -> FULL_SLICE.
        """
        env = CompileEnvironment.current()
        info = env.block_sizes[block_id]
        if not isinstance(info.size, (int, torch.SymInt)):
            return ReductionCategory.DECLINED
        if block_id in grid_ids:
            if self._is_fully_resident_grid_axis(block_id):
                return ReductionCategory.FULL_GRID
            return ReductionCategory.GRID_TILE
        if block_id in env.config_spec.block_sizes.valid_block_ids():
            return ReductionCategory.USER_TILE
        from .compile_environment import FixedBlockSizeSource as _Fixed

        source = info.block_size_source
        if isinstance(source, _Fixed):
            block = source.value
            if isinstance(block, (int, torch.SymInt)) and not env.known_equal(
                block, info.size
            ):
                return ReductionCategory.FIXED_TILE
        # FULL_SLICE is reached by elimination, so guard the structural invariant it relies on:
        # a genuine full-slice reduction is one the compiler allocated a reduction dimension for,
        # either ROLLED into reduction_loops (``ReductionLoopBlockSizeSource``) or MATERIALIZED
        # full-width after the roller declined. A fully-resident specialized axis reduced over in
        # one program is a ``FixedBlockSizeSource`` whose block equals its extent
        # (rms_norm_per_block_quant's group_size=128 in a sequential graph -- on the grid only via
        # a shared hl.tile, so absent from grid_ids here). A smaller fixed block returned above as
        # FIXED_TILE rather than falling through to this full-width case.
        # ANY OTHER source landing here (e.g. a plain ``LoopSpecBlockSizeSource`` that should have
        # been USER_TILE) means the kernel fell through for the WRONG reason and may be mis-sized.
        # Debug-level (this fires on real corpus cells -- rms_norm_per_block_quant -- so it is not
        # an anomaly, just an inspection hook), never crash.
        from .compile_environment import ReductionLoopBlockSizeSource as _RedLoop

        if not isinstance(source, (_RedLoop, _Fixed)):
            log.debug(
                "reduction block_id %s classified FULL_SLICE by fallthrough but carries "
                "%s, not ReductionLoopBlockSizeSource or FixedBlockSizeSource -- the full-slice "
                "sizing assumption (a compiler-allocated reduction dimension) may not hold",
                block_id,
                type(info.block_size_source).__name__,
            )
        return ReductionCategory.FULL_SLICE

    def build_reduction_kernel_fact(
        self,
        memory_op_facts: list[MemoryOpFact],
        analysis: DeviceIRAnalysis,
    ) -> None:
        """Build reduction descriptors, loop/grid axes, and complete liveness facts.

        The reduction seed resolves every candidate against the full live-step timeline.
        """
        env = CompileEnvironment.current()
        spec = env.config_spec
        grid_ids = {b for bids in self.grid_block_ids for b in bids}

        occurrences = analysis.original_reductions()
        descriptors: list[ReductionDescriptor] = []
        for gid, bid in occurrences:
            category = self._categorize_reduction(bid, grid_ids)
            info = env.block_sizes[bid]
            size_hint = (
                info.size_hint() if isinstance(info.size, (int, torch.SymInt)) else 0
            )
            fixed_tile_size_hint = None
            if category is ReductionCategory.FIXED_TILE:
                from .compile_environment import FixedBlockSizeSource

                source = info.block_size_source
                assert isinstance(source, FixedBlockSizeSource)
                fixed_tile_size_hint = env.size_hint(source.value)
            per = self._per_reduction_memory_fields(bid, memory_op_facts)
            descriptors.append(
                ReductionDescriptor(
                    category=category,
                    block_id=bid,
                    graph_id=gid,
                    size_hint=size_hint,
                    input_load_itemsize=per["input_load_itemsize"],
                    row_reread=per["row_reread"],
                    reread_eviction_index=per["reread_eviction_index"],
                    fixed_tile_size_hint=fixed_tile_size_hint,
                )
            )

        # Non-reduction loops + parallel grid axes. Every tunable off-grid loop that is not itself
        # a reduction receives the same policy; extent equality with a reduction is not a useful
        # distinction (an apply pass may legitimately have a different logical extent).
        sized_bids = {
            d.block_id for d in descriptors if d.category in SIZED_REDUCTION_CATEGORIES
        }
        reduction_bids = {d.block_id for d in descriptors}
        non_reduction_loops = set(spec.block_sizes.valid_block_ids()) - (
            grid_ids | reduction_bids
        )
        grid_axis_block_ids = tuple(sorted(grid_ids - sized_bids))

        coalescing_sensitive: set[int] = set()
        for memory in memory_op_facts:
            axis_ids = (
                memory.subscript_affine_block_ids
                or memory.subscript_block_ids
                or memory.indexed_block_ids
            )
            fed_reduction_ids = tuple(axis for axis, _ in memory.reductions_fed)
            for index, block_id in enumerate(axis_ids):
                stride = (
                    memory.subscript_strides[index]
                    if index < len(memory.subscript_strides)
                    else 0
                )
                gather_scale = (
                    memory.subscript_index_scales[index]
                    if index < len(memory.subscript_index_scales)
                    else 1
                )
                if stride != 1 or gather_scale != 1:
                    continue
                if block_id is not None:
                    coalescing_sensitive.add(block_id)
                elif len(fed_reduction_ids) == 1:
                    # A plain ``:`` slice has no tile-index block id even
                    # though the compiler later rolls that contiguous axis as
                    # a reduction. The dataflow attribution supplies the
                    # otherwise missing identity without guessing by extent.
                    coalescing_sensitive.add(fed_reduction_ids[0])

        spec.reduction_kernel_fact = ReductionKernelFact(
            reductions=tuple(descriptors),
            non_reduction_loop_block_ids=tuple(sorted(non_reduction_loops)),
            grid_axis_block_ids=grid_axis_block_ids,
            live_tile_steps=analysis.kernel_live_tile_steps(),
            coalescing_sensitive_block_ids=tuple(sorted(coalescing_sensitive)),
            reduction_operands=analysis.kernel_reduction_operands(),
            has_unsized_value_or_access=analysis.kernel_has_unsized_value_or_access(),
            load_vectors=analysis.kernel_load_vectors(),
            # Only the reduction seed reads it, for a kernel with a sized
            # reduction and a rollable axis beside it.
            resizes_copied_axes=(
                bool(sized_bids)
                and bool(spec.rollable_reduction_block_ids() - sized_bids)
                and analysis.kernel_resizes_copied_axes(env)
            ),
        )

    def _per_reduction_memory_fields(
        self,
        red_block_id: int,
        memory_op_facts: list[MemoryOpFact],
    ) -> dict:
        """Derive the reduction's row reread and input-width memory signals."""
        row_reread = False
        reread_eviction_index: int | None = None
        for f in memory_op_facts:
            if f.kind != "load":
                continue
            cnt = next((c for ax, c in f.reductions_fed if ax == red_block_id), 0)
            if cnt >= 2 or (cnt >= 1 and f.stores_fed):
                row_reread = True
                reread_eviction_index = f.eviction_index
                break
        fed_sizes = [
            f.dtype.itemsize
            for f in memory_op_facts
            if f.kind == "load"
            and f.dtype is not None
            and any(ax == red_block_id for ax, _ in f.reductions_fed)
        ]
        if fed_sizes:
            input_load_itemsize = min(fed_sizes)
        else:
            row_sizes = [
                f.dtype.itemsize
                for f in memory_op_facts
                if f.kind == "load"
                and f.dtype is not None
                and (
                    (
                        f.subscript_block_ids
                        and f.subscript_block_ids[-1] == red_block_id
                    )
                    or (f.indexed_block_ids and f.indexed_block_ids[-1] == red_block_id)
                )
            ]
            input_load_itemsize = min(row_sizes) if row_sizes else 0
        return {
            "row_reread": row_reread,
            "reread_eviction_index": reread_eviction_index,
            "input_load_itemsize": input_load_itemsize,
        }

    def build_kernel_matmul_fact(self, analysis: DeviceIRAnalysis) -> None:
        """Install the contraction fact derived by the analysis layer."""
        env = CompileEnvironment.current()
        env.config_spec.kernel_matmul_fact = analysis.kernel_matmul_fact(
            env,
            env.config_spec,
        )

    def build_matmul_reduction_epilogue_facts(self) -> None:
        """Phase 4: compose a ``MatmulWithReductionEpilogueFact`` for a fused matmul +
        reduction-over-output-axis epilogue. Fires iff exactly one ``MatmulFact`` AND exactly
        one sized full-extent reduction descriptor in its original graph (the epilogue
        reduction over specialized output N); holds the matmul fact plus the
        N-extent the seed keys on. Pure-matmul kernels have no epilogue reduction and
        pure-reduction kernels no MatmulFact, so the composed fact fires ONLY on the fused
        family.

        The epilogue seed is tuned for one full-extent reduction over specialized output N.
        Another reduction in the same original graph makes that N attribution ambiguous.
        """
        env = CompileEnvironment.current()
        spec = env.config_spec

        if len(spec.matmul_facts) != 1:
            return
        kf = spec.reduction_kernel_fact
        if kf is None:
            return
        sized = [d for d in kf.reductions if d.category in SIZED_REDUCTION_CATEGORIES]
        if len(sized) != 1 or sized[0].category not in FULL_EXTENT_CATEGORIES:
            return
        if sum(d.graph_id == sized[0].graph_id for d in kf.reductions) != 1:
            return
        matmul = spec.matmul_facts[0]
        # N-extent = the epilogue reduction's extent (the specialized, hl.specialize'd output N).
        spec.matmul_reduction_epilogue_facts.append(
            MatmulWithReductionEpilogueFact(
                matmul=matmul,
                n_extent=sized[0].size_hint,
                m_block_id=matmul.m_block_id,
                k_block_id=matmul.k_block_id,
            )
        )

    def build_pointwise_facts(self, analysis: DeviceIRAnalysis) -> None:
        """Install the pure-elementwise fact derived by the analysis layer."""
        spec = CompileEnvironment.current().config_spec
        fact = analysis.pointwise_fact(spec)
        if fact is not None:
            spec.pointwise_facts.append(fact)

    def build_accumulator_facts(
        self,
        analysis: DeviceIRAnalysis,
    ) -> list[AccumulatorFact]:
        """Return loop-carried accumulator facts derived by the analysis layer."""
        return analysis.accumulator_facts(CompileEnvironment.current())

    def _is_fully_resident_grid_axis(self, block_id: int) -> bool:
        """True iff a grid axis is tiled at its FULL extent (``block_size == extent`` =>
        ``cdiv(extent, block) == 1`` => the whole axis is resident in each program). Such an axis
        is on ``grid_block_ids`` only because it shares a combined ``hl.tile`` (per_token_group's
        ``hl.specialize``'d ``group_size``); a reduction over it reduces the WHOLE extent in one
        program, so its ``size_hint`` is a faithful per-program reduction extent and it is worth
        seeding as a TILED reduction.

        This is a PERF/SIZING eligibility gate, NOT a correctness guard: the seed only proposes a
        starting config that the autotuner accuracy-gates, so it can neither make a correct kernel
        wrong nor fix a wrong one. Its job is (a) to ADMIT a fully-resident grid reduction so it
        FIRES and gets a sized seed (per_token_group; dropping this check un-fires it -> starved
        default), and (b) to DECLINE a PARTIAL grid axis (``cdiv > 1``) whose whole-axis
        ``size_hint`` is NOT what one program reduces -- feeding that lie to the footprint sizer
        would mis-size. (A kernel that reduces over a partial grid axis WITHOUT a cross-CTA combine
        is already miscompiled at every config including the default -- that is an upstream lowering
        bug, unrelated to and unaffected by this seed-time classification.)

        Reads the FIXED block size from ``env.block_sizes`` (keyed by all block_ids incl. grid);
        a non-static extent or non-fixed source (a tunable grid tile) is never fully resident.
        """
        from .compile_environment import FixedBlockSizeSource

        env = CompileEnvironment.current()
        info = env.block_sizes[block_id]
        if not isinstance(info.size, (int, torch.SymInt)):
            return False
        source = info.block_size_source
        if not isinstance(source, FixedBlockSizeSource):
            return False
        block = source.value
        if not isinstance(block, (int, torch.SymInt)):
            return False
        return bool(env.known_equal(block, info.size))

    def build_codegen_graphs(
        self, config: Config, *, roll_reductions: bool = True
    ) -> list[GraphInfo]:
        """Build and return graph copies with reduction rolling and epilogue subtiling applied.

        Creates a temporary DeviceIR with copied graphs, applies reduction
        rolling and epilogue subtiling based on the config, and returns the
        resulting graphs. The original graphs are never modified.
        """

        if self._coordinate_mask_extents:
            self._check_coordinate_masks(config)
        temp = copy.copy(self)
        # Rolling registers new graphs on the copy. Their masks were
        # already checked above and must not accumulate on the bound IR.
        temp._coordinate_mask_extents = []
        graphs = self.graphs if roll_reductions else self.source_graphs
        temp.graphs = [g.copy() for g in graphs]
        temp.rebind_control_flow_captures()
        if self.host_function is not None:
            from .selected_tunable_types import specialize_selected_tunable_types

            specialize_selected_tunable_types(
                self.host_function, graphs, temp.graphs, config
            )
        if roll_reductions:
            temp._apply_rolling(config)
        temp._apply_epilogue_subtiling(config)
        temp._hoist_inband_polls(config)
        # Pallas uses functional regions (lax.cond, pipeline bodies)
        # whose assignments cannot update a variable of the caller.
        # Keep its existing explicit carries (second-holder-reads-the-rebound-value).
        if (
            self.host_function is not None
            and self.host_function.compiler_state.updates_in_place
            and CompileEnvironment.current().backend_name != "pallas"
        ):
            _separate_conditional_bindings(temp.graphs)
        temp.rebind_control_flow_captures()
        return temp.graphs

    def keep_rebound_values(self) -> None:
        """Let what reads a value behind a loop or a branch that assigns its variable
        read a copy from ahead of that.  The tracer lets nothing read it there, but a
        rewrite may, such as one that multiplies ``a`` in place of ``wide``:

            wide = a.float()           for t in range(2):       a_copy = a
            for t in range(2):             a = a + 1            for t in range(2):
                a = a + 1              p = a * b   # wrong          a = a + 1
            p = (wide * b).half()                               p = a_copy * b

        Not in a kernel whose names share variables
        (``CompilerState.names_share_variables``)."""
        assert self.host_function is not None
        if self.host_function.compiler_state.names_share_variables:
            return
        pending = [node for info in self.graphs for node in info.graph.nodes]
        while pending:
            value = pending.pop()
            statements = statements_that_rebind(value, self.graphs.__getitem__)
            statement = min(statements, default=None)
            if statement is None:
                continue
            late = [
                user
                for user in value.users
                if user > statement
                and not (
                    user.target is _tracing_ops._phi and user.args[1] in statement.users
                )
            ]
            if late:
                copy = copy_ahead_of(statement, value)
                for user in late:
                    user.replace_input_with(value, copy)
                # A later loop may assign the variable of the copy.
                pending.append(copy)

    def rebind_control_flow_captures(self) -> None:
        # The current call operands are authoritative. Earlier graph rewrites
        # may already have removed the nodes recorded in node_args, and copies
        # retain those old references. Helper graphs without a control-flow
        # capture slot keep their separate argument convention unchanged.
        parents: dict[int, tuple[torch.fx.Node, int]] = {}
        graphs = {info.graph_id: info.graph for info in self.graphs}
        pending = list(reversed(self.root_ids))
        visited: set[int] = set()
        while pending:
            graph_id = pending.pop()
            if graph_id in visited:
                continue
            visited.add(graph_id)
            for node in graphs[graph_id].nodes:
                for child_id, slot in _control_flow_graph_entries(node):
                    # While arguments are mutable state, not invariant
                    # captures, but still need the copied initial operands.
                    capture_slot = 2 if slot is None else slot
                    parents.setdefault(child_id, (node, capture_slot))
                    pending.append(child_id)
        # Reduction analysis appends unreachable copies of parent graphs.
        # They must not replace the operands of a root-reachable call.
        for info in self.graphs:
            if isinstance(info, NodeArgsGraphInfo) and info.graph_id in parents:
                parent, slot = parents[info.graph_id]
                info.node_args = list(
                    cast("Sequence[torch.fx.Node]", parent.args[slot])
                )

    def config_memory_op_facts(self, config: Config) -> list[MemoryOpFact]:
        """The config facts of ``config_memory_op_fact_pairs``."""
        return [fact for _persistent, fact in self.config_memory_op_fact_pairs(config)]

    def config_memory_op_fact_pairs(
        self, config: Config
    ) -> list[tuple[MemoryOpFact, MemoryOpFact]]:
        """The facts of the loads and stores the code for ``config`` lowers,
        in the order it lowers them: each pairs the
        ``config_spec.memory_op_facts`` entry of a load or store with that fact
        renumbered to the config, whose ``indexing_index`` and
        ``eviction_index`` are the slots that code gives it.

        ``config_spec.memory_op_facts`` follows the slot order before
        rolling reductions and folding branches. Rolling reorders the slots: the loads its
        loop does not need can land ahead of the loop, and a load whose value
        a later loop needs is lowered again there, under a slot of its own.  A
        seed that sets per-slot values for a config that rolls reads them
        here.  As in ``memory_op_slots``, the loads that take no ``indexing``
        slot have the slots after the others.

        A backend that lowers just the taken branch of a constant
        condition skips the other branch before numbering slots. Both
        branches still count in the configuration-independent facts.
        """
        backend = CompileEnvironment.current().backend
        config = backend.codegen_config(config)
        graphs = self._projected_codegen_graphs(config)
        # The condition can read physical block sizes. Use the same projection
        # as the graph passes, with the host's block-size origins in scope.
        with self.host_function or contextlib.nullcontext():
            try:
                live = backend.config_live_graph_ids(self, graphs, config)
            except (ArithmeticError, ValueError, KeyError, IndexError) as error:
                # A partial seed can omit a size or make a reached test
                # undefined. Treat it as an invalid candidate here only.
                # Explicit code generation retains its original error.
                raise exc.InvalidConfig(
                    f"Cannot evaluate branches for this config: {error}"
                ) from error
        return codegen_memory_op_fact_pairs(graphs, self.root_ids, live_graph_ids=live)

    def host_scalar_checks(self) -> Iterator[HostScalarCheck]:
        """The checks that ``settle_host_scalar_checks`` kept, in the order
        the program reaches their operations: the top-level loops in turn,
        and a nested loop where it stands in the loop around it.  Eager
        raises at the first operation whose check fails."""

        def walk(graph_id: int) -> Iterator[HostScalarCheck]:
            for node in self.graphs[graph_id].graph.nodes:
                yield from node.meta.get(HOST_SCALAR_CHECKS, ())
                for child in control_flow_child_graph_ids(node):
                    yield from walk(child)

        for root_id in self.root_ids:
            yield from walk(root_id)

    def config_codegen_graphs(self, config: Config) -> list[GraphInfo]:
        """The graphs whose loads and stores the code for ``config`` lowers in
        their order: these graphs unless it rolls a reduction (the pieces of
        a subtiled store and the hoisted polls keep their slots), else its
        codegen graphs (``build_codegen_graphs``)."""
        return self._projected_codegen_graphs(
            CompileEnvironment.current().backend.codegen_config(config)
        )

    def _projected_codegen_graphs(self, config: Config) -> list[GraphInfo]:
        """Memory-op graphs for an already projected codegen config."""
        if not self._rolled_reduction_block_ids(config):
            return self.graphs
        env = CompileEnvironment.current()
        assert self.host_function is not None
        # A roll asks for the storage facts of the bound inputs (a store
        # between two sweeps may alias the row the later one reloads), and
        # seed registration reads these graphs before the runtime's storage
        # snapshot: evaluate the registered classifiers here and restore the
        # prior snapshot afterwards, as the CuTe facts hooks do.
        saved = env.bound_runtime_input_specialization_results
        try:
            if not saved and env.runtime_arg_values_by_name:
                env.snapshot_runtime_input_specialization_results(
                    env.runtime_arg_values_by_name
                )
            # Rolling reads the host function's origins, as codegen does.
            with self.host_function:
                return self.build_codegen_graphs(config)
        finally:
            env.bound_runtime_input_specialization_results = saved

    def _hoist_inband_polls(self, config: Config) -> None:
        """Move each inband peer load (of the inband allocations ``config``
        leaves in band), with its pure inputs, up to the previous impure node
        or load, so consecutive polls share one wait.

        Memory ops keep their order, and with it their config slots.
        """
        from ..language import memory_ops
        from ..language.inline_asm_ops import inline_asm_elementwise
        from .tile_dependency import TILE_ACCESS_META
        from .tile_dependency import configured_transports

        dependency_graph = self.tile_dependency_graph
        if dependency_graph is None or not dependency_graph.inband_allocation_ids:
            return
        dependency_graph = dependency_graph.with_transports(
            configured_transports(config)
        )

        def is_poll(node: torch.fx.Node) -> bool:
            ids = node.meta.get(TILE_ACCESS_META)
            return (
                node.target is memory_ops.load
                and bool(ids)
                and dependency_graph.is_inband(dependency_graph.accesses[ids[0]])
            )

        def reorderable(node: torch.fx.Node) -> bool:
            # Poll hoisting conservatively leaves all inline assembly in place.
            return (
                node.op == "call_function"
                and node.target not in (memory_ops.load, inline_asm_elementwise)
                and not is_impure_node(node)
            )

        for graph_info in self.graphs:
            for node in [node for node in graph_info.graph.nodes if is_poll(node)]:
                segment: list[torch.fx.Node] = []
                floor = node.prev
                while floor.op != "root" and reorderable(floor):
                    segment.append(floor)
                    floor = floor.prev
                needed = {node}
                for candidate in segment:
                    if any(user in needed for user in candidate.users):
                        needed.add(candidate)
                anchor = floor
                for moved in [*reversed(segment), node]:
                    if moved in needed:
                        anchor.append(moved)
                        anchor = moved

    def _rolled_reduction_block_ids(self, config: Config) -> list[int]:
        """The reduction blocks whose loops ``config`` rolls: a dim kept
        persistent (``ReductionLoopSpec.persistent_reason``) rolls for no
        value, also one a seed sets before the config is normalized."""
        loops = CompileEnvironment.current().config_spec.reduction_loops
        return [
            spec.block_id
            for spec in loops
            if spec.persistent_reason is None
            and loops.config_get(config.reduction_loops, spec.block_id, None)
            is not None
        ]

    def _apply_rolling(self, config: Config) -> None:
        """Apply reduction rolling on the graph copies, a dim at a time.  The loops over the
        first dim are graphs of their own for the second one, which can have a store to run
        in a loop inside them:

            for roffset_1 in tl.range(0, 512, 8):
                row = tl.sum(..., 2)
                for roffset_3 in tl.range(0, 1024, 8):
                    # q[r, :, :] = row[:, :, None].expand(-1, -1, 1024)
                    tl.store(q + ..., row[:, :, None])
        """
        env = CompileEnvironment.current()
        enabled_reduction_blocks = self._rolled_reduction_block_ids(config)
        if not enabled_reduction_blocks:
            return
        if self._rolls_beside_a_wider_row(config) and not env.per_call_facts_enforced:
            raise env.backend.unsupported(
                "a loop over a row beside a wider one in an export, as the loop computes "
                "the same only if no two tensors of a call overlap"
            )

        rdims_by_block = {bs.block_id: bs for bs in env.block_sizes if bs.reduction}

        for block_id in enabled_reduction_blocks:
            rdim = rdims_by_block.get(block_id)
            if rdim is None:
                continue

            graph_to_info = self._rolled_infos(block_id)
            loops_for_stores = env.backend.gives_rolled_stores_loops()
            if loops_for_stores:
                # A previous dim can have added callees above their callers' ids.
                order = self._callees_first()
                num_graphs = len(self.graphs)
                for graph_id in order:
                    if graph_id not in graph_to_info:
                        roller = ReductionRoller(
                            self, rdim, graph_to_info, allow_unbound_alias_facts=True
                        )
                        roller.process(self.graphs[graph_id].graph)
                        graph_to_info[graph_id] = _rolled_reduction_info(
                            roller, graph_id
                        )
                del self.graphs[num_graphs:]
            else:
                order = sorted(graph_to_info)

            # Move captures from callers to callees before deciding which stores
            # need their own loop. A branch that now reduces its input locally
            # no longer runs in the caller's sweep.
            preparer = ReductionRoller(self, rdim, graph_to_info)
            for graph_id in reversed(order):
                if graph_to_info[graph_id].used_rdim:
                    for call in control_flow_calls(self.graphs[graph_id].graph):
                        preparer.sink_row_inputs(call)
            followers = self._followers(preparer) if loops_for_stores else {}

            # A child that fits entirely in one sweep can run in its caller's
            # sweep. Keep its original body for that context: the standalone
            # entry below still needs its own reduction loop.
            caller_bodies = {
                graph_id: self.graphs[graph_id].copy()
                for graph_id, info in graph_to_info.items()
                if info.used_rdim and info.can_be_rolled_by_caller
            }
            inner_graph_ids: list[int] = []
            for graph_id, info in sorted(graph_to_info.items()):
                graph_followers = followers.get(graph_id, [])
                if not (info.used_rdim or graph_followers):
                    continue
                graph_info = self.graphs[graph_id]
                enable_fusion = bool(
                    config.reduction_fusion
                ) and env.config_spec.supports_config_key("reduction_fusion")
                roller = ReductionRoller(
                    self,
                    rdim,
                    graph_to_info,
                    enable_fusion=enable_fusion,
                    followers=graph_followers,
                )
                new_graph = roller.process(graph_info.graph)
                inner_graph_ids.extend(roller.graphs_added)
                new_graph_id = self.add_graph(
                    new_graph, type(graph_info), **graph_info.kwargs()
                )
                # Replace only the graph payload to preserve root metadata
                # (e.g., phase_index used for barrier phase splitting).
                graph_info.graph = self.graphs[new_graph_id].graph

            self._bind_caller_rolled_graphs(caller_bodies, inner_graph_ids)

    def _rolls_beside_a_wider_row(self, config: Config) -> bool:
        return not self.rows_beside_wider_ones.isdisjoint(
            self._rolled_reduction_block_ids(config)
        )

    def _callees_first(self) -> list[int]:
        """The graphs that the code runs, each behind those that it calls."""
        order: dict[int, None] = {}

        def visit(graph_id: int) -> None:
            for call in control_flow_calls(self.graphs[graph_id].graph):
                for child in control_flow_child_graph_ids(call):
                    if child not in order:
                        visit(child)
            order[graph_id] = None

        for root_id in self.root_ids:
            visit(root_id)
        return [*order]

    def _bind_caller_rolled_graphs(
        self, caller_bodies: dict[int, GraphInfo], inner_graph_ids: list[int]
    ) -> None:
        """Bind nested calls to bodies owned by this reduction sweep."""
        caller_entries: dict[int, int] = {}

        def caller_entry(graph_id: int) -> int:
            if graph_id in caller_entries:
                return caller_entries[graph_id]
            if graph_id not in caller_bodies:
                return graph_id
            body = caller_bodies[graph_id]
            new_id = self.add_graph(body.graph, type(body), **body.kwargs())
            caller_entries[graph_id] = new_id
            rebind_calls(body.graph)
            entry = self.graphs[new_id]
            if isinstance(entry, IfGraphInfo) and entry.else_branch is not None:
                # If codegen also follows this edge through GraphInfo.
                entry.else_branch = caller_entry(entry.else_branch)
            return new_id

        def rebind_calls(graph: torch.fx.Graph) -> None:
            for node in graph.nodes:
                if _tracing_ops.is_for_loop_target(node.target):
                    slots = (0,)
                elif node.target is _tracing_ops._if:
                    slots = (1, 2)
                else:
                    continue
                args = list(node.args)
                for slot in slots:
                    child_id = args[slot]
                    assert isinstance(child_id, int)
                    args[slot] = caller_entry(child_id)
                if node.target is _tracing_ops._if:
                    branch = self.graphs[args[1]]
                    assert isinstance(branch, IfGraphInfo)
                    if branch.else_branch != args[2]:
                        # This particular call has its own else edge (an
                        # else-only sweep, or an arm moved out of a sweep).
                        # Codegen also follows it through the then descriptor.
                        paired = branch.copy()
                        assert isinstance(paired, IfGraphInfo)
                        paired.else_branch = cast("int", args[2])
                        args[1] = self.add_graph(
                            paired.graph, IfGraphInfo, **paired.kwargs()
                        )
                node.args = tuple(args)

        # Only calls already inside a sweep use these entries. Calls from
        # outside it retain their independently rolled graph, including
        # when the same child is reached in both contexts.
        for graph_id in inner_graph_ids:
            rebind_calls(self.graphs[graph_id].graph)

    def _apply_epilogue_subtiling(self, config: Config) -> None:
        """Apply epilogue subtiling on the graph copies if enabled."""
        split_factor = config.epilogue_subtile
        if not split_factor:
            return
        if self._rolls_beside_a_wider_row(config):
            # (The length of a piece could name a rolled row of that length as well.)
            warn_dropped(
                "epilogue_subtile",
                split_factor,
                "a row rolls beside a wider one, and a chunk of it has no pieces",
            )
            return

        from ..language import memory_ops
        from .epilogue_subtiling import apply_epilogue_subtiling

        env = CompileEnvironment.current()
        configured_block_sizes = {
            info.block_id: info.from_config_assert(config)
            for info in env.block_sizes
            if info.is_tile
        }
        # The extent ``config`` gives each tile, or None where it stays
        # dynamic: which tiles the split may take.
        configured_extents = {
            block_id: env.config_value(size, config)
            for block_id, size in configured_block_sizes.items()
        }
        descriptor_output_nodes_by_graph: dict[int, set[torch.fx.Node]] = {}
        # The slots of these graphs, the ones this config lowers: numbered in
        # the order codegen lowers them, as codegen does.
        for graph_id, node, slot in memory_op_slots(
            self.graphs, self.root_ids, unreached=False
        ):
            if node.target is memory_ops.load:
                continue
            indexing = (
                config.indexing
                if node.target is memory_ops.store
                else config.atomic_indexing
            )
            if _indexing_uses_tensor_descriptor(indexing, slot):
                descriptor_output_nodes_by_graph.setdefault(graph_id, set()).add(node)

        rolled = set(self._rolled_reduction_block_ids(config))
        for graph_info in self.graphs:
            # Epilogue output ops can live in nested/reduction/control-flow graphs,
            # not just roots.  The indexing configs are global across codegen_graphs.
            apply_epilogue_subtiling(
                graph_info.graph,
                split_factor,
                configured_block_sizes,
                descriptor_output_nodes_by_graph.get(graph_info.graph_id, set()),
                configured_extents,
                rolled,
            )
        # The pieces of a store run what it stores directly ahead of it, where a loop may
        # have changed what that reads.
        self.keep_rebound_values()

    def __enter__(self) -> None:
        try:
            tls.device_irs.append(self)
        except AttributeError:
            tls.device_irs = [self]

    def __exit__(self, *args: object) -> None:
        tls.device_irs.pop()

    @staticmethod
    def current() -> DeviceIR:
        return tls.device_irs[-1]


def _is_static_slice_bound(bound: object) -> bool:
    """A compile-time-known slice bound: a plain int or a backed SymInt."""
    from .compile_environment import _has_unbacked

    if isinstance(bound, int):
        return True
    if isinstance(bound, torch.SymInt):
        return not _has_unbacked(bound._sympy_())
    return False


@dataclasses.dataclass
class _SequenceOrigin:
    """Element paths and allocation provenance, shared by static aliases."""

    items: list[_StaticOrigin]
    constructed: bool = False
    captured: bool = False


@dataclasses.dataclass
class _MappingOrigin:
    """Paths of constructed dictionary values, including nested mappings."""

    items: dict[object, _StaticOrigin]
    constructed: bool = False


_StaticOrigin: TypeAlias = Origin | _SequenceOrigin | _MappingOrigin | None


def _flatten_generator_tuple(
    value: _GeneratorTuple,
) -> tuple[list[object], _GeneratorIdentity]:
    return list(value), value._identity


def _flatten_generator_tuple_with_keys(
    value: _GeneratorTuple,
) -> tuple[list[tuple[pytree.KeyEntry, object]], _GeneratorIdentity]:
    entries = [(pytree.SequenceKey(index), item) for index, item in enumerate(value)]
    # pyrefly: ignore [bad-return]
    return entries, value._identity


def _unflatten_generator_tuple(
    values: Iterable[object], identity: _GeneratorIdentity
) -> object:
    return _GeneratorTuple(values, identity)


# Flattened as a tuple is (the lifted inputs of a branch or a loop, the
# arguments of a traced call, a helper's walk with key paths), and rebuilt as
# the same generator's value.
pytree.register_pytree_node(
    _GeneratorTuple,
    _flatten_generator_tuple,
    _unflatten_generator_tuple,
    serialized_type_name="helion._compiler.device_ir._GeneratorTuple",
    flatten_with_keys_fn=_flatten_generator_tuple_with_keys,
)


def _item_origin(origin: _StaticOrigin, index: int | str) -> _StaticOrigin:
    if isinstance(origin, _SequenceOrigin):
        assert isinstance(index, int)
        if not -len(origin.items) <= index < len(origin.items):
            raise _item_added_in_place("list")
        return origin.items[index]
    if isinstance(origin, _MappingOrigin):
        if index not in origin.items:
            raise _item_added_in_place("dict")
        return origin.items[index]
    return GetItemOrigin(origin, index) if origin is not None else None


def _not_typed(what: str) -> exc.TypeInferenceError:
    """A walk can reach untyped code, e.g. after a helper mutates a list."""
    return exc.TypeInferenceError(
        f"{what} is not supported here: type propagation did not reach this code"
    )


def _item_added_in_place(kind: str) -> exc.StatementNotSupported:
    """The error for an item that a container holds and its record does
    not.  The record is the container as device code built it; a call that
    adds an item in place does not reach it, and where the item comes from
    is not known.  Every caller asks for an item that the container has."""
    return exc.StatementNotSupported(
        f"that reads an item that a call added to a {kind} built in device code"
    )


def _merge_hint(lhs: object, rhs: object) -> str:
    """What to write in place of a merge that ``_phi`` refuses, for the two
    kinds of value that it never takes: a container, and every scalar but a
    float computed from the kernel's scalar arguments (a ``SymFloat``). Empty
    for anything else.

    The text names less than ``_phi`` takes: the shape that is right on
    every backend.  ``_phi`` also merges a float that two arms of a branch
    bind.  One backend types its scalars and keeps one type for the float
    across the branch: on a device it compiles the kernel where the arms'
    values are of float arguments and constants, and refuses it by name
    where an int makes a value a wider float, which the join would round.
    A float of float arguments that is bound ahead of the branch and
    rebound in one arm, or that a loop carries, compiles and is right on
    every backend."""
    values = (lhs, rhs)
    if any(isinstance(value, (tuple, list, dict)) for value in values):
        return (
            "a loop or branch that runs on the device does not merge a tuple, "
            "list or dict. Bind its elements to names of their own."
        )
    if any(
        isinstance(value, (int, float, torch.SymInt, torch.SymBool)) for value in values
    ):
        return (
            "a loop or branch that runs on the device merges a scalar only "
            "when it is a float computed from the kernel's float arguments, "
            "not an int, a bool or a constant; for a branch, bind the float "
            "ahead of it and rebind it in one arm. Keep the value in a tensor "
            "(for example `hl.full`), or bind it to another name if nothing "
            "reads this name afterwards, which in a loop includes the next "
            "iteration."
        )
    return ""


class WalkDeviceAST(NodeVisitor):
    def __init__(self, device_ir: DeviceIR) -> None:
        super().__init__()
        self.device_ir = device_ir
        hf = device_ir.host_function
        self.tuple_constants = hf.tuple_constants if hf is not None else None
        self.scope: dict[str, object] = {}
        # Preserve actual input paths through unrolling for folded comparison guards.
        self.scope_origins: dict[str, _StaticOrigin] = {}
        self.expression_origins: dict[ast.AST, _StaticOrigin] = {}
        # The expression ``_visit_truth`` is visiting, for ``visit_BoolOp``.
        self._truth_only: ast.AST | None = None
        # Values that are read later and not by a name in ``scope``, each time those
        # of a sequence from a place on: the names of the caller of a function that
        # the kernel defines, and the items that an unrolled loop has not reached.
        self._held: list[tuple[Sequence[object], int]] = []
        self._held_views: dict[torch.Tensor, int] = {}
        self._aliased_counters: dict[torch.UntypedStorage, torch.Tensor] = {}

    def _value_origin(self, node: ast.AST) -> _StaticOrigin:
        if isinstance(node, ast.Name) and node.id in self.scope_origins:
            return self.scope_origins[node.id]
        if node in self.expression_origins:
            return self.expression_origins[node]
        assert isinstance(node, ExtendedAST)
        return node._type_info.origin if node._type_info is not None else None

    def _index_origin(self, node: ast.AST, index: int | str) -> _StaticOrigin:
        return _item_origin(self._value_origin(node), index)

    def generic_visit(self, node: ast.AST) -> None:
        raise exc.StatementNotSupported(type(node).__name__)

    # pyrefly: ignore [bad-override]
    def visit(self, node: ast.AST) -> object:
        result = super().visit(node)
        # A specialized size read here (``x.size(1)``) is a SymInt the shape
        # env has replaced by a constant: an int, as a host read is
        # (``SymIntType.proxy``), not a symnode of the graph.
        if isinstance(result, torch.SymInt):
            constant = result.node.maybe_as_int()
            if constant is not None:
                return constant
        return result

    def _assign(
        self,
        target: ast.AST,
        value: object,
        origin: _StaticOrigin = None,
        *,
        address: tuple[object, list[object]] | None = None,
    ) -> None:
        if isinstance(target, ast.Name):
            if isinstance(
                value, torch.SymFloat
            ) and HostFunction.current().is_host_scalar_expr(value.node.expr):
                # A host expression may be a kernel argument. Loop/branch phi
                # outputs can overwrite their input's generated name, so each
                # device binding needs its own SSA value at the assignment.
                value = _new_var(value)
            if isinstance(value, torch.SymFloat):
                host = HostFunction.current()
                if host.binding_counts[target.id] == 1:
                    host.compiler_state.record_invariant_float(value)
            if isinstance(value, torch.Tensor):
                # rename the node to match the variable name
                mode = proxy_tensor.get_proxy_mode()
                assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
                tracer = mode.tracer
                slot = proxy_tensor.get_proxy_slot(value, tracer, default=None)
                if isinstance(slot, proxy_tensor._ProxyTensor):
                    node = slot.proxy.node
                    if target.id not in node.name:
                        node.name = node.graph._graph_namespace.create_name(
                            target.id, None
                        )
            self.scope[target.id] = value
            self.scope_origins[target.id] = origin
        elif isinstance(target, (ast.Tuple, ast.List)):
            for i, n in enumerate(target.elts):
                if isinstance(n, ast.Starred):
                    raise exc.StarredArgsNotSupportedOnDevice

                self._assign(
                    n,
                    # pyrefly: ignore [bad-index]
                    value[i],
                    _item_origin(origin, i),
                )
        elif isinstance(target, ast.Subscript):
            # The target of an augmented assignment or of a loop: a tensor
            # stored into a host tensor or a stack tensor.  An assignment
            # statement does more (``visit_Assign``): it assigns an item of a
            # list and stores a number.  Neither is done here.  A number is
            # a loop's index or element, and this branch does not know its
            # loop: the iterations of a grid loop run side by side.
            assert isinstance(target.value, ExtendedAST)
            container_type = target.value._type_info
            if container_type is None:
                raise _not_typed(f"Storing to {ast.unparse(target)!r}")
            if (
                isinstance(container_type, TensorType)
                and not container_type.origin.is_host()
            ):
                raise exc.DeviceTensorSubscriptAssignmentNotAllowed(
                    target.value.id
                    if isinstance(target.value, ast.Name)
                    else str(target.value)
                )
            if not isinstance(
                container_type, (TensorType, StackTensorType)
            ) or not isinstance(value, torch.Tensor):
                raise exc.NonTensorSubscriptAssign(container_type, type(value))
            host_origin = HostFunction.current().tensor_to_origin.get(value)
            if host_origin is not None:
                # A loop's element that is a tensor of the host: no device
                # statement has loaded it, and the store would name a
                # placeholder.  It is not loaded here: the element is read
                # from a container, whose type a later statement can change
                # (KNOWN_GAPS.md, container-changed-in-place).
                raise exc.HostTensorDirectUsage(host_origin.host_str(), "store")
            # Marked as the assignment statement's store is: the container is
            # a tensor or a stack tensor (checked above), as it is there.
            if address is None:
                address = (
                    self.visit(target.value),
                    self._subscript_slice_proxy(target.slice),
                )
            self._store_assigned(*address, value)
        else:
            raise NotImplementedError(
                f"Unsupported target type {type(target).__name__}"
            )

    def _body(self, body: list[ast.stmt]) -> None:
        for stmt in body:
            self.visit(stmt)

    def _static_scope(self) -> dict[str, object]:
        return {k: v for k, v in self.scope.items() if not self.should_become_arg(v)}

    def _start_apart(self, merged: Iterable[str], read: Collection[str]) -> None:
        """Give each of the ``merged`` names, whose value a loop or a branch is
        about to merge with the one that it computes, a value of its own where
        the same one is held by a name of ``read``, itself or in a tuple or a
        list, or outside the scope (``_held``).

        ``b = a.float()`` of an fp32 ``a`` is ``a``.  As ``a.clone()`` it is a
        node of its own, for which the code generator decides whether it needs
        a variable (``GraphInterpreter._shares_a_rebound_variable``)."""
        state = HostFunction.current().compiler_state
        for name in merged:
            value = self.scope.get(name)
            if (
                isinstance(value, (torch.Tensor, torch.SymFloat))
                and not isinstance(value, Tile)
                and self.should_become_arg(value)
            ):
                others = [
                    held
                    for key, held in self.scope.items()
                    if key != name and key in read
                ]
                later = [values[start:] for values, start in self._held]
                leaves = pytree.tree_leaves([others, later])
                # A repeated ordered expression can reuse this very node
                # after the merge, even without a second name in scope.
                if not (
                    isinstance(value, torch.SymFloat)
                    and value.node.expr.has(OrderedFloat)
                ) and not any(value is leaf for leaf in leaves):
                    continue
                if isinstance(value, torch.SymFloat):
                    self.scope[name] = _new_var(value)
                    continue
                self.scope[name] = copy = value.clone()
                # In the kernel's Python it is still ``value``: ``b is a``.
                state.record_ssa_copy(copy, (value,))
                state.named_copies[copy.untyped_storage()] = copy
                state.tracer_copies.add(copy.untyped_storage())

    @contextlib.contextmanager
    def _holding(self, values: Sequence[object], start: int = 0) -> Iterator[None]:
        """Walk the block with ``values[start:]`` read behind it (``_held``)."""
        self._held.append((values, start))
        try:
            yield
        finally:
            self._held.pop()

    @staticmethod
    def _live_behind(statement: ast.For | ast.If | ast.While) -> set[str]:
        live = HostFunction.current().live_behind
        if (
            statement not in live
            and isinstance(statement, ExtendedAST)
            and isinstance(statement._static_source, ast.stmt)
        ):
            return live.get(statement._static_source, set())
        return live.get(statement, set())

    def _lift_inputs(self, names: Iterable[str]) -> LiftGraphArgs:
        return LiftGraphArgs(
            {
                name: self.scope[name]
                for name in names
                if name in self.scope and self.should_become_arg(self.scope[name])
            }
        )

    def _collect_outputs(
        self,
        subgraph_scope: dict[str, object],
        writes: dict[str, int],
        include_new: bool = False,
    ) -> LiftGraphArgs:
        outputs = {
            k: v
            for k, v in subgraph_scope.items()
            if k in writes
            and (include_new or k in self.scope)
            and self.scope.get(k) is not v
            # Host tensors bound in the body (e.g. `for peer in peers`) stay static.
            and not (isinstance(v, torch.Tensor) and not self.should_become_arg(v))
        }
        # Each output gets its own variable, or the ``_phi`` merges after the
        # loop or branch would make the names one: an in-place method returns
        # its receiver (``result = acc.add_(1)`` binds both names to one
        # tensor), and a ``while`` body traces the tensors bound outside it,
        # which the loop's outputs are then tracked onto.
        claimed = [*self.scope.values()]
        for k, v in outputs.items():
            if isinstance(v, (torch.Tensor, torch.SymFloat)) and not isinstance(
                v, Tile
            ):
                if any(v is w for w in claimed):
                    outputs[k] = _new_var(v)
                claimed.append(v)
        return LiftGraphArgs(outputs)

    def _rebound(
        self, rw: ReadWrites, node: ast.If | ast.For | ast.While
    ) -> dict[str, int]:
        """The names ``rw``'s statements rebind: assigned ones and the tensors
        an in-place method mutates (``acc.add_(x)``), which ``make_fx`` rebinds
        to the in-place node's output, so a loop or branch must carry them out
        as it does an assigned value."""
        rebound = {**rw.method_writes, **rw.writes}
        if rw.static_writes:
            # Two arms often use the same induction variable. Carry only
            # targets that escape the subgraph, or a dead integer index
            # would need a runtime phi. A later trip can also read it.
            live = self._live_behind(node)
            if not isinstance(node, ast.If):
                live = live | Liveness().ahead(node.body, set())
                if isinstance(node, ast.While):
                    live = live | ReadWrites.from_ast(node.test).reads.keys()
            for name, count in rw.static_writes.items():
                if (
                    name not in live
                    and name not in rw.method_writes
                    and count == rw.writes[name]
                ):
                    rebound.pop(name)
        return rebound

    @staticmethod
    def _rw_names(rw: ReadWrites) -> tuple[str, ...]:
        ordered = dict.fromkeys(
            [
                *(name for name in rw.reads if name not in rw.augassign_reads),
                *rw.writes.keys(),
            ]
        )
        return tuple(ordered)

    def _record_tunable_integers(
        self, graph: torch.fx.Graph, tracer: proxy_tensor.PythonKeyTracer
    ) -> dict[torch.fx.Node, torch.fx.Node]:
        """Keep the source of a rounded tunable captured by a nested loop.

        The child has only an integer expression, and the parent's copy can
        disappear as dead. Check the parent's FX operands before that happens.
        SymPy alone cannot distinguish e from (e + 1e18) - 1e18. Return
        the parent nodes so a computation on several captures can check
        every operand even when only one needs an outer name.
        """
        # A direct declaration can be rounded in the parent itself, or
        # in a middle loop which reads a proven invariant copy.
        tunables = HostFunction.current().compiler_state.invariant_tunable_copies | {
            v._sympy_()
            for v in CompileEnvironment.current().tunable_values.values()
            if isinstance(v, torch.SymFloat)
        }
        if not tunables:
            return {}

        captures: dict[torch.fx.Node, torch.fx.Node] = {}
        for node in graph.find_nodes(
            op="call_function", target=_tracing_ops._get_symnode
        ):
            value = node.meta["val"]
            if (
                isinstance(value, torch.SymInt)
                and (expr := _traced_expr(value)) is not None
                and expr.free_symbols
                and (expr.free_symbols <= tunables or _captured_tunable_integer(value))
                and value in tracer.symnode_tracker
            ):
                (proxy,) = args_to_proxies(tracer, (value,))[0]
                assert isinstance(proxy, torch.fx.Proxy)
                captures[node] = proxy.node
                if expr.free_symbols <= tunables:
                    integer = scale_expression(proxy.node, tunable_floats=tunables)
                    if integer is not None:
                        node.meta[_tracing_ops.TUNABLE_INTEGER] = integer
        return captures

    def _trace_graph(
        self,
        inputs: LiftGraphArgs,
        build_fn: Callable[[WalkDeviceAST], tuple[object, LiftGraphArgs]],
        *,
        graph_info_cls: type[NodeArgsGraphInfo],
        copy_tensor_args: bool = True,
        loop_lengths: dict[str, Padding] | None = None,
        **graph_kwargs: object,
    ) -> tuple[int, LiftGraphArgs]:
        outputs_holder: LiftGraphArgs | None = None

        def runner(*args: object) -> object:
            nonlocal outputs_holder
            subgraph_walker = WalkDeviceAST(self.device_ir)
            subgraph_walker._aliased_counters = self._aliased_counters
            subgraph_walker.scope.update(self._static_scope())
            subgraph_walker.scope_origins.update(self.scope_origins)
            scope = inputs.replace_graph_args(args, copy_tensors=copy_tensor_args)
            if copy_tensor_args:
                # A body or an arm reads its inputs through copies.  A name
                # that the kernel's source binds at most once is not bound
                # again in the body: its copy holds the object that the name
                # holds outside, on every trip and in either arm.
                host_function = HostFunction.current()
                named_copies = host_function.compiler_state.named_copies
                invariant = host_function.compiler_state.invariant_tunable_copies
                for name, value in scope.items():
                    if (
                        isinstance(value, torch.SymFloat)
                        and host_function.binding_counts[name] == 1
                    ):
                        host_function.compiler_state.record_invariant_float(value)
                    if (
                        isinstance(value, torch.Tensor)
                        and value is not inputs.values[name]
                        and host_function.binding_counts[name] <= 1
                    ):
                        named_copies[value.untyped_storage()] = value
                    elif (
                        isinstance(value, torch.SymFloat)
                        and host_function.binding_counts[name] == 1
                        and (
                            isinstance(source := inputs.values[name], torch.SymFloat)
                            and source._sympy_() in invariant
                            or any(
                                source is t
                                and t._sympy_() not in host_function.expr_to_origin
                                for t in CompileEnvironment.current().tunable_values.values()
                            )
                        )
                    ):
                        # Compare by identity. An expression like (e + 1e18)
                        # - 1e18 has e's symbol but can have a different value.
                        invariant.add(value._sympy_())
            subgraph_walker.scope.update(scope)
            # A nested shape query runs before add_graph associates these
            # placeholders with their outer arguments. Keep the links only
            # while tracing the body, before loop updates are available.
            captured: list[torch.fx.Node] = []
            if CompileEnvironment.current().codegen_name == "triton":
                mode = proxy_tensor.get_proxy_mode()
                assert mode is not None
                for arg, outer in zip(args, inputs.get_graph_args(), strict=True):
                    if not isinstance(arg, torch.Tensor) or not isinstance(
                        outer, torch.Tensor
                    ):
                        continue
                    source = tracer.tensor_tracker.get(outer)
                    if isinstance(source, proxy_tensor._ProxyTensor):
                        placeholder = proxy_tensor.get_proxy_slot(
                            arg, mode.tracer
                        ).proxy.node
                        placeholder.meta["tracing_input"] = source.proxy.node
                        captured.append(placeholder)
                if loop_lengths:
                    for name, lengths in loop_lengths.items():
                        value = scope[name]
                        assert isinstance(value, torch.Tensor)
                        current = proxy_tensor.get_proxy_slot(
                            value, mode.tracer
                        ).proxy.node
                        current.meta["live_axes"] = lengths
            result, outputs_holder = build_fn(subgraph_walker)
            for placeholder in captured:
                placeholder.meta.pop("tracing_input", None)
            return result

        with self.disable_tracing() as tracer:
            graph = proxy_tensor.make_fx(
                runner, decomposition_table=_get_custom_decomp_table()
            )(*inputs.get_graph_args()).graph
            captures = self._record_tunable_integers(graph, tracer)
            node_args = inputs.get_node_args(tracer)
            if any(_tracing_ops.TUNABLE_INTEGER not in n.meta for n in captures):
                _reuse_outer_scalars(graph, inputs, node_args, captures)
            graph_id = self.device_ir.add_graph(
                graph,
                graph_info_cls=graph_info_cls,
                node_args=node_args,
                **graph_kwargs,
            )
        assert outputs_holder is not None
        return graph_id, outputs_holder

    def visit_Pass(self, node: ast.Pass) -> None:
        return None

    def visit_BinOp(self, node: ast.BinOp) -> object:
        left = self.visit(node.left)
        right = self.visit(node.right)
        # Special handling for Tile + offset: expand to tile.index + offset
        # and mark with metadata for indexing strategies to recognize
        if (
            isinstance(node.op, ast.Add)
            and isinstance(left, Tile)
            and isinstance(right, (int, torch.SymInt))
        ):
            # Implicitly expand to tile.index + offset
            left = hl.tile_index(left)
        return _eval_binary(node.op, left, right)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> object:
        length = (
            self._host_collection_length(node.operand)
            if isinstance(node.op, ast.Not)
            else None
        )
        if isinstance(node.op, ast.Not):
            operand = length if length is not None else self._visit_truth(node.operand)
            return self._trace_not(operand)
        return _eval_unary(node.op, self.visit(node.operand))

    @staticmethod
    def _trace_not(operand: object) -> object:
        """``not operand``, traced like ``and``/``or`` (visit_BoolOp) instead
        of decided with bool() at trace time (SymInt and SymFloat compare
        with zero in ``_eval_unary``).  A tensor holds one element here (type
        propagation rejects others) and is compared with zero first, since
        Triton's ``not`` only accepts int1 operands."""
        if isinstance(operand, torch.SymBool):
            return _tracing_ops._not(operand)
        if isinstance(operand, torch.Tensor):
            if operand.dtype != torch.bool:
                operand = operand != 0
            return _tracing_ops._not(operand)
        return _eval_unary(ast.Not(), operand)

    def visit_Compare(self, node: ast.Compare) -> object:
        lhs_node = node.left
        # Identity classification uses the existing input/capture provenance
        # guards, including unproved origins. It does not interpret contents.
        # Keep that path separate from equality or other value operations.
        visit_operand = (
            self._identity_operand
            if all(isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops)
            else self.visit
        )
        lhs = visit_operand(lhs_node)
        results = []
        for op, rhs_node in zip(node.ops, node.comparators, strict=True):
            rhs = visit_operand(rhs_node)
            if isinstance(op, (ast.Is, ast.IsNot)) and (
                type(lhs) is _GeneratorTuple or type(rhs) is _GeneratorTuple
            ):
                # A generator is itself and no other value.
                same = type(lhs) is _GeneratorTuple and lhs.same_generator(rhs)
                result = same if isinstance(op, ast.Is) else not same
            elif isinstance(op, (ast.Is, ast.IsNot)) and (
                type(lhs) in (tuple, list, dict) or type(rhs) in (tuple, list, dict)
            ):
                left_origin = self._value_origin(lhs_node)
                right_origin = self._value_origin(rhs_node)
                result = compare_container_identity(
                    op,
                    lhs,
                    left_origin if isinstance(left_origin, Origin) else None,
                    rhs,
                    right_origin if isinstance(right_origin, Origin) else None,
                    left_constructed=isinstance(
                        left_origin, (_SequenceOrigin, _MappingOrigin)
                    )
                    and left_origin.constructed,
                    right_constructed=isinstance(
                        right_origin, (_SequenceOrigin, _MappingOrigin)
                    )
                    and right_origin.constructed,
                    left_captured=isinstance(left_origin, _SequenceOrigin)
                    and left_origin.captured,
                    right_captured=isinstance(right_origin, _SequenceOrigin)
                    and right_origin.captured,
                )
            else:
                result = _eval_compare(op, lhs, rhs, device=True)
            results.append(result)
            assert isinstance(lhs_node, ExtendedAST)
            assert isinstance(rhs_node, ExtendedAST)
            left_type, right_type = lhs_node._type_info, rhs_node._type_info
            if (
                isinstance(op, (ast.Eq, ast.NotEq))
                and isinstance(left_type, SequenceType)
                and isinstance(right_type, SequenceType)
                and type(lhs) is type(rhs)
            ):
                self._guard_sequence_equality(
                    lhs, self._value_origin(lhs_node), rhs, self._value_origin(rhs_node)
                )
            if (
                isinstance(left_type, LiteralType)
                and isinstance(right_type, LiteralType)
                and (
                    isinstance(lhs, ConfigSpecFragment)
                    or isinstance(rhs, ConfigSpecFragment)
                )
            ):
                left_origin = self._value_origin(lhs_node)
                right_origin = self._value_origin(rhs_node)
                if isinstance(left_origin, Origin) and isinstance(right_origin, Origin):
                    guard_fragment_comparison(
                        op,
                        LiteralType(left_origin, lhs),
                        LiteralType(right_origin, rhs),
                        result,
                    )
            if not isinstance(result, _tracing_ops._symbolic_types) and not result:
                break
            lhs = rhs
            lhs_node = rhs_node
        return functools.reduce(_tracing_ops._and, results)

    def _guard_sequence_equality(
        self,
        left: object,
        left_origin: _StaticOrigin,
        right: object,
        right_origin: _StaticOrigin,
    ) -> None:
        if type(left) is _GeneratorTuple or type(right) is _GeneratorTuple:
            # Identity decides the comparison without reading the elements.
            return
        if isinstance(left, (tuple, list)) and isinstance(right, (tuple, list)):
            for index, (a, b) in enumerate(zip(left, right, strict=False)):
                self._guard_sequence_equality(
                    a,
                    _item_origin(left_origin, index),
                    b,
                    _item_origin(right_origin, index),
                )
        elif (
            isinstance(left_origin, Origin)
            and isinstance(right_origin, Origin)
            and (
                isinstance(left, ConfigSpecFragment)
                or isinstance(right, ConfigSpecFragment)
            )
        ):
            guard_fragment_comparison(
                ast.Eq(),
                LiteralType(left_origin, left),
                LiteralType(right_origin, right),
                _eval_compare(ast.Eq(), left, right),
            )

    def _visit_truth(self, node: ast.AST) -> object:
        """Visit an expression of which only the truth is used: the test of
        an ``if``, a ``while`` or a conditional expression, the operand of
        ``not`` and of ``bool()``, and the operands of an ``and`` / ``or`` in
        such a place (``_tracing_ops.truth_only`` says what that changes)."""
        self._truth_only = node
        return self.visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> object:
        truth_only = node is self._truth_only
        self._truth_only = None
        if isinstance(node.op, ast.And):
            combine_op = _tracing_ops._and
            early_exit = operator.not_
        else:
            assert isinstance(node.op, ast.Or)
            combine_op = _tracing_ops._or
            early_exit = operator.truth
        visit = self._visit_truth if truth_only else self.visit
        results = []
        for value in node.values:
            results.append(result := visit(value))
            if not isinstance(result, _tracing_ops._symbolic_types) and early_exit(
                result
            ):
                break
        if truth_only:
            with _tracing_ops.truth_only():
                return functools.reduce(combine_op, results)
        return functools.reduce(combine_op, results)

    @staticmethod
    @contextlib.contextmanager
    def disable_tracing() -> Iterator[proxy_tensor.PythonKeyTracer]:
        mode = proxy_tensor.get_proxy_mode()
        assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
        tracer = mode.tracer
        assert isinstance(tracer, proxy_tensor.PythonKeyTracer)
        with proxy_tensor.disable_proxy_modes_tracing():
            yield tracer

    @staticmethod
    def should_become_arg(value: object) -> bool:
        from ..language.distributed_ops import AsyncCopyDescriptor

        # Descriptor operations in a dynamic branch close over the descriptor
        # created by the surrounding graph. The lowering resolves that handle by
        # compiler ID, so it is a compile-time value rather than a branch input.
        if isinstance(value, AsyncCopyDescriptor):
            return False
        if isinstance(value, (Tile, int, float, bool, type(None), torch.SymInt)):
            return False
        if isinstance(value, torch.Tensor):
            if (
                origin := HostFunction.current().tensor_to_origin.get(value)
            ) is not None:
                return origin.is_device()
        return True

    @staticmethod
    def _simple_callee(func: ast.expr) -> bool:
        return isinstance(func, ast.Name) or (
            isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name)
        )

    def _extract_tile_range(
        self, for_node: ast.For, *, supports_step: bool
    ) -> tuple[object, object, object | None]:
        call_node = for_node.iter
        assert isinstance(call_node, ast.Call)
        func_node = call_node.func
        assert isinstance(func_node, ExtendedAST)
        func_type = func_node._type_info
        assert isinstance(func_type, CallableType)
        assert func_type.value in (hl.jagged_tile, hl.tile, hl.grid, builtins.range)
        if not self._simple_callee(func_node):
            self.visit(func_node)
        # A normal nested tile's size is resolved during type propagation
        # and can refer to a sibling that is no longer active. Reevaluate
        # it only on replay, including after source unrolling has removed
        # the original loop, or for ** expansion as before.
        replay = False
        if func_type.value is hl.tile and (
            len(call_node.args) > 2
            or call_node.keywords
            or any(isinstance(arg, ast.Starred) for arg in call_node.args)
        ):
            assert isinstance(call_node, ExtendedAST)
            site = call_node._static_source or call_node
            assert isinstance(site, ast.Call)
            replay = site in self.device_ir.traced_tiles or any(
                isinstance(parent, ast.For)
                and isinstance(parent.iter, ExtendedAST)
                and isinstance(parent.iter._type_info, SequenceType)
                for parent in ExtendedAST.current()
            )
            self.device_ir.traced_tiles.add(site)
        if (
            replay
            or func_type.value is hl.jagged_tile
            or any(keyword.arg is None for keyword in call_node.keywords)
        ):
            args, _ = self._visit_call_args(call_node)
            kwargs, _ = self._visit_call_keywords(call_node)
            callee = hl.grid if func_type.value is builtins.range else func_type.value
            assert is_api_func(callee)
            bound = bind_compiler_api_call(callee, args, kwargs)
            if callee is hl.jagged_tile:
                return None, bound.arguments["parent"], None
            from ..language.loops import _check_matching

            begin_or_end = bound.arguments["begin_or_end"]
            last = bound.arguments.get("end_or_none")
            if last is not None:
                _check_matching(begin_or_end, last)
            extent = begin_or_end if last is None else last
            if callee is hl.tile:
                assert isinstance(call_node, ExtendedAST)
                assert isinstance(call_node._type_info, IterType)
                axes = call_node._type_info.inner
                axes = axes.unpack() if isinstance(axes, SequenceType) else [axes]
                block_size = bound.arguments.get("block_size")
                if block_size is not None:
                    _check_matching(extent, block_size)
                sizes = (
                    [None] * len(axes)
                    if block_size is None
                    else (
                        list(block_size)
                        if isinstance(block_size, (list, tuple))
                        else [block_size]
                    )
                )
                sizes = Tile._tiles_to_sizes(sizes)
                env = CompileEnvironment.current()
                if len(sizes) != len(axes):
                    raise exc.TypeInferenceError(
                        "hl.tile() block_size rank changed during static unrolling"
                    )
                for axis, size in zip(axes, sizes, strict=True):
                    assert isinstance(axis, TileIndexType)
                    source = env.block_sizes[axis.block_id].block_size_source
                    if (
                        size is None
                        and not isinstance(source, FixedBlockSizeSource)
                        or isinstance(size, torch.SymInt)
                        and env.get_block_id(size) == axis.block_id
                        or isinstance(size, (int, torch.SymInt))
                        and isinstance(source, FixedBlockSizeSource)
                        and env.known_equal(source.value, size)
                    ):
                        continue
                    raise exc.TypeInferenceError(
                        "hl.tile() block_size changed during static unrolling"
                    )
            step = (
                Tile._tiles_to_sizes(bound.arguments.get("step"))
                if supports_step
                else None
            )
            if step is not None:
                _check_matching(extent, step)
                for part in step if isinstance(step, (list, tuple)) else (step,):
                    if isinstance(part, int) and part == 0:
                        raise exc.InvalidAPIUsage("range() arg 3 must not be zero")
                    if part is not None and not isinstance(part, (int, torch.SymInt)):
                        raise exc.InvalidAPIUsage(
                            "a nested hl.grid step must be an integer"
                        )
            if isinstance(step, tuple):
                step = list(step)
            if callee is hl.tile and last is None:
                return None, begin_or_end, step
            return (None, args[0], step) if len(args) == 1 else (args[0], args[1], step)
        args = call_node.args
        assert len(args) >= 1
        if len(args) == 1:
            begin = None
            end = self.visit(args[0])
            step = (
                next(
                    (
                        self.visit(keyword.value)
                        for keyword in call_node.keywords
                        if keyword.arg == "step"
                    ),
                    None,
                )
                if supports_step
                else None
            )
        else:
            begin = self.visit(args[0])
            end = self.visit(args[1])
            if end is None:
                # An end written as `None` is an end left out, as reference
                # mode and the binding branch above read it: the first
                # argument is the end and the begin is 0.
                begin, end = None, begin
            step = (
                self.visit(args[2])
                if supports_step and len(args) >= 3
                else next(
                    (
                        self.visit(keyword.value)
                        for keyword in call_node.keywords
                        if keyword.arg == "step"
                    ),
                    None,
                )
                if supports_step
                else None
            )
        return begin, end, step

    def _static_values(
        self, sequence_iter: ast.expr
    ) -> Iterator[tuple[int, object, _StaticOrigin]]:
        """Evaluate the iterable once and keep later elements live."""
        held = self.visit(sequence_iter)
        assert isinstance(held, (tuple, list))
        # A generator object is true even when it has no elements.
        if len(held):
            assert isinstance(sequence_iter, ExtendedAST)
            typed = sequence_iter._type_info
            if typed is not None and typed.iterates_nothing():
                raise exc.TypeInferenceError(
                    f"Iteration over {typed!s} is not supported: it has no "
                    "elements where the kernel is typed, and "
                    f"{len(held)} where the loop is unrolled"
                )

        # A view's FX proxy names the version of the base at view creation.
        # Replay just the view on an updated base, never its source expression.
        for value in pytree.tree_leaves(held):
            if (
                isinstance(value, torch.Tensor)
                and not isinstance(value, Tile)
                and value._base is not None
                and not value.is_inference()
            ):
                self._held_views.setdefault(value, value._version)
        for index, value in enumerate(held):
            with self._holding(held, index + 1):
                yield index, value, self._index_origin(sequence_iter, index)

    def _handle_tuple_unrolling(self, node: ast.For) -> None:
        for index, value, origin in self._static_values(node.iter):
            step = static_step(node, index)
            self._assign(step.target, value, origin)
            self._body(step.body)

    def visit_For(self, node: ast.For) -> None:
        assert isinstance(node, ExtendedAST)
        if node.orelse:
            # There is no `else` block for a loop over a sequence or a range
            # in device code.  Refused here and not in type propagation,
            # which also types the branches that this walk never reaches.
            raise exc.StatementNotSupported("for ... else ... in device code")
        assert isinstance(node.iter, ExtendedAST)
        iter_type = node.iter._type_info

        # Check if we're iterating directly over a sequence (tuple unrolling)
        if isinstance(iter_type, SequenceType):
            self._handle_tuple_unrolling(node)
            return

        # Special handling for variables that might contain sequences from list comprehensions
        if isinstance(node.iter, ast.Name) and node.iter.id in self.scope:
            scope_value = self.scope[node.iter.id]
            if isinstance(scope_value, (tuple, list)):
                # This is a sequence in the scope, we should try to unroll it
                # even if the type info doesn't indicate it's a SequenceType
                self._handle_tuple_unrolling(node)
                return

        if not isinstance(iter_type, IterType):
            raise exc.InvalidDeviceForLoop(iter_type)
        inner_type: TypeInfo = iter_type.inner
        if node._loop_type == LoopType.GRID:
            self._assign(node.target, inner_type.proxy())
            self._body(node.body)
        elif node._loop_type == LoopType.DEVICE:
            supports_step = False
            if isinstance(inner_type, SequenceType):
                supports_step = all(
                    isinstance(value, GridIndexType) for value in inner_type.unpack()
                )
            else:
                supports_step = isinstance(inner_type, GridIndexType)
            begin, end, step = specialize_quotient(
                self._extract_tile_range(node, supports_step=supports_step)
            )
            # The callee and bounds execute once, before the loop reads
            # any inputs. Only the body contributes loop-carried writes.
            rw = ReadWrites.from_list(node.body)
            # Keep the capture order of ordinary loops, including their
            # bounds. CuTe KV attention identifies the start and end
            # among the inputs of the traced body.
            names = self._rw_names(ReadWrites.from_ast(node))
            rebound = self._rebound(rw, node)
            self._start_apart(rebound, {*names, *self._live_behind(node)})
            inputs = self._lift_inputs(names)
            if isinstance(inner_type, SequenceType):
                iter_vars = inner_type.unpack()
                # The loop node takes its bounds and steps as lists, and a
                # ``torch.Size`` or another tuple a loop may be written
                # with is not a list.
                begin, end, step = (
                    [*bound] if isinstance(bound, tuple) else bound
                    for bound in (begin, end, step)
                )
                if begin is None:
                    begin = [0] * len(iter_vars)
                if step is None:
                    step = [None] * len(iter_vars)
            else:
                if isinstance(inner_type, JaggedTileIndexType):
                    # hl.jagged_tile takes an N-D parent tensor, not a scalar bound.
                    assert isinstance(end, torch.Tensor)
                    jagged_parent = end

                    inputs.set_jagged_parent(
                        jagged_parent,
                        (self.scope.get(name) for name in rebound),
                    )

                    # Flatten so the global max becomes a single-axis reduction —
                    # Inductor only supports one reduction dim per buffer.
                    end = torch.amax(jagged_parent.reshape(-1))

                iter_vars = [inner_type]
                begin = [0] if begin is None else [begin]
                end = [end]
                step = [step]
            assert all(isinstance(x, (TileIndexType, GridIndexType)) for x in iter_vars)

            def build_subgraph(
                subgraph_walker: WalkDeviceAST,
            ) -> tuple[list[object], LiftGraphArgs]:
                subgraph_walker._assign(node.target, inner_type.proxy())
                subgraph_walker._body(node.body)
                loop_outputs = self._collect_outputs(subgraph_walker.scope, rebound)
                return loop_outputs.get_graph_args(), loop_outputs

            block_ids: list[int] = []
            for var in iter_vars:
                assert isinstance(var, (TileIndexType, GridIndexType))
                block_ids.append(var.block_id)
            # One entry per dim: type propagation takes no single number
            # for a loop of several dims.
            assert isinstance(begin, list)
            assert isinstance(step, list)
            for block_id, begin_value, step_value in zip(
                block_ids, begin, step, strict=True
            ):
                if (
                    not isinstance(begin_value, int)
                    or begin_value != 0
                    or step_value not in (None, 1)
                ):
                    self.device_ir.noncanonical_task_origin_block_ids.add(block_id)

            lengths = self._loop_lengths(node)
            graph_idx, outputs = self._trace_graph(
                inputs,
                build_subgraph,
                loop_lengths=lengths,
                graph_info_cls=ForLoopGraphInfo,
                block_ids=block_ids,
            )
            if all(s is None for s in step):
                args = (
                    graph_idx,
                    begin,
                    end,
                    inputs.get_graph_args(),
                )
                loop_target = _tracing_ops._for_loop
            else:
                args = (
                    graph_idx,
                    begin,
                    end,
                    inputs.get_graph_args(),
                    step,
                )
                loop_target = _tracing_ops._for_loop_step
            mode = proxy_tensor.get_proxy_mode()
            assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
            tracer = mode.tracer
            proxy_out = tracer.create_proxy(
                "call_function",
                loop_target,
                # pyrefly: ignore [bad-argument-type]
                *args_to_proxies(tracer, args),
            )
            proxy_tensor.track_tensor_tree(
                outputs.get_graph_args(),
                proxy_out,
                constant=None,
                tracer=tracer,
            )
            for name, value in outputs.unflatten().items():
                if isinstance(value, Tile):
                    continue
                if name in self.scope:
                    self.scope[name] = self._merge(name, self.scope[name], value)
                else:
                    self.scope[name] = value
            if lengths:
                self._join_lengths(proxy_out.node, lengths)
        else:
            raise AssertionError(f"Unexpected loop type {node._loop_type}")

    def visit_While(self, node: ast.While) -> None:
        if node.orelse:
            raise exc.StatementNotSupported("while ... else ...")

        if isinstance(node, ExtendedAST) and node._counted_while_trips is not None:
            for index in range(node._counted_while_trips):
                self._body(static_step(node, index).body)
            return

        test_rw = ReadWrites.from_ast(node.test)
        body_rw = ReadWrites.from_list(node.body)
        # A functional counter update rebinds just the loop variable.
        # Give its phi a separate input after earlier in-place updates
        # have reached all aliases of the initial tensor.
        counter_aliases: dict[str, list[str]] = {}
        if self._aliased_counters:
            for name in test_rw.reads.keys() & body_rw.writes.keys():
                value = self.scope.get(name)
                if not self._is_counter(value):
                    continue
                if name not in body_rw.augassign_reads:
                    self.scope[name] = initial = _new_var(value)
                    mode = proxy_tensor.get_proxy_mode()
                    assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
                    slot = proxy_tensor.get_proxy_slot(initial, mode.tracer)
                    slot.proxy.node.meta["counter_input"] = True
                    # Keep tracking the result, but let the conditional
                    # binding decide which earlier aliases it still has.
                    counter_aliases[name] = []
                else:
                    counter_aliases[name] = [
                        key
                        for key, alias in self.scope.items()
                        if alias is value
                        and (
                            key not in body_rw.writes
                            or key in body_rw.augassign_reads
                            and body_rw.writes[key] == 1
                        )
                    ]
        names = tuple(
            dict.fromkeys((*self._rw_names(test_rw), *self._rw_names(body_rw)))
        )

        rebound = self._rebound(body_rw, node)
        read = {*names, *self._live_behind(node)}
        # The trace of the body copies floats, but not tensors (see below).
        floats = [n for n in rebound if isinstance(self.scope.get(n), torch.SymFloat)]
        self._start_apart(floats, read)
        inputs = self._lift_inputs(names)

        def build_condition(
            subgraph_walker: WalkDeviceAST,
        ) -> tuple[list[object], LiftGraphArgs]:
            result = subgraph_walker._visit_truth(node.test)
            return [result], LiftGraphArgs({})

        lengths = self._loop_lengths(node)
        cond_graph_id, _ = self._trace_graph(
            inputs,
            build_condition,
            loop_lengths=lengths,
            graph_info_cls=WhileConditionGraphInfo,
            copy_tensor_args=False,
        )

        def build_body(
            subgraph_walker: WalkDeviceAST,
        ) -> tuple[list[object], LiftGraphArgs]:
            subgraph_walker._body(node.body)
            # The body traces the loop's own tensors, not copies, so a tensor an
            # in-place method mutated (``acc.add_(x)``) is still the object
            # bound outside the loop: give it a fresh variable to carry out.
            for name in rebound:
                value = subgraph_walker.scope.get(name)
                if (
                    isinstance(value, torch.Tensor)
                    and (name in body_rw.method_writes or self._is_counter(value))
                    and value is self.scope.get(name)
                    and self.should_become_arg(value)
                ):
                    subgraph_walker.scope[name] = _new_var(value)
            loop_outputs = self._collect_outputs(subgraph_walker.scope, rebound)
            return loop_outputs.get_graph_args(), loop_outputs

        body_graph_id, outputs = self._trace_graph(
            inputs,
            build_body,
            loop_lengths=lengths,
            graph_info_cls=WhileLoopGraphInfo,
            cond_graph_id=cond_graph_id,
            copy_tensor_args=False,
        )
        # The condition and the body are traced with the tensors from ahead of the
        # loop: they may ask ``b is a`` or update ``b`` in place, which ``a`` sees.
        # So the loop gets its copies behind the trace.  The graphs do not tell
        # which name of a tensor a statement read, so a name that the loop reads
        # gets one only if it reads the tensor by no other name (KNOWN_GAPS.md,
        # second-holder-reads-the-rebound-value).
        used = Liveness().ahead(node.body, {*outputs.values}) | test_rw.reads.keys()

        def readers(value: object) -> list[str]:
            return [
                name
                for name, held in inputs.values.items()
                if name in used and any(value is v for v in pytree.tree_leaves(held))
            ]

        merged = [
            name
            for name in outputs.values
            if name not in used or readers(self.scope.get(name)) == [name]
        ]
        self._start_apart(merged, read)
        # What the graphs read of a tensor is what its reader holds now.
        for index in inputs.graph_indices:
            value = inputs.flat_values[index]
            for name in readers(value):
                if inputs.values[name] is value:
                    inputs.flat_values[index] = self.scope[name]

        args = (
            cond_graph_id,
            body_graph_id,
            inputs.get_graph_args(),
            None,
        )
        mode = proxy_tensor.get_proxy_mode()
        assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
        tracer = mode.tracer
        for graph_id in (cond_graph_id, body_graph_id):
            graph = cast("NodeArgsGraphInfo", self.device_ir.graphs[graph_id])
            graph.node_args = inputs.get_node_args(tracer)
        proxy_out = tracer.create_proxy(
            "call_function",
            _tracing_ops._while_loop,
            # pyrefly: ignore [bad-argument-type]
            *args_to_proxies(tracer, args),
        )
        proxy_tensor.track_tensor_tree(
            outputs.get_graph_args(),
            proxy_out,
            constant=None,
            tracer=tracer,
        )

        for name, value in outputs.unflatten().items():
            if isinstance(value, Tile):
                continue
            if name in self.scope:
                self.scope[name] = self._merge(name, self.scope[name], value)
            else:
                self.scope[name] = value
        for name, aliases in counter_aliases.items():
            counter = self.scope[name]
            assert isinstance(counter, torch.Tensor)
            self._aliased_counters[counter.untyped_storage()] = counter
            for alias in aliases:
                self.scope[alias] = counter
        if lengths:
            self._join_lengths(proxy_out.node, lengths)

    def visit_If(self, node: ast.If) -> object:
        test = node.test
        if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
            length = self._host_collection_length(test.operand)
            operand = length if length is not None else self._visit_truth(test.operand)
            if isinstance(operand, torch.Tensor) and tensor_may_have_many_elements(
                operand
            ):
                # ``if not t:`` is ``if t:`` with the branches swapped, so a
                # tensor predicate stays one (predicate_is_tensor).
                self._create_if_subgraph(node, operand, node.orelse, node.body)
                return
            test_proxy = self._trace_not(operand)
        else:
            length = self._host_collection_length(test)
            test_proxy = length if length is not None else self._visit_truth(test)
        if not isinstance(test_proxy, _tracing_ops._symbolic_types):
            body = node.body if test_proxy else node.orelse
            if body:
                self._body(body)
            return
        self._create_if_subgraph(node, test_proxy, node.body, node.orelse)

    def visit_IfExp(self, node: ast.IfExp) -> object:
        length = self._host_collection_length(node.test)
        test_proxy = length if length is not None else self._visit_truth(node.test)
        if isinstance(test_proxy, _tracing_ops._symbolic_types):
            raise exc.StatementNotSupported("dynamic conditional expression")
        return self.visit(node.body if test_proxy else node.orelse)

    def _create_if_subgraph(
        self,
        node: ast.If,
        test_proxy: object,
        body: list[ast.stmt],
        orelse: list[ast.stmt],
    ) -> int:
        # Track whether the predicate is a tensor with numel > 1
        predicate_is_tensor = (
            isinstance(test_proxy, torch.Tensor) and math.prod(test_proxy.shape) > 1
        )

        if_branch_rw: ReadWrites = ReadWrites.from_list(body)
        else_branch_rw: ReadWrites = ReadWrites.from_list(orelse)

        if_branch_inputs = self._lift_inputs(self._rw_names(if_branch_rw))
        else_branch_inputs = self._lift_inputs(self._rw_names(else_branch_rw))

        def build_body(
            subgraph_walker: WalkDeviceAST,
            stmts: list[ast.stmt],
            rw: ReadWrites,
            other: ReadWrites,
        ) -> tuple[list[object], LiftGraphArgs]:
            subgraph_walker._body(stmts)
            # A name new to this branch that the other one does not bind is
            # gone after the branch (no ``_phi``): no output, so no value of
            # the branch escapes through it. (``other``'s names include those
            # bound only in its nested statements: such a name keeps its
            # output, as before.)
            joined = self._rebound(other, node)
            outputs_local = self._collect_outputs(
                subgraph_walker.scope,
                {
                    name: count
                    for name, count in self._rebound(rw, node).items()
                    if name in self.scope or name in joined
                },
                include_new=True,
            )
            return outputs_local.get_graph_args(), outputs_local

        else_graph_idx, else_outputs = self._trace_graph(
            else_branch_inputs,
            functools.partial(
                build_body, stmts=orelse, rw=else_branch_rw, other=if_branch_rw
            ),
            graph_info_cls=ElseGraphInfo,
        )

        if_graph_idx, if_outputs = self._trace_graph(
            if_branch_inputs,
            functools.partial(
                build_body, stmts=body, rw=if_branch_rw, other=else_branch_rw
            ),
            graph_info_cls=IfGraphInfo,
            predicate_is_tensor=predicate_is_tensor,
            else_branch=else_graph_idx,
        )
        if_graph = cast("IfGraphInfo", self.device_ir.graphs[if_graph_idx])
        # The arm that does not assign a name merges the name's argument.  A name
        # that both arms assign takes nothing from ahead of the branch.
        both_arms = if_outputs.values.keys() & else_outputs.values.keys()
        one_arm = [
            name
            for name in (*if_outputs.values, *else_outputs.values)
            if name not in both_arms
        ]
        read = {*one_arm} | (self._live_behind(node) - both_arms)
        self._start_apart(one_arm, read)
        if_branch_inputs = self._lift_inputs(self._rw_names(if_branch_rw))
        else_branch_inputs = self._lift_inputs(self._rw_names(else_branch_rw))

        if_arg_values = if_branch_inputs.get_graph_args()
        else_arg_values = else_branch_inputs.get_graph_args()
        if_graph.if_arg_names = if_branch_inputs.get_graph_arg_names()
        if_graph.else_arg_names = else_branch_inputs.get_graph_arg_names()

        args = (
            test_proxy,
            if_graph_idx,
            else_graph_idx,
            if_arg_values,
            else_arg_values,
        )
        mode = proxy_tensor.get_proxy_mode()
        assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
        tracer = mode.tracer
        if_graph.node_args = if_branch_inputs.get_node_args(tracer)
        else_graph = cast("ElseGraphInfo", self.device_ir.graphs[else_graph_idx])
        else_graph.node_args = else_branch_inputs.get_node_args(tracer)
        proxy_out = tracer.create_proxy(
            "call_function",
            _tracing_ops._if,
            # pyrefly: ignore [bad-argument-type]
            *args_to_proxies(tracer, args),
        )

        if_output_values = if_outputs.values
        else_output_values = else_outputs.values

        common_output_names = [n for n in if_output_values if n in else_output_values]
        if_nonlocal_outputs_names = [
            name
            for name in if_output_values
            if name not in common_output_names and name in self.scope
        ]
        else_nonlocal_output_names = [
            name
            for name in else_output_values
            if name not in common_output_names and name in self.scope
        ]

        if_common_outputs = [if_output_values[name] for name in common_output_names]
        if_nonlocal_outputs = [
            if_output_values[name] for name in if_nonlocal_outputs_names
        ]
        if_unmodified_nonlocal_outputs = [
            self.scope[name] for name in else_nonlocal_output_names
        ]
        else_common_outputs = [else_output_values[name] for name in common_output_names]
        else_unmodified_nonlocal_outputs = [
            self.scope[name] for name in if_nonlocal_outputs_names
        ]
        else_nonlocal_outputs = [
            else_output_values[name] for name in else_nonlocal_output_names
        ]
        proxy_tensor.track_tensor_tree(
            if_common_outputs
            + if_nonlocal_outputs
            + if_unmodified_nonlocal_outputs
            + else_common_outputs
            + else_unmodified_nonlocal_outputs
            + else_nonlocal_outputs,
            proxy_out,
            constant=None,
            tracer=tracer,
        )

        # branches_outputs:  [(if_out_0, else_out_0), (if_out_1, else_out_1), ...]
        # where each output is either an index if the graph's output values,
        # or a name of a nonlocal variable which the opposite branch writes to.
        # Ordering: common -> if-only-nonlocal -> else-only-nonlocal,
        # (i.e. same as ordering of values in track_tensor_tree above)
        if_graph.branches_outputs = []
        if_graph.output_variables = [
            *common_output_names,
            *if_nonlocal_outputs_names,
            *else_nonlocal_output_names,
        ]

        def get_output_idx(name: str, outputs: LiftGraphArgs) -> int:
            # A branch graph returns only its graph outputs
            # (``get_graph_args``), not every value the branch assigns.
            value = outputs.values[name]
            return next(
                i for i, arg in enumerate(outputs.get_graph_args()) if arg is value
            )

        for name in common_output_names:
            if_value = if_output_values[name]
            else_value = else_output_values[name]
            self.scope[name] = self._merge(name, if_value, else_value)
            if_output_index = get_output_idx(name, if_outputs)
            else_output_index = get_output_idx(name, else_outputs)
            if_graph.branches_outputs.append((if_output_index, else_output_index))

        for name in if_nonlocal_outputs_names:
            self.scope[name] = self._merge(
                name, self.scope[name], if_output_values[name]
            )
            if_output_index = get_output_idx(name, if_outputs)
            if_graph.branches_outputs.append((if_output_index, name))

        for name in else_nonlocal_output_names:
            self.scope[name] = self._merge(
                name, self.scope[name], else_output_values[name]
            )
            else_output_index = get_output_idx(name, else_outputs)
            if_graph.branches_outputs.append((name, else_output_index))

        env = CompileEnvironment.current()
        if env.has_padded_factories:
            self._join_lengths(proxy_out.node, dict.fromkeys(if_graph.output_variables))
        return if_graph_idx

    def _loop_lengths(self, node: ast.For | ast.While) -> dict[str, Padding]:
        """Give a changing axis its own symbol before tracing any reads."""
        from .indexing_strategy import LiveLength
        from .indexing_strategy import padding_lengths

        result: dict[str, Padding] = {}
        axes = CompileEnvironment.current().loop_length_axes.get(node)
        if not axes:
            return result
        mode = proxy_tensor.get_proxy_mode()
        assert mode is not None
        for name, changed in axes.items():
            value = self.scope.get(name)
            if not isinstance(value, torch.Tensor):
                continue
            slot = mode.tracer.tensor_tracker.get(value)
            if not isinstance(slot, proxy_tensor._ProxyTensor):
                continue
            initial = padding_lengths(slot.proxy.node) or (None,) * value.ndim
            result[name] = tuple(
                LiveLength.new(width)
                if i in changed and isinstance(width, int)
                else initial[i]
                for i, width in enumerate(value.shape)
            )
        return result

    def _join_lengths(
        self, control: torch.fx.Node, carried: Mapping[str, Padding | None]
    ) -> None:
        """Share one length for identical branch choices, including when
        several merged tensors subsequently feed the same operation."""
        from .indexing_strategy import LiveLength
        from .indexing_strategy import PaddingMemo
        from .indexing_strategy import _merged_dims

        mode = proxy_tensor.get_proxy_mode()
        assert mode is not None
        choices: dict[tuple[int | LiveLength, int | LiveLength], LiveLength] = {}
        memo = PaddingMemo()
        for name, held in carried.items():
            value = self.scope[name]
            if not isinstance(value, torch.Tensor) or not any(
                isinstance(width, int) and width > 1 for width in value.shape
            ):
                continue
            phi = proxy_tensor.get_proxy_slot(value, mode.tracer).proxy.node
            if phi.target is not _tracing_ops._phi:
                continue
            left, right = phi.args
            if held is None:
                # The if returns all then results before all else results,
                # regardless of the order of the operands of the phi.
                assert isinstance(left, torch.fx.Node) and isinstance(
                    right, torch.fx.Node
                )
                lhs, rhs = left.args[1], right.args[1]
                assert isinstance(lhs, int) and isinstance(rhs, int)
                if lhs > rhs:
                    left, right = right, left
            before = _merged_dims(left, True, memo) or (None,) * value.ndim
            after = _merged_dims(right, True, memo) or (None,) * value.ndim
            dims = list(before)
            for i, width in enumerate(value.shape):
                if not isinstance(width, int):
                    continue
                a, b = before[i] or width, after[i] or width
                if held is not None:
                    length = held[i]
                    if not isinstance(length, LiveLength) or length == a:
                        continue
                elif a != b:
                    if (a, b) not in choices:
                        choices[a, b] = LiveLength.new(width)
                    length = choices[a, b]
                else:
                    continue
                control.meta.setdefault("length_changes", {})[length] = (a, b)
                if isinstance(a, int) and isinstance(b, int):
                    CompileEnvironment.current().logical_choices[length.expr] = (a, b)
                dims[i] = length
            if any(isinstance(n, LiveLength) for n in dims):
                phi.meta["live_axes"] = tuple(dims)

    @staticmethod
    def _merge(name: str, lhs: object, rhs: object) -> object:
        """The value of ``name`` after a loop or branch that leaves it
        ``lhs`` on one path and ``rhs`` on the other."""
        try:
            result = _tracing_ops._phi(lhs, rhs)
        except Exception as e:
            raise exc.CantCombineTypesInControlFlow(
                name, lhs, rhs, hint=_merge_hint(lhs, rhs)
            ) from e
        if isinstance(result, torch.SymFloat):
            assert isinstance(lhs, torch.SymFloat) and isinstance(rhs, torch.SymFloat)
            record_float_join(lhs, rhs, result)
        return result

    def _identity_operand(self, node: ast.AST) -> object:
        if isinstance(node, ast.Name) and node.id not in self.scope:
            assert isinstance(node, ExtendedAST)
            info = node._type_info
            if (
                type(info) in (SequenceType, DictType)
                and isinstance(info, CollectionType)
                and info.origin.is_host()
            ):
                return info.tree_map(lambda item: item.proxy())
        return self._named_tensor(self.visit(node))

    def _named_tensor(self, value: object) -> object:
        """The tensor that ``value`` names, else ``value``.

        ``w = y`` binds ``w`` to an SSA copy of ``y`` (``_new_var``): another
        object, with a dense layout of its own.  What Python decides from the
        object while the kernel is traced (``w is y``, ``w.stride(0)``) is
        asked of the tensor that the copy names, where the source binds
        ``w`` once and ``y`` at most once (``CompilerState.named_tensor``).
        """
        if isinstance(value, torch.Tensor) and not isinstance(value, Tile):
            return HostFunction.current().compiler_state.named_tensor(value)
        return value

    def _host_collection_length(self, node: ast.AST) -> int | torch.SymInt | None:
        if not isinstance(node, ast.Name) or node.id in self.scope:
            return None
        assert isinstance(node, ExtendedAST)
        info = node._type_info
        if (
            type(info) not in (SequenceType, DictType)
            or not isinstance(info, CollectionType)
            or not info.contains_approximate_contents()
            or not info.length_projection_safe
            or not info.origin.is_host()
        ):
            return None
        if info.contents_exact:
            # Type propagation folds truth from the outer collection alone;
            # approximate children must not turn that into a dynamic branch.
            assert isinstance(info.element_types, (list, tuple, dict))
            return len(info.element_types)
        # Read the named host value already produced by the original code.
        # Do not rerun its comprehension or an arbitrary producing helper.
        value = CompileEnvironment.current().create_unbacked_symint()
        HostFunction.current().expr_to_origin[value._sympy_()] = SymbolOrigin(
            CollectionLengthOrigin(NameOrigin(node.id))
        )
        return value

    def visit_Name(self, node: ast.Name) -> object:
        if node.id in self.scope:
            value = self.scope[node.id]
            if (
                self._aliased_counters
                and isinstance(value, torch.Tensor)
                and (base := self._counter_view_base(value)) is not None
            ):
                # Inference tensors have no version counter. Refresh the
                # view's proxy from the current scalar, keeping its identity.
                mode = proxy_tensor.get_proxy_mode()
                assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
                view = base.view(value.shape)
                proxy = proxy_tensor.get_proxy_slot(view, mode.tracer).proxy
                proxy_tensor.track_tensor_tree(
                    value, proxy, constant=None, tracer=mode.tracer
                )
                return value
            if (
                self._held_views
                and isinstance(value, torch.Tensor)
                and value in self._held_views
                and self._held_views[value] != value._version
            ):
                assert value._base is not None
                value = cast("_TensorView", value)._view_func(value._base)
                self._held_views[value] = value._version
                self.scope[node.id] = value
            return value
        assert isinstance(node, ExtendedAST)
        type_info = node._type_info
        if type_info is None:
            raise _not_typed(f"Reading {node.id!r}")
        if isinstance(type_info, (TileIndexType, SequenceType)):
            # A sibling loop's block size belongs to its declaration.
            # A multidimensional target first selects the tile (ij[0]).
            # Let visit_Subscript resolve the actual index on each replay.
            active = ExtendedAST.current()
            parent = active[-2] if len(active) > 1 else None
            tile = type_info
            if (
                isinstance(type_info, SequenceType)
                and isinstance(parent, ast.Subscript)
                and parent.value is node
                and isinstance(parent._type_info, TileIndexType)
            ):
                tile = parent._type_info
                parent = active[-3] if len(active) > 2 else None
            if isinstance(tile, TileIndexType) and (
                isinstance(parent, ast.Attribute)
                and parent.attr == "block_size"
                or isinstance(parent, ast.Call)
                and isinstance(parent.func, ExtendedAST)
                and isinstance(parent.func._type_info, CallableType)
                and parent.func._type_info.value is hl.tile_block_size
            ):
                return type_info.proxy()
        # The root target was typed at host depth but its coordinates
        # are only defined in the program that produced them.
        if type_info.origin.is_device() or type_info.contains_type(
            (TileIndexType, GridIndexType)
        ):
            raise exc.CrossRootDeviceValue(node.id)
        if isinstance(type_info, NestedFunctionType):
            # A helper can be held under another name or in a display.
            # The call site supplies the typed body when it is invoked.
            return type_info
        try:
            return type_info.proxy()
        except NotImplementedError:
            if (
                isinstance(type_info, (SequenceType, DictType))
                and not type_info.contains_approximate_contents()
                and type_info.contains_type(NestedFunctionType)
            ):
                return type_info.tree_map(
                    lambda item: (
                        item if isinstance(item, NestedFunctionType) else item.proxy()
                    )
                )
            raise exc.CantReadOnDevice(type_info) from None

    def _subscript_slice_proxy(self, slice_node: ast.AST) -> list[object]:
        assert isinstance(slice_node, ExtendedAST)
        result = self.visit(slice_node)
        if isinstance(result, (list, tuple)):
            return [*result]
        return [result]

    def visit_Tuple(self, node: ast.Tuple) -> tuple[object, ...]:
        values = tuple([self.visit(x) for x in node.elts])
        if (
            self.tuple_constants is not None
            and (constant := self.tuple_constants.resolve(node, values)) is not None
        ):
            self.expression_origins[node] = self._constant_tuple_origin(constant)
            return constant
        self.expression_origins[node] = _SequenceOrigin(
            [self._value_origin(x) for x in node.elts], constructed=True
        )
        return values

    @staticmethod
    def _constant_tuple_origin(value: tuple[object, ...]) -> _SequenceOrigin:
        return _SequenceOrigin(
            [
                WalkDeviceAST._constant_tuple_origin(item)
                if type(item) is tuple
                else None
                for item in value
            ],
            captured=True,
        )

    def visit_List(self, node: ast.List) -> list[object]:
        values: list[object] = [self.visit(x) for x in node.elts]
        self.expression_origins[node] = _SequenceOrigin(
            [self._value_origin(x) for x in node.elts], constructed=True
        )
        return values

    def _visit_comprehension(
        self, node: ast.ListComp | ast.GeneratorExp | ast.DictComp, name: str
    ) -> Iterator[object]:
        if len(node.generators) != 1 or node.generators[0].ifs:
            raise exc.StatementNotSupported(f"Complex {name}s are not supported")
        generator = node.generators[0]
        assert isinstance(generator.iter, ExtendedAST)
        if not isinstance(generator.iter._type_info, SequenceType):
            raise exc.StatementNotSupported(
                f"{name.capitalize()}s over non-sequence types are not supported"
            )

        origins: list[_StaticOrigin] = []
        entries: dict[object, _StaticOrigin] = {}
        self.expression_origins[node] = (
            _MappingOrigin(entries, constructed=True)
            if isinstance(node, ast.DictComp)
            else _SequenceOrigin(origins, constructed=True)
        )
        # Only the iteration target belongs to the comprehension. Keep
        # assignment expressions in the scope that contains it.
        private = target_names(generator.target)
        for index, value, origin in self._static_values(generator.iter):
            step = static_step(node, index)
            saved = {k: self.scope[k] for k in private if k in self.scope}
            paths = {
                k: self.scope_origins[k] for k in private if k in self.scope_origins
            }
            try:
                self._assign(step.generators[0].target, value, origin)
                if isinstance(step, ast.DictComp):
                    key = self.visit(step.key)
                    result = (key, self.visit(step.value))
                    entries[key] = self._value_origin(step.value)
                else:
                    result = self.visit(step.elt)
                    origins.append(self._value_origin(step.elt))
                    if isinstance(result, torch.SymInt) and not free_unbacked_symbols(
                        result
                    ):
                        with contextlib.suppress(ValueError, TypeError):
                            result = int(result)
            finally:
                for k in private:
                    self.scope.pop(k, None)
                    self.scope_origins.pop(k, None)
                self.scope.update(saved)
                self.scope_origins.update(paths)
            yield result

    def visit_ListComp(self, node: ast.ListComp) -> list[object]:
        return list(self._visit_comprehension(node, "list comprehension"))

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> _GeneratorTuple:
        return _GeneratorTuple(self._visit_comprehension(node, "generator expression"))

    def visit_DictComp(self, node: ast.DictComp) -> dict[object, object]:
        pairs = self._visit_comprehension(node, "dict comprehension")
        return dict(cast("Iterator[tuple[object, object]]", pairs))

    def visit_Dict(self, node: ast.Dict) -> dict[object, object]:
        result: dict[object, object] = {}
        origins: dict[object, _StaticOrigin] = {}
        for key_expr, value_expr in zip(node.keys, node.values, strict=True):
            if key_expr is None:
                mapping = self.visit(value_expr)
                if not isinstance(mapping, dict):
                    raise exc.TypeInferenceError(
                        "dictionary expansion requires a mapping"
                    )
                for key, value in mapping.items():
                    result[key] = value
                    origins[key] = self._index_origin(value_expr, key)
            else:
                key = self.visit(key_expr)
                result[key] = self.visit(value_expr)
                origins[key] = self._value_origin(value_expr)
        self.expression_origins[node] = _MappingOrigin(origins, constructed=True)
        return result

    def visit_Slice(self, node: ast.Slice) -> slice | torch.Tensor | torch.SymInt:
        if node.lower is None:
            lower = None
        else:
            lower = self.visit(node.lower)
        if node.upper is None:
            upper = None
        else:
            upper = self.visit(node.upper)
        if node.step is None:
            step = None
        else:
            step = self.visit(node.step)

        # A fully-bounded unit-step slice becomes hl.arange so FX can trace
        # dynamic bounds.  Static bounds don't need that and stay a real slice.
        if step not in (None, 1) or lower is None or upper is None:
            return slice(lower, upper, step)

        if (tile := tile_spanned_by_slice(lower, upper)) is not None:
            # ``tile.begin:tile.end`` indexes what the tile does; as a range
            # its length would be a device value, which no range can take.
            # Keep it a tile until memory indexing has distinguished it
            # from a written scalar tile.block_size.
            block_id = CompileEnvironment.current().get_block_id(tile)
            assert block_id is not None
            return cast(
                "Tile",
                TileIndexType(DeviceOrigin(current_location()), block_id).proxy(),
            )

        if not (_is_static_slice_bound(lower) and _is_static_slice_bound(upper)):
            # The positions are coordinates, of a tile's index type
            # (``Backend.tile_index_dtype``): at least 32 bits on a backend
            # whose coordinates need them under a narrower index type.
            env = CompileEnvironment.current()
            dtype = env.backend.tile_index_dtype(env.index_dtype)
            # pyrefly: ignore [bad-argument-type]
            positions = hl.arange(lower, upper, dtype=dtype)
            # The range holds a slice's positions, not an index tensor's
            # elements: the slice's bounds go with it, for a backend that
            # counts an index tensor's element below zero from the end.
            mode = proxy_tensor.get_proxy_mode()
            assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
            slot = proxy_tensor.get_proxy_slot(positions, mode.tracer, default=None)
            if isinstance(slot, proxy_tensor._ProxyTensor):
                slot.proxy.node.meta["slice_range"] = (lower, upper)
            return positions

        return slice(lower, upper, step)

    def visit_NamedExpr(self, node: ast.NamedExpr) -> object:
        # A walrus reached inside a generator would bind too early. Keep
        # the existing refusal until we can evaluate elements on demand.
        if any(
            isinstance(parent, ast.GeneratorExp) for parent in ExtendedAST.current()
        ):
            raise exc.StatementNotSupported(
                "assignment expression in a device generator"
            )
        value = self.visit(node.value)
        origin = self._value_origin(node.value)
        self._assign(node.target, value, origin)
        self.expression_origins[node] = origin
        return value

    def visit_Assign(self, node: ast.Assign) -> None:
        if len(node.targets) != 1:
            raise exc.AssignmentMultipleTargets
        (target,) = node.targets
        if isinstance(target, ast.Name):
            # TODO(jansel): should assert that name is only used on device
            value = self.visit(node.value)
            if (
                isinstance(node.value, ExtendedAST)
                and node.value._aliased_counter
                and isinstance(value, torch.Tensor)
            ):
                self._aliased_counters[value.untyped_storage()] = value
            # Ordinary name assignments need a separate input to a phi.
            # A counter alias has to see mutations until the loop itself
            # separates a functional update from its initial value.
            if isinstance(node.value, ast.Name) and (
                isinstance(value, (torch.Tensor, torch.SymFloat))
                and not isinstance(value, Tile)
                and not self._is_counter(value)
            ):
                value = _new_var(value)
                host_function = HostFunction.current()
                bindings = host_function.binding_counts
                if (
                    isinstance(value, torch.Tensor)
                    and bindings[target.id] == 1
                    and bindings[node.value.id] <= 1
                ):
                    # The one binding of ``target``, to a name with no
                    # second binding: the name holds what the value holds.
                    state = host_function.compiler_state
                    state.named_copies[value.untyped_storage()] = value
            self._assign(target, value, self._value_origin(node.value))
            return None
        if isinstance(target, ast.Tuple):
            # Handle tuple unpacking
            value = self.visit(node.value)
            if not isinstance(value, (tuple, list)):
                raise exc.InvalidAssignment
            if len(target.elts) != len(value):
                raise exc.InvalidAssignment
            for index, (t, v) in enumerate(zip(target.elts, value, strict=True)):
                if isinstance(t, ast.Name):
                    self._assign(t, v, self._index_origin(node.value, index))
                elif isinstance(t, ast.Subscript):
                    # Handle subscript targets in tuple unpacking (e.g., a[i], b[j] = tuple)
                    self._assign_subscript(t, v)
                else:
                    raise exc.InvalidAssignment
            return None
        if not isinstance(target, ast.Subscript):
            raise exc.InvalidAssignment
        assert isinstance(target, ExtendedAST)
        assert isinstance(target.value, ExtendedAST)
        if target.value._type_info is None:
            raise _not_typed(f"Storing to {ast.unparse(target)!r}")
        # Handle list element assignment (e.g., cached[i] = tensor in static_range)
        if isinstance(target.value._type_info, SequenceType):
            val = self.visit(node.value)
            base_list = self.visit(target.value)
            index_value = specialize_quotient(self.visit(target.slice))
            if not isinstance(index_value, int):
                raise exc.InvalidSequenceSubscription(target.slice)
            if not isinstance(base_list, list):
                raise exc.TypeInferenceError(
                    f"TypeError: '{type(base_list).__name__}' object does not support item assignment"
                )
            try:
                base_list[index_value] = val
            except IndexError as e:
                raise target.value._type_info.subscript_error(e) from None
            origin = self._value_origin(target.value)
            if isinstance(origin, _SequenceOrigin):
                origin.items[index_value] = self._value_origin(node.value)
            return None
        assert isinstance(node.value, ExtendedAST)
        rhs_type = node.value._type_info
        lhs_type = target._type_info
        if not isinstance(lhs_type, TensorType) or not isinstance(
            rhs_type, (TensorType, NumericType, LiteralType)
        ):
            raise exc.NonTensorSubscriptAssign(lhs_type, rhs_type)
        target_origin = target.value._type_info.origin
        if not target_origin.is_host() and not isinstance(
            target.value._type_info, StackTensorType
        ):
            # Get the variable name for the error message
            var_name = (
                target.value.id
                if isinstance(target.value, ast.Name)
                else str(target.value)
            )
            raise exc.DeviceTensorSubscriptAssignmentNotAllowed(var_name)
        val = self.visit(node.value)
        if (
            isinstance(rhs_type, TensorType)
            and rhs_type.origin.is_host()
            and not isinstance(node.value, ast.Subscript)
        ):
            full_slices: list[object] = [slice(None)] * rhs_type.fake_value.ndim
            # pyrefly: ignore [bad-argument-type]
            val = hl.load(val, full_slices)
        self._assign_subscript(target, val)

    def _assign_subscript(self, target: ast.Subscript, val: object) -> None:
        """Helper method to assign a value to a subscript target."""
        assert isinstance(target, ExtendedAST)
        lhs_type = target._type_info
        if lhs_type is None:
            raise _not_typed(f"Storing to {ast.unparse(target)!r}")

        # Validate that we're assigning to a tensor subscript
        from .type_info import TensorType

        if not isinstance(lhs_type, TensorType):
            raise exc.NonTensorSubscriptAssign(lhs_type, type(val))

        assert isinstance(target.value, ExtendedAST)
        assert target.value._type_info is not None
        target_origin = target.value._type_info.origin
        assert target_origin.is_host() or isinstance(
            target.value._type_info, StackTensorType
        )

        return self._store_assigned(
            self.visit(target.value),
            self._subscript_slice_proxy(target.slice),
            val,
        )

    def _store_assigned(self, dst: object, index: list[object], value: object) -> None:
        """The store of ``dst[index] = value``, marked as an assignment
        (``indexing_strategy.SUBSCRIPT_ASSIGNMENT_META`` in the node's meta).

        Type propagation compared the value's rank with the region the
        subscript was typed with (``TensorType.propagate_setitem``); for a
        call of ``hl.store`` it compares nothing, and the two are one kind of
        node.  A lowering that addresses another region than the typed one
        (``indexing_strategy._refuse_value_typed_for_a_paired_region``)
        reads the mark to tell a value that was admitted for the typed
        region from one that nothing judged."""
        from .indexing_strategy import SUBSCRIPT_ASSIGNMENT_META

        mode = proxy_tensor.get_proxy_mode()
        assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
        graph = mode.tracer.graph
        before = next(reversed(graph.nodes), None)
        # pyrefly: ignore [bad-argument-type]
        hl.store(dst, index, value)
        for node in reversed(graph.nodes):
            if node is before:
                break
            if node.op == "call_function" and node.target is hl.store:
                node.meta[SUBSCRIPT_ASSIGNMENT_META] = True
                break

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if node.value is not None:
            self.visit(
                create(
                    ast.Assign,
                    targets=[node.target],
                    value=node.value,
                )
            )

    def _is_counter(self, value: object) -> TypeGuard[torch.Tensor]:
        return (
            bool(self._aliased_counters)
            and isinstance(value, torch.Tensor)
            and not isinstance(value, Tile)
            and self._aliased_counters.get(value.untyped_storage()) is value
        )

    def _counter_view_base(self, value: torch.Tensor) -> torch.Tensor | None:
        # A same-dtype view of a scalar with only unit axes covers the
        # counter exactly. Its FX proxy and the base's are still distinct.
        if (
            self._aliased_counters
            and not isinstance(value, Tile)
            and (base := self._aliased_counters.get(value.untyped_storage()))
            is not None
            and value is not base
            and value.dtype == base.dtype
            and not value.is_conj()
            and not value.is_neg()
            and all(type(size) is int and size == 1 for size in value.shape)
        ):
            return base
        return None

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        assert isinstance(node, ExtendedAST)
        assert isinstance(node.target, ExtendedAST)
        address = None
        if (
            isinstance(node.target, ast.Subscript)
            and isinstance(node.target.value, ExtendedAST)
            and (
                isinstance(node.target.value._type_info, StackTensorType)
                or isinstance(node.target.value._type_info, TensorType)
                and node.target.value._type_info.origin.is_host()
            )
        ):
            # Augmented stores evaluate the base and index only once, before
            # the RHS. Keep that address for the store as well as the load.
            with node.target:
                address = (
                    self.visit(node.target.value),
                    self._subscript_slice_proxy(node.target.slice),
                )
                receiver = hl.load(*address)  # pyrefly: ignore [bad-argument-type]
        else:
            receiver = self.visit(node.target)
        if isinstance(receiver, torch.Tensor) and address is None:
            HostFunction.current().compiler_state.updates_in_place = True
        result = _eval_binary(node.op, receiver, self.visit(node.value))
        if (
            address is None
            and isinstance(receiver, torch.Tensor)
            and isinstance(result, torch.Tensor)
        ):
            mode = proxy_tensor.get_proxy_mode()
            assert isinstance(mode, proxy_tensor.ProxyTorchDispatchMode)
            slot = proxy_tensor.get_proxy_slot(result, mode.tracer, default=None)
            if isinstance(slot, proxy_tensor._ProxyTensor):
                slot.proxy.node.meta["augmented_assignment"] = True
                state = HostFunction.current().compiler_state
                if result.untyped_storage() != receiver.untyped_storage():
                    state.augmented_receivers[result.untyped_storage()] = receiver
        # A rebinding must leave captured values alone. An augmented
        # assignment updates the object an iterable or counter alias holds.
        if isinstance(receiver, torch.Tensor) and isinstance(result, torch.Tensor):
            base = self._counter_view_base(receiver)
            if (
                node._updates_static_element
                or self._is_counter(receiver)
                or base is not None
            ):
                result = receiver.copy_(result)
                if base is not None:
                    base.copy_(result.reshape(()))
        self._assign(
            node.target, result, DeviceOrigin(current_location()), address=address
        )

    def _load_subscript(self, node: ast.Subscript) -> torch.Tensor:
        from .indexing_strategy import SUBSCRIPT_LOAD_META

        # Mark only the load made here. An explicit hl.load can run
        # inside a Python helper without a visit_Call of its own.
        result = hl.load(
            self.visit(node.value),  # pyrefly: ignore [bad-argument-type]
            self._subscript_slice_proxy(node.slice),
        )
        mode = proxy_tensor.get_proxy_mode()
        if mode is not None:
            slot = proxy_tensor.get_proxy_slot(result, mode.tracer, default=None)
            if isinstance(slot, proxy_tensor._ProxyTensor):
                slot.proxy.node.meta[SUBSCRIPT_LOAD_META] = True
        return result

    def visit_Subscript(self, node: ast.Subscript) -> object:
        value = node.value
        assert isinstance(value, ExtendedAST)
        type_info = value._type_info
        if isinstance(type_info, SequenceType):
            record = (
                type_info.record_choices
                and isinstance(value, ast.Name)
                and value.id not in self.scope
                and type_info.origin.is_host()
            )
            # Python evaluates the container before its index.
            sequence = None if record else self.visit(value)
            index_value = specialize_quotient(self.visit(node.slice))
            if isinstance(index_value, int):
                if record:
                    assert isinstance(value, ast.Name)
                    # A variable-length host record has no single proxy.
                    # Lift its actual field, just like its length.
                    origin = GetItemOrigin(NameOrigin(value.id), index_value)
                    field = type_info.propagate_getitem(
                        LiteralType(origin, index_value), origin
                    )
                    field.populate_symbol_origins(origin)
                    return field.proxy()
                # Look up the item before its origin so a missing item
                # gets the sequence's own error.
                try:
                    item = cast("Sequence[object]", sequence)[index_value]
                except IndexError as e:
                    raise type_info.subscript_error(e) from None
                self.expression_origins[node] = self._index_origin(value, index_value)
                return item
            raise exc.InvalidSequenceSubscription(node.slice)
        # Check StackTensorType before DictType since StackTensorType inherits from DictType
        if isinstance(type_info, StackTensorType):
            return self._load_subscript(node)
        if isinstance(type_info, DictType):
            mapping = self.visit(value)
            key_value = specialize_quotient(self.visit(node.slice))
            if isinstance(key_value, (str, int)):
                try:
                    # pyrefly: ignore [bad-index]
                    item = mapping[key_value]
                except KeyError as e:
                    raise type_info.subscript_error(e) from None
                self.expression_origins[node] = self._index_origin(value, key_value)
                return item
            raise exc.TypeInferenceError(
                f"Dict subscript must be a literal str or int, got {type(key_value).__name__}"
            )
        if type_info is not None and type_info.origin.is_host():
            return self._load_subscript(node)
        assert isinstance(node, ExtendedAST)
        if node._type_info is None:
            return self._untyped_subscript(node)
        # pyrefly: ignore [bad-argument-type]
        return hl.subscript(self.visit(value), self._subscript_slice_proxy(node.slice))

    def _untyped_subscript(self, node: ast.Subscript) -> object:
        """A subscript in code that type propagation did not reach
        (``_not_typed``).  Type propagation picks a subscript's lowering by
        the type of its value, and completes a tensor subscript in place;
        here the value decides.  An item of a tuple, a list, a dict or a
        ``torch.Size`` that the device code holds is taken as the typed
        paths take it, and a subscript of a tensor that the device code
        computed, which names each of its dims, is the one that type
        propagation leaves as it is.  The rest is refused: a key that the
        container does not hold; a host tensor, which typed code loads; a
        tensor subscript with an ``...`` or fewer indices than the tensor's
        dims, which type propagation completes; and every other value (a
        generator, which Python does not subscript; a stack tensor, which
        typed code loads; a tile)."""
        value = node.value
        base = self.visit(value)
        if type(base) in (tuple, list, dict, torch.Size):
            key = self.visit(node.slice)
            size = len(cast("Sized", base))
            if (
                type(base) is dict
                and isinstance(key, (str, int))
                and key in cast("dict[object, object]", base)
            ) or (
                type(base) is not dict and isinstance(key, int) and -size <= key < size
            ):
                self.expression_origins[node] = self._index_origin(value, key)
                # pyrefly: ignore [bad-index]
                return base[key]
            raise _not_typed(f"Subscripting {ast.unparse(value)!r}")
        if not isinstance(base, torch.Tensor) or isinstance(base, Tile):
            raise _not_typed(f"Subscripting {ast.unparse(value)!r}")
        index = self._subscript_slice_proxy(node.slice)
        # A name of a host tensor that device code binds holds a copy of it
        # (``_new_var``), which ``ssa_source`` follows.
        host_function = HostFunction.current()
        source = host_function.compiler_state.ssa_source(base)
        origin = host_function.tensor_to_origin.get(base if source is None else source)
        if (
            (origin is not None and origin.is_host())
            or any(entry is Ellipsis for entry in index)
            or sum(entry is not None for entry in index) < base.ndim
        ):
            raise _not_typed(f"Subscripting {ast.unparse(value)!r}")
        # pyrefly: ignore [bad-argument-type]
        return hl.subscript(base, index)

    def _visit_call_args(
        self, node: ast.Call, *, truth: bool = False
    ) -> tuple[list[object], list[_StaticOrigin]]:
        """The call's positional arguments and their origins.  ``truth``: the
        callee uses only the truth of each argument (``bool(x)``)."""
        args = []
        arg_origins = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                start = len(args)
                # pyrefly: ignore [bad-argument-type]
                args.extend(self.visit(arg.value))
                arg_origins.extend(
                    self._index_origin(arg.value, index)
                    for index in range(len(args) - start)
                )
            else:
                args.append(self._visit_truth(arg) if truth else self.visit(arg))
                arg_origins.append(self._value_origin(arg))
        return args, arg_origins

    def _visit_call_keywords(
        self, node: ast.Call
    ) -> tuple[dict[str, object], dict[str, _StaticOrigin]]:
        kwargs = {}
        origins = {}
        for expanded, group in itertools.groupby(
            node.keywords, lambda kw: kw.arg is None
        ):
            if not expanded:
                # Python evaluates a contiguous group of named arguments before
                # merging it with previous ** expansions.
                named = [
                    (kw.arg, self.visit(kw.value), self._value_origin(kw.value))
                    for kw in group
                ]
                for name, value, origin in named:
                    key = checked_call_keyword(name, kwargs)
                    kwargs[key] = value
                    origins[key] = origin
                continue
            for kw in group:
                mapping = self.visit(kw.value)
                if not isinstance(mapping, dict):
                    raise exc.TypeInferenceError("keyword expansion requires a mapping")
                for name, value in mapping.items():
                    key = checked_call_keyword(name, kwargs)
                    kwargs[key] = value
                    origins[key] = self._index_origin(kw.value, key)
        return kwargs, origins

    def visit_Call(self, node: ast.Call) -> object:
        assert isinstance(node, ExtendedAST)
        # pyrefly: ignore [missing-attribute]
        func_type_info = node.func._type_info
        # Evaluating a computed callee can bind names or mutate tensors,
        # even when we inline the call or already know its replacement.
        simple = self._simple_callee(node.func)
        func = None if simple else self.visit(node.func)
        if (
            isinstance(func_type_info, CallableType)
            and any(func_type_info.value is builtin for builtin in (len, bool))
            and len(node.args) == 1
            and not node.keywords
            and (length := self._host_collection_length(node.args[0])) is not None
        ):
            return length if func_type_info.value is len else length != 0
        if (
            isinstance(func_type_info, CallableType)
            and func_type_info.value is hl.register_block_size
            and isinstance(node._type_info, BlockSizeType)
        ):
            from ..language.tunable_ops import _block_registration_key
            from ..language.tunable_ops import _registered_block_bounds
            from ..language.tunable_ops import _same_block_registration

            # Reuse the type pass's block identity only for the same domain.
            args, _ = self._visit_call_args(node)
            kwargs, _ = self._visit_call_keywords(node)
            assert is_api_func(func_type_info.value)
            bound = bind_compiler_api_call(func_type_info.value, args, kwargs)
            minimum, maximum = (
                bound.arguments["min_or_max"],
                bound.arguments.get("max_or_none"),
            )
            if maximum is None:
                minimum, maximum = 1, minimum
            bounds = _registered_block_bounds(minimum, maximum)
            key = _block_registration_key(minimum, maximum, bounds)
            if not _same_block_registration(key, node._type_info.registration_key):
                raise exc.TypeInferenceError(
                    "hl.register_block_size() bounds changed during static unrolling"
                )
            return node._type_info.value
        builtin_fragment_constructor = isinstance(func_type_info, CallableType) and any(
            func_type_info.value is cls for cls in _BUILTIN_TUNABLE_FRAGMENTS
        )
        if (
            isinstance(node._type_info, ConfigFragmentType)
            and builtin_fragment_constructor
        ):
            # Type propagation already constructed and validated this metadata,
            # including recovery of recorded global literals. Custom constructors
            # and helpers must still evaluate each iteration's actual values.
            if any(kw.arg is None for kw in node.keywords) or any(
                isinstance(arg, ast.Starred) for arg in node.args
            ):
                args, _ = self._visit_call_args(node)
                kwargs, _ = self._visit_call_keywords(node)

                from ..language.tunable_ops import _concrete_fragment_metadata
                from ..language.tunable_ops import _same_replayed_fragment

                env = CompileEnvironment.current()

                def normalize(value: object) -> object:
                    return _concrete_fragment_metadata(value, env)

                args, kwargs = pytree.tree_map(
                    normalize,
                    (args, kwargs),
                    is_leaf=lambda value: type(value) not in (list, tuple, dict),
                )
                constructor = func_type_info.value
                try:
                    actual = constructor(*args, **kwargs)
                except (TypeError, ValueError) as error:
                    raise exc.TypeInferenceError(
                        f"{constructor.__name__}(): {error}"
                    ) from None
                assert isinstance(actual, ConfigSpecFragment)
                if not _same_replayed_fragment(actual, node._type_info.value, env):
                    raise exc.TypeInferenceError(
                        "fragment constructor arguments changed during static unrolling"
                    )
            return node._type_info.as_literal()
        # Evaluate the receiver before any argument can rebind it.
        replacement = (
            get_device_func_replacement(func_type_info.value)
            if isinstance(func_type_info, CallableType)
            else None
        )
        if isinstance(func_type_info, NestedFunctionType) or replacement is not None:
            func = replacement
            opaque_call = False
        else:
            if simple:
                func = self.visit(node.func)
            # Tensor methods have dedicated type propagation and operate on
            # tracing proxies; they do not inspect opaque fragment state.
            opaque_call = (
                not builtin_fragment_constructor
                and not isinstance(func_type_info, TensorAttributeType)
                and not is_api_func(func)
            )
        # ``bool(x)`` uses the truth of ``x`` only.
        args, arg_origins = self._visit_call_args(
            node,
            truth=isinstance(func_type_info, CallableType)
            and func_type_info.value is bool,
        )
        kwargs, kwarg_origins = self._visit_call_keywords(node)

        if isinstance(func_type_info, NestedFunctionType):
            return self._call_nested_function(
                func_type_info, args, kwargs, arg_origins, node
            )
        # pyrefly: ignore [missing-attribute]
        result_type_info = node._type_info
        if (
            isinstance(func_type_info, CallableType)
            and func_type_info.value in CallableType._new_symint_on_host_fns()
            and isinstance(result_type_info, SymIntType)
            and _symint_expr(result_type_info.value)
            in CompileEnvironment.current().config_value_expressions
        ):
            # A host helper over config values (``next_power_of_2(foo)``):
            # the type pass recorded its value as an expression of the
            # config, which running the helper again here would replace
            # with the tunables' hints.
            return result_type_info.value
        if (rounded := device_scalar_conversion(func, args, kwargs)) is not None:
            return rounded
        if func is len and len(args) == 1 and not kwargs:
            operand = tensor_for_shape_read(args[0])
            if operand is not args[0] and isinstance(operand, torch.Tensor):
                return operand.size(0)
        if (
            func is getattr
            and len(args) in (2, 3)
            and not kwargs
            and isinstance(args[0], torch.Tensor)
            and isinstance(args[1], str)
            and args[1] in SHAPE_ATTRIBUTES
        ):
            return shape_attribute(args[0], args[1])
        offset_tensor = self._named_tensor(storage_offset_receiver(func, args, kwargs))
        if isinstance(offset_tensor, torch.Tensor):
            return offset_tensor.storage_offset()
        if args and (
            func is id
            or any(func is getattr(torch.Tensor, name) for name in _LAYOUT_READS)
            or (
                func is getattr
                and len(args) > 1
                and isinstance(args[1], str)
                and args[1] in _LAYOUT_READS
            )
        ):
            # ``id(w)``, ``torch.Tensor.stride(w, 0)`` and
            # ``getattr(w, "stride")`` read what ``w is y`` and ``w.stride``
            # read: the tensor that ``w`` names.
            args[0] = self._named_tensor(args[0])
        if not CompileEnvironment.current().settings.static_shapes:
            # ``x.stride(0)`` and the class's method, ``torch.Tensor.stride(x,
            # 0)``, whose receiver is its first argument.
            tensor = None
            stride_args = args
            if (
                isinstance(func_type_info, TensorAttributeType)
                and func_type_info.attr() == "stride"
            ):
                tensor = cast("torch.Tensor", cast("BuiltinMethodType", func).__self__)
            elif (
                func is torch.Tensor.stride
                and args
                and isinstance(args[0], torch.Tensor)
            ):
                tensor, stride_args = args[0], args[1:]
            if tensor is not None:
                origin = HostFunction.current().tensor_to_origin.get(tensor)
                source = CompileEnvironment.current().tensor_stride_input_source(tensor)
                if origin is not None and origin.is_host():
                    # Re-evaluate the actual receiver and dimension. The raw
                    # fake stride can be a size expression or lack a host
                    # symbol origin.
                    func = functools.partial(host_tensor_stride, tensor, origin, source)
                    args = stride_args
                    # A tensor's method in either spelling: it reads no
                    # fragment that the call's arguments could hold.
                    opaque_call = False

        if "origin" in kwargs and is_api_func(func):
            bind_compiler_api_call(func, args, kwargs)
        # The clamp nodes that the call adds for a bound that it writes as an
        # integer are marked (clamp_bounds).
        written = written_clamp_bounds(func, node)
        graph = last = None
        mode = proxy_tensor.get_proxy_mode()
        if written != (None, None) and mode is not None:
            graph = mode.tracer.graph
            last = next(iter(reversed(graph.nodes)), None)
        # The walk can encounter a different object than type propagation
        # saw (for example after a helper mutated a list).
        env = CompileEnvironment.current()
        with (
            device_assertion_context(func, args, kwargs),
            (
                helper_zero_guards(env, func, args, kwargs)
                if opaque_call
                and type(func) is types.FunctionType
                and not env.settings.static_shapes
                else contextlib.nullcontext((args, kwargs, None))
            ) as (call_args, call_kw, reads),
        ):
            try:
                target = cast("Callable[..., object]", func)
                if opaque_call and env.has_padded_factories:
                    target = LogicalShapeReads(target)
                result = _CheckForIndexCalls.retry_call(target, call_args, call_kw)
                if reads is not None:
                    reads.guard_layout(result)
            except TypeError:
                if is_api_func(func):
                    bind_compiler_api_call(func, args, kwargs)
                raise
        if graph is not None:
            added = itertools.takewhile(lambda n: n is not last, reversed(graph.nodes))
            mark_written_bounds(written, added)
        if mode is not None and isinstance(result, torch.Tensor):
            if (base := self._counter_view_base(result)) is not None:
                # An in-place operation updates the view's proxy. The
                # loop condition reads the base, so update it too.
                slot = proxy_tensor.get_proxy_slot(result, mode.tracer, default=None)
                if (
                    isinstance(slot, proxy_tensor._ProxyTensor)
                    and isinstance(op := slot.proxy.node.target, torch._ops.OpOverload)
                    and op._schema.is_mutable
                ):
                    base.copy_(result.reshape(()))
            # A non-contiguous reshape can trace as clone followed by a
            # view with every size resolved. Preserve the inferred axis
            # for backends that track the run-time length of a slice.
            dims: object = None
            if func is torch.reshape or func is torch.Tensor.reshape:
                dims = kwargs.get("shape", args[1:])
            elif (
                isinstance(func_type_info, TensorAttributeType)
                and func_type_info.attr() == "reshape"
            ):
                dims = kwargs.get("shape", args)
            if isinstance(dims, (tuple, list)):
                if len(dims) == 1 and isinstance(dims[0], (tuple, list)):
                    dims = dims[0]
                for axis, dim in enumerate(dims):
                    if type(dim) is int and dim == -1:
                        slot = proxy_tensor.get_proxy_slot(
                            result, mode.tracer, default=None
                        )
                        if isinstance(slot, proxy_tensor._ProxyTensor):
                            slot.proxy.node.meta["inferred_reshape_dim"] = axis
                        break
        if len(args) == 1 and not kwargs and (func is tuple or func is list):
            if result is args[0]:
                self.expression_origins[node] = arg_origins[0]
            elif type(args[0]) is _GeneratorTuple and isinstance(
                arg_origins[0], _SequenceOrigin
            ):
                # A new list can replace an item without changing its source.
                self.expression_origins[node] = _SequenceOrigin(
                    arg_origins[0].items.copy(), constructed=True
                )
        if opaque_call:
            if not any(func is fn for fn in (tuple, list, dict)):
                record_opaque_container_result(result)
            callee_origin = self._value_origin(node.func)
            if isinstance(callee_origin, Origin):
                guard_fragment_call_input(callee_origin)
            for arg, origin in zip(args, arg_origins, strict=True):
                self._guard_fragment_call_inputs(arg, origin)
            for key, arg in kwargs.items():
                self._guard_fragment_call_inputs(arg, kwarg_origins[key])
        return result

    def _guard_fragment_call_inputs(self, value: object, origin: _StaticOrigin) -> None:
        if isinstance(
            value, (ConfigSpecFragment, types.FunctionType, types.MethodType)
        ):
            if isinstance(origin, Origin):
                guard_fragment_call_input(origin)
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                self._guard_fragment_call_inputs(item, _item_origin(origin, index))
        elif isinstance(value, dict):
            for key, item in value.items():
                self._guard_fragment_call_inputs(item, _item_origin(origin, key))

    def visit_Attribute(self, node: ast.Attribute) -> object:
        value = self.visit(node.value)
        # Apply the replacement here so saved bound methods use it too.
        assert isinstance(node, ExtendedAST)
        assert isinstance(node.value, ExtendedAST)
        if isinstance(node.value._type_info, ClassType):
            origin = self._value_origin(node.value)
            if isinstance(origin, _SequenceOrigin):
                # Constructed field values retain their individual input paths.
                index = list(node.value._type_info.element_types).index(node.attr)
                field_origin = _item_origin(origin, index)
            else:
                field_origin = (
                    AttributeOrigin(origin, node.attr)
                    if isinstance(origin, Origin)
                    else None
                )
            self.expression_origins[node] = field_origin
            if isinstance(value, dict):
                # ClassType models dataclass/namedtuple fields as a mapping.
                return value[node.attr]
        if (
            isinstance(node._type_info, TensorAttributeType)
            and node.attr in _TENSOR_METHOD_REPLACEMENTS
            and (
                replacement := get_device_func_replacement(
                    getattr(torch.Tensor, node.attr)
                )
            )
        ):
            return functools.partial(replacement, value)
        if node.attr in SHAPE_ATTRIBUTES:
            return shape_attribute(value, node.attr)
        if node.attr in _LAYOUT_READS:
            value = self._named_tensor(value)
        return getattr(value, node.attr)

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        self.scope[node.name] = None

    def _call_nested_function(
        self,
        func: NestedFunctionType,
        args: list[object],
        kwargs: dict[str, object],
        arg_origins: list[_StaticOrigin],
        call_node: ast.Call,
    ) -> object:
        func_node = func.func_node
        params = func_node.args
        if kwargs:
            raise exc.StatementNotSupported(
                f"Keyword arguments are not supported when calling nested "
                f"function '{func_node.name}'"
            )
        func.find_effective_return()
        old_scope, old_origins = self.scope, self.scope_origins
        self.scope, self.scope_origins = old_scope.copy(), old_origins.copy()
        for param, arg_val, origin in zip(params.args, args, arg_origins, strict=True):
            self.scope[param.arg] = arg_val
            self.scope_origins[param.arg] = origin
        try:
            with self._holding([*old_scope.values()]):
                for stmt in func_node.body:
                    if isinstance(stmt, ast.Return):
                        if stmt.value is None:
                            return None
                        value = self.visit(stmt.value)
                        self.expression_origins[call_node] = self._value_origin(
                            stmt.value
                        )
                        return value
                    self.visit(stmt)
        finally:
            self.scope = old_scope
            self.scope_origins = old_origins
        return None

    def visit_Expr(self, node: ast.Expr) -> object:
        return self.visit(node.value)

    def visit_Constant(self, node: ast.Constant) -> object:
        return node.value


class LiftGraphArgs:
    values: dict[str, object]
    flat_values: list[object]
    spec: pytree.TreeSpec
    graph_indices: list[int]
    leading_tensor: torch.Tensor | None

    def __init__(self, values: dict[str, object]) -> None:
        self.values = values
        self.leading_tensor = None
        self.flat_values, self.spec = pytree.tree_flatten(values)
        # Host float expressions crossing a device branch need scalar SSA
        # inputs/outputs, even though they do not have tensor metadata.
        self.graph_indices = [
            i
            for i, v in enumerate(self.flat_values)
            if isinstance(v, (torch.Tensor, torch.SymFloat)) and not isinstance(v, Tile)
        ]

    def unflatten(self) -> dict[str, object]:
        return pytree.tree_unflatten(self.flat_values, self.spec)

    def set_jagged_parent(
        self, parent: torch.Tensor, rebound: Iterable[object]
    ) -> None:
        # The per-lane mask reads slot zero on every iteration. If a phi
        # can rebind the named tensor or one of its SSA copies, capture the
        # original value in a separate outer variable for the mask.
        state = HostFunction.current().compiler_state
        parent_storages = state.ssa_storages(parent)
        if any(
            isinstance(value, torch.Tensor)
            and not isinstance(value, Tile)
            and not parent_storages.isdisjoint(state.ssa_storages(value))
            for item in rebound
            for value in pytree.tree_leaves(item)
        ):
            self.leading_tensor = _new_var(parent)
            return
        for position, index in enumerate(self.graph_indices):
            if self.flat_values[index] is parent:
                self.graph_indices.insert(0, self.graph_indices.pop(position))
                return
        self.leading_tensor = parent

    def replace_graph_args(
        self, args: Sequence[object], *, copy_tensors: bool = True
    ) -> dict[str, object]:
        # The implicit header argument has a graph placeholder but no name
        # in the Python body. Named inputs still unflatten in their own order.
        if self.leading_tensor is not None:
            args = args[1:]
        flat_values = [*self.flat_values]
        assert len(self.graph_indices) == len(args)
        for i, v in zip(self.graph_indices, args, strict=False):
            copy = copy_tensors or isinstance(v, torch.SymFloat)
            flat_values[i] = _new_var(v) if copy else v
        return pytree.tree_unflatten(flat_values, self.spec)

    def get_graph_args(self) -> list[object]:
        args = [self.flat_values[i] for i in self.graph_indices]
        if self.leading_tensor is not None:
            args.insert(0, self.leading_tensor)
        return args

    def get_graph_arg_names(self) -> list[str]:
        """The name that holds each of ``get_graph_args``, or ``name[i]`` for
        the ``i``-th value in a tuple or a list."""
        names = [
            name if leaf is value else f"{name}[{i}]"
            for name, value in self.values.items()
            for i, leaf in enumerate(pytree.tree_leaves(value))
        ]
        return [names[i] for i in self.graph_indices]

    def get_node_args(
        self,
        tracer: proxy_tensor.PythonKeyTracer | proxy_tensor._GraphAppendingTracerEx,
    ) -> list[torch.fx.Node]:
        proxy_args = args_to_proxies(tracer, self.get_graph_args())[0]
        result = []
        for proxy in proxy_args:
            assert isinstance(proxy, torch.fx.Proxy)
            result.append(proxy.node)
        return result


def _literal_sequence_is(
    expr: ast.expr,
    *,
    rank: int,
    value: int,
) -> bool:
    if isinstance(expr, ast.Constant) and expr.value == value:
        return True
    if not isinstance(expr, (ast.List, ast.Tuple)) or len(expr.elts) != rank:
        return False
    return all(
        isinstance(item, ast.Constant) and item.value == value for item in expr.elts
    )


def _root_loop_begin_and_step(
    iter_expr: ast.expr,
) -> tuple[ast.expr | None, ast.expr | None] | None:
    """The begin and step expressions a root loop's ``hl.grid``/``hl.tile``
    call spells out (None: the default zero begin or unit step), or None
    when they are not spelled out."""
    if not isinstance(iter_expr, ast.Call) or not iter_expr.args:
        return None
    if any(isinstance(arg, ast.Starred) for arg in iter_expr.args) or any(
        keyword.arg is None for keyword in iter_expr.keywords
    ):
        # ``hl.tile(*ranges)`` or ``hl.grid(n, **options)``: the begin and
        # the step are not spelled out.
        return None
    if len(iter_expr.args) == 1 or (
        isinstance(iter_expr.args[1], ast.Constant) and iter_expr.args[1].value is None
    ):
        begin = None
    else:
        begin = iter_expr.args[0]
    step = (
        iter_expr.args[2]
        if len(iter_expr.args) >= 3
        else next(
            (keyword.value for keyword in iter_expr.keywords if keyword.arg == "step"),
            None,
        )
    )
    return begin, step


def _root_loop_has_canonical_task_origin(
    iter_expr: ast.expr,
    rank: int,
    *,
    supports_step: bool,
) -> bool:
    """Return whether local PIDs map to zero-based, unit-stride coordinates."""
    bounds = _root_loop_begin_and_step(iter_expr)
    if bounds is None:
        return False
    begin, step = bounds
    if begin is not None and not _literal_sequence_is(begin, rank=rank, value=0):
        return False
    if not supports_step:
        return True
    return step is None or _literal_sequence_is(step, rank=rank, value=1)


def _root_loop_int32_literal_axes(iter_expr: ast.expr, rank: int) -> list[int]:
    """The axes of a root loop whose begin and step are integer literals in
    the int32 range (or the defaults)."""
    bounds = _root_loop_begin_and_step(iter_expr)
    if bounds is None:
        return []

    def literal(expr: ast.expr | None, axis: int) -> bool:
        if expr is None:
            return True
        assert isinstance(expr, ExtendedAST)
        info = expr._type_info
        if isinstance(info, SequenceType):
            items = info.unpack()
            info = items[axis] if len(items) == rank else None
        if not isinstance(info, TypeInfo) or not info.is_literal():
            return False
        value = info.as_literal()
        return type(value) is int and -(2**31) <= value < 2**31

    return [axis for axis in range(rank) if all(literal(expr, axis) for expr in bounds)]


class WalkHostAST(NodeVisitor):
    def __init__(self, device_ir: DeviceIR) -> None:
        super().__init__()
        self.device_ir = device_ir
        self.root_index = 0
        self.current_phase_roots: list[int] = []
        self.phases: list[KernelPhase] = []
        self.root_nodes: list[ast.For] = []

    def _flush_current_phase(self) -> None:
        assert self.current_phase_roots
        self.phases.append(
            KernelPhase(
                roots=self.current_phase_roots,
                root_nodes=[self.root_nodes[r] for r in self.current_phase_roots],
            )
        )
        self.current_phase_roots = []

    def visit_For(self, node: ast.For) -> None:
        assert isinstance(node, ExtendedAST)
        if node._loop_type == LoopType.GRID:
            # Inference tensors have neither a view base nor a version.
            # Trace kernels holding views across static iterations with
            # ordinary no-grad fakes so updates can reach those views.
            need_versions = torch.is_inference_mode_enabled() and any(
                isinstance(loop, (ast.For, ast.comprehension))
                and isinstance(loop.iter, ExtendedAST)
                and isinstance(loop.iter._type_info, SequenceType)
                and loop.iter._type_info.contains_tensor()
                for loop in ast.walk(node)
            )
            with (
                torch.inference_mode(False)
                if need_versions
                else contextlib.nullcontext(),
                torch.no_grad() if need_versions else contextlib.nullcontext(),
            ):
                self.device_ir.add_root_graph(
                    _make_fx(lambda: WalkDeviceAST(self.device_ir).visit(node))
                )
            # pyrefly: ignore [missing-attribute]
            iter_type = node.iter._type_info
            assert isinstance(iter_type, IterType)
            inner = iter_type.inner
            if isinstance(inner, SequenceType):
                # pyrefly: ignore [missing-attribute]
                block_ids = [x.block_id for x in inner.unpack()]
            else:
                # pyrefly: ignore [missing-attribute]
                block_ids = [inner.block_id]
            self.device_ir.grid_block_ids.append(block_ids)
            supports_step = (
                all(isinstance(value, GridIndexType) for value in inner.unpack())
                if isinstance(inner, SequenceType)
                else isinstance(inner, GridIndexType)
            )
            canonical_origin = _root_loop_has_canonical_task_origin(
                node.iter,
                len(block_ids),
                supports_step=supports_step,
            )
            if not canonical_origin:
                self.device_ir.noncanonical_task_origin_block_ids.update(block_ids)
                self.device_ir.int32_literal_task_origin_block_ids.update(
                    block_ids[axis]
                    for axis in _root_loop_int32_literal_axes(node.iter, len(block_ids))
                )
            from .tile_dependency import TaskAxis
            from .tile_dependency import TaskFamily

            env = CompileEnvironment.current()
            self.device_ir.task_families.append(
                TaskFamily(
                    axes=tuple(
                        TaskAxis(
                            block_id=block_id,
                            extent=(
                                env.block_sizes[block_id].numel
                                if isinstance(
                                    env.block_sizes[block_id].size,
                                    (int, torch.SymInt),
                                )
                                else None
                            ),
                            canonical_origin=canonical_origin,
                        )
                        for block_id in block_ids
                    ),
                )
            )
            # store root index (position) not graph id
            self.root_nodes.append(node)
            self.current_phase_roots.append(len(self.device_ir.root_ids) - 1)
            self.root_index += 1
        else:
            self.generic_visit(node)

    def visit_Expr(self, node: ast.Expr) -> None:
        # Record barrier placement between top-level loops.
        from .type_info import BarrierResultType

        assert isinstance(node, ExtendedAST)
        assert isinstance(node.value, ExtendedAST)
        is_barrier = isinstance(node.value._type_info, BarrierResultType)

        if is_barrier:
            if self.root_index == 0 or not self.current_phase_roots:
                raise exc.BarrierOnlyAllowedAtTopLevel
            self._flush_current_phase()
            return
        self.generic_visit(node)

    def flush_phases(self) -> None:
        if self.current_phase_roots:
            self._flush_current_phase()


def _indexing_uses_tensor_descriptor(
    indexing_config: object,
    op_index: int,
) -> bool:
    if isinstance(indexing_config, str):
        return indexing_config == "tensor_descriptor"
    if isinstance(indexing_config, (list, tuple)):
        return (
            op_index < len(indexing_config)
            and indexing_config[op_index] == "tensor_descriptor"
        )
    return False


def _count_device_atomics(device_ir: DeviceIR) -> int:
    """The ``atomic_indexing`` slots code generation numbers: one per atomic,
    and one more each time a backend that slots each lowering lowers a
    ``while`` condition's atomic again (``memory_op_slots``)."""
    from ..language.atomic_ops import ATOMIC_OPS

    return sum(
        node.target in ATOMIC_OPS
        for _graph_id, node, _slot in memory_op_slots(
            device_ir.graphs, device_ir.root_ids
        )
    )


def _register_load_store_tunables(
    total_load_count: int,
    loads_without_eviction_policy: int,
    loads_without_cache_modifier: int,
    stores_without_cache_modifier: int,
    store_indices: list[int],
) -> None:
    """Register list-based tunables for device loads and stores.

    Args:
        total_load_count: Total number of loads (for indexing tunable)
        loads_without_eviction_policy: Number of loads that need eviction policy tuning
        loads_without_cache_modifier: Number of loads that need cache modifier tuning
        stores_without_cache_modifier: Number of stores that need cache modifier tuning
        store_indices: Positions of store ops in the combined indexing list
    """
    store_count = len(store_indices)
    env = CompileEnvironment.current()
    env.config_spec.store_indices = store_indices
    if total_load_count == 0 and store_count == 0:
        return

    from ..autotuner.config_fragment import EnumFragment
    from ..autotuner.config_fragment import ListOf

    # Register eviction policies only for loads without explicit eviction_policy
    if loads_without_eviction_policy > 0:
        eviction = env.config_spec.load_eviction_policies.inner
        assert isinstance(eviction, EnumFragment)
        choices = cast("tuple[str, ...]", eviction.choices)
        search_choices = (
            env.backend.config_spec_extension().eviction_policy_search_choices(
                env.config_spec, choices
            )
        )
        env.config_spec.load_eviction_policies = ListOf(
            EnumFragment(choices=choices, search_choices=search_choices),
            length=loads_without_eviction_policy,
        )

    # Register cache modifiers only for loads and only when the backend has
    # a non-trivial search space.
    loads = env.config_spec.load_cache_modifiers
    stores = env.config_spec.store_cache_modifiers
    assert isinstance(loads.inner, EnumFragment)
    assert isinstance(stores.inner, EnumFragment)
    if loads_without_cache_modifier > 0 and len(loads.inner.choices) > 1:
        loads.length = loads_without_cache_modifier
    if stores_without_cache_modifier > 0 and len(stores.inner.choices) > 1:
        stores.length = stores_without_cache_modifier

    # Indexing applies to ALL loads and stores
    total_count = total_load_count + store_count
    if total_count > 0:
        env.config_spec.indexing = ListOf(
            EnumFragment(choices=env.config_spec.valid_indexing_types()),
            length=total_count,
        )


def _register_atomic_tunables(atomic_count: int) -> None:
    """Register atomic_indexing tunable for all atomic operations."""
    if atomic_count == 0:
        return

    from ..autotuner.config_fragment import EnumFragment
    from ..autotuner.config_fragment import ListOf

    env = CompileEnvironment.current()
    env.config_spec.atomic_indexing = ListOf(
        EnumFragment(choices=env.config_spec.valid_atomic_indexing_types()),
        length=atomic_count,
    )


def _number_prefetches(device_ir: DeviceIR) -> list[torch.fx.Node]:
    """Give each prefetch its ``prefetch_indexing`` slot
    (``memory_ops.PREFETCH_SLOT_META``), one per ``hl.prefetch`` in code
    generation order, and return them in slot order.  It runs before
    reduction rolling copies the nodes (copies keep their meta), so every
    lowering of a prefetch reads its slot."""
    from ..language import memory_ops

    prefetches = list(
        dict.fromkeys(
            node
            for _graph_id, node in codegen_node_order(
                device_ir.graphs, device_ir.root_ids, unreached=False
            )
            if node.op == "call_function" and node.target is memory_ops.prefetch
        )
    )
    for slot, node in enumerate(prefetches):
        node.meta[memory_ops.PREFETCH_SLOT_META] = slot
    return prefetches


def _register_prefetch_tunables(
    prefetches: list[torch.fx.Node], box_possible: list[torch.fx.Node]
) -> None:
    """Register the prefetch_indexing tunable, one entry per prefetch, when
    some prefetch can take the box form (``Backend.prefetch_box_possible``):
    for the others "tensor_descriptor" compiles what "pointer" does."""
    if not box_possible:
        return

    from ..autotuner.config_fragment import EnumFragment
    from ..autotuner.config_fragment import ListOf

    env = CompileEnvironment.current()
    env.config_spec.prefetch_indexing = ListOf(
        EnumFragment(choices=env.config_spec.valid_prefetch_indexing_types()),
        length=len(prefetches),
    )


def _box_possible_prefetches(prefetches: list[torch.fx.Node]) -> list[torch.fx.Node]:
    """The prefetches some config can give the box form
    (``Backend.prefetch_box_possible``)."""
    env = CompileEnvironment.current()

    def value(arg: object) -> object:
        return arg.meta.get("val") if isinstance(arg, torch.fx.Node) else arg

    result = []
    for node in prefetches:
        tensor, index, extra_mask = node.args
        tensor = value(tensor)
        assert isinstance(tensor, torch.Tensor)
        assert isinstance(index, (list, tuple))
        if env.backend.prefetch_box_possible(
            tensor, [value(i) for i in index], extra_mask is not None
        ):
            result.append(node)
    return result


def _register_tensor_descriptor_layout_guards(
    device_ir: DeviceIR, box_prefetches: list[torch.fx.Node]
) -> None:
    env = CompileEnvironment.current()

    from ..language import memory_ops
    from .indexing_strategy import _contiguous_integer_tensor_index

    if not env.config_spec.tensor_descriptor_supported:
        return

    def tensor_arg_value(arg: object) -> object:
        if isinstance(arg, torch.fx.Node):
            return arg.meta.get("val")
        return arg

    def has_derived_block_extent(node: torch.fx.Node) -> bool:
        indices = node.args[1] if len(node.args) > 1 else None
        if not isinstance(indices, (list, tuple)):
            return False
        for index in indices:
            if not isinstance(index, torch.fx.Node):
                continue
            fake = index.meta.get("val")
            if not isinstance(fake, torch.Tensor):
                continue
            info = _contiguous_integer_tensor_index(fake, index)
            if info is not None and env.get_block_id(info.extent) is None:
                return True
        return False

    # A box-form prefetch (``prefetch_indexing``) keys the kernel on its base's
    # alignment (a misaligned base keeps the pointer form); its map needs
    # nothing else.
    for node in box_prefetches:
        tensor = tensor_arg_value(node.args[0])
        assert isinstance(tensor, torch.Tensor)
        env.register_prefetch_alignment_guard(tensor)

    def base_alignments(node: torch.fx.Node) -> tuple[int, ...]:
        # A load a Gluon ring may land padded (an E2M1 operand beside a
        # non-E2M1 one) needs a wider base under a descriptor too.
        if env.backend_name == "gluon" and node.target is memory_ops.load:
            from .triton import gluon_ops

            if gluon_ops.padded_fp4_load(node):
                return (DESCRIPTOR_BASE_ALIGNMENT, gluon_ops.FP4_PADDED_ALIGNMENT)
        return (DESCRIPTOR_BASE_ALIGNMENT,)

    # The slots of the configs that roll no reduction; one that rolls can
    # reorder them (``BoundKernel`` maps them through
    # ``DeviceIR.config_memory_op_fact_pairs``).
    for _graph_id, node, slot in memory_op_slots(device_ir.graphs, device_ir.root_ids):
        tensor = tensor_arg_value(node.args[0])
        if not (isinstance(tensor, torch.Tensor) and 2 <= tensor.ndim <= 5):
            continue
        if node.target in (memory_ops.load, memory_ops.store):
            env.register_tensor_descriptor_layout_guard(
                tensor,
                memory_op_index=slot,
                has_derived_block_extent=has_derived_block_extent(node),
                alignments=base_alignments(node),
            )
        else:
            env.register_tensor_descriptor_layout_guard(
                tensor,
                atomic_op_index=slot,
                has_derived_block_extent=has_derived_block_extent(node),
            )
    # The native packed MXFP8 lowering loads its dot's operands and scale
    # words through host descriptors whatever ``indexing`` says.  This is
    # ``native_packed_mxfp8_kernel``, keeping the match.
    if (
        native_packed_mxfp8_target(env)
        and (found := find_packed_mxfp8(device_ir.graphs)) is not None
    ):
        for operand in found[1]:
            for tensor in (operand.tensor, operand.scale.tensor):
                env.register_native_packed_mxfp8_guard(tensor)


def _root_phases(phases: list[KernelPhase], root_count: int) -> tuple[int, ...]:
    result = [-1] * root_count
    for phase_index, phase in enumerate(phases):
        for root in phase.roots:
            result[root] = phase_index
    assert all(phase >= 0 for phase in result)
    return tuple(result)


def _install_dependency_phases(
    device_ir: DeviceIR,
    root_nodes: list[ast.For],
    dependency_graph: TileDependencyGraph,
    source_phase_starts: frozenset[int],
) -> None:
    predecessors_by_consumer: list[list[int]] = [[] for _ in device_ir.task_families]
    for edge in dependency_graph.edges:
        predecessors_by_consumer[edge.consumer_root].append(edge.producer_root)
    stage_by_root: list[int] = []
    implicit_starts: set[int] = set()
    stage = 0
    for root in range(len(device_ir.task_families)):
        if root in source_phase_starts:
            stage += 1
        if any(
            stage_by_root[producer] == stage
            for producer in predecessors_by_consumer[root]
        ):
            implicit_starts.add(root)
            stage += 1
        stage_by_root.append(stage)

    device_ir.implicit_dependency_starts = frozenset(implicit_starts)
    stage_count = stage_by_root[-1] + 1 if stage_by_root else 0
    roots_by_stage = [[] for _ in range(stage_count)]
    for root, root_stage in enumerate(stage_by_root):
        roots_by_stage[root_stage].append(root)
    device_ir.phases = [
        KernelPhase(
            roots=roots,
            root_nodes=[root_nodes[root] for root in roots],
        )
        for roots in roots_by_stage
    ]
    for phase_index, phase in enumerate(device_ir.phases):
        for root in phase.roots:
            graph_info = device_ir.graphs[device_ir.root_ids[root]]
            assert isinstance(graph_info, RootGraphInfo)
            graph_info.phase_index = phase_index


def fast_math_sensitive_ops(device_ir: DeviceIR, backend: Backend) -> list[str]:
    """Names of the floating-point operations in ``device_ir`` that the
    ``fast_math`` setting would lower to approximate forms on ``backend``,
    sorted (``Backend.fast_math_name``)."""
    names: set[str] = set()
    for graph_info in device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function":
                continue
            val = node.meta.get("val")
            if not (isinstance(val, torch.Tensor) and val.dtype.is_floating_point):
                continue
            name = backend.fast_math_name(node)
            if name is not None:
                names.add(name)
    return sorted(names)


def fast_math_unused_ops(device_ir: DeviceIR) -> list[str]:
    """The operations ``exc.FastMathUnused`` names for ``device_ir``: none when
    ``fast_math`` is on or the backend does not warn."""
    env = CompileEnvironment.current()
    if env.settings.fast_math or not env.backend.warns_fast_math_unused:
        return []
    return fast_math_sensitive_ops(device_ir, env.backend)


def warn_fast_math_unused(ops: list[str]) -> None:
    """Warn once per kernel when ``fast_math`` is off and the kernel has
    operations the setting would speed up (``exc.FastMathUnused``): ``ops``,
    read from the traced graphs (``fast_math_unused_ops``), unless the backend
    has since found that the setting changes none of the kernel's code
    (``Backend.fast_math_reaches_code``)."""
    backend = CompileEnvironment.current().backend
    if ops and backend.fast_math_reaches_code():
        warning(exc.FastMathUnused(", ".join(ops)))


def _traced_expr(value: object) -> sympy.Expr | None:
    """``value`` (an int, a symbolic int, bool or float, or an FX node of
    one) as the trace has it, before the shape environment replaced a
    symbol of it by a value (``SymNode._expr``: ``b = n > 3`` keeps ``n``);
    None for another value (a tensor's element)."""
    if isinstance(value, torch.fx.Node):
        value = value.meta.get("val")
    if type(value) is int:
        return sympy.Integer(value)
    if isinstance(value, (torch.SymInt, torch.SymBool, torch.SymFloat)):
        return cast("sympy.Expr", value.node._expr)
    return None


def _host_text(expr: sympy.Expr) -> str | None:
    """``expr`` as host code from its symbols' host names, without the
    shape environment's replacements; None where a symbol is no value of
    the host function (the device loop computes it).  A name stands for
    its symbol's kind (``named_symbol``): a float argument's symbol named
    as an integer would print ``math.floor(s)`` as ``s``."""
    origins = HostFunction.current().expr_to_origin
    names = {}
    for symbol in expr.free_symbols:
        origin = origins.get(symbol)
        if origin is None or not origin.origin.is_host():
            return None
        names[symbol] = named_symbol(
            cast("sympy.Symbol", symbol), origin.origin.host_str()
        )
    return pexpr(expr.xreplace(names))


def refuse_replaced_power_scalars(device_ir: DeviceIR) -> None:
    """Refuse a kernel whose integer power has a scalar argument, exponent
    or base, or a loop around it an extent, that the shape environment has
    replaced by a value.  A comparison of a step argument with 1 does so
    where the first call has 1 (``hl.grid(b, e, n)``: the device walk,
    ``WalkDeviceAST``, compares the step of a grid from 0, code generation
    that of any other):
    the device code then computes with that value at every call, where
    eager raises for a negative exponent, computes another power or runs
    another number of iterations.  The powers are integer powers, which the
    trees without these checks bind none of: an exponent's checks
    (``settle_host_scalar_checks`` keeps them on their nodes) have a
    ``refusal``, and a scalar without a check (a base, a bool exponent) is
    recorded on its node with the extents of the loops around it, whatever
    their step, under a branch as well (``INTEGER_POWER_SCALAR``).  Called
    once the device code is generated, when every such replacement has been
    made.  What is refused is a scalar or an extent that reaches the
    lowering as a traced value; a tensor's size so replaced is refused too,
    although dispatch keys it (``BoundKernel._guarded_input_facts``).  A
    read of the argument after the device
    loop that replaced it is the value already (``WalkDeviceAST.visit``
    folds it), and the power computes with that value at every call
    (KNOWN_GAPS.md, dispatch-does-not-key-guarded-values)."""
    env = CompileEnvironment.current()
    origins = HostFunction.current().expr_to_origin
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            records = [
                check
                for check in node.meta.get(HOST_SCALAR_CHECKS, ())
                if check.refusal
            ]
            if INTEGER_POWER_SCALAR in node.meta:
                records.append(node.meta[INTEGER_POWER_SCALAR])
            for check in records:
                symbols = check.scalar.free_symbols.union(
                    *(size.free_symbols for size in check.reached)
                )
                # A symbol that ``hl.specialize`` replaced is a key of the
                # binding (``specialized_vars``): each value has its own.
                replaced = sorted(
                    origins[symbol].origin.host_str()
                    for symbol in symbols
                    if symbol in origins
                    and symbol not in env.specialized_vars
                    and env.shape_env.replace(symbol) != symbol
                )
                if not replaced:
                    continue
                name = replaced[0]
                with node.meta["location"]:
                    raise env.backend.unsupported(
                        "an integer power whose scalar (its exponent or its "
                        "base), or the extent of a loop around it, is an "
                        f"argument `{name}` that the kernel also compares with a "
                        "number where it is traced (a loop "
                        f"`hl.grid(b, e, {name})` compares its step with 1): the "
                        f"trace then holds `{name}` as its value at the first call, "
                        "and the kernel would compute with that value at every "
                        "call, where PyTorch computes with the argument and raises "
                        "for a negative exponent. Step the loop by a number "
                        "(`hl.grid(b, e, 2)`), or make the argument a value of the "
                        f"kernel's binding (`{name} = hl.specialize({name})`)"
                    )


def _scale_reach(
    graph_id: int,
    device_ir: DeviceIR,
    parents: dict[int, tuple[int, torch.fx.Node]],
    reached: dict[int, tuple[sympy.Expr, ...]],
) -> tuple[sympy.Expr, ...] | None:
    """Positive extents for a scale under a branch or a computed loop.

    A linear condition on a tile's begin holds somewhere iff it holds
    at the endpoint that maximizes it. Two conditions on the same axis
    need not hold at the same coordinate. Leave those, and data-dependent
    conditions, for the actual operation on the device.
    """
    env = CompileEnvironment.current()
    host = HostFunction.current()
    used: set[int] = set()
    guards: list[sympy.Expr] = []
    while graph_id not in reached:
        if graph_id not in parents:
            return None
        parent, node = parents[graph_id]
        if node.target is _tracing_ops._if:
            test = _traced_expr(node.args[0])
            if not isinstance(
                test, (sympy.Gt, sympy.Ge, sympy.Lt, sympy.Le, sympy.Eq, sympy.Ne)
            ):
                return None
            if not all(arg.is_integer for arg in test.args):
                return None
            if node.args[2] == graph_id:
                test = test.negated
            if isinstance(test, (sympy.Eq, sympy.Ne)):
                guards.append(sympy.Piecewise((1, test), (0, True)))
            else:
                inclusive = int(isinstance(test, (sympy.Ge, sympy.Le)))
                guards.append(sympy.Add(test.gts, -test.lts, inclusive))
        elif _tracing_ops.is_for_loop_target(node.target):
            loop = device_ir.graphs[graph_id]
            assert isinstance(loop, ForLoopGraphInfo)
            for block in loop.block_ids:
                starts = env.loop_starts.get(block)
                size = _traced_expr(env.block_sizes[block].size)
                if size is None or not starts or len(starts) != 1:
                    return None
                step = _traced_expr(starts[0][1])
                if step is None:
                    return None
                guards.append(sympy.Mul(size, step))
        else:
            return None
        graph_id = parent

    result = list(reached[graph_id])
    for guard in reversed(guards):
        for symbol in guard.free_symbols:
            info = host.expr_to_origin.get(symbol)
            if symbol in env.tunable_symbols:
                continue
            if info is None:
                return None
            origin = info.origin
            if origin.is_host() or isinstance(origin, BlockSizeOrigin):
                continue
            if not isinstance(origin, TileBeginOrigin):
                return None
            block = origin.block_id
            starts = env.loop_starts.get(block)
            if block in used or not starts or len(starts) != 1:
                return None
            used.add(block)
            begin = _traced_expr(starts[0][0])
            axis = env.block_sizes[block]
            size = _traced_expr(axis.size)
            if (
                begin is None
                or size is None
                or not host.is_host_scalar_expr(begin)
                or not host.is_host_scalar_expr(size)
            ):
                return None
            # The coordinate must occur only as a linear term.
            coefficient = guard.coeff(symbol)
            if coefficient not in (1, -1) or sympy.Add(
                guard, sympy.Mul(-coefficient, symbol)
            ).has(symbol):
                return None
            if coefficient == 1:
                width = axis.symbol()
                last = FloorDiv(sympy.Add(size, -1), width)
                begin = sympy.Add(begin, sympy.Mul(last, width))
            guard = guard.xreplace({symbol: begin})
        result.append(guard)
    return tuple(result)


def _lift_rounded_integer_operands(graph: torch.fx.Graph) -> None:
    """Finish integer arithmetic before a narrow launch for floating uses.

    In ``x + (math.trunc(s % r) + 1)``, both the truncation and the sum
    can exceed int32. Sending the truncation as a float instead can lose
    low bits needed by the sum. Capture the final value in the graph
    that reads it, so its usual branch and empty-loop guards still apply.
    """
    env = CompileEnvironment.current()
    origins = HostFunction.current().expr_to_origin
    for node in graph.nodes:
        if node.op != "call_function":
            continue
        # masked_fill's scalar_tensor has a sym_float between the
        # arithmetic and the floating consumer. Convert only once.
        source = node.args[0] if node.target is torch.sym_float else node
        if not isinstance(source, torch.fx.Node) or not isinstance(
            source.meta.get("val"), torch.SymInt
        ):
            continue
        expr = _traced_expr(source)
        if (
            expr is None
            or expr.is_Symbol
            or not any(
                (info := origins.get(sym)) and integer_arithmetic(info.origin)
                for sym in expr.free_symbols
            )
        ):
            continue
        floating = [
            user
            for user in node.users
            if (source is node or user.target is torch.ops.aten.scalar_tensor.default)
            and user.target is not torch.sym_float
            and not isinstance(user.meta.get("val"), torch.SymBool)
            and not _needs_integer_scalar(user, node)
        ]
        if not floating:
            continue
        origin = _host_number(expr, integer=True)
        if not isinstance(origin, ScalarArithmeticOrigin) or not origin.guarded:
            continue
        # Keep any use as an index or integer operand on its signed path.
        value = env.cached_create_unbacked_symint(("rounded_operand", expr))
        symbol = _symint_sympy_symbol(value)
        origins[symbol] = SymbolOrigin(dataclasses.replace(origin, integer=True))
        with graph.inserting_before(node):
            capture = graph.call_function(
                _tracing_ops._get_symnode, (env.sympy_debug(symbol),)
            )
        capture.meta.update(
            val=value, location=node.meta["location"], helion_host_scalar=True
        )
        for user in floating:
            if user.target in hl._MEMORY_OPS:
                # The same integer can also occur in the address.
                for index in (2, 3) if user.target is hl.atomic_cas else (2,):
                    if user.args[index] is node:
                        user.update_arg(index, capture)
            elif user.target is hl.full:
                user.update_arg(1, capture)
            else:
                user.replace_input_with(node, capture)


def _needs_integer_scalar(user: torch.fx.Node, node: torch.fx.Node) -> bool:
    """Does this user need every bit of an integer launch argument?"""
    if user.target is torch.sym_float:
        return False
    if user.target is hl.full and user.args[1] is node:
        return not user.meta["val"].dtype.is_floating_point
    if (
        user.target in hl._MEMORY_OPS
        and user.target is not hl.load
        and (
            user.args[2] is node
            or user.target is hl.atomic_cas
            and user.args[3] is node
        )
    ):
        target = user.args[0]
        if isinstance(target, torch.fx.Node):
            return not target.meta["val"].dtype.is_floating_point
    if isinstance(user.meta.get("val"), torch.SymBool):
        # A comparison lifted as a whole uses the original integer.
        expr = _traced_expr(user)
        if expr is not None and (
            info := HostFunction.current().expr_to_origin.get(expr)
        ):
            if guarded_arithmetic(info.origin):
                return False
    return float_operand_dtype(user, node) is None


def settle_host_scalar_checks(device_ir: DeviceIR) -> None:
    """Keep the checks of host scalars (``HostScalarCheck``) of the
    operations that the host function knows a launch to reach, and settle
    the others.

    The host function makes a check before the launch.  Eager raises when
    it reaches the operation, which it does when every loop around the
    operation has an iteration: a kept check records the sizes of those
    loops (``reached``) and is made when all of them are positive.  Under a
    branch (``if``, ``while``), or in a loop whose range or step the device
    loop computes, a scale can have a more precise host guard
    (``_scale_reach``), or be checked on the device. A power's check is
    dropped there, or the kernel is refused when it has a ``refusal``.
    A check names its scalar and the sizes of its loops as the trace has
    them (``_traced_expr``), so it reads the values of each call; a kept
    check one of whose symbols the shape environment replaced by a value
    is judged once the device code is generated
    (``refuse_replaced_power_scalars``)."""
    env = CompileEnvironment.current()
    origins = HostFunction.current().expr_to_origin

    def sizes(
        block_ids: Sequence[int], steps: Sequence[object]
    ) -> tuple[sympy.Expr, ...] | None:
        """For the loop over ``block_ids`` with ``steps``, the sizes that are
        positive when it has an iteration: the extent of an ascending
        dimension, and of a descending one its negation (the extent is the
        end less the begin).  None when the host function cannot tell: an
        extent that is no value of it, a step whose sign is not known."""
        found = []
        for block_id, step in zip(block_ids, steps, strict=True):
            info = env.block_sizes[block_id]
            if not isinstance(info.size, (int, torch.SymInt)):
                return None
            if not isinstance(step, int) or step == 0:
                return None
            # The extent as traced: a comparison of an argument with 1 can
            # replace it by its value at the first call (``_traced_expr``).
            numel = cast("sympy.Expr", _traced_expr(info.size))
            if not all(
                (origin := origins.get(symbol)) is not None and origin.origin.is_host()
                for symbol in numel.free_symbols
            ):
                return None
            found.append(numel if step > 0 else -numel)
        return tuple(found)

    reached: dict[int, tuple[sympy.Expr, ...]] = {}
    pending: list[int] = []

    def reach(
        graph_id: int,
        outer: tuple[sympy.Expr, ...],
        block_ids: Sequence[int],
        steps: Sequence[object],
    ) -> None:
        loop = sizes(block_ids, steps)
        if loop is not None and graph_id not in reached:
            reached[graph_id] = outer + loop
            pending.append(graph_id)

    for root_id, block_ids, root in zip(
        device_ir.root_ids, device_ir.grid_block_ids, device_ir.root_nodes, strict=True
    ):
        # A top-level ``hl.grid`` runs one iteration a program, whatever its
        # step, which the config spec holds where it is a literal
        # (``literal_root_grid_steps``; None for any other step, whose sign
        # the host function does not know).  A tile steps upward.
        # pyrefly: ignore [missing-attribute]
        inner = root.iter._type_info.inner
        parts = inner.unpack() if isinstance(inner, SequenceType) else [inner]
        steps: list[object] = []
        for block_id, part in zip(block_ids, parts, strict=True):
            if isinstance(part, GridIndexType):
                steps.append(env.config_spec.literal_root_grid_steps[block_id])
            else:
                steps.append(1)
        reach(root_id, (), block_ids, steps)
    while pending:
        graph_id = pending.pop()
        for node in device_ir.graphs[graph_id].graph.nodes:
            if node.op == "call_function" and _tracing_ops.is_for_loop_target(
                node.target
            ):
                for child in control_flow_child_graph_ids(node):
                    loop = device_ir.graphs[child]
                    assert isinstance(loop, ForLoopGraphInfo)
                    steps = [1] * len(loop.block_ids)
                    if node.target is _tracing_ops._for_loop_step:
                        steps = [1 if step is None else step for step in node.args[4]]
                    reach(child, reached[graph_id], loop.block_ids, steps)

    def extents(block_ids: Sequence[int]) -> tuple[sympy.Expr, ...]:
        """The extents of the loop over ``block_ids`` as traced, whatever its
        step: ``refuse_replaced_power_scalars`` reads their symbols alone."""
        found = (_traced_expr(env.block_sizes[b].size) for b in block_ids)
        return tuple(extent for extent in found if extent is not None)

    # The extents of every loop around every graph, through branches as
    # well: the scalar of an integer power that has no check (a base, a bool
    # exponent) needs no reach for a check, and a loop extent around it that
    # the shape environment replaced is refused wherever the power stands
    # and whatever the loop's step (``refuse_replaced_power_scalars``).
    around: dict[int, tuple[sympy.Expr, ...]] = {
        root_id: extents(block_ids)
        for root_id, block_ids in zip(
            device_ir.root_ids, device_ir.grid_block_ids, strict=True
        )
    }
    parents: dict[int, tuple[int, torch.fx.Node]] = {}
    walk = list(around)
    while walk:
        graph_id = walk.pop()
        for node in device_ir.graphs[graph_id].graph.nodes:
            for child in control_flow_child_graph_ids(node):
                if child in around:
                    continue
                parents[child] = (graph_id, node)
                own: tuple[sympy.Expr, ...] = ()
                if _tracing_ops.is_for_loop_target(node.target):
                    loop = device_ir.graphs[child]
                    assert isinstance(loop, ForLoopGraphInfo)
                    own = extents(loop.block_ids)
                around[child] = around[graph_id] + own
                walk.append(child)
    captures: dict[sympy.Basic, list[tuple[torch.fx.Node, bool]]] = {}
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if (
                (
                    node.target is _tracing_ops._get_symnode
                    or isinstance(node.meta.get("val"), torch.SymBool)
                )
                and (symbol := _traced_expr(node)) is not None
                and (origin := origins.get(symbol)) is not None
                and guarded_arithmetic(origin.origin)
            ):
                # As for checked scales, execute Python arithmetic only
                # where the device statement runs. Different uses can have
                # different conditions, or a condition only the device knows.
                path = reached.get(info.graph_id)
                if path is None:
                    path = _scale_reach(info.graph_id, device_ir, parents, reached)
                uses = device_ir.scalar_extents
                if isinstance(node.meta.get("val"), torch.SymInt):
                    integer = any(
                        _needs_integer_scalar(user, node) for user in node.users
                    )
                    captures.setdefault(symbol, []).append((node, integer))
                    if integer:
                        uses = device_ir.integer_scalar_extents
                previous = uses.setdefault(symbol, path)
                if previous != path:
                    # Reading in an outer loop guarantees a read whenever
                    # the inner one runs. Otherwise check at each use.
                    if previous is None or path is None:
                        uses[symbol] = None
                    elif previous[: len(path)] == path:
                        uses[symbol] = path
                    elif path[: len(previous)] != previous:
                        uses[symbol] = None
            checks = node.meta.pop(HOST_SCALAR_CHECKS, None)
            if INTEGER_POWER_SCALAR in node.meta and info.graph_id in around:
                node.meta[INTEGER_POWER_SCALAR] = node.meta[
                    INTEGER_POWER_SCALAR
                ]._replace(reached=around[info.graph_id])
            if checks is None:
                continue
            if info.graph_id in reached:
                node.meta[HOST_SCALAR_CHECKS] = [
                    check._replace(reached=reached[info.graph_id]) for check in checks
                ]
                continue
            for check in checks:
                if check.scale_dtype is not None:
                    path = _scale_reach(info.graph_id, device_ir, parents, reached)
                    if path is None:
                        node.meta[DEVICE_SCALE_CHECK] = check
                    else:
                        node.meta[HOST_SCALAR_CHECKS] = [check._replace(reached=path)]
                    continue
                if check.refusal:
                    with node.meta["location"]:
                        raise env.backend.unsupported(check.refusal)

    # A signed argument suffices when its check runs on every floating
    # read. Otherwise a skipped integer operand must stay integral even
    # when the floating operand needs a value outside the launcher range.
    for symbol in (
        device_ir.integer_scalar_extents.keys() & device_ir.scalar_extents.keys()
    ):
        signed = device_ir.integer_scalar_extents[symbol]
        path = device_ir.scalar_extents[symbol]
        if signed is None or path is None or path[: len(signed)] != signed:
            for node, integer in captures[symbol]:
                node.meta[_tracing_ops.INTEGER_SCALAR_READ] = integer


def lower_to_device_ir(func: HostFunction) -> DeviceIR:
    device_ir = DeviceIR()
    device_ir.host_function = func
    with func, device_ir, compile_lock:
        env = CompileEnvironment.current()
        # From this point the FX value edges supply each logical shape.
        env.has_padded_factories = bool(env.logical_factory_shapes)
        env.logical_factory_shapes.clear()
        env.renew_pinned_subscript_extents()
        env.renew_factory_pinned_extents()
        visitor = WalkHostAST(device_ir)
        with preserve_float_operations(env, device_trace=True):
            for stmt in func.body:
                visitor.visit(stmt)
        propagate_float_joins(func)
        visitor.flush_phases()
        device_ir.phases = visitor.phases
        device_ir.root_nodes = visitor.root_nodes
        if env.codegen_name == "triton":
            from .indexing_strategy import track_tile_selections

            track_tile_selections(device_ir.graphs)
        func.compiler_state.updates_in_place |= any(
            isinstance(node.target, torch._ops.OpOverload)
            and node.target._schema.is_mutable
            for info in device_ir.graphs
            for node in info.graph.nodes
        )
        func.compiler_state.names_share_variables = (
            func.compiler_state.updates_in_place
            or any(
                _changes_a_value_with_two_names(node, device_ir.graphs.__getitem__)
                for info in device_ir.graphs
                for node in info.graph.nodes
            )
        )
        source_root_phases = _root_phases(device_ir.phases, len(device_ir.root_ids))
        source_phase_starts = frozenset(
            phase.roots[0] for phase in device_ir.phases[1:]
        )
        for phase_idx, phase in enumerate(device_ir.phases):
            for ridx in phase.roots:
                graph_info = device_ir.graphs[device_ir.root_ids[ridx]]
                assert isinstance(graph_info, RootGraphInfo)
                graph_info.phase_index = phase_idx
        # If there are no top-level device loops, we cannot generate a valid kernel.
        # Raise a friendly error instead of emitting an empty Triton function body.
        if len(device_ir.root_ids) == 0:
            raise exc.NoDeviceLoopsInKernel
        from ..language.random_ops import rewrite_implicit_random_ops

        drop_written_bounds(graph.graph for graph in device_ir.graphs)
        drop_ruled_out_infinities(device_ir)
        # Resolve source-level sizes before RNG lowering introduces internal
        # size queries that identify physical tile coordinates.
        extents = restate_reduction_extents()
        for graph in device_ir.graphs:
            resolve_reduction_sizes(graph.graph, extents)
        merged_rdims = merge_reduction_dims(device_ir.graphs)
        backend = CompileEnvironment.current().backend
        backend.rewrite_device_ir(DeviceIRStage.BEFORE_RANDOM_OPS, func, device_ir)
        for graph in device_ir.graphs:
            rewrite_implicit_random_ops(
                graph.graph,
                native_words=not isinstance(graph, HelperFunctionGraphInfo),
            )
        fast_math_ops = fast_math_unused_ops(device_ir)
        backend.rewrite_device_ir(DeviceIRStage.BEFORE_GRAPH_LOWERINGS, func, device_ir)
        # After the backend's rewrites: a native plan they prove may ignore the setting.
        warn_fast_math_unused(fast_math_ops)
        for graph in device_ir.graphs:
            prepare_graph_lowerings(graph.graph)
        settle_host_scalar_checks(device_ir)
        backend.rewrite_device_ir(DeviceIRStage.AFTER_GRAPH_LOWERINGS, func, device_ir)
        pin_unflattened_loops(device_ir)
        is_pallas = CompileEnvironment.current().backend.name == "pallas"
        if is_pallas:
            from .pallas.canonicalize_jagged_bounds import canonicalize_jagged_bounds

            canonicalize_jagged_bounds(device_ir.graphs)
        for graph in device_ir.graphs:
            validate_host_tensor_usage(graph.graph)
            add_tile_with_offset_metadata(graph)
            remove_unnecessary_tile_index(graph.graph)
            if is_pallas:
                defer_pallas_load_masks(graph.graph)
            remove_unnecessary_masking(graph.graph)
        mask_loop_carries(device_ir.graphs)

        if (
            func.stable_alias_sources
            and (spec := CompileEnvironment.current().config_spec).range_num_stages
            and "range_num_stages" in spec.supported_config_keys()
        ):
            from .loop_dependency_checker import pin_range_num_stages_for_host_aliases

            pin_range_num_stages_for_host_aliases(device_ir)

        warp_specialize_specs = (
            CompileEnvironment.current().config_spec.range_warp_specialize
        )
        if warp_specialize_specs:
            from .loop_dependency_checker import intra_loop_raw_reread_block_ids

            # A loop that stores and then re-reads the same storage (or reads
            # and then overwrites it) cannot be warp-specialized (see
            # intra_loop_raw_reread_block_ids); its slot stays in the config
            # space pinned to None.
            # The walk reads the IR's task origins (index ranges).
            with HostFunction.current().lent_device_ir(device_ir):
                reread_block_ids = intra_loop_raw_reread_block_ids(
                    device_ir.graphs,
                    device_ir.root_ids,
                    device_ir.grid_block_ids,
                    backend,
                )
            for spec in warp_specialize_specs:
                if reread_block_ids.intersection(spec.block_ids):
                    spec.pinned = True

        backend.rewrite_device_ir(
            DeviceIRStage.AFTER_WARP_SPECIALIZE_PINNING, func, device_ir
        )

        # TODO(hinriksnaer): extract into a separate step? everything below
        # is post-processing computed from the completed DeviceIR.
        from .epilogue_subtiling import has_epilogue_subtiling_candidate

        has_epilogue_subtile_candidate = has_epilogue_subtiling_candidate(
            graph_info.graph for graph_info in device_ir.graphs
        )
        config_spec = CompileEnvironment.current().config_spec
        config_spec.epilogue_subtile_candidate_enabled = has_epilogue_subtile_candidate
        config_spec.epilogue_subtile_k_hint = 0
        config_spec.epilogue_subtile_autotune_choices = None
        backend.rewrite_device_ir(
            DeviceIRStage.AFTER_EPILOGUE_SUBTILE_DETECTION, func, device_ir
        )
        # Phase 1: roll + register the reduction_loops spec. The ReductionKernelFact is built
        # in Phase 3 (after analysis derives memory_op_facts) so it can read the enriched
        # load/store facts.
        retirable_rdims = merged_rdims | device_ir.retirable_reduction_block_ids
        if retirable_rdims:
            # Merged dims can leave their per-dim rdims unused, and so can a
            # rewrite that removed the reductions over a dim.  Stop treating
            # them as reductions, or they would gain unused tuning slots and
            # rolling analysis. CuTe would also claim a thread axis for each.
            # Only rdims nothing uses are demoted: a later slice of the same
            # extent would come from a subscript that kept the rdim in use.
            from .active_blocks import unused_block_ids

            unused_rdims = unused_block_ids(
                device_ir.graphs,
                retirable_rdims,
                used_block_ids=device_ir.codegen_active_block_ids,
            )
            for block_id in unused_rdims:
                block = CompileEnvironment.current().block_sizes[block_id]
                block.retire_reduction()
        prefetches = _number_prefetches(device_ir)
        device_ir.register_rollable_reductions()
        backend.register_search_surface(device_ir, config_spec)
        if len(device_ir.root_ids) > 1 and not backend.roots_fissioned(
            CompileEnvironment.current()
        ):
            # xyz is not supported with shared program IDs. Non-tcgen05
            # persistent kernels are allowed; tcgen05 persistent has a
            # single-root scheduler/grid contract today.
            config_spec.disallow_pid_type(
                "xyz",
                reason="multiple root loops share program IDs; xyz grids are not "
                "supported with shared program IDs",
            )
        backend.rewrite_device_ir(
            DeviceIRStage.AFTER_MULTI_ROOT_PID_RESTRICTION, func, device_ir
        )

        # Build structural and liveness observations once, after reduction rolling has
        # finalized the graph set. Specialized fact passes consume this shared analysis.
        from .device_ir_analysis import DeviceIRAnalysis
        from .device_ir_analysis import check_pre_wait_loops

        env = CompileEnvironment.current()
        analysis = DeviceIRAnalysis.build(device_ir, env)
        config_spec.kernel_grid_fact = analysis.kernel_grid_fact
        # After the grid topology is recorded: the floors budget each root
        # grid separately, so this must see ``kernel_grid_fact``.
        grid_policy = config_spec.backend.autotune_grid_policy(config_spec)
        if grid_policy.raise_independent_axis_block_size_minimums:
            config_spec.raise_grid_block_minimums()
        backend.rewrite_device_ir(
            DeviceIRStage.AFTER_ANALYSIS, func, device_ir, analysis=analysis
        )

        # Collect per-load/store metadata so heuristics can map each Config.indexing
        # slot to its graph op.
        memory_op_facts = analysis.memory_op_facts(device_ir, env, func)
        check_pre_wait_loops(device_ir, env, func)
        tile_accesses = analysis.tile_accesses(device_ir, env, func)
        config_spec.memory_op_facts = memory_op_facts
        from .. import _dist_utils
        from .tile_dependency import build_tile_dependency_graph

        if len(device_ir.task_families) > 1 and not env.backend.roots_fissioned(env):
            # Ranks check that they agree at the first launch, not here.
            group_name = env.process_group_name
            group = (
                _dist_utils._resolve_process_group(group_name)
                if group_name is not None
                else None
            )
            world_size = (
                torch.distributed.get_world_size(group) if group is not None else 1
            )
            graph = build_tile_dependency_graph(
                tile_accesses,
                device_ir=device_ir,
                root_phases=source_root_phases,
                world_size=world_size,
            )
            if source_phase_starts and graph.edges:
                if all(
                    source_root_phases[edge.producer_root]
                    != source_root_phases[edge.consumer_root]
                    for edge in graph.edges
                ):
                    # Cross-rank dependencies across a barrier, and no
                    # tile-dependency stage to schedule them in.
                    raise exc.CrossLoopSchedulingError(
                        "a cross-rank tile dependency across an hl.barrier() in "
                        "a kernel without tile-dependency stages is not "
                        "supported yet"
                    )
                # A megakernel: one schedule, whose root barriers order the
                # same-rank dependencies an hl.barrier() crosses.
                graph = dataclasses.replace(
                    build_tile_dependency_graph(
                        tile_accesses, device_ir=device_ir, world_size=world_size
                    ),
                    barrier_starts=source_phase_starts,
                )
            device_ir.tile_dependency_graph = graph
            cross_rank = device_ir.tile_dependency_graph.crosses_ranks()
            if config_spec.supports_config_key("cross_loop_transport"):
                # A mirror is polled by a Gluon ring's producers only.
                entries = device_ir.tile_dependency_graph.transport_entries(
                    mirrors=env.backend_name == "gluon"
                )
                config_spec.cross_loop_transport_entries = entries
                config_spec.cross_loop_transport = ListOfChoices(
                    EnumFragment(choices=TRANSPORTS),
                    length=len(entries),
                    choices=tuple(entry.choices for entry in entries),
                )
            _install_dependency_phases(
                device_ir,
                visitor.root_nodes,
                device_ir.tile_dependency_graph,
                source_phase_starts,
            )
            # Dropped hint edges were the kernel's only dependencies.
            config_spec.cross_loop_pipeline_retired = (
                bool(device_ir.tile_dependency_graph.unordered_hint_reads)
                and not device_ir.implicit_dependency_starts
            )
            if device_ir.implicit_dependency_starts and not (
                env.backend.lower_dependency_phases_as_ordered_launches(func, device_ir)
            ):
                if env.device.type != "cuda" or not config_spec.supports_config_key(
                    "cross_loop_pipeline"
                ):
                    edge = next(
                        edge
                        for edge in device_ir.tile_dependency_graph.edges
                        if edge.consumer_root in device_ir.implicit_dependency_starts
                    )
                    names = sorted(edge.tensor_names)
                    raise exc.LoopDependencyError(
                        names[0] if names else "tensor allocation"
                    )
                reason = (
                    "tile dependencies require a persistent blocked kernel for "
                    "tile-dependency scheduling"
                )
                # Peer transports order static and dynamic schedules alike; only
                # static ones, and dynamic ones with a gluon ring's claimed roots
                # (ConfigSpec.normalize checks the config), mark guard-skipped
                # tasks for inband scatters.
                graph = device_ir.tile_dependency_graph
                allowed = (
                    ("static", "dynamic") if cross_rank else VALID_CROSS_LOOP_PIPELINES
                )
                if env.backend_name != "gluon" and any(
                    graph.scatter_position(allocation_id) is not None
                    for allocation_id in graph.inband_allocation_ids
                ):
                    allowed = ("static",)
                choices = tuple(
                    pipeline
                    for pipeline in env.backend.cross_loop_pipelines()
                    if pipeline in allowed
                )
                if not choices:
                    raise exc.BackendUnsupported(
                        env.backend.name,
                        "tile dependencies that require cross_loop_pipeline in "
                        f"{allowed}",
                    )
                if (
                    not cross_rank
                    and choices == ("barrier",)
                    and env.backend.barrier_allows_pid_type("persistent_interleaved")
                ):
                    # Both persistent layouts preserve the barrier. Arrival
                    # counters and peer transport still need blocked ownership.
                    env.require_persistent(
                        reason="local grid barriers require a persistent kernel"
                    )
                else:
                    env.require_persistent_blocked(reason)
                config_spec.enable_cross_loop_pipeline(choices=choices)
                if config_spec.supports_config_key("cross_loop_tmem_prefetch"):
                    for block_ids in env.backend.tmem_prefetch_candidates(device_ir):
                        config_spec.cross_loop_tmem_prefetch.append(
                            CrossLoopTmemPrefetchSpec(block_ids)
                        )
                if config_spec.supports_config_key("cross_loop_dsmem"):
                    config_spec.cross_loop_dsmem.length = len(graph.dsmem_candidates)
                    config_spec.cross_loop_dsmem_slabs = dsmem_slab_facts(
                        graph, device_ir.root_ids
                    )
        if not device_ir.implicit_dependency_starts and not env.has_barrier:
            # Root loops that wait for each other need all of their programs on the GPU at
            # once.  With the registers that the splits of a view take, configs that
            # launch would no longer fit (KNOWN_GAPS.md,
            # view-in-root-loops-that-wait-for-each-other).
            env.views_in_order, regrouped = order_of_views(
                [
                    info
                    for info in device_ir.graphs
                    # Those hold copies of the views, whose sums end outside of them.
                    if not isinstance(info, ReductionLoopGraphInfo)
                ]
            )
            if regrouped:
                config_spec.pin_reduction_loops(regrouped, _REGROUPED_REASON)
                device_ir._offer_reduction_fusion()
        config_spec.multi_phase = len(device_ir.phases) > 1
        if config_spec.supports_config_key("pallas_load_buffer_count"):
            config_spec.pallas_load_buffer_count.length = sum(
                isinstance(arg, torch.Tensor)
                for arg in LiftGraphArgs(dict(func.params.arguments)).get_graph_args()
            )
        if config_spec.supports_config_key("pallas_worklist_buffer_count"):
            config_spec.pallas_worklist_buffer_count.length = sum(
                isinstance(arg, torch.Tensor)
                for arg in LiftGraphArgs(dict(func.params.arguments)).get_graph_args()
            )
        if config_spec.supports_config_key("pallas_indirect_access_mode"):
            from .pallas.tensorcore_plan import indirect_access_modes

            config_spec.pallas_indirect_access_modes = indirect_access_modes(device_ir)
        load_count = sum(f.kind == "load" for f in memory_op_facts)
        _register_load_store_tunables(
            load_count,
            sum(f.eviction_index is not None for f in memory_op_facts),
            # cache_modifier is tuned for every load (no per-load override)
            load_count,
            sum(f.kind == "store" for f in memory_op_facts),
            [f.indexing_index for f in memory_op_facts if f.kind == "store"],
        )
        _register_atomic_tunables(_count_device_atomics(device_ir))
        box_prefetches = _box_possible_prefetches(prefetches)
        _register_prefetch_tunables(prefetches, box_prefetches)
        _register_tensor_descriptor_layout_guards(device_ir, box_prefetches)

        # Accumulator facts are a standalone, reduction-agnostic fact layer (any heuristic
        # may read them), so build them independently of the reduction facts. Must run
        # after the rolling (it walks the rolled loop subgraphs).
        config_spec.accumulator_facts = device_ir.build_accumulator_facts(analysis)
        # Build the reduction descriptors and candidate-resolved liveness facts.
        device_ir.build_reduction_kernel_fact(
            memory_op_facts,
            analysis,
        )
        # Phase 3b: compose the whole-kernel contraction fact for ANY kernel with a matmul,
        # so both matmul front ends read one description of the workload (axis roles, knob
        # competition, per-dot placement/work, peak liveness).
        device_ir.build_kernel_matmul_fact(analysis)
        backend.rewrite_device_ir(
            DeviceIRStage.AFTER_KERNEL_MATMUL_FACT, func, device_ir, analysis=analysis
        )
        # Phase 4: compose a matmul + reduction-over-output epilogue fact when a matmul AND a
        # register-resident epilogue reduction co-occur (matmul_rms_norm etc.).
        device_ir.build_matmul_reduction_epilogue_facts()
        # Phase 5: record a PointwiseElementwiseFact for a PURE elementwise kernel (no
        # reduction/matmul/accumulator fact) so the pointwise seed can size a BW-saturating
        # tile instead of the starved block_size=32 default.
        device_ir.build_pointwise_facts(analysis)
        backend.rewrite_device_ir(
            DeviceIRStage.AFTER_POINTWISE_FACTS, func, device_ir, analysis=analysis
        )

        return device_ir


@dataclasses.dataclass
class HelperFunctionGraphInfo(NodeArgsGraphInfo):
    """Graph info for helper functions in higher-order operations like associative_scan."""

    _param_names: list[str] = dataclasses.field(default_factory=list)
    original_function_name: str | None = dataclasses.field(default=None)
    # A reduction's combine function that its eager mode and its compiled
    # mode call with their operands in different layouts
    # (``helper_function.reduction_layouts_differ``): this graph is the
    # compiled layout's.
    layouts_differ: bool = dataclasses.field(default=False)

    @property
    def name(self) -> str:
        # This property should only be used during registration, not for final names
        # Final names are generated in codegen using the namespace below
        if self.original_function_name:
            return f"{self.original_function_name}_{self.graph_id}"
        return f"helper_function_{self.graph_id}"

    def kwargs(self) -> dict[str, object]:
        return {
            **super().kwargs(),
            "_param_names": [*self._param_names],
            "original_function_name": self.original_function_name,
            "layouts_differ": self.layouts_differ,
        }

    def find_input_nodes(self) -> list[torch.fx.Node]:
        """Find all placeholder nodes (inputs) in the graph."""
        return self.graph.find_nodes(op="placeholder")

    def codegen(self, state: CodegenState) -> list[object]:
        from .helper_function import codegen_helper_function_graph_info

        return codegen_helper_function_graph_info(self, state)


def resolve_scalar_index_aliases(graph: torch.fx.Graph) -> None:
    """A local name for a scalar tensor still indexes from the argument's storage."""
    from ..language._tracing_ops import _host_tensor
    from ..language.atomic_ops import ATOMIC_OPS

    for alias in graph.find_nodes(op="call_function", target=_new_var):
        source = alias.args[0]
        while isinstance(source, torch.fx.Node) and source.target is _new_var:
            source = source.args[0]
        if not isinstance(source, torch.fx.Node) or source.target is not _host_tensor:
            continue
        tensor = source.meta["val"]
        if not isinstance(tensor, torch.Tensor) or tensor.ndim != 0:
            continue
        for user in tuple(alias.users):
            if (
                user.target in (hl.load, hl.store, hl.prefetch)
                or user.target in ATOMIC_OPS
            ):
                indices = user.args[1]
                if isinstance(indices, (list, tuple)) and alias in indices:
                    user.update_arg(1, [source if i is alias else i for i in indices])


def validate_host_tensor_usage(graph: torch.fx.Graph) -> None:
    """
    Validate that scalar _host_tensor ops only flow into allowed operations.
    This replaces the AST visitor context detection with cleaner FX graph validation.
    Only checks 0-dimensional tensors (scalars), not regular tensors.
    Uses decorator metadata to determine which operations allow host tensors.
    """
    from ..language._decorators import is_api_func
    from ..language._tracing_ops import _host_tensor

    for node in graph.find_nodes(op="call_function", target=_host_tensor):
        scalar_tensor_name = node.args[0]
        assert isinstance(scalar_tensor_name, str), scalar_tensor_name

        # Check all users of this scalar _host_tensor node
        for user in node.users:
            if user.op == "call_function":
                # Check if this operation allows host tensors via decorator metadata
                if not (
                    is_api_func(user.target)
                    and getattr(user.target, "_allow_host_tensor", False)
                ):
                    op_name = getattr(user.target, "__name__", str(user.target))
                    raise exc.HostTensorDirectUsage(scalar_tensor_name, op_name)


def add_tile_with_offset_metadata(graph_info: GraphInfo) -> None:
    """
    Recognize tile.index + offset patterns and add metadata to enable tensor descriptor indexing.

    This pass identifies FX nodes that represent `tile.index + offset` (where offset is an
    integer or SymInt), and adds the `tile_with_offset` metadata to those nodes so that
    indexing strategies can generate efficient code (e.g., tensor descriptors) for them.
    """
    graph = graph_info.graph
    env = CompileEnvironment.current()
    add_targets = (operator.add, torch.ops.aten.add.Tensor)
    offset_types = (int, torch.SymInt)
    for node in graph.nodes:
        if (
            node.op != "call_function"
            or node.target not in add_targets
            or node.kwargs
            or len(node.args) != 2
        ):
            continue

        block_id: int | None = None
        total_offset: int | torch.SymInt = 0
        valid = True

        for arg in node.args:
            tile_offset_value: int | torch.SymInt | None = None
            arg_block_id: int | None = None

            if isinstance(arg, torch.fx.Node):
                meta_tile = arg.meta.get("tile_with_offset")
                if meta_tile is not None:
                    arg_block_id = meta_tile.get("block_id")
                    if arg_block_id is None:
                        valid = False
                        break
                    tile_offset_value = meta_tile.get("offset", 0)
                elif (
                    arg.op == "call_function"
                    and arg.target == hl.tile_index
                    and arg.args
                    and isinstance(arg.args[0], torch.fx.Node)
                ):
                    tile_val = arg.args[0].meta.get("val")
                    if isinstance(tile_val, torch.SymInt):
                        arg_block_id = env.get_block_id(tile_val)
                        if arg_block_id is None:
                            valid = False
                            break
                        tile_offset_value = 0
                else:
                    val = arg.meta.get("val")
                    if isinstance(val, offset_types):
                        total_offset = total_offset + val
                        continue

                if arg_block_id is not None:
                    if block_id is not None:
                        valid = False
                        break
                    if tile_offset_value is None:
                        tile_offset_value = 0
                    block_id = arg_block_id
                    total_offset = total_offset + tile_offset_value
                    continue

                val = arg.meta.get("val")
                if isinstance(val, offset_types):
                    total_offset = total_offset + val
                    continue

                valid = False
                break

            if isinstance(arg, offset_types):
                total_offset = total_offset + arg
                continue
            valid = False
            break

        if not valid or block_id is None:
            continue

        node.meta["tile_with_offset"] = {
            "block_id": block_id,
            "offset": total_offset,
        }


def remove_unnecessary_tile_index(graph: torch.fx.Graph) -> None:
    """
    Remove unnecessary tile_index nodes from the graph.
    Passing a tile directly results block_ptrs being supported.
    """
    from .indexing_strategy import REPLACED_TILE_INDEX_META

    for node in graph.find_nodes(op="call_function", target=hl.tile_index):
        for user in [*node.users]:
            if user.op == "call_function" and user.target in (hl.load, hl.store):
                new_args = [*user.args]
                assert isinstance(new_args[1], (list, tuple))
                user.meta[REPLACED_TILE_INDEX_META] = {
                    **user.meta.get(REPLACED_TILE_INDEX_META, {}),
                    **{
                        i: node.meta["val"]
                        for i, x in enumerate(new_args[1])
                        if x is node
                    },
                }
                new_args[1] = [(node.args[0] if x is node else x) for x in new_args[1]]
                user.args = tuple(new_args)
        if len(node.users) == 0:
            graph.erase_node(node)
