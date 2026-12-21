"""What a backend does with the bytes of a packed ``float4_e2m1fn_x2``
tensor.

A byte of such a tensor packs two fp4 values, and the backends that take the
dtype hold the bytes as 8-bit unsigned numbers (the Triton backends bind the
storage as uint8).  Three things that a backend does with a byte are right
for the two values in it: it moves the byte as it is (loads, stores, views,
slices, a gather, a row lookup, ``torch.where``), it says whether two bytes
are the same, and it writes the byte of two zeros.  Helion's own operations
also decode the bytes (``hl.float4_e2m1fn_x2_to_float32``), multiply them in
the scaled contractions, and hand them as raw bits to the code that a
kernel's author writes for them (``hl.inline_asm_elementwise``,
``hl.inline_triton``).  Anything else computes with the bytes or makes
a byte of a number: a sum would add them, a ``relu`` keep every one of
them, a sort order them, a fill with ``1.0`` write the byte 1 and a compare
with ``0.5`` compare each byte, as a number, with it, which is no sum,
sign, order or value of what they pack; and as an index, a mask, the value
of an atomic or the test of an ``if`` a byte would be read as a number.
Eager PyTorch implements none of these for the dtype.
``refuse_packed_operations`` refuses them by name before any code is
generated: it lists what is right for the bytes, among the ATen operations
and among Helion's own, and refuses the rest.  A backend that holds the
bytes this way runs it first in its ``pre_codegen``.
"""

from __future__ import annotations

import inspect
import math
import operator
from typing import TYPE_CHECKING

import torch

from .. import exc
from ..language._tracing_ops import _for_loop
from ..language._tracing_ops import _for_loop_step
from ..language._tracing_ops import _host_tensor
from ..language._tracing_ops import _if
from ..language._tracing_ops import _inductor_lowering_extra
from ..language._tracing_ops import _mask_select
from ..language._tracing_ops import _mask_to
from ..language._tracing_ops import _new_var
from ..language._tracing_ops import _phi
from ..language._tracing_ops import _while_loop
from ..language.creation_ops import full
from ..language.device_print import device_print
from ..language.distributed_ops import make_async_remote_copy
from ..language.inline_asm_ops import inline_asm_elementwise
from ..language.inline_triton_ops import inline_triton
from ..language.inline_triton_ops import triton_kernel
from ..language.matmul_ops import dot_scaled
from ..language.memory_ops import load
from ..language.memory_ops import prefetch
from ..language.memory_ops import store
from ..language.quantized_ops import float4_e2m1fn_x2_to_float32
from ..language.quantized_ops import load_float4_e2m1fn_x16_to_float16
from ..language.reduce_ops import _reduce
from ..language.scan_ops import _associative_scan
from ..language.view_ops import join
from ..language.view_ops import split
from ..language.view_ops import subscript
from .device_ir import WhileConditionGraphInfo

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence

    from .device_ir import GraphInfo

_PACKED = torch.float4_e2m1fn_x2


def _aten(*names: str) -> frozenset[object]:
    return frozenset(getattr(torch.ops.aten, name) for name in names)


def _prims(*names: str) -> frozenset[object]:
    return frozenset(getattr(torch.ops.prims, name) for name in names)


# The ATen operations that the backend lowers for packed bytes, and the prims
# that ATen ones decompose into (``flip`` is ``prims.rev``), by what they do
# with an operand's elements.  (The writes by index, ``index_put``,
# ``scatter`` and the like, do not come this far: the shared lowering
# refuses them for every dtype.)
#
# They read the operand's shape.
_SHAPES = _aten(
    "sym_size",
    "size",
    "sym_numel",
    "numel",
    "dim",
    "sym_stride",
    "sym_storage_offset",
)
# The result's elements are the operand's, as they are: views and copies of
# the whole of it, some of its elements, or its elements elsewhere.  Every
# tensor operand is packed (``view.dtype``, which gives the same bytes
# another dtype, apart).
_MOVES = _aten(
    "alias",
    "detach",
    "clone",
    "copy",
    "contiguous",
    "lift_fresh",
    "lift_fresh_copy",
    "to",
    "_to_copy",
    "view",
    "_unsafe_view",
    "view_as",
    "reshape",
    "flatten",
    "unflatten",
    "expand",
    "expand_as",
    "permute",
    "transpose",
    "t",
    "movedim",
    "squeeze",
    "unsqueeze",
    "slice",
    "select",
    "narrow",
    "narrow_copy",
    "unbind",
    "split",
    "split_with_sizes",
    "chunk",
    "cat",
    "stack",
    "flip",
    "roll",
    "repeat",
    "tile",
    # A copy of one operand with a slice or one position of it from another.
    "slice_scatter",
    "select_scatter",
) | _prims(
    "view_of",
    "broadcast_in_dim",
    "squeeze",
    "transpose",
    "reshape",
    "collapse",
    "collapse_view",
    "split_dim",
    "clone",
    "copy_to",
    "device_put",
    "cat",
    "rev",
    "convert_element_type",
)
# The moves that name a dtype for their result: a copy when that is the
# packed dtype too (``x.to(x.dtype, copy=True)`` reaches the backend as
# ``prims.convert_element_type``), and a conversion of the bytes otherwise.
_CONVERSIONS = _aten("to", "_to_copy") | _prims("convert_element_type")
# The same, with the elements chosen by an index or a condition, which are
# the operands of another dtype.
_SELECTIONS = _aten(
    "gather",
    "index",
    "index_select",
    "take",
    "take_along_dim",
    "where",
) | _prims("where")
# The selections that choose between two values by a condition: both values
# are packed.
_SELECTS = _aten("where") | _prims("where")
# Whether two elements are the same, of two packed tensors, or one is not
# the same as itself (``isnan``: never, fp4 has no NaN, as in eager).
_EQUALITY = _aten("eq", "ne", "isnan") | _prims("eq", "ne")
# A tensor without elements of its own yet, or of zeros.
_ZEROS = _aten(
    "empty",
    "empty_like",
    "new_empty",
    "zeros",
    "zeros_like",
    "new_zeros",
)
# A tensor of one number: packed, the number is zero.  (The fills and the
# zeros of PyTorch all reach the backend as ``aten.full`` or
# ``aten.scalar_tensor`` today.)
_FILLS = _aten("full", "full_like", "new_full", "scalar_tensor")
_BYTE_OPERATIONS = _MOVES | _SELECTIONS | _EQUALITY

# Helion's own operations that make elements of a value: where the value
# stands among their arguments, and what to call them.  (``_mask_to`` and
# ``_mask_select`` give the lanes outside a tile the ``other=`` of
# ``hl.reduce``, the identity of a reduction or a dot, or the value that a
# loop carries.)
_OWN_VALUES: dict[object, tuple[int, str]] = {
    full: (1, "hl.full"),
    _mask_to: (1, "a fill of the lanes outside a tile"),
    _mask_select: (1, "a fill of the lanes outside a tile"),
    store: (2, "a store"),
}
# Helion's own operations that packed bytes pass through, and the arguments
# that may hold them: the operation moves the elements of these arguments as
# they are, decodes them, or hands them on (to a loop's body, or to the
# author's own assembly or Triton code).  From its other arguments it
# reads numbers (an index, a mask, the bounds of a loop, the test of an
# ``if``), and a byte is no number.
_OWN_PLACES: dict[object, tuple[int, ...]] = {
    # A value as it is: a host tensor, a variable and the two values that
    # meet in one, an element of a tuple, a view, a print.
    _host_tensor: (),
    _new_var: (0,),
    _phi: (0, 1),
    operator.getitem: (0,),
    subscript: (0,),
    split: (0,),
    join: (0, 1),
    device_print: (1,),
    # The tensor that the operation reaches, and the value that a store
    # writes; the decodes.
    load: (0,),
    store: (0, 2),
    prefetch: (0,),
    load_float4_e2m1fn_x16_to_float16: (0,),
    float4_e2m1fn_x2_to_float32: (0,),
    # The two operands of a scaled dot, each when its format (two arguments
    # on) is the packed one.
    dot_scaled: (0, 3),
    # The operands that inline assembly and inline Triton hand to the code
    # of the kernel's author, which takes the bytes as the raw bits they
    # are, and the tensor that its result is like.
    inline_asm_elementwise: (2,),
    inline_triton: (1, 2),
    triton_kernel: (1, 2),
    # The tensors that a copy between devices reads and writes.
    make_async_remote_copy: (0, 3),
    # What a loop or the branches of an ``if`` take, and the input of a
    # reduction or a scan, whose function stands in a graph of its own.
    _for_loop: (3,),
    _for_loop_step: (3,),
    _while_loop: (2,),
    _if: (3, 4),
    _reduce: (1,),
    _associative_scan: (1,),
    # The value of a fill, and the tensor whose lanes outside a tile take
    # another value (``_OWN_VALUES`` says which values go with packed bytes).
    full: (1,),
    _mask_to: (0,),
    _mask_select: (0, 1),
}
# What to call the ones that a kernel's author does not write by that name (a
# subscript is a load or a store); the others are ``hl.`` and their name.
_OWN_NAMES: dict[object, str] = {
    load: "a load",
    store: "a store",
    _if: "an if",
    _for_loop: "a loop",
    _for_loop_step: "a loop",
    _while_loop: "a while loop",
}

_LIMIT = (
    ": a byte of a float4_e2m1fn_x2 tensor packs two fp4 values.  The backend "
    "moves such bytes, compares two of them for equality and writes zero "
    "ones, and no more.  Decode them first (hl.float4_e2m1fn_x2_to_float32), "
    "take them as the numbers of their bytes with .view(torch.uint8), or pack "
    "fp4 codes into a torch.uint8 tensor and view that as torch.float4_e2m1fn_x2"
)


def _is_packed(value: object) -> bool:
    if isinstance(value, torch.Tensor):
        return value.dtype is _PACKED
    return isinstance(value, (list, tuple)) and any(map(_is_packed, value))


def _holds_packed(argument: object) -> bool:
    """Whether ``argument`` of a node is a packed tensor, or holds one."""
    if isinstance(argument, torch.fx.Node):
        return _is_packed(argument.meta.get("val"))
    return isinstance(argument, (list, tuple)) and any(map(_holds_packed, argument))


def _is_zero(value: object) -> bool:
    """Whether ``value`` is the number whose byte the backend writes: zero,
    and not the negative one, whose two values carry their sign bits."""
    return (
        isinstance(value, (int, float))
        and value == 0
        and math.copysign(1.0, value) == 1.0
    )


def _described(value: object) -> str:
    if isinstance(value, (int, float)):
        return f"the number {value!r}"
    result = value.meta.get("val") if isinstance(value, torch.fx.Node) else None
    if isinstance(result, torch.Tensor):
        return f"a {result.dtype} element"
    return "a number that the kernel computes"


def _numbers(node: torch.fx.Node, target: torch._ops.OpOverload) -> list[object]:
    """The arguments of ``node``, a call of the ATen or prims ``target``,
    that the schema types as a number (``Scalar``)."""
    arguments = target._schema.arguments
    names = (argument.name for argument in arguments)
    given = dict(zip(names, node.args, strict=False))
    given.update(node.kwargs)
    return [
        given[argument.name]
        for argument in arguments
        if isinstance(argument.type, torch.NumberType) and argument.name in given
    ]


def _aten_refusal(node: torch.fx.Node) -> str | None:
    """What the ATen or prims operation of ``node``, which takes or returns
    packed bytes, does that the backend cannot do with them: the start of
    the refusal, or None."""
    target = node.target
    assert isinstance(target, torch._ops.OpOverload)
    packet = target.overloadpacket
    if packet in _SHAPES or packet in _ZEROS or target is torch.ops.aten.view.dtype:
        return None
    numbers = _numbers(node, target)
    if packet in _FILLS:
        if not _is_packed(node.meta.get("val")) or all(map(_is_zero, numbers)):
            return None
        return f"{target} of {_described(numbers[0])} as a float4_e2m1fn_x2 tensor"
    computation = f"{target} of a float4_e2m1fn_x2 tensor"
    if packet not in _BYTE_OPERATIONS:
        return computation
    if numbers:
        return f"{computation} and {_described(numbers[0])}"
    if packet in _CONVERSIONS and not _is_packed(node.meta.get("val")):
        return f"{computation} to another dtype"
    if packet in _SELECTS:
        # The condition has another dtype; the two values to choose between
        # do not (the dtype counts as a float in type promotion, so a select
        # between packed bytes and a 0-dim tensor of another dtype would
        # have a packed result).
        operands = [
            value for value in node.args[1:] if isinstance(value, torch.fx.Node)
        ]
    elif packet in _SELECTIONS:
        operands = []
    else:
        operands = node.all_input_nodes
    for operand in operands:
        result = operand.meta.get("val")
        if isinstance(result, torch.Tensor) and result.dtype is not _PACKED:
            return f"{computation} and a {result.dtype} tensor"
    return None


def _combine_refusal(node: torch.fx.Node, graphs: Sequence[GraphInfo]) -> str | None:
    """What the function of a reduction or a scan (``node``) makes of the
    elements it combines: each of its results stands for an element of the
    stream at its place, whose dtype the operation gives its own result.  A
    result of another dtype for packed elements (a compare of two of them)
    would be stored as a byte, and packed bytes for elements of another
    dtype would be read as numbers."""
    target = node.target
    assert callable(target)
    function_id, streams = node.args[0], node.args[1]
    if not isinstance(function_id, int) or not 0 <= function_id < len(graphs):
        # A call that names no graph has no function to read.  The rule
        # runs before the lowering, which refuses such a call by its own
        # error (``InvalidConfig`` on CuTe); it must not end in another.
        return None
    (output,) = graphs[function_id].graph.find_nodes(op="output")
    results = output.args[0]
    if not isinstance(streams, (list, tuple)):
        streams = [streams]
    if not isinstance(results, (list, tuple)):
        results = [results]
    function = f"a function of hl.{target.__name__.removeprefix('_')} that makes"
    for stream, result in zip(streams, results, strict=False):
        if _holds_packed(stream) == _holds_packed(result):
            continue
        if _holds_packed(stream):
            return f"{function} {_described(result)} of float4_e2m1fn_x2 elements"
        return f"{function} a float4_e2m1fn_x2 element of elements of another dtype"
    return None


def _own_refusal(node: torch.fx.Node) -> str | None:
    """The same for one of Helion's own operations that make elements of a
    value: packed elements take a packed element or a zero, and a packed
    element is the value of packed elements only."""
    position, name = _OWN_VALUES[node.target]
    value = node.args[position]
    packed = _is_packed(node.meta.get("val")) or _holds_packed(node.args[0])
    if packed == _holds_packed(value) or (packed and _is_zero(value)):
        return None
    elements = "a float4_e2m1fn_x2 tensor" if packed else "a tensor of another dtype"
    return f"{name} with {_described(value)} for the elements of {elements}"


def _place_refusal(node: torch.fx.Node) -> str | None:
    """What one of Helion's own operations would read as a number: a packed
    argument outside the operation's places for bytes, under its name in
    the operation's signature.  An operation that is not listed has no such
    place, and makes no packed bytes either."""
    target = node.target
    assert callable(target)
    name = _OWN_NAMES.get(target) or f"hl.{target.__name__}"
    places = _OWN_PLACES.get(target, ())
    if target is dot_scaled:
        places = tuple(place for place in places if node.args[place + 2] == "e2m1")
    for position, argument in enumerate(node.args):
        if position not in places and _holds_packed(argument):
            parameter = list(inspect.signature(target).parameters)[position]
            return f"a float4_e2m1fn_x2 tensor as the {parameter} of {name}"
    if target in _OWN_PLACES:
        return None
    return f"{name} as a float4_e2m1fn_x2 tensor"


def _refusals(graphs: Sequence[GraphInfo]) -> Iterable[str | None]:
    """The ATen and prims operations first: a number that Helion gives the
    lanes outside a tile stands in front of the reduction that asked for it,
    and the refusal names what the kernel's author wrote."""
    own = []
    functions = []
    for info in graphs:
        for node in info.graph.nodes:
            if node.op != "call_function":
                continue
            if node.target in (_reduce, _associative_scan):
                # Whatever its streams are: the function of a reduction or
                # a scan of another dtype's elements can return packed
                # bytes, and the operation's result is not packed then.
                functions.append(node)
            if not (
                _is_packed(node.meta.get("val"))
                or any(map(_holds_packed, node.all_input_nodes))
            ):
                continue
            if isinstance(node.target, torch._ops.OpOverload):
                yield _aten_refusal(node)
            elif node.target is _inductor_lowering_extra:
                # A step of a lowering in several steps, which none of the
                # operations in the lists has.
                yield f"{node.meta['orig_node'].target} of a float4_e2m1fn_x2 tensor"
            else:
                own.append(node)
    for node in own:
        if node.target in _OWN_VALUES:
            yield _own_refusal(node)
        yield _place_refusal(node)
    for node in functions:
        yield _combine_refusal(node, graphs)
    for info in graphs:
        # The condition of a ``while`` is the value that its graph returns.
        if isinstance(info, WhileConditionGraphInfo):
            (output,) = info.graph.find_nodes(op="output")
            if _holds_packed(output.args[0]):
                yield "a float4_e2m1fn_x2 tensor as the condition of a while loop"


def refuse_packed_operations(graphs: Sequence[GraphInfo], backend: str) -> None:
    """Refuse a kernel of ``backend`` in which an operation takes or returns
    packed ``float4_e2m1fn_x2`` bytes and does more with them than move
    them, compare two of them for equality or write zero ones, or reads them
    as numbers (see the lists above)."""
    for refusal in _refusals(graphs):
        if refusal is not None:
            raise exc.BackendUnsupported(backend, refusal + _LIMIT)
