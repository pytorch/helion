"""Render a flex mask region as a host function.

A derived KV walk (``FlexKvWalk.derived``) has no BlockMask tables: the host
evaluates the kernel's own mask predicate over every (query row, key) pair
and reduces it to tile membership
(``helion.runtime.cute.flash_flex.flex_derived_tables``).  The predicate is
the plan's mask region (``FlexRegion``), the pointwise FX graph the device
hook is rendered from; here the same graph is printed as a module-level
Python function over broadcast coordinate tensors, one statement per node,
each node the ATen overload the kernel traced.  The host therefore evaluates
the kernel's statements themselves (integer division, remainders and
promotions included), not a second lowering of them.

A tile the host finds full or empty never runs the device hook, so the two
have to agree on every element.  They do for a predicate of integers and
booleans, whose operations have one result, and that is the kind the host
evaluates.  A predicate with a float in it (a float table or host scalar
that it compares; one that computes a float is not captured at all,
``collapsed_flex_match``) is not rendered: nothing holds torch's kernels
and the hook's lowerings to the same float results, and the walk of every
tile leaves each element to the hook.  The one place the statements leave
open is a table index outside its table (undefined in the kernel): the hook
reads 0 there (``flash_score_mod``), and so does the host function, on the
dimensions the hook guards (``flex_load_index_facts``).  A region the host
cannot evaluate that way is not rendered; its walk lists every tile as
partial.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING
from typing import NamedTuple

import torch

from ... import exc
from .flash_score_mod import _is_int_dtype
from .flash_score_mod import _node_dtype
from .flash_score_mod import flex_load_index_facts
from .flash_score_mod import wrapped_int_literal
from .flex_match import _FULL_TARGETS
from .flex_match import _aten
from .flex_match import _prims
from .math_templates import float_literal

if TYPE_CHECKING:
    from .attention_plan import AttentionScorePlan
    from .attention_plan import FlexRegion

# Keyword arguments that describe where a constant lives, not its value: the
# host builds constants beside the coordinates.
_PLACEMENT_KWARGS = frozenset({"device", "layout", "pin_memory", "requires_grad"})


class _NotHostEvaluable(Exception):
    """The region has a value the host function cannot produce."""


def _int32(value: object) -> int:
    """``value`` as the device hook takes a table index: wrapped to a signed
    32-bit integer (``cutlass.Int32``)."""
    return (int(value) + (1 << 31)) % (1 << 32) - (1 << 31)  # type: ignore[call-overload]


def _integral(value: object) -> bool:
    """Whether ``value`` (a node, a literal or a list of them) is an
    integer or a boolean: what the host and the device hook compute alike."""
    if isinstance(value, torch.fx.Node):
        dtype = _node_dtype(value)
        return dtype is torch.bool or (dtype is not None and _is_int_dtype(dtype))
    if isinstance(value, (list, tuple)):
        return all(_integral(item) for item in value)
    return not isinstance(value, float)


def _literal(value: object) -> str:
    if isinstance(value, bool) or value is None:
        return repr(value)
    if isinstance(value, float):
        return float_literal(value)
    if isinstance(value, (int, str)):
        return repr(value)
    if isinstance(value, torch.dtype):
        return repr(value)
    raise _NotHostEvaluable(repr(value))


def _render_host_mask(
    region: FlexRegion, name: str, plan: AttentionScorePlan
) -> tuple[str, tuple[int, ...], tuple[int, ...]]:
    """``(source, aux indices, scalar indices)``: the function takes the
    coordinates and, of the plan's aux tensors and host scalars, the ones
    the region reads (the indices, in plan order)."""
    from ...language import creation_ops
    from ...language import memory_ops

    graph = region.graph
    names: dict[torch.fx.Node, str] = {}
    params: list[str] = []
    lines: list[str] = []
    placeholders = [node for node in graph.nodes if node.op == "placeholder"]
    score = placeholders[0]
    if score.users:
        raise _NotHostEvaluable("score")
    num_aux = len(plan.aux_buffers)
    read: tuple[list[int], list[int]] = ([], [])
    for slot, node in enumerate(placeholders[1:], start=1):
        if slot >= 5:
            # A table or scalar of the plan's other region alone is no
            # input of this predicate.
            if not node.users:
                continue
            is_scalar = slot >= 5 + num_aux
            read[is_scalar].append(slot - 5 - (num_aux if is_scalar else 0))
        param = str(node.target)
        names[node] = param
        params.append(param)
    scalars = frozenset(placeholders[5 + num_aux :])
    walk = plan.kv_walk
    assert walk is not None and plan.q_seq is not None and plan.kv_seq is not None
    # The coordinates the host evaluates: every row and key, and the batch
    # heads the tables distinguish.
    try:
        load_facts = flex_load_index_facts(
            plan, region, (walk.table_batch, 1, plan.q_seq, plan.kv_seq)
        )
    except exc.BackendUnsupported as error:
        raise _NotHostEvaluable(str(error)) from error

    def arg(value: object) -> str:
        if isinstance(value, torch.fx.Node):
            if value not in names:
                raise _NotHostEvaluable(value.name)
            return names[value]
        if isinstance(value, (list, tuple)):
            inner = ", ".join(arg(item) for item in value)
            if isinstance(value, tuple):
                return f"({inner},)" if len(value) == 1 else f"({inner})"
            return f"[{inner}]"
        return _literal(value)

    def constant(value: object, dtype: object) -> str:
        # A fill on the device: a host tensor would be copied from pageable
        # memory, which a CUDA-graph capture does not allow.
        if isinstance(dtype, torch.dtype) and _is_int_dtype(dtype):
            # The kernel's literal wraps to its dtype (300 in int8 is 44,
            # as in the hook); ``torch.full`` raises for it.
            value = wrapped_int_literal(value, dtype)
            if value is None:
                raise _NotHostEvaluable(repr(dtype))
        dtype_arg = "" if dtype is None else f", dtype={_literal(dtype)}"
        return f"torch.full((), {_literal(value)}{dtype_arg}, device=q_idx.device)"

    output: str | None = None
    for node in graph.nodes:
        if node.op == "placeholder":
            continue
        if node.op == "output":
            (result,) = node.args
            output = arg(result)
            continue
        if node.op != "call_function":
            raise _NotHostEvaluable(node.op)
        if not (_integral(node) and _integral(node.args)):
            # A float value: the hook decides every element.
            raise _NotHostEvaluable(node.name)
        if not _integral(tuple(node.kwargs.values())):
            raise _NotHostEvaluable(node.name)
        target = node.target
        var = f"v{len(names)}"
        if target is memory_ops.load:
            table, indices = node.args[0], node.args[1]
            assert isinstance(table, torch.fx.Node)
            assert isinstance(indices, (list, tuple))
            buffer = next(
                buffer
                for buffer, placeholder in zip(
                    plan.aux_buffers, placeholders[5:], strict=False
                )
                if placeholder is table
            )
            # The address is always clamped into the table.  On a dimension
            # the device hook guards (its index is not proven inside the
            # table) an index outside it reads 0, as in the hook.
            parts: list[str] = []
            guards: list[str] = []
            for (index, size), (proven, varies) in zip(
                zip(indices, buffer.shape, strict=True), load_facts[node], strict=True
            ):
                if index in scalars:
                    # A host scalar is a Python number here; the hook takes
                    # it as an int32 and, where it is negative, counts it
                    # from the end of its dimension, as the kernel's
                    # statement does.
                    number = (
                        f"((int({arg(index)}) + {1 << 31}) % {1 << 32} - {1 << 31})"
                    )
                    number = f"(lambda i: i + {size} if i < 0 else i)({number})"
                    parts.append(f"min(max({number}, 0), {size - 1})")
                    if not proven:
                        guards.append(f"(0 <= {number} < {size})")
                elif isinstance(index, torch.fx.Node):
                    if not varies:
                        # A 0-d device tensor: indexing with it reads it
                        # back to the host (no CUDA-graph capture allows
                        # that).
                        raise _NotHostEvaluable(index.name)
                    text = arg(index)
                    value = index.meta.get("val")
                    dtype = value.dtype if isinstance(value, torch.Tensor) else None
                    if dtype is not torch.int32:
                        # The hook reads the table at the index as an int32
                        # (and torch gathers with int32 / int64 alone).
                        text = f"{text}.to(torch.int32)"
                    parts.append(f"torch.clamp({text}, 0, {size - 1})")
                    if not proven:
                        guards.append(f"({text} >= 0) & ({text} < {size})")
                else:
                    assert isinstance(index, int) and not isinstance(index, bool)
                    index = _int32(index)
                    parts.append(str(min(max(index, 0), size - 1)))
                    if not 0 <= index < size:
                        guards.append("False")
            # (A rank-0 table has no index: its one element.)
            expr = f"{arg(table)}[{', '.join(parts)}]" if parts else arg(table)
            if guards:
                zero = "False" if buffer.dtype is torch.bool else "0"
                inside = " & ".join([constant(True, torch.bool), *guards])
                expr = f"torch.where({inside}, {expr}, {zero})"
        elif target in _FULL_TARGETS or target is creation_ops.full:
            dtype = node.kwargs.get(
                "dtype", node.args[2] if len(node.args) > 2 else None
            )
            expr = constant(node.args[1], dtype)
        elif target is _aten.scalar_tensor.default:
            expr = constant(node.args[0], node.kwargs.get("dtype"))
        elif target is _prims.convert_element_type.default:
            expr = f"{arg(node.args[0])}.to({arg(node.args[1])})"
        else:
            if not isinstance(target, torch._ops.OpOverload):
                raise _NotHostEvaluable(str(target))
            call_args = [arg(value) for value in node.args]
            call_args += [
                f"{key}={arg(value)}"
                for key, value in node.kwargs.items()
                if key not in _PLACEMENT_KWARGS
            ]
            expr = f"torch.ops.{target}({', '.join(call_args)})"
        names[node] = var
        lines.append(f"    {var} = {expr}")
    assert output is not None
    lines.append(f"    return {output}")
    source = "\n".join([f"def {name}({', '.join(params)}):", *lines]) + "\n"
    return source, tuple(read[0]), tuple(read[1])


class FlexHostMask(NamedTuple):
    """A plan's mask region as a host function ``name(b_idx, h_idx, q_idx,
    kv_idx, *aux, *scalars)`` over broadcast int32 coordinate tensors:
    ``source`` defines it, ``aux`` / ``scalars`` are the indices (plan
    order) of the aux tensors and host scalars it takes, the ones the
    predicate reads, and ``key`` is a digest of its body, the same for
    every config of a kernel."""

    name: str
    source: str
    key: str
    aux: tuple[int, ...]
    scalars: tuple[int, ...]


def flex_host_mask_source(plan: AttentionScorePlan, prefix: str) -> FlexHostMask | None:
    """The plan's mask region as a host function, or None when the host
    cannot evaluate the predicate (it reads the scores, or holds a value
    this printer does not render): the derived walk then lists every tile
    as partial."""
    region = plan.mask_region
    assert region is not None
    try:
        body, aux, scalars = _render_host_mask(region, "mask", plan)
    except _NotHostEvaluable:
        return None
    key = hashlib.sha256(body.encode()).hexdigest()[:16]
    name = f"{prefix}_{key}"
    source = body.replace("def mask(", f"def {name}(", 1)
    return FlexHostMask(name, source, key, aux, scalars)
