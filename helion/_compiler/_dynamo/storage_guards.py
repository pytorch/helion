"""Guard physical storage when functionalizing a newly observed input mutation."""

from __future__ import annotations

from functools import partial
import operator
from typing import TYPE_CHECKING
from typing import Any
from typing import NamedTuple
from typing import cast

import torch
from torch._dynamo import guards as dynamo_guards
from torch._dynamo.guards import install_guard
from torch._dynamo.source import is_constant_source

from helion.runtime.kernel import _byte_layout
from helion.runtime.kernel import _bytes_meet

if TYPE_CHECKING:
    from torch._dynamo.symbolic_convert import InstructionTranslatorBase
    from torch._dynamo.variables.builder import GuardBuilder
    from torch._guards import Guard
    from torch._guards import Source


class TensorSource(NamedTuple):
    source: Source | None
    example: torch.Tensor
    fake_tensor: torch.Tensor | None


def tensor_argument_source(
    tx: InstructionTranslatorBase,
    operand: torch.fx.Node,
    tensor: torch.Tensor,
    source: Source | None,
) -> tuple[TensorSource | None, bool, bool]:
    """Return the actual guardable caller storage, or a proven fresh graph result."""
    pending = [operand]
    seen = set()
    external = False
    while pending:
        node = pending.pop()
        if node in seen:
            continue
        seen.add(node)
        fake = node.meta.get("example_value")
        arg = node.meta.get("grapharg")
        if arg is not None and isinstance(arg.example, torch.Tensor):
            fake = arg.fake_tensor
            if (
                node is operand
                or isinstance(fake, torch.Tensor)
                and fake.untyped_storage() == tensor.untyped_storage()
            ):
                if arg.source is not None:
                    return (
                        TensorSource(arg.source, arg.example, fake),
                        node is operand,
                        False,
                    )
                external = True
        if node.op == "get_attr" and (
            node is operand
            or isinstance(fake, torch.Tensor)
            and fake.untyped_storage() == tensor.untyped_storage()
        ):
            if node is operand:
                real = tx.output.example_value_from_input_node(node)
                if isinstance(real, torch.Tensor):
                    return (
                        TensorSource(
                            source
                            if source is not None and not is_constant_source(source)
                            else None,
                            real,
                            fake if isinstance(fake, torch.Tensor) else None,
                        ),
                        True,
                        False,
                    )
            external = True
        if (
            isinstance(fake, torch.Tensor)
            and fake.untyped_storage() == tensor.untyped_storage()
            and getattr(node.target, "__name__", "").lstrip("_")
            in {"from_dlpack", "frombuffer", "from_numpy", "as_tensor"}
        ):
            external = True
        pending.extend(node.all_input_nodes)
    return None, False, not external


def spans_separate(
    a: torch.Tensor, b: torch.Tensor, logical_a: bool, logical_b: bool
) -> bool:
    if a.device != b.device:
        return True
    # Independent allocations are the common case. Avoid inspecting
    # individual sizes and strides in a guard run on every frame reuse.
    storage_a, storage_b = a.untyped_storage(), b.untyped_storage()
    if storage_a != storage_b:
        begin_a, begin_b = storage_a.data_ptr(), storage_b.data_ptr()
        if (
            begin_a + storage_a.nbytes() <= begin_b
            or begin_b + storage_b.nbytes() <= begin_a
        ):
            return True
    elif not logical_a and not logical_b:
        return storage_a.nbytes() == 0

    def physical(t: torch.Tensor, logical: bool) -> tuple[int, int]:
        if logical:
            if t.numel() == 0:
                return 0, 0
            offset = t.data_ptr()
            span = 1 + sum(
                (size - 1) * stride
                for size, stride in zip(t.shape, t.stride(), strict=True)
            )
            return offset, offset + span * t.element_size()
        storage = t.untyped_storage()
        offset = storage.data_ptr()
        return offset, offset + storage.nbytes()

    left = physical(a, logical_a)
    right = physical(b, logical_b)
    if left[0] >= right[1] or right[0] >= left[1]:
        return True
    return (
        logical_a
        and logical_b
        and not _bytes_meet(right[0] - left[0], _byte_layout(a), _byte_layout(b))
    )


def _frame_storage_relation(
    a: torch.Tensor, b: torch.Tensor, logical_a: bool, logical_b: bool
) -> int:
    """Separate, normal PyTorch alias, or independently wrapped physical overlap."""
    if spans_separate(a, b, logical_a, logical_b):
        return 0
    return 1 if a.untyped_storage() == b.untyped_storage() else 2


def build_pair_guard(
    builder: GuardBuilder,
    guard: Guard,
    *,
    other: Source,
    left_logical: bool,
    right_logical: bool,
    expected: bool | int,
    frame: bool = False,
) -> None:
    left = builder.arg_ref(guard)
    right = builder.arg_ref(other.make_guard(build_pair_guard))
    test = f"___helion_spans_separate({left}, {right}, {left_logical!r}, {right_logical!r}) == {expected!r}"
    defaults = getattr(dynamo_guards, "_get_closure_vars", None)
    closure = dict(
        defaults() if defaults is not None else vars(dynamo_guards)["CLOSURE_VARS"]
    )
    closure["___helion_spans_separate"] = (
        _frame_storage_relation if frame else spans_separate
    )
    builder.add_python_lambda_leaf_guard_to_root([test], [test], closure)


def guarded_spans_separate(
    left: TensorSource,
    right: TensorSource,
    left_logical: bool,
    right_logical: bool,
) -> bool:
    """Guard separately supplied inputs, including a tensor fixed in the graph."""
    if left.source is None:
        left, right = right, left
        left_logical, right_logical = right_logical, left_logical
    if left.source is None:
        return False
    safe = spans_separate(left.example, right.example, left_logical, right_logical)
    if right.source is None:
        install_guard(
            left.source.make_guard(
                partial(
                    _guard_fixed_graph_tensor,
                    peer=right.example,
                    logical=left_logical,
                    peer_logical=right_logical,
                    expected=safe,
                    frame=False,
                )
            )
        )
    else:
        install_guard(
            left.source.make_guard(
                partial(
                    build_pair_guard,
                    other=right.source,
                    left_logical=left_logical,
                    right_logical=right_logical,
                    expected=safe,
                )
            )
        )
    return safe


def _guard_fixed_graph_tensor(
    builder: GuardBuilder,
    guard: Guard,
    *,
    peer: torch.Tensor,
    logical: bool,
    expected: int | bool,
    peer_logical: bool = False,
    frame: bool = True,
) -> None:
    relation = _frame_storage_relation if frame else spans_separate
    builder.get_guard_manager(guard).add_lambda_guard(
        lambda value: relation(value, peer, logical, peer_logical) == expected,
        ["Helion output and fixed graph tensor retain their storage relation"],
        guard.user_stack,
    )


def _other_backing_use(
    graph: torch.fx.GraphModule, peer: torch.fx.Node, hop: torch.fx.Node
) -> bool:
    """Whether another operation may reach beyond this supplied logical view."""
    example = peer.meta.get("example_value")
    if not isinstance(example, torch.Tensor):
        return True
    storage = example.untyped_storage()
    for node in graph.graph.nodes:
        if node is hop or node.op not in {
            "call_method",
            "call_function",
            "call_module",
        }:
            continue
        # Only operations whose reads stay within a supplied tensor's
        # logical coordinates can reuse the argument-level storage proof.
        # Check the full allocation for an unknown operator or another HOP.
        if node.op == "call_method" and node.target in {
            "sum",
            "mean",
            "amin",
            "amax",
            "all",
            "any",
            "numel",
            "size",
            "stride",
            "dim",
        }:
            continue
        if node.op == "call_function" and any(
            node.target is f
            for f in (
                operator.add,
                operator.sub,
                operator.mul,
                operator.truediv,
                operator.neg,
                torch.add,
                torch.sub,
                torch.mul,
                torch.div,
                torch.sum,
                torch.mean,
                torch.amin,
                torch.amax,
            )
        ):
            continue
        if any(
            isinstance(t := arg.meta.get("example_value"), torch.Tensor)
            and t.untyped_storage() == storage
            for arg in node.all_input_nodes
        ):
            return True
    return False


def _check_other_frame_inputs(
    graph: torch.fx.GraphModule,
    *,
    hop: torch.fx.Node,
    writes: dict[Source, tuple[torch.Tensor, bool]],
    known: set[Source],
    error_key: str,
) -> None:
    """Dynamo can discover a later reader of an independently wrapped output."""
    if hop.graph is not graph.graph or hop not in set(graph.graph.nodes):
        return
    error = None
    for node in graph.graph.nodes:
        if node.op == "get_attr":
            fixed: object = graph
            for part in str(node.target).split("."):
                fixed = getattr(fixed, part)
            if isinstance(fixed, torch.Tensor):
                for source, (value, logical) in writes.items():
                    relation = _frame_storage_relation(value, fixed, logical, False)
                    install_guard(
                        source.make_guard(
                            partial(
                                _guard_fixed_graph_tensor,
                                peer=fixed,
                                logical=logical,
                                expected=relation,
                            )
                        )
                    )
                    if relation == 2:
                        error = "a fixed tensor in the Dynamo graph independently wraps the destination storage"
            continue
        if node.op != "placeholder":
            continue
        peer = node.meta.get("grapharg")
        if (
            peer is None
            or peer.source is None
            or (peer.source in known and not _other_backing_use(graph, node, hop))
            or not isinstance(peer.example, torch.Tensor)
        ):
            continue
        for source, (value, logical) in writes.items():
            if peer.source == source:
                continue
            relation = _frame_storage_relation(value, peer.example, logical, False)
            install_guard(
                source.make_guard(
                    partial(
                        build_pair_guard,
                        other=peer.source,
                        left_logical=logical,
                        right_logical=False,
                        expected=relation,
                        frame=True,
                    )
                )
            )
            if relation == 2:
                error = "another Dynamo graph input independently wraps storage that the newly recorded destination may write"
    if error is not None:
        spec = dict(cast("dict[str,Any]", hop.kwargs["output_spec"]))
        spec[error_key] = error
        hop.kwargs = {**hop.kwargs, "output_spec": spec}
        graph.recompile()


def guard_other_frame_inputs(
    tx: InstructionTranslatorBase,
    guard: tuple[dict[Source, tuple[torch.Tensor, bool]], set[Source]] | None,
    target: object,
    error_key: str,
) -> None:
    if guard is None:
        return
    for node in reversed(tx.output.graph.nodes):
        if node.op == "call_function" and node.target is target:
            writes, known = guard
            finalizer = getattr(tx.output, "add_graph_finalizer", None)
            if finalizer is None:
                spec = dict(cast("dict[str,Any]", node.kwargs["output_spec"]))
                spec[error_key] = (
                    "this Dynamo build cannot check independent frame input storage"
                )
                node.kwargs = {**node.kwargs, "output_spec": spec}
            else:
                finalizer(
                    partial(
                        _check_other_frame_inputs,
                        hop=node,
                        writes=writes,
                        known=known,
                        error_key=error_key,
                    )
                )
            return
