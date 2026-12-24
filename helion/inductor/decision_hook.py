"""Opt-in per-subgraph decision tracing and policy overrides for ``helion.inductor``."""

from __future__ import annotations

import contextlib
import contextvars
import dataclasses
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal

from torch._inductor import config as inductor_config

if TYPE_CHECKING:
    from collections.abc import Generator

DecisionKind = Literal["use_native_matmul", "can_fuse", "kernel_backend"]
BackendChoice = Literal["cute", "triton", "metal"]
VALID_BACKENDS: frozenset[str] = frozenset({"cute", "triton", "metal"})


@dataclasses.dataclass(frozen=True)
class DecisionEvent:
    """Recorded compiler decision for one subgraph or op site."""

    kind: DecisionKind
    ops: tuple[str, ...]
    shapes: tuple[tuple[int, ...], ...]
    default_decision: Any
    decision: Any
    overridden: bool
    reason: str
    node_names: tuple[str, ...] = ()
    extra: dict[str, Any] = dataclasses.field(default_factory=dict)


class DecisionPolicy:
    """Base policy for overriding ``helion.inductor`` decisions per subgraph.

    Return ``None`` from any hook to keep ``HelionChoices``' default heuristic.
    """

    def use_native_matmul(self, ctx: dict[str, Any], default: bool) -> bool | None:
        return None

    def can_fuse(self, ctx: dict[str, Any], default: bool) -> bool | None:
        """Return ``False`` to decline an allowed fusion, or ``None`` to keep default."""
        return None

    def kernel_backend(self, ctx: dict[str, Any], default: str) -> BackendChoice | None:
        return None


_ACTIVE_POLICY: contextvars.ContextVar[DecisionPolicy | None] = contextvars.ContextVar(
    "helion_inductor_decision_policy", default=None
)
_ACTIVE_TRACE: contextvars.ContextVar[list[DecisionEvent] | None] = (
    contextvars.ContextVar("helion_inductor_decision_trace", default=None)
)


def is_active() -> bool:
    return _ACTIVE_POLICY.get() is not None or _ACTIVE_TRACE.get() is not None


@contextlib.contextmanager
def decision_context(
    policy: DecisionPolicy | None = None,
    trace: list[DecisionEvent] | None = None,
) -> Generator[list[DecisionEvent], None, None]:
    """Activate an optional per-subgraph decision policy and/or trace collector.

    Disables Inductor's ``fx_graph_cache`` for the duration of the context so
    cached Inductor graphs do not bypass overrides or tracing. Callers reusing
    a previously compiled callable should also call ``torch._dynamo.reset()``
    so Dynamo does not serve an earlier guarded frame.
    """
    events = trace if trace is not None else []
    tok_p = _ACTIVE_POLICY.set(policy)
    tok_t = _ACTIVE_TRACE.set(events)
    try:
        with inductor_config.patch(fx_graph_cache=False):
            yield events
    finally:
        _ACTIVE_POLICY.reset(tok_p)
        _ACTIVE_TRACE.reset(tok_t)


def apply_decision(
    kind: DecisionKind,
    *,
    ops: tuple[str, ...],
    shapes: tuple[tuple[int, ...], ...],
    default_decision: Any,  # noqa: ANN401
    reason: str,
    node_names: tuple[str, ...] = (),
    extra: dict[str, Any] | None = None,
    allow_override: bool = True,
) -> Any:  # noqa: ANN401
    policy = _ACTIVE_POLICY.get()
    trace = _ACTIVE_TRACE.get()
    if policy is None and trace is None:
        return default_decision

    extra_copy = dict(extra) if extra else {}
    ctx: dict[str, Any] = {
        **extra_copy,
        "kind": kind,
        "ops": ops,
        "shapes": shapes,
        "node_names": node_names,
        "reason": reason,
    }
    override: Any = None
    if policy is not None and allow_override:
        if kind == "use_native_matmul":
            override = policy.use_native_matmul(ctx, bool(default_decision))
        elif kind == "can_fuse":
            override = policy.can_fuse(ctx, bool(default_decision))
        elif kind == "kernel_backend":
            override = policy.kernel_backend(ctx, str(default_decision))
    final = default_decision if override is None else override
    overridden = override is not None and override != default_decision
    if trace is not None:
        trace.append(
            DecisionEvent(
                kind=kind,
                ops=ops,
                shapes=shapes,
                default_decision=default_decision,
                decision=final,
                overridden=overridden,
                reason=f"policy_override({reason})" if overridden else reason,
                node_names=node_names,
                extra=extra_copy,
            )
        )
    return final
