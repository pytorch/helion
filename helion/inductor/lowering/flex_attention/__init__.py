"""Opt-in FlexAttention lowerings for PyTorch Inductor."""

from __future__ import annotations

from contextlib import ExitStack
from contextlib import contextmanager
from contextvars import ContextVar
from contextvars import Token
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch._inductor import config
from torch._inductor.lowering import register_lowering
from torch._inductor.lowering import user_lowerings

from ._arguments import unpack
from ._lowering import lower_flex_attention

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

__all__ = ["register_flex_attention", "unregister_flex_attention", "use_flex_attention"]

# Inductor's slots are global, but its cache patch belongs to one context.
_owner: ContextVar[ExitStack] = ContextVar("helion_flex_attention")
_registration: tuple[ExitStack, Token[ExitStack]] | None = None


@contextmanager
def _install(op: torch._ops.HigherOrderOperator) -> Iterator[None]:
    # GraphLowering looks up HOPs in this table too, not just OpOverloads.
    slots = cast("dict[torch._ops.HigherOrderOperator, Callable]", user_lowerings)
    previous = slots.get(op)

    @register_lowering(op, type_promotion_kind=None, lowering_dict=user_lowerings)
    def lower(*args: object, **kwargs: object) -> object:
        call = unpack(op, args, kwargs)
        if call is not None:
            result = lower_flex_attention(call)
            if result is not None:
                return result
        return previous(*args, **kwargs) if previous is not None else None

    try:
        yield
    finally:
        if slots.get(op) is lower:
            if previous is None:
                del slots[op]
            else:
                slots[op] = previous


def register_flex_attention() -> None:
    """Register both FlexAttention lowerings until unregister_flex_attention().

    Register, compile, run backward and unregister in the same execution
    context (thread and asyncio task). Repeated calls are a no-op. The user
    lowering table is process-wide, but the cache patch is context-local.
    Already compiled Dynamo graphs are not invalidated.
    """
    global _registration
    if _registration is not None:
        if _owner.get(None) is not _registration[0]:
            raise RuntimeError("FlexAttention is registered in another context")
        return
    ops = torch.ops.higher_order
    # Roll back the forward registration and cache patch if backward fails.
    with ExitStack() as stack:
        stack.enter_context(config.patch(force_disable_caches=True))
        stack.enter_context(_install(ops.flex_attention))
        stack.enter_context(_install(ops.flex_attention_backward))
        installed = stack.pop_all()
        _registration = installed, _owner.set(installed)


def unregister_flex_attention() -> None:
    """Restore prior lowerings and cache settings after the last lazy backward."""
    global _registration
    if _registration is not None:
        installed, token = _registration
        # A copied context sees the marker too, but cannot reset our token.
        # Check before unwinding either lowering or the cache patch.
        try:
            _owner.reset(token)
        except ValueError as exc:
            raise RuntimeError(
                "Unregister FlexAttention in the context that registered it"
            ) from exc
        _registration = None
        installed.close()


@contextmanager
def use_flex_attention() -> Iterator[None]:
    """Temporarily register Helion unless a caller already registered it."""
    previous = _registration
    register_flex_attention()
    owned = _registration
    try:
        yield
    finally:
        # Leave pre-existing and replacement registrations alone.
        if previous is None and _registration is owned:
            unregister_flex_attention()
