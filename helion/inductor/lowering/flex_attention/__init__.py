"""Opt-in FlexAttention lowerings for PyTorch Inductor."""

from __future__ import annotations

from contextlib import ExitStack
from contextlib import contextmanager
from contextvars import ContextVar
from contextvars import Token
import hashlib
import inspect
import platform
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import torch
from torch._inductor import config
from torch._inductor import lowering as inductor_lowering
from torch._inductor.lowering import register_lowering
from torch._inductor.lowering import user_lowerings
from torch.nn.attention import flex_attention as flex

from ._arguments import unpack
from ._kernels import kernel_environment
from ._lowering import lower_flex_attention
from helion._compiler.cute.cutedsl_compat import _cute_backend_requirement_error
from helion._compiler.cute.cutedsl_compat import installed_cute_dsl_version
from helion.autotuner.base_cache import helion_key

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

__all__ = ["register_flex_attention", "unregister_flex_attention", "use_flex_attention"]

# Inductor's slots are global, but its cache patch belongs to one context.
_owner: ContextVar[ExitStack] = ContextVar("helion_flex_attention")
_registration: tuple[ExitStack, Token[ExitStack]] | None = None

# PyTorch #211671 has no removal handle. Only use its named path when we
# can also remove our callback and restore the frontend's list of names.
# On stock PyTorch the empty tuple never matches an isinstance check.
_DISPATCHER = getattr(inductor_lowering, "_NamedFlexLowerings", ())
_REGISTER_PARAMS = inspect.signature(register_lowering).parameters
_HAS_NAMED_LOWERINGS = (
    bool(_DISPATCHER)
    and "name" in _REGISTER_PARAMS
    and hasattr(flex, "_VALID_BACKENDS")
)
_HAS_CACHE_KEY = _HAS_NAMED_LOWERINGS and "cache_key" in _REGISTER_PARAMS


def _cache_key() -> str | None:
    """Match kernel construction settings without logging raw environment values."""
    target = None
    if torch.backends.mps.is_available():
        target = (torch.backends.mps.get_name(), platform.mac_ver()[0])
    elif torch.version.cuda is not None and torch.cuda.is_available():
        # Inductor keys the current GPU, but the query can be on a different GPU.
        try:
            capabilities = tuple(
                torch.cuda.get_device_capability(i)
                for i in range(torch.cuda.device_count())
            )
        except (AssertionError, RuntimeError):
            # Even CPU graphs reach this probe. CUDA init can fail after fork.
            return None
        target = (
            capabilities,
            str(installed_cute_dsl_version()),
            _cute_backend_requirement_error(),
        )
    state = (helion_key(), kernel_environment(), target)
    return hashlib.sha256(repr(state).encode()).hexdigest()


def _providers(slot: object) -> dict[str, Callable]:
    if isinstance(slot, _DISPATCHER):
        return cast("Any", slot).providers
    return {}


@contextmanager
def _install(op: torch._ops.HigherOrderOperator) -> Iterator[None]:
    # GraphLowering looks up HOPs in this table too, not just OpOverloads.
    slots = cast("dict[torch._ops.HigherOrderOperator, Callable]", user_lowerings)
    previous = slots.get(op)
    options: dict[str, Any] = {"name": "HELION"} if _HAS_NAMED_LOWERINGS else {}
    if _HAS_CACHE_KEY:
        options["cache_key"] = _cache_key

    @register_lowering(
        op, type_promotion_kind=None, lowering_dict=user_lowerings, **options
    )
    def lower(*args: object, **kwargs: object) -> object:
        call = unpack(op, args, kwargs)
        if call is not None:
            result = lower_flex_attention(call)
            if result is not None:
                return result
        if _HAS_NAMED_LOWERINGS:
            return NotImplemented
        return previous(*args, **kwargs) if previous is not None else None

    installed = slots[op]
    try:
        yield
    finally:
        active = slots.get(op)
        restore = active is installed
        if _HAS_NAMED_LOWERINGS:
            # Registration can extend a dispatcher in place, even after entry.
            providers = _providers(installed)
            if providers.get("HELION") is lower:
                del providers["HELION"]
                if (
                    op is torch.ops.higher_order.flex_attention
                    and "HELION" not in _providers(active)
                ):
                    frontend = cast("Any", flex)
                    frontend._VALID_BACKENDS = tuple(
                        name for name in frontend._VALID_BACKENDS if name != "HELION"
                    )
            restore = restore and not providers
        if restore:
            if previous is None:
                del slots[op]
            else:
                slots[op] = previous


def register_flex_attention() -> None:
    """Register both FlexAttention lowerings until unregister_flex_attention().

    On PyTorch builds with named lowerings, BACKEND="HELION" selects only
    this provider and raises if it declines. Stock PyTorch supports AUTO.

    Register, compile, run backward and unregister in the same execution
    context (thread and asyncio task). Repeated calls are a no-op. Registration
    is process-wide. Builds without lowering cache keys require a context-local
    cache bypass. Already compiled Dynamo graphs are not invalidated.
    """
    global _registration
    if _registration is not None:
        if _owner.get(None) is not _registration[0]:
            raise RuntimeError("FlexAttention is registered in another context")
        return
    ops = torch.ops.higher_order
    # Roll back the forward registration and cache patch if backward fails.
    with ExitStack() as stack:
        if not _HAS_CACHE_KEY:
            # Older builds cannot tell a native AUTO graph from a Helion one.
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
