"""Helion's compiler stage passes (``prefetch_code``, ``tma_cache_policy``,
``gluon_slp``) share
Triton's one ``add_stages_inspection_hook``: each pass's hook calls the hook it
replaced, and names the passes of the chain in install order (their keys'
order in the cache key)."""

from __future__ import annotations

from typing import Any
from typing import Callable
from typing import cast


def stage_passes(hook: object) -> tuple[str, ...]:
    """The modules of the Helion stage passes ``hook`` chains, in install order."""
    return tuple(getattr(hook, "helion_stage_passes", ()))


def install(
    name: str, key: str, wrap_stages: Callable[[dict[str, Any], object, object], None]
) -> None:
    """Chain stage pass ``name`` (its module) onto Triton's stages hook, once:
    ``key`` (the pass's source hash) joins the cache key of every kernel
    compiled after, and ``wrap_stages`` wraps each compilation's stages (given
    its language and capability) after the earlier passes do."""
    import triton

    prev: Any = triton.knobs.runtime.add_stages_inspection_hook
    passes = stage_passes(prev)
    if name in passes:
        return  # Installed already (a reload of the module).

    # Triton calls the hook with no args for a cache key, else with
    # (backend, stages, options, language, capability).
    def hook(*args: object) -> tuple[str, str] | None:
        if not args:
            if prev is None:
                return key, key
            prev_key, digest = prev()
            return prev_key + key, f"{digest}{key}"
        if prev is not None:
            prev(*args)
        wrap_stages(cast("dict[str, Any]", args[1]), args[3], args[4])
        return None

    hook.helion_stage_passes = (*passes, name)  # pyrefly: ignore[missing-attribute]
    triton.knobs.runtime.add_stages_inspection_hook = hook  # pyrefly: ignore[bad-assignment]
