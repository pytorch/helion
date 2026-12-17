from __future__ import annotations

import inspect
from typing import TYPE_CHECKING

from .. import exc
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.type_info import BarrierResultType
from .._compiler.type_info import LiteralType
from . import _decorators

if TYPE_CHECKING:
    from .._compiler.variable_origin import Origin

__all__ = ["barrier"]

BARRIER_PID_TYPE_REASON = (
    "hl.barrier() needs its phases (the top-level loops between barriers) to "
    "run in order, which this backend doesn't do under this pid_type"
)


@_decorators.api(
    is_device_loop=False,
    is_device_only=False,
    cache_type=True,
    signature=inspect.signature(lambda: None),
)
def barrier() -> None:
    """Grid-wide barrier separating top-level `hl.tile` / `hl.grid` loops.

    In a megakernel (loops scheduled by their tile dependencies), every
    same-rank dependency it separates is synchronized as a whole-root barrier;
    independent loops are not ordered."""
    raise exc.NotInsideKernel


@_decorators.type_propagation(barrier)
def _(origin: Origin, **kwargs: object) -> LiteralType:
    # Only allowed on the host between top-level device loops.
    if origin.is_device():
        raise exc.BarrierOnlyAllowedAtTopLevel

    env = CompileEnvironment.current()
    # Keep blocked persistent execution and any additional PID schedules in
    # which this backend can preserve the phase boundary.
    env.has_barrier = True
    for disallowed in ("flat", "xyz", "persistent_interleaved"):
        if env.backend.barrier_allows_pid_type(disallowed):
            continue
        env.config_spec.disallow_pid_type(disallowed, reason=BARRIER_PID_TYPE_REASON)

    # Return None literal with a dedicated marker type.
    return BarrierResultType(origin=origin, value=None)


@_decorators.ref(barrier)
def _() -> None:
    # No-op in ref/interpret mode
    return None
