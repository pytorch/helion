"""Launch side of the CuTe companion pipeline (``cross_loop_pipeline="companion"``).

The generated host function calls :func:`companion_launch` with the host
wrappers of the pipeline's roots.  Each producer's wrapper runs first with a
launcher that only records its launch arguments; the consumer's wrapper then
launches the joined kernel with its own arguments, the producers' in the order
of the producers, and the launch state, on a block that has the companion
warps.

The launch state (ticket, arrivals, a guard's arrivals and alias word, one
count word per ``COUNT_TICKETS`` tickets;
``_compiler/cute/companion_device.py``) is owned here: one zeroed tensor per
kernel, device, grid, stream and graph capture.  The device code keeps it
consistent from launch to launch, so nothing is reset on the host and a
captured launch replays with no host work.  Launches that share a state run
one after another: they are on one stream (a graph has a state of its own,
whatever stream replays it), and a launch that starts as a programmatic
dependent under the launch before it waits for that launch ahead of every
access to the state.
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from .launch_caches import cuda_stream_capture_context
from .launch_caches import track_cuda_graph_cache_entry
from .paged_partition import _capturing_on_any_device
from .paged_partition import _other_threads_captures_ignored

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

_STATE_CACHE = "_helion_cute_companion_state_cache"
_SPARE_CACHE = "_helion_cute_companion_spare_states"
_STATE_CACHE_LIMIT = 8


def _zeroed(device: torch.device, nbytes: int) -> torch.Tensor:
    """A state of zeros, filled on ``device``'s current stream; nothing waits
    for the fill."""
    return torch.zeros(nbytes // 4, dtype=torch.int32, device=device)


def _spare_state(device: torch.device, nbytes: int) -> torch.Tensor | None:
    """A zeroed state whose fill has completed, for a later capture to take;
    None where it cannot be made without risk to a capture.

    A capture may use the spare on another stream than the one that filled
    it, so the fill is waited for.  In the mode a thread has by default CUDA
    refuses that wait while any thread of the process captures a graph, and
    the refused wait invalidates that capture: the fill and the wait run
    with the captures of other threads ignored
    (``paged_partition._other_threads_captures_ignored``), and no spare is
    made where CUDA refuses that mode.  A capture of the calling thread bars
    the wait in either mode, so none is made while its current stream
    captures on any device (``paged_partition._capturing_on_any_device``)."""
    if _capturing_on_any_device():
        return None
    with _other_threads_captures_ignored() as exchanged:
        if not exchanged:
            return None
        state = _zeroed(device, nbytes)
        torch.cuda.current_stream(device).synchronize()
    return state


def _eager_state(device: torch.device, nbytes: int) -> torch.Tensor:
    """The zeroed state of the eager launches of one stream.

    Its fill runs on the launch's stream and nothing waits for it on the
    host: the launches that use the state are on that stream, behind the
    fill.  While the calling thread captures a graph on another device, a new
    state is refused before it is allocated or filled: CUDA would refuse
    either in the global and the thread-local capture modes (measured for
    the paged partition's spare, ``paged_partition._restore_spare``), and a
    refused call can cost that capture.  The refusal is conservative: it
    also meets a capture in the relaxed mode, where CUDA permits an
    allocation of the thread's own, and it comes after the questions about
    the streams' captures, which are CUDA calls.  A state that exists
    bypasses it (``companion_state`` returns it first)."""
    if _capturing_on_any_device():
        raise exc.BackendUnsupported(
            "cute",
            "companion pipeline: the first eager launch on a stream needs a "
            "new launch state, which is not allocated or filled while this "
            "thread captures a CUDA graph on another device (CUDA refuses both in "
            "the global and thread-local capture modes); launch once on this "
            "stream before the capture",
        )
    return _zeroed(device, nbytes)


def companion_state(
    cute_kernel: object, device: torch.device, grid: tuple[int, ...], nbytes: int
) -> torch.Tensor:
    """The launch state of ``cute_kernel`` for the current stream: int32 words,
    zero before the first launch that uses it.

    A graph capture can neither wait for a fill nor run one outside the graph
    (the capture forbids synchronizing any stream), and a fill inside the
    graph would clear the state at every replay.  So every launch outside a
    capture keeps one spare zeroed state ready where one can be made
    (``_spare_state``), and a capture takes it.  A
    capture that finds none (no launch of this kernel came before it) zeroes
    its state inside the graph: one more node per replay, and still correct,
    since each replay then starts from the zero state.
    """
    stream_handle, capture_id = cuda_stream_capture_context(device)
    cache_key = (device.type, device.index, grid, nbytes, stream_handle, capture_id)
    spare_key = (device.type, device.index, nbytes)
    try:
        cache = cast(
            "OrderedDict[tuple[object, ...], torch.Tensor]",
            getattr(cute_kernel, _STATE_CACHE),
        )
        spares = cast(
            "dict[tuple[object, ...], torch.Tensor]", getattr(cute_kernel, _SPARE_CACHE)
        )
    except AttributeError:
        cache = OrderedDict()
        spares = {}
        setattr(cute_kernel, _STATE_CACHE, cache)
        setattr(cute_kernel, _SPARE_CACHE, spares)
    if capture_id is None and spare_key not in spares:
        spare = _spare_state(device, nbytes)
        if spare is not None:
            spares[spare_key] = spare
    state = cache.get(cache_key)
    if state is not None:
        return state
    if capture_id is None:
        state = _eager_state(device, nbytes)
    else:
        state = spares.pop(spare_key, None)
        if state is None:
            state = _zeroed(device, nbytes)
    cache[cache_key] = state
    if capture_id is not None:
        track_cuda_graph_cache_entry(
            cute_kernel, _STATE_CACHE, cache_key, state, (state,)
        )
    else:
        eager_keys = [key for key in cache if key[-1] is None]
        while len(eager_keys) > _STATE_CACHE_LIMIT:
            cache.pop(eager_keys.pop(0))
    return state


def companion_launch(
    launcher: Callable[..., object],
    producer_hosts: Sequence[Callable[..., object]],
    consumer_host: Callable[..., object],
    args: tuple[object, ...],
    *,
    warps: int,
    tasks: int,
    state_bytes: int,
) -> object:
    """Run the roots' host wrappers as one launch; return what the consumer's
    wrapper returns (the kernel's result)."""
    recorded: list[tuple[object, ...]] = []

    def record(
        _kernel: object, grid: tuple[int, ...], *launch_args: object, **kwargs: object
    ) -> None:
        if tuple(grid) != (tasks,) or kwargs.get("block") != (32, 1, 1):
            raise exc.BackendUnsupported(
                "cute",
                "companion pipeline: a producer launched grid "
                f"{tuple(grid)}, {kwargs}; it was compiled for one warp per "
                f"task of {tasks} tasks",
            )
        recorded.append(launch_args)

    for launched, producer_host in enumerate(producer_hosts, start=1):
        producer_host(*args, _launcher=record)
        if len(recorded) != launched:
            raise exc.BackendUnsupported(
                "cute", "companion pipeline: a producer did not launch exactly once"
            )
    producer_args = [argument for launch_args in recorded for argument in launch_args]

    def launch(
        cute_kernel: object,
        grid: tuple[int, ...],
        *launch_args: object,
        **kwargs: object,
    ) -> object:
        device = next(
            argument.device
            for argument in launch_args
            if isinstance(argument, torch.Tensor)
        )
        state = companion_state(cute_kernel, device, tuple(grid), state_bytes)
        threads, consumer_warps, depth = cast("tuple[int, int, int]", kwargs["block"])
        return launcher(
            cute_kernel,
            grid,
            *launch_args,
            *producer_args,
            state,
            **{**kwargs, "block": (threads, consumer_warps + warps, depth)},
        )

    return consumer_host(*args, _launcher=launch)
