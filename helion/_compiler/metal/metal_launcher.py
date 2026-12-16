from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._guards import detect_fake_mode

from ... import exc
from ..host_tensor_placeholders import raise_unloaded_host_tensor

if TYPE_CHECKING:
    from .metal_jit import _MetalKernel

#: The threadgroup shape a launch takes when codegen names none.
DEFAULT_BLOCK_DIMS: tuple[int, int, int] = (256, 1, 1)


def default_metal_launcher(
    metal_kernel: _MetalKernel,
    grid: tuple[int, ...],
    *args: object,
    _block_dims: tuple[int, int, int] = DEFAULT_BLOCK_DIMS,
    _by_value: tuple[int, ...] = (),
    _thread_layout: tuple[int, int, int] | None = None,
    **kwargs: object,
) -> None:
    """Launch a ``@metal_jit`` kernel: ``grid`` threadgroups of ``_block_dims``.

    ``_by_value`` holds the positions in ``args`` of the runtime scalars,
    which codegen passes as Python floats and the kernel binds by value.
    ``_thread_layout`` is the layout of a threadgroup ``_block_dims``
    dispatches as one row of threads (``_MetalKernel.lay_out``).
    """
    if kwargs:
        check_launcher_kwargs(kwargs)
    metal_kernel.lay_out(_thread_layout)
    try:
        metal_kernel.launch(grid, _block_dims, args, _by_value)
    except Exception as error:
        # The MSL is compiled here: a use of an unloaded host tensor fails on
        # the placeholder that names the tensor.
        raise_unloaded_host_tensor(error, lambda: metal_kernel.fn_globals)
        raise


def check_launcher_kwargs(kwargs: dict[str, object]) -> None:
    """Drop the launch options Metal ignores; refuse any other."""
    kwargs.pop("num_warps", None)
    kwargs.pop("num_stages", None)
    if kwargs:
        raise exc.BackendUnsupported(
            "metal", f"unexpected launcher kwargs: {sorted(kwargs)}"
        )


#: Threadgroups along x a launch may have: a flat launch's program ids, and
#: the boundaries between its roots (``ForEachProgramID``), are sums of
#: threadgroup counts in ``int``.
MAX_GRID_X = 2**31 - 1


def check_grid(threadgroups_x: int) -> None:
    """Refuse a launch of more than ``MAX_GRID_X`` threadgroups along x."""
    if threadgroups_x > MAX_GRID_X:
        raise exc.BackendUnsupported(
            "metal",
            f"a launch of {threadgroups_x} threadgroups along x: its program "
            "ids are int sums of threadgroup counts, which pass 2**31 - 1",
        )


def tile_counters(
    metal_kernel: _MetalKernel, groups: int | torch.SymInt, device: torch.device
) -> torch.Tensor:
    """The counters of a per-tile ``hl.barrier()`` launch of
    ``metal_kernel`` (``ticketed_phases._complete_per_tile``): the first
    ``groups`` of one ``int32`` buffer per kernel, device and stream, zeroed
    when it is made or grown and kept there.  The last arriver of each group
    resets its counter, so a launch that completes leaves them all zero for
    the next; launches of one kernel on one stream run in order, and another
    stream gets counters of its own.  A launch that stops part-way leaves its
    counters non-zero for the later launches on its stream.

    Under fake tensors (the host code traced at symbolic sizes,
    ``runtime_sizes``) the counters are fresh zeros, and nothing is kept."""
    if not isinstance(groups, int) or detect_fake_mode() is not None:
        return torch.zeros((groups,), device=device, dtype=torch.int32)
    # torch.mps grew streams after the oldest torch Helion supports; without
    # them every launch is on the one stream.
    stream = (
        torch.mps.current_stream().stream_id
        if device.type == "mps" and hasattr(torch.mps, "current_stream")
        else None
    )
    key = (str(device), stream)
    counters = metal_kernel.tile_counters.get(key)
    if counters is None or counters.numel() < groups:
        counters = torch.zeros((groups,), device=device, dtype=torch.int32)
        metal_kernel.tile_counters[key] = counters
    return counters[:groups]
