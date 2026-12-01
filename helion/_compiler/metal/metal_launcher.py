from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from ... import exc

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
    **kwargs: object,
) -> None:
    """Launch a ``@metal_jit`` kernel: ``grid`` threadgroups of ``_block_dims``.

    ``_by_value`` holds the positions in ``args`` of the runtime scalars,
    which codegen passes as Python floats and the kernel binds by value.
    """
    check_launcher_kwargs(kwargs)
    metal_kernel.launch(grid, _block_dims, args, _by_value)


def check_launcher_kwargs(kwargs: dict[str, object]) -> None:
    """Drop the launch options Metal ignores; refuse any other."""
    kwargs.pop("num_warps", None)
    kwargs.pop("num_stages", None)
    if kwargs:
        raise exc.BackendUnsupported(
            "metal", f"unexpected launcher kwargs: {sorted(kwargs)}"
        )


def tile_counters(
    metal_kernel: _MetalKernel, groups: int, device: torch.device
) -> torch.Tensor:
    """The counters of a per-tile ``hl.barrier()`` launch of
    ``metal_kernel`` (``ticketed_phases._complete_per_tile``): ``groups``
    ``int32`` zeroed once per kernel, device, stream and size, and kept
    there.  The last arriver of each group resets its counter, so a launch
    that completes leaves them all zero for the next; launches of one kernel
    on one stream run in order, and another stream gets counters of its
    own."""
    # torch.mps grew streams after the oldest torch Helion supports; without
    # them every launch is on the one stream.
    stream = (
        torch.mps.current_stream().stream_id
        if device.type == "mps" and hasattr(torch.mps, "current_stream")
        else None
    )
    key = (str(device), stream, groups)
    counters = metal_kernel.tile_counters.get(key)
    if counters is None:
        counters = torch.zeros((groups,), device=device, dtype=torch.int32)
        metal_kernel.tile_counters[key] = counters
    return counters
