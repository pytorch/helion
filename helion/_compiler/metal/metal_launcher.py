from __future__ import annotations

from typing import TYPE_CHECKING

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
