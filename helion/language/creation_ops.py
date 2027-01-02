from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch

from .._compiler.ast_extension import expr_from_string
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.fill_value import fill_masked_value
from .._compiler.fill_value import fill_value_ast
from .._compiler.tensor_utils import factory_backing_shape
from .._compiler.tensor_utils import record_factory_axes
from ..exc import NotInsideKernel
from . import _decorators

if TYPE_CHECKING:
    import ast
    from collections.abc import Sequence

    from .._compiler.inductor_lowering import CodegenState
    from .ref_tile import RefTile

__all__ = ["arange", "full", "zeros"]


def zeros(
    shape: Sequence[object],
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Return a device-tensor filled with zeros.

    Equivalent to ``hl.full(shape, 0.0 if dtype.is_floating_point else 0, dtype=dtype)``.

    Note:
        Only use within ``hl.tile()`` loops for creating local tensors.
        For output tensor creation, use ``torch.zeros()`` with proper device placement.

    Args:
        shape: A list of sizes (or tile indices which are implicitly converted to sizes)
        dtype: Data type of the tensor (default: torch.float32)
        device: Device must match the current compile environment device

    Returns:
        torch.Tensor: A device tensor of the given shape and dtype filled with zeros

    Examples:

        .. code-block:: python

            @helion.kernel
            def process_kernel(input: torch.Tensor) -> torch.Tensor:
                result = torch.empty_like(input)

                for tile in hl.tile(input.size(0)):
                    buffer = hl.zeros([tile], dtype=input.dtype)  # Local buffer
                    buffer += input[tile]  # Add input values to buffer
                    result[tile] = buffer

                return result

    See Also:
        - :func:`~helion.language.full`: For filling with arbitrary values
        - :func:`~helion.language.arange`: For creating sequences
    """
    return full(
        shape, 0.0 if dtype.is_floating_point else 0, dtype=dtype, device=device
    )


@_decorators.api(tiles_as_sizes=True)
def full(
    shape: Sequence[object],
    value: float | torch.Tensor,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    """
    Create a device-tensor filled with a specified value.

    Note:
        Only use within ``hl.tile()`` loops for creating local tensors.
        For output tensor creation, use ``torch.full()`` with proper device placement.

        On Triton, suppose a branch selects a tensor of length 5 or 8
        at run time and ``n`` is its length. With a block size of 4,
        ``hl.full([tile.block_size + 8 - n], 1.0).sum()`` counts the live
        tile elements when ``n`` is 8 and all seven elements when ``n`` is 5.
        A second factory of length ``tile.block_size + 3`` sharing this
        eight-lane backing counts seven elements on both paths.

    Args:
        shape: A list of sizes (or tile indices which are implicitly converted to sizes)
        value: The number or zero-dimensional tensor to fill the tensor with
        dtype: The data type of the tensor (default: torch.float32)
        device: Device must match the current compile environment device

    Returns:
        torch.Tensor: A device tensor of the given shape and dtype filled with value

    Examples:
        .. code-block:: python

            @helion.kernel
            def process_kernel(input: torch.Tensor) -> torch.Tensor:
                result = torch.empty_like(input)

                for tile in hl.tile(input.size(0)):
                    # Create local buffer filled with initial value
                    buffer = hl.full([tile], 0.0, dtype=input.dtype)
                    buffer += input[tile]  # Add input values to buffer
                    result[tile] = buffer

                return result

    See Also:
        - :func:`~helion.language.zeros`: For filling with zeros
        - :func:`~helion.language.arange`: For creating sequences
    """
    raise NotInsideKernel


@_decorators.post_create_proxy(full)
def _record_block_axes(
    node: torch.fx.Node, shape: Sequence[object], *args: object
) -> None:
    record_factory_axes(node, shape)


@_decorators.register_fake(full)
def _full_fake(
    shape: list[int | torch.SymInt],
    value: float | torch.Tensor,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    if not isinstance(shape, (list, tuple)):
        raise TypeError(f"Expected list[SymInt], got {type(shape).__name__}")
    env = CompileEnvironment.current()
    physical = factory_backing_shape(shape)
    env.add_kernel_tensor_size(physical)
    result = torch.empty(
        [*physical],
        dtype=dtype,
        device=env.device if device is None else device,
    )
    if physical is not shape and env.typing_root_id is not None:
        env.logical_factory_shapes[result] = torch.Size(cast("list[int]", shape))
    return result


@_decorators.codegen(full, "common")
def _full_codegen(state: CodegenState) -> ast.AST:
    fake_value = state.fake_value
    assert isinstance(fake_value, torch.Tensor)
    shape_dims = state.device_function.tile_strategy.shape_dims(fake_value.size())
    backend = CompileEnvironment.current().backend

    # The value is a number written in the kernel (static), whose text
    # literal_expr gives (it keeps float('-inf')), or a node (dynamic),
    # whose expression ast_arg gives.
    proxy_value = state.proxy_arg(1)
    static = isinstance(proxy_value, (int, float, bool))
    value_ast = fill_value_ast(
        state.codegen,
        proxy_value,
        proxy_value if static else state.ast_arg(1),
        fake_value.dtype,
        state.device_function.literal_expr,
    )
    return expr_from_string(
        backend.full_expr(shape_dims, "{value}", fake_value.dtype), value=value_ast
    )


@_decorators.get_masked_value(full)
def _(
    node: torch.fx.Node,
) -> float | bool | None:
    # None for dynamic values (like tensor elements)
    return fill_masked_value(node.args[1], node.meta["val"].dtype)


@_decorators.ref(full)
def _(
    shape: list[int | RefTile],
    value: float,
    dtype: torch.dtype = torch.float32,
    device: torch.device | None = None,
) -> torch.Tensor:
    from ..runtime.ref_mode import _factory_size
    from ..runtime.ref_mode import record_tile_shape

    env = CompileEnvironment.current()
    result = torch.full(
        cast("list[int]", _factory_size(shape)),
        value,
        dtype=dtype,
        device=env.device if device is None else device,
    )
    return record_tile_shape(result, shape, factory=True)


def arange(
    *args: int,
    dtype: torch.dtype | None = None,
    device: torch.device | None = None,
    **kwargs: object,
) -> torch.Tensor:
    """
    Same as `torch.arange()`, but defaults to same device as the current kernel.

    Creates a 1D tensor containing a sequence of integers in the specified range,
    automatically using the current kernel's device and index dtype.

    Args:
        args: Positional arguments passed to torch.arange(start, end, step).
        dtype: Data type of the result tensor (defaults to kernel's index dtype)
        device: Device must match the current compile environment device
        kwargs: Additional keyword arguments passed to torch.arange

    Returns:
        torch.Tensor: 1D tensor containing the sequence

    See Also:
        - :func:`~helion.language.tile_index`: For getting tile indices
        - :func:`~helion.language.zeros`: For creating zero-filled tensors
        - :func:`~helion.language.full`: For creating constant-filled tensors
    """
    env = CompileEnvironment.current()
    if dtype is None:
        dtype = env.index_dtype
    target = env.device if device is None else device
    try:
        return torch.arange(  # pyrefly: ignore [no-matching-overload]
            *args, **kwargs, dtype=dtype, device=target
        )
    except NotImplementedError:
        from ..runtime.ref_mode import RefModeContext

        if (
            dtype not in (torch.uint16, torch.uint32, torch.uint64)
            or kwargs.get("out") is not None
            or not RefModeContext.has_current()
        ):
            raise
        return torch.arange(  # pyrefly: ignore [no-matching-overload]
            *args, **kwargs, dtype=torch.int64, device=target
        ).to(dtype)
