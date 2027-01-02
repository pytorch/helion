from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx.experimental import proxy_tensor

from .. import exc
from .._compiler.ast_extension import expr_from_string
from .._compiler.compile_environment import CompileEnvironment
from .._compiler.utils import is_full_slice
from .._compiler.utils import refuse_bool_index_entry
from ..exc import NotInsideKernel
from . import _decorators

if TYPE_CHECKING:
    import ast

    from .._compiler.inductor_lowering import CodegenState

__all__ = ["join", "split", "subscript"]


@_decorators.device_func_replacement(torch.Tensor.expand_as)
def _torch_expand_as(self: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """Keep the target's logical shape when ATen expands to its backing."""
    from .._compiler.indexing_strategy import padding_lengths
    from .._compiler.tensor_utils import logical_shape

    result = self.expand_as(other)
    env = CompileEnvironment.current()
    if env.codegen_name != "triton":
        return result
    if env.typing_root_id is not None:
        if other in env.logical_factory_shapes:
            env.logical_factory_shapes[result] = env.logical_factory_shapes[other]
    elif (mode := proxy_tensor.get_proxy_mode()) is not None:
        target = mode.tracer.tensor_tracker.get(other)
        if isinstance(target, proxy_tensor._ProxyTensor):
            lengths = padding_lengths(target.proxy.node)
            if lengths and len(lengths) == other.ndim and any(lengths):
                node = proxy_tensor.get_proxy_slot(result, mode.tracer).proxy.node
                node.meta["declared_shape"] = tuple(logical_shape(other.shape, lengths))
                node.meta["live_axes"] = lengths
    return result


def _split_dim(tensor: torch.Tensor, dim: int, op: str) -> tuple[int, int]:
    if type(dim) is not int or not -tensor.ndim <= dim < tensor.ndim:
        raise exc.UnsupportedSplitConfiguration(
            op=op, requirement="a constant dim within the input rank"
        )
    dim %= tensor.ndim
    size = tensor.shape[dim]
    if isinstance(size, torch.SymInt):
        size = CompileEnvironment.current().static_kernel_tensor_extent(size)
        if size is None:
            raise exc.UnsupportedSplitConfiguration(
                op=op, requirement="a compile-time constant split dimension size"
            )
    return dim, size


def _check_split_backend(op: str) -> None:
    backend = CompileEnvironment.current().backend
    if not backend.lowers_chunk_unbind:
        raise backend.unsupported(
            f"{op} device lowering. Use hl.split() for a trailing size-two axis"
        )


def _unbind_two(tensor: torch.Tensor, dim: int) -> tuple[torch.Tensor, torch.Tensor]:
    if dim != tensor.ndim - 1:
        order = [i for i in range(tensor.ndim) if i != dim] + [dim]
        tensor = tensor.permute(order)
    return split(tensor)


@_decorators.device_func_replacement(torch.unbind)
@_decorators.device_func_replacement(torch.Tensor.unbind)
def _torch_unbind(
    input: torch.Tensor,  # noqa: A002  Match PyTorch's input keyword.
    dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower a size-two unbind to a permutation and hl.split."""
    _check_split_backend("torch.unbind")
    dim, size = _split_dim(input, dim, "torch.unbind")
    if size != 2:
        raise exc.UnsupportedSplitConfiguration(
            op="torch.unbind", requirement="a split dimension of size 2"
        )
    shape = list(input.shape)
    # Replace a specialized SymInt with a literal 2 so hl.split sees a constant.
    shape[dim] = size
    return _unbind_two(input.reshape(shape), dim)


@_decorators.device_func_replacement(torch.chunk)
@_decorators.device_func_replacement(torch.Tensor.chunk)
def _torch_chunk(
    input: torch.Tensor,  # noqa: A002  Match PyTorch's input keyword.
    chunks: int,
    dim: int = 0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Lower two equal, contiguous chunks through a size-two unbind."""
    _check_split_backend("torch.chunk")
    if type(chunks) is not int or chunks != 2:
        raise exc.UnsupportedSplitConfiguration(
            op="torch.chunk", requirement="chunks=2"
        )
    dim, size = _split_dim(input, dim, "torch.chunk")
    if size == 0 or size % 2:
        raise exc.UnsupportedSplitConfiguration(
            op="torch.chunk", requirement="a positive even split dimension size"
        )
    if size & (size - 1):
        # Triton pads to powers of two. Reshaping a padded axis into
        # [2, size // 2] would split at the padded midpoint instead of
        # the logical midpoint.
        raise exc.UnsupportedSplitConfiguration(
            op="torch.chunk",
            requirement="a power-of-two split dimension size",
        )
    shape = list(input.shape)
    shape[dim : dim + 1] = [2, size // 2]
    # TODO(jjjxia): Lower trailing-axis chunk without a logical permutation so it can
    # support flattened tiles. The inserted size-two axis is never trailing.
    return _unbind_two(input.reshape(shape), dim)


@_decorators.api(tiles_as_sizes=True)
def subscript(tensor: torch.Tensor, index: list[object]) -> torch.Tensor:
    """
    Equivalent to tensor[index] where tensor is a kernel-tensor (not a host-tensor).

    Can be used to add dimensions to the tensor, e.g. tensor[None, :] or tensor[:, None].

    Args:
        tensor: The kernel tensor to index
        index: List of indices, including None for new dimensions and : for existing dimensions

    Returns:
        torch.Tensor: The indexed tensor with potentially modified dimensions

    Examples:
        .. code-block:: python

            @helion.kernel
            def broadcast_multiply(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                # x has shape (N,), y has shape (M,)
                result = torch.empty(
                    [x.size(0), y.size(0)], dtype=x.dtype, device=x.device
                )

                for tile_i, tile_j in hl.tile([x.size(0), y.size(0)]):
                    # Get tile data
                    x_tile = x[tile_i]
                    y_tile = y[tile_j]

                    # Make x broadcastable: (tile_size, 1)
                    # same as hl.subscript(x_tile, [slice(None), None])
                    x_expanded = x_tile[:, None]
                    # Make y broadcastable: (1, tile_size)
                    # same as hl.subscript(y_tile, [None, slice(None)])
                    y_expanded = y_tile[None, :]

                    result[tile_i, tile_j] = x_expanded * y_expanded

                return result

    See Also:
        - :func:`~helion.language.load`: For loading tensor values
        - :func:`~helion.language.store`: For storing tensor values

    Note:
        - Supports None and : (slice(None)) indexing on every backend
        - Used for reshaping kernel tensors by adding dimensions
        - Prefer direct indexing syntax when possible: ``tensor[None, :]``
        - Pallas also supports one contiguous narrowing index when compiler
          planning can keep the source block resident in VMEM
    """
    raise NotInsideKernel


@_decorators.register_fake(subscript)
def _(tensor: torch.Tensor, index: list[object]) -> torch.Tensor:
    env = CompileEnvironment.current()
    for entry in index:
        refuse_bool_index_entry(entry)
    output_size = env.backend.fake_subscript_shape(tensor, index)
    return env.new_index_result(tensor, output_size, keep_static_extents=True)


@_decorators.codegen(subscript, "common")
def _(state: CodegenState) -> ast.AST:
    output_keys = []
    # pyrefly: ignore [not-iterable]
    for val in state.proxy_arg(1):
        if val is None:
            output_keys.append("None")
        elif is_full_slice(val):
            output_keys.append(":")
        else:
            raise exc.InvalidIndexingType(repr(val))
    if not output_keys:
        # A rank-zero tensor indexed by () already has the requested shape.
        return state.ast_arg(0)
    output = state.fake_value
    assert isinstance(output, torch.Tensor)
    value = state.proxy_arg(0)
    assert isinstance(value, torch.Tensor)
    # A value of one element may be a scalar in the code, which takes no
    # subscript by its typed dims
    block = state.tile_strategy.one_element_block(
        state.ast_arg(0), value.shape, output.size()
    )
    if block is not None:
        return block
    keys = state.tile_strategy.physical_keys(output.size(), output_keys)
    return expr_from_string(
        f"{{base}}[{', '.join(keys)}]",
        base=state.ast_arg(0),
    )


@_decorators.ref(subscript)
def _(tensor: torch.Tensor, index: list[object]) -> torch.Tensor:
    # Each entry is a separate dimension. In particular [] denotes (),
    # whereas indexing with the list itself selects an empty tensor.
    return tensor[tuple(index)]  # pyrefly: ignore[bad-index]


@_decorators.get_masked_value(subscript)
def _(node: torch.fx.Node) -> float | bool | None:
    from .._compiler.node_masking import cached_masked_value

    other = node.args[0]
    assert isinstance(other, torch.fx.Node)
    return cached_masked_value(other)


@_decorators.api(is_device_only=True)
def split(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Split the last dimension of a tensor with size two into two separate tensors.

    Args:
        tensor: The input tensor whose last dimension has length two.

    Returns:
        A tuple ``(lo, hi)`` where each tensor has the same shape as ``tensor``
        without its last dimension.

    .. rubric:: PyTorch alternate forms

    The Triton and CuTe backends support ``torch.chunk(x, 2, dim)`` for two
    equal chunks and ``torch.unbind(x, dim)`` when the selected dimension has
    size two. Tensor method forms (``x.chunk(...)`` and ``x.unbind(...)``),
    including saved bound methods, are also supported. Both operations
    accept positive and negative axes and return a tuple of two tensors.
    ``chunk`` keeps the input rank; ``unbind`` removes the selected axis.
    They lower through reshape/permute and ``hl.split``.

    For an accumulator of shape ``[tile_m, 128]``:

    .. code-block:: python

        left, right = torch.chunk(acc, 2, dim=-1)  # each is [tile_m, 64]
        grouped = acc.reshape(tile_m, 2, 64).permute(0, 2, 1)
        left, right = grouped.unbind(dim=-1)  # same contiguous halves
        left, right = hl.split(grouped)  # equivalent lowering

    Note:
        These PyTorch alternate forms are available inside device loops on
        the Triton and CuTe backends. The axis and split size must be known
        at compile time; use :func:`~helion.language.specialize` before the
        loop when needed. Other tile dimensions can remain symbolic. Because
        tile dimensions are padded to powers of two, ``chunk`` requires a
        power-of-two split size of at least two. Other chunk counts, uneven
        chunks, and unbinding dimensions of other sizes raise an
        unsupported-configuration error. Host-side calls retain normal
        PyTorch behavior.

        On Triton, lowerings that permute rank-compacted tile tensors are
        unsupported. This includes ``chunk`` even on the trailing axis.
        Unbinding an already trailing size-two axis remains supported with
        flattened tiles. Direct ``permute`` calls have the same restriction:
        the autotuner skips configurations that compact the input rank.
        Disable ``flatten_loops`` for the affected tile axes to use these
        permutations.

        On CuTe, each thread holds one element of a tile: a split of a loaded
        tile re-reads each half from memory, while a split of a computed tile
        exchanges the halves through shared memory, which is refused unless
        both halves are proved to be staged in the same lane-loop iteration
        (the halves of a computed row wider than a warp are not). The halves
        can feed element-wise ops, ``hl.join``, stores of full slices and a
        ``torch.unbind`` of their ``torch.stack``; other consumers, such as a
        reduction over a half or an operand distributed by another block
        (``bias[tile, :]``), are refused. Loops and branches can take a half,
        change it and give it back. A variable that may hold a half or a value
        of other lanes behind them (``v = bias[tile, :]``, then
        ``if flag > 0: v, _ = hl.split(...)``) is refused where it is read, and so
        is a half under a test of several elements that decides by other lanes
        (``if bias[tile, :] > 0``).

    See Also:
        - :func:`~helion.language.join`
    """
    raise NotInsideKernel


@_decorators.register_fake(split)
def _(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out_shape = tensor.shape[:-1]
    return (
        tensor.new_empty(out_shape),
        tensor.new_empty(out_shape),
    )


@_decorators.ref(split)
def _(tensor: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return cast("tuple[torch.Tensor, torch.Tensor]", torch.unbind(tensor, dim=-1))


@_decorators.api(is_device_only=True)
def join(
    tensor0: torch.Tensor,
    tensor1: torch.Tensor,
) -> torch.Tensor:
    """
    Join two tensors along a new minor dimension.

    Args:
        tensor0: First tensor to join.
        tensor1: Second tensor to join. Must be broadcast-compatible with
            ``tensor0``.

    Returns:
        torch.Tensor: A tensor with shape ``broadcast_shape + (2,)`` where
        ``broadcast_shape`` is the broadcast of the input shapes.

    See Also:
        - :func:`~helion.language.split`
    """
    raise NotInsideKernel


@_decorators.register_fake(join)
def _(tensor0: torch.Tensor, tensor1: torch.Tensor) -> torch.Tensor:
    if tensor0.dtype != tensor1.dtype:
        raise TypeError("join() requires both tensors to have the same dtype")
    if tensor0.device != tensor1.device:
        raise ValueError("join() requires both tensors to be on the same device")

    broadcast_shape = torch.broadcast_shapes(tensor0.shape, tensor1.shape)
    return tensor0.new_empty([*broadcast_shape, 2])


@_decorators.ref(join)
def _(tensor0: torch.Tensor, tensor1: torch.Tensor) -> torch.Tensor:
    left, right = torch.broadcast_tensors(tensor0, tensor1)
    return torch.stack((left, right), dim=-1)
