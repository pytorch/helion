from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING
from typing import Callable
from typing import cast
from typing import overload

import torch
from torch.fx.experimental import proxy_tensor

from .. import exc
from .._compiler.compile_environment import CompileEnvironment
from . import _decorators

if TYPE_CHECKING:
    from .._compiler.helper_function import CombineFunction
    from .._compiler.helper_function import CombineFunctionBasic


__all__ = ["histogram", "reduce"]


@overload
@_decorators.api(is_device_only=True)
def reduce(
    combine_fn: CombineFunction,
    input_tensor: torch.Tensor,
    dim: int | None = None,
    other: float = 0,
    keep_dims: bool = False,
) -> torch.Tensor: ...


@overload
@_decorators.api(is_device_only=True)
def reduce(
    combine_fn: CombineFunction,
    input_tensor: tuple[torch.Tensor, ...],
    dim: int | None = None,
    other: float | tuple[float, ...] = 0,
    keep_dims: bool = False,
) -> tuple[torch.Tensor, ...]: ...


@_decorators.api(is_device_only=True)
def reduce(
    combine_fn: CombineFunction,
    input_tensor: torch.Tensor | tuple[torch.Tensor, ...],
    dim: int | None = None,
    other: float | tuple[float, ...] = 0,
    keep_dims: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """
    Applies a reduction operation along a specified dimension or all dimensions.

    This function is only needed for user-defined combine functions.
    Standard PyTorch reductions (such as sum, mean, amax, etc.) work
    directly in Helion without requiring this function.

    Args:
        combine_fn: A binary function that combines two elements element-wise.
                   Must be associative and commutative for correct results.
                   Can be tensor->tensor or tuple->tuple function.
        input_tensor: Input tensor or tuple of tensors to reduce
        dim: The dimension along which to reduce (None for all dimensions)
        other: Value for masked/padded elements (default: 0)
               For tuple inputs, can be tuple of values with same length.
               Where padded elements are left out of the reduction (the
               reference mode, and on the CuTe backend a combine that it
               does not recognize as a built-in reduction: see the CuTe
               section of docs/backends.md), it is the result of an empty
               reduction.
        keep_dims: If True, reduced dimensions are retained with size 1

    Returns:
        torch.Tensor or tuple[torch.Tensor, ...]: Tensor(s) with reduced dimensions

    See Also:
        - :func:`~helion.language.associative_scan`: For prefix operations

    Note:
        - combine_fn must be associative and commutative
        - For standard reductions, use PyTorch functions directly (faster)
        - Masked elements use the 'other' value during reduction, except
          where they are left out of it (see ``other``)
    """
    raise exc.NotInsideKernel


@_decorators.register_fake(reduce)
def _(
    combine_fn: CombineFunction,
    input_tensor: torch.Tensor | tuple[torch.Tensor, ...],
    dim: int | None = None,
    other: float | tuple[float, ...] = 0,
    keep_dims: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Fake implementation that returns fake tensors with reduced shape."""
    if isinstance(input_tensor, (tuple, list)):
        return tuple(_fake_reduce_tensor(t, dim, keep_dims) for t in input_tensor)
    return _fake_reduce_tensor(input_tensor, dim, keep_dims)


@_decorators.ref(reduce)
def _(
    combine_fn: CombineFunction,
    input_tensor: torch.Tensor | tuple[torch.Tensor, ...],
    dim: int | None = None,
    other: float | tuple[float, ...] = 0,
    keep_dims: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Reference implementation of reduce."""
    from .._compiler.helper_function import create_combine_function_wrapper
    from ..runtime.ref_mode import RefModeContext
    from ..runtime.ref_mode import _ReductionLayout

    is_tuple = isinstance(input_tensor, tuple)
    combine_fn = create_combine_function_wrapper(
        combine_fn, input_tensor, target_format="tuple", reduction_mode="eager"
    )

    # Normalize inputs to always work with lists
    if not is_tuple:
        assert isinstance(other, (int, float)), (
            "other must be a scalar for single tensor input"
        )
        input_data = [input_tensor]
        other = (other,)
        # Wrap single-tensor combine function to work with tuples
        original_fn = cast("CombineFunctionBasic", combine_fn)

        def wrapped_combine_fn(
            left_tuple: tuple[torch.Tensor, ...], right_tuple: tuple[torch.Tensor, ...]
        ) -> tuple[torch.Tensor, ...]:
            result = original_fn(left_tuple[0], right_tuple[0])
            return cast("tuple[torch.Tensor, ...]", (result,))

        combine_fn = wrapped_combine_fn
    else:
        input_data = list(input_tensor)
        # Ensure other is a tuple with same length
        if not isinstance(other, tuple):
            other = (other,) * len(input_data)
        else:
            assert len(other) == len(input_data), (
                "other tuple must match input tensor tuple length"
            )

    # Prepare reduction parameters
    ndim = input_data[0].ndim
    if dim is None:
        dims_to_reduce = list(range(ndim))
    else:
        if dim < 0:
            dim = ndim + dim
        dims_to_reduce = [dim]

    # This loop reads individual elements inside a Helion reference
    # implementation, outside torch's reduction dispatch. Apply the tile
    # masks before indexing, sharing the iteration space across the tuple.
    layouts = []
    if RefModeContext.has_current() and RefModeContext.current().func_mode.tile_tails:
        align = {
            axis
            for axis in range(ndim)
            if any(t.size(axis) != input_data[0].size(axis) for t in input_data[1:])
        }
        reduced = set(dims_to_reduce)
        layouts = [_ReductionLayout(t, reduced) for t in input_data]
        input_data = [
            layout.with_other(t, fill, align)
            for layout, t, fill in zip(layouts, input_data, other, strict=True)
        ]
    shape = input_data[0].shape

    # Calculate output shape
    output_shape = []
    for i, s in enumerate(shape):
        if i in dims_to_reduce:
            output_shape.append(1 if keep_dims else None)
        else:
            output_shape.append(s)
    output_shape = [s for s in output_shape if s is not None]

    # Create output tensors (always as list)
    outputs = [
        torch.full(output_shape, other[i], dtype=t.dtype, device=t.device)
        for i, t in enumerate(input_data)
    ]

    # Perform reduction
    # Create index iterators for non-reduced dimensions
    index_iterators = [
        [slice(None)] if i in dims_to_reduce else list(range(shape[i]))
        for i in range(len(shape))
    ]

    # Iterate over all combinations of non-reduced dimensions
    # pyrefly: ignore [no-matching-overload]
    for idx in itertools.product(*index_iterators):
        # Gather values along reduction dimensions
        values_list = []

        # Get ranges for each dimension being reduced
        reduction_ranges = [range(shape[d]) for d in dims_to_reduce]

        # Iterate over all combinations of indices in reduction dimensions
        for reduction_indices in itertools.product(*reduction_ranges):
            full_idx = list(idx)
            # Fill in the reduction dimension indices
            for d, pos in zip(dims_to_reduce, reduction_indices, strict=False):
                full_idx[d] = pos
            values_list.append(tuple(t[tuple(full_idx)] for t in input_data))

        if not values_list:
            continue  # No values to reduce

        # Reduce values
        result = values_list[0]
        tuple_combine_fn = cast(
            "Callable[[tuple[torch.Tensor, ...], tuple[torch.Tensor, ...]], tuple[torch.Tensor, ...]]",
            combine_fn,
        )
        for values in values_list[1:]:
            result = tuple_combine_fn(result, values)

        # Build output index
        output_idx = tuple(
            0 if isinstance(idx_val, slice) and keep_dims else idx_val
            for idx_val in idx
            if not isinstance(idx_val, slice) or keep_dims
        )

        # Store results
        for i, out in enumerate(outputs):
            out[output_idx] = result[i]

    for i, layout in enumerate(layouts):
        layout.record(outputs[i])

    # Convert back to single tensor if needed
    if not is_tuple:
        return outputs[0]
    return tuple(outputs)


def _fake_reduce_tensor(
    tensor: torch.Tensor, dim: int | None, keep_dims: bool
) -> torch.Tensor:
    """Helper to create a fake tensor with reduced dimensions."""
    if dim is None:
        # Reduce all dimensions
        if keep_dims:
            return torch.empty(
                [1] * tensor.ndim, dtype=tensor.dtype, device=tensor.device
            )
        return torch.empty([], dtype=tensor.dtype, device=tensor.device)
    # Reduce specific dimension
    new_shape = [*tensor.shape]
    # Handle negative dimension indexing
    if dim < 0:
        dim = tensor.ndim + dim

    if keep_dims:
        new_shape[dim] = 1
    else:
        new_shape.pop(dim)
    result = torch.empty(new_shape, dtype=tensor.dtype, device=tensor.device)
    env = CompileEnvironment.current()
    if (
        env.typing_root_id is not None
        and (logical := env.logical_factory_shapes.get(tensor)) is not None
    ):
        env.logical_factory_shapes[result] = torch.Size(
            1 if axis == dim else length
            for axis, length in enumerate(logical)
            if keep_dims or axis != dim
        )
    return result


@_decorators.register_to_device_ir(reduce)
def _(
    tracer: proxy_tensor.PythonKeyTracer,
    combine_fn: CombineFunction,
    input_tensor: torch.Tensor | tuple[torch.Tensor, ...],
    dim: int | None = None,
    other: float | tuple[float, ...] = 0,
    keep_dims: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """
    Device IR implementation that handles tracing for reduce. We map
    reduce to _reduce, with a pre-traced graph for the combine function.
    """
    from .._compiler.device_ir import DeviceIR
    from .._compiler.device_ir import HelperFunctionGraphInfo
    from .._compiler.device_ir import args_to_proxies
    from .._compiler.helper_function import create_combine_function_wrapper
    from .._compiler.helper_function import extract_helper_function_name
    from .._compiler.helper_function import reduction_layouts_differ
    from .._compiler.helper_function import trace_combine_graph

    is_tuple_input = isinstance(input_tensor, (tuple, list))
    if is_tuple_input:
        assert all(isinstance(t, torch.Tensor) for t in input_tensor), (
            "reduce input must be a tuple of tensors"
        )
    else:
        assert isinstance(input_tensor, torch.Tensor), "reduce input must be a tensor"

    assert callable(combine_fn), "combine_fn must be callable"
    # Extract the function name before wrapping
    original_function_name = extract_helper_function_name(combine_fn)
    layouts_differ = reduction_layouts_differ(combine_fn, input_tensor)
    combine_fn = create_combine_function_wrapper(
        combine_fn, input_tensor, target_format="tuple", reduction_mode="compiled"
    )

    combine_graph = trace_combine_graph(combine_fn, input_tensor, reduction=True)
    combine_graph_id = DeviceIR.current().add_graph(
        combine_graph,
        HelperFunctionGraphInfo,
        node_args=[],
        original_function_name=original_function_name,
        layouts_differ=layouts_differ,
    )

    # Validate other parameter for mask_node_inputs
    if is_tuple_input:
        assert isinstance(input_tensor, (tuple, list))

        # Handle other parameter for tuple inputs
        if isinstance(other, (tuple, list)):
            if len(other) != len(input_tensor):
                raise ValueError(
                    f"other tuple length {len(other)} must match input tensor length {len(input_tensor)}"
                )
            # For tuple inputs with tuple others, mask_node_inputs doesn't directly support this
            # We'll handle this in a different way below
        else:
            # Broadcast single other value to all tensors - mask_node_inputs will handle this
            pass
    else:
        # Single tensor case
        if isinstance(other, (tuple, list)):
            raise ValueError("other must be a scalar for single tensor input")

    # Create the reduce tracing operation without other values (masking will be handled by mask_node_inputs)
    reduce_args = (
        combine_graph_id,
        input_tensor,
        dim,
        keep_dims,
        is_tuple_input,
    )
    proxy_args, proxy_kwargs = args_to_proxies(tracer, reduce_args)
    proxy_out = tracer.create_proxy(
        "call_function",
        _reduce,
        proxy_args,
        proxy_kwargs,
    )

    # Apply masking to the input tensors in the proxy node
    from .._compiler.node_masking import apply_masking

    # Get the actual node from the proxy and apply masking
    actual_node = proxy_out.node

    if is_tuple_input and isinstance(other, (tuple, list)):
        # For tuple inputs with tuple others, apply masking to each tensor separately
        input_arg = actual_node.args[1]
        assert isinstance(input_arg, (tuple, list))
        masked_tensors = []
        for tensor_node, other_val in zip(input_arg, other, strict=True):
            assert isinstance(tensor_node, torch.fx.Node)
            masked_tensor = apply_masking(
                tensor_node, base_node=actual_node, other=other_val
            )
            masked_tensors.append(masked_tensor)
        # Update the args with masked tensors
        actual_node.args = (
            actual_node.args[0],
            tuple(masked_tensors),
            *actual_node.args[2:],
        )
    else:
        # For single tensor or single other value, use mask_node_inputs
        from .._compiler.node_masking import mask_node_inputs

        # pyrefly: ignore [bad-argument-type]
        mask_node_inputs(actual_node, other=other)

    # Create output tensors with reduced shape
    if is_tuple_input:
        output_tensors = []
        assert isinstance(input_tensor, (tuple, list))
        for i, tensor in enumerate(input_tensor):
            reduced_tensor = _fake_reduce_tensor(tensor, dim, keep_dims)
            element_proxy = tracer.create_proxy(
                "call_function",
                operator.getitem,
                (proxy_out, i),
                {},
            )
            proxy_tensor.track_tensor_tree(
                reduced_tensor, element_proxy, constant=None, tracer=tracer
            )
            output_tensors.append(reduced_tensor)
        return tuple(output_tensors)

    output_tensor = _fake_reduce_tensor(input_tensor, dim, keep_dims)
    proxy_tensor.track_tensor_tree(
        output_tensor, proxy_out, constant=None, tracer=tracer
    )
    return output_tensor


@_decorators.api()
def _reduce(
    combine_graph_id: int,
    input_tensor: torch.Tensor | tuple[torch.Tensor, ...],
    dim: int | None = None,
    keep_dims: bool = False,
    is_tuple_input: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Device IR implementation of reduce, not meant to be called directly."""
    raise AssertionError("this should never be called")


@_decorators.register_fake(_reduce)
def _(
    combine_graph_id: int,
    input_tensor: torch.Tensor | tuple[torch.Tensor, ...],
    dim: int | None = None,
    keep_dims: bool = False,
    is_tuple_input: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, ...]:
    """Fake implementation that returns tensors with reduced shape."""
    if is_tuple_input:
        assert isinstance(input_tensor, (tuple, list)), input_tensor
        return tuple(_fake_reduce_tensor(t, dim, keep_dims) for t in input_tensor)
    assert isinstance(input_tensor, torch.Tensor), input_tensor
    return _fake_reduce_tensor(input_tensor, dim, keep_dims)


@_decorators.api(is_device_only=True)
def histogram(
    values: torch.Tensor,
    num_bins: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """
    Count the values of a 1-D integer tensor in ``num_bins`` bins of width one
    starting at zero.

    Args:
        values: A 1-D integer tensor (a tile of values).
        num_bins: The number of bins, a compile-time power of two.
        mask: An optional bool tensor of the shape of ``values``: only the
            elements where it holds are counted.

    Returns:
        torch.Tensor: An int32 tensor of shape ``[num_bins]``; element ``b``
        counts the counted elements equal to ``b``.

    The lanes past the end of a tile are never counted.  Counted elements must
    lie in ``[0, num_bins)``: an element outside it lands in an unspecified bin
    (mask it off).  The op has no memory effects.

    Lowers to ``tl.histogram`` on the Triton backend and to ``gl.histogram`` on
    the Gluon backend, whose result takes Triton's default layout for its
    shape; other backends refuse it.

    Examples:
        .. code-block:: python

            @helion.kernel
            def row_histograms(x: torch.Tensor) -> torch.Tensor:
                rows, cols = x.size()
                out = torch.empty([rows, 64], dtype=torch.int32, device=x.device)
                for r in hl.grid(rows):
                    counts = hl.zeros([64], dtype=torch.int32)
                    for c in hl.tile(cols):
                        v = x[r, c]
                        counts = counts + hl.histogram(v, 64, mask=(v >= 0) & (v < 64))
                    out[r, :] = counts
                return out
    """
    raise exc.NotInsideKernel


@_decorators.register_fake(histogram)
def _(
    values: torch.Tensor,
    num_bins: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    env = CompileEnvironment.current()
    if not env.backend.lowers_histogram:
        raise env.backend.unsupported(
            "hl.histogram (it lowers on the triton and gluon backends)"
        )
    if not isinstance(values, torch.Tensor) or values.ndim != 1:
        raise exc.InvalidAPIUsage("hl.histogram takes a 1-D tensor of values")
    if values.dtype.is_floating_point or values.dtype in (
        torch.bool,
        torch.complex64,
        torch.complex128,
    ):
        raise exc.InvalidAPIUsage(
            f"hl.histogram takes integer values, got {values.dtype}"
        )
    if type(num_bins) is not int or num_bins < 1 or num_bins & (num_bins - 1):
        raise exc.InvalidAPIUsage(
            f"hl.histogram's num_bins must be a power of two known at compile time, got {num_bins!r}"
        )
    if mask is not None and (
        not isinstance(mask, torch.Tensor)
        or mask.dtype != torch.bool
        or mask.ndim != 1
        or not env.known_equal(mask.size(0), values.size(0))
    ):
        raise exc.InvalidAPIUsage(
            "hl.histogram's mask must be a bool tensor of the values' shape"
        )
    env.add_kernel_tensor_size([num_bins])
    return torch.empty([num_bins], dtype=torch.int32, device=env.device)


@_decorators.ref(histogram)
def _(
    values: torch.Tensor,
    num_bins: int,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if mask is not None:
        values = values[mask]
    values = values[(values >= 0) & (values < num_bins)]
    return torch.bincount(values.to(torch.int64), minlength=num_bins).to(torch.int32)
