from __future__ import annotations

import contextlib
import contextvars
import inspect
from typing import TYPE_CHECKING
from typing import Callable
from typing import ClassVar
from typing import cast

import sympy
import torch
from torch._ops import _len_torch_dispatch_stack_pre_dispatch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.fx.experimental import proxy_tensor
from torch.utils._device import DeviceContext
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
from torch.utils._pytree import tree_map
from torch.utils._sympy.functions import Where
from torch.utils._sympy.value_ranges import ValueRanges
from torch.utils._sympy.value_ranges import bound_sympy

from .._utils import next_power_of_2
from .compile_environment import CompileEnvironment

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from .indexing_strategy import Padding

# Dispatch modes Helion pushes around host code (fake tensors and peer-view
# capture while binding, its CPU codegen harness's CUDA guard), each with the
# __torch_dispatch__ it had when registered: their Python changes no existing
# tensor's layout (host_modes_trusted).
HOST_DISPATCH_MODES: dict[type[TorchDispatchMode], object] = {
    FakeTensorMode: inspect.getattr_static(FakeTensorMode, "__torch_dispatch__")
}
_DEVICE_CONTEXT_HOOK = DeviceContext.__dict__["__torch_function__"]


def host_dispatch_mode(kind: type[TorchDispatchMode]) -> type[TorchDispatchMode]:
    """Register ``kind`` in HOST_DISPATCH_MODES."""
    HOST_DISPATCH_MODES[kind] = inspect.getattr_static(kind, "__torch_dispatch__")
    return kind


def function_modes_trusted() -> bool:
    """Whether every active torch function mode is a stock torch.device context:
    its class keeps its import-time __torch_function__ and the instance holds
    none of its own. Dynamo traces this: it keeps the function mode stack
    symbolically (without torch.device contexts)."""
    return (
        all(
            type(mode := torch._C._get_function_stack_at(i)) is DeviceContext
            and "__torch_function__" not in vars(mode)
            for i in range(torch._C._len_torch_function_stack())
        )
        and DeviceContext.__dict__.get("__torch_function__") is _DEVICE_CONTEXT_HOOK
    )


def host_modes_trusted() -> bool:
    """Whether no torch mode can run Python of its own inside a host torch call:
    function_modes_trusted, every dispatch mode is an instance of one in
    HOST_DISPATCH_MODES whose class keeps its registered __torch_dispatch__
    and which holds none of its own, and the pre-dispatch stack is empty."""
    if _len_torch_dispatch_stack_pre_dispatch():
        return False
    if not (
        torch._C._len_torch_function_stack() or torch._C._len_torch_dispatch_stack()
    ):
        # The common case, on every call of a kernel whose binding asked. The
        # torch.device hook is checked even with no context active, as under
        # capture, where Dynamo's stack leaves torch.device contexts out.
        return DeviceContext.__dict__.get("__torch_function__") is _DEVICE_CONTEXT_HOOK
    return function_modes_trusted() and all(
        (kind := type(mode)) in HOST_DISPATCH_MODES
        and inspect.getattr_static(kind, "__torch_dispatch__")
        is HOST_DISPATCH_MODES[kind]
        and "__torch_dispatch__" not in vars(mode)
        for mode in _get_current_dispatch_mode_stack()
    )


def exact_tensor(value: object) -> bool:
    """Whether ``value`` is a plain ``torch.Tensor`` or ``nn.Parameter``: its
    class is one of the two itself. By identity: the ``==`` and the hash of a
    class are its metaclass's to answer, so a membership test takes a
    subclass that says it is ``torch.Tensor``."""
    kind = type(value)
    return kind is torch.Tensor or kind is torch.nn.Parameter


def _holds_none_of_its_own(mode: object, name: str) -> bool:
    """Whether ``mode`` holds no attribute ``name`` of its own, asked of
    builtin objects alone: its ``__dict__`` is exactly a ``dict`` (one of a
    subclass answers ``in`` by what the subclass defines) and every key of
    it is exactly a ``str`` (a key of a subclass answers the ``==`` of the
    lookup itself)."""
    own = vars(mode)
    return (
        type(own) is dict and all(type(key) is str for key in own) and name not in own
    )


def _registered_dispatch(kind: type) -> object:
    """The ``__torch_dispatch__`` that a class of HOST_DISPATCH_MODES was
    registered with, None for any other class. The class is looked up by
    identity: a dict asks a key's hash and ``==``, which the metaclass of a
    class answers."""
    return next(
        (hook for known, hook in HOST_DISPATCH_MODES.items() if known is kind), None
    )


def call_modes_held() -> bool:
    """Whether no torch mode around the caller of a bind can run Python of
    the caller's inside a host torch call: what a bind that reasons from the
    tensors its host code makes asks where it begins. It asks builtin
    objects alone, so that the question itself runs none, and calls nothing
    of host_modes_trusted, which asks a mode's class and ``__dict__`` by
    their own answers.

    The pre-dispatch stack is empty; every function mode is a stock
    torch.device context whose class keeps its import-time
    ``__torch_function__`` and which holds none of its own
    (``_holds_none_of_its_own``); every dispatch mode is an instance of
    exactly a class of HOST_DISPATCH_MODES, by identity, that keeps its
    registered ``__torch_dispatch__`` and which holds none of its own; and
    none is a ``FakeTensorMode``. The registered ``__torch_dispatch__`` of a
    ``FakeTensorMode`` hands every call to a method of the instance
    (``dispatch``), which a caller can replace on the instance, and which
    calls further methods of the instance and reads its state (its
    converter, its shape environment), so a fake mode of the caller's can
    answer a host torch call with a tensor of any layout. The other classes
    of HOST_DISPATCH_MODES are Helion's own, and their hooks call no method
    of the instance.

    This is asked of the call that a bind is made for, and no cache key
    holds it: a bind that rests on the answer asks it again of every call
    that it launches (``launch_modes_held``). A bind that is made
    while Dynamo captures is not asked this: Dynamo of PyTorch 2.13 does
    not trace a read of the dispatch stack, and the answer is False."""
    if torch.compiler.is_dynamo_compiling():
        return False
    return (
        not _len_torch_dispatch_stack_pre_dispatch()
        and all(
            type(mode := torch._C._get_function_stack_at(i)) is DeviceContext
            and _holds_none_of_its_own(mode, "__torch_function__")
            for i in range(torch._C._len_torch_function_stack())
        )
        and DeviceContext.__dict__.get("__torch_function__") is _DEVICE_CONTEXT_HOOK
        and all(
            type(mode) is not FakeTensorMode
            and (hook := _registered_dispatch(kind := type(mode))) is not None
            and inspect.getattr_static(kind, "__torch_dispatch__") is hook
            and _holds_none_of_its_own(mode, "__torch_dispatch__")
            for mode in _get_current_dispatch_mode_stack()
        )
    )


def launch_modes_held() -> bool:
    """``call_modes_held`` for a launch of a bind that was asked it where it
    began, asked on every call: with no torch function mode, no dispatch
    mode and no pre-dispatch mode active (three lengths of stacks that torch
    keeps in C++), no mode's Python can run inside a host torch call, and
    nothing more is read; with one active the question is
    ``call_modes_held`` itself, which lets a stock ``torch.device`` context
    and Helion's own dispatch modes pass."""
    return (
        not (
            torch._C._len_torch_function_stack()
            or torch._C._len_torch_dispatch_stack()
            or _len_torch_dispatch_stack_pre_dispatch()
        )
        or call_modes_held()
    )


_VIEWS_WITH_SHAPE = frozenset(
    {
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
        torch.ops.aten._unsafe_view.default,
        torch.ops.aten.expand.default,
    }
)


PADDED_VIEWS = _VIEWS_WITH_SHAPE | {
    torch.ops.aten.squeeze.default,
    torch.ops.aten.squeeze.dim,
    torch.ops.aten.squeeze.dims,
    torch.ops.aten.unsqueeze.default,
    torch.ops.aten.alias.default,
    torch.ops.aten.clone.default,
    torch.ops.aten.detach.default,
    torch.ops.aten._to_copy.default,
}


# These ATen overloads take dim(s) as their second argument. Use the
# same axis rule in type propagation and in FX before lowering installs
# ReductionLowering (a mean's final buffer can even be pointwise).
_DIM_REDUCTIONS = frozenset(
    {
        torch.ops.aten.sum.dim_IntList,
        torch.ops.aten.prod.dim_int,
        torch.ops.aten.amax.default,
        torch.ops.aten.amin.default,
        torch.ops.aten.argmax.default,
        torch.ops.aten.argmin.default,
        torch.ops.aten.max.dim,
        torch.ops.aten.min.dim,
        torch.ops.aten.any.dim,
        torch.ops.aten.all.dim,
        torch.ops.aten.mean.dim,
        torch.ops.aten.var.dim,
        torch.ops.aten.var.correction,
        torch.ops.aten.var_mean.dim,
        torch.ops.aten.var_mean.correction,
        torch.ops.aten.std.dim,
        torch.ops.aten.std.correction,
        torch.ops.aten.std_mean.dim,
        torch.ops.aten.std_mean.correction,
    }
)


def reduction_axes(op: object, dim: object, rank: int) -> set[int] | None:
    """The axes dropped or replaced by ones by a dimensioned reduction."""
    if op not in _DIM_REDUCTIONS:
        return None
    if isinstance(dim, int):
        dim = (dim,)
    if not isinstance(dim, (tuple, list)) or not dim:
        return set(range(rank))
    return {i % rank for i in dim} if rank else set()


def view_axis_positions(
    op: object,
    source: Sequence[int | torch.SymInt],
    result: Sequence[int | torch.SymInt],
) -> list[int] | None:
    """Where each axis lands in a view that preserves padded lanes."""
    from .inductor_lowering import size1_reduction_positions

    if op is torch.ops.aten.expand.default:
        offset = len(result) - len(source)
        if offset < 0:
            return None
        env = CompileEnvironment.current()
        return [
            i + offset if env.known_equal(size, result[i + offset]) else -1
            for i, size in enumerate(source)
        ]
    return size1_reduction_positions(source, result)


def _physical_view(
    op: object, args: tuple[object, ...]
) -> tuple[tuple[object, ...], torch.Size | None]:
    """Map a view naming logical dimensions back to its padded backing."""
    tensor, shape = args[:2]
    env = CompileEnvironment.current()
    # Even a power-of-two target can expand a selected singleton.
    selected_expand = op is torch.ops.aten.expand.default and bool(env.logical_widths)
    if (
        not isinstance(tensor, torch.Tensor)
        or not isinstance(shape, (tuple, list))
        or not any(
            isinstance(d, int)
            and d > 0
            and (d.bit_count() != 1 or selected_expand)
            or isinstance(d, torch.SymInt)
            and (env.has_padded_factories or env.logical_factory_shapes)
            for d in shape
        )
    ):
        return args, None
    logical = tensor_for_shape_read(tensor)
    if not isinstance(logical, torch.Tensor) or logical is tensor:
        return args, None
    requested = list(shape)
    if op is torch.ops.aten.expand.default:
        offset = len(requested) - tensor.ndim
        if offset < 0:
            return args, None
        sources = list(range(tensor.ndim))
        targets = [i + offset for i in sources]
    else:
        # A lane-preserving view inserts or removes only ones. Its inferred
        # axis is either a new one or the corresponding unpaired source axis.
        sources = [i for i, n in enumerate(logical.shape) if not env.known_equal(n, 1)]
        targets = [i for i, n in enumerate(requested) if not env.known_equal(n, 1)]
        inferred = [
            i for i, n in enumerate(requested) if isinstance(n, int) and n == -1
        ]
        if len(inferred) > 1:
            return args, None
        if inferred and len(targets) == len(sources) + 1:
            requested[inferred[0]] = 1
            targets.remove(inferred[0])
        if len(sources) != len(targets):
            return args, None

    for src, dst in zip(sources, targets, strict=True):
        n = requested[dst]
        if isinstance(n, int) and n == -1:
            requested[dst] = logical.size(src)
        elif (
            env.typing_root_id is not None
            and isinstance(logical.size(src), torch.SymInt)
            and isinstance(tensor.size(src), int)
            and isinstance(n, torch.SymInt)
            and env.get_block_id(n) is None
        ):
            # Joining a loop's typing passes can give v.size(0) a fresh
            # unknown distinct from v's own. Type a positional view on that
            # axis's backing. Tracing checks the actual symbols for equality.
            requested[dst] = logical.size(src)
    if any(isinstance(d, int) and d < 0 for d in requested):
        return args, None
    positions = view_axis_positions(op, logical.shape, requested)
    if positions is None:
        return args, None
    physical = list(requested)
    for i, pos in enumerate(positions):
        if pos >= 0:
            physical[pos] = tensor.size(i)
        elif selected_expand and isinstance(size := logical.size(i), torch.SymInt):
            dst = i + len(requested) - tensor.ndim
            n = requested[dst]
            if (
                isinstance(n, int)
                and n > 0
                and isinstance(width := tensor.size(i), int)
                and width > 1
                and isinstance(expr := size._sympy_(), sympy.Expr)
                and expr.free_symbols.intersection(env.logical_widths)
            ):
                physical[dst] = next_power_of_2(n)
                if width == physical[dst] or logical_bounds(env, expr).lower > 1:
                    continue
                # A branch may expand only the singleton to a different
                # width. Type that view with one input lane, keeping the
                # original operand in FX for codegen to resize.
                with proxy_tensor.disable_proxy_modes_tracing():
                    view = tensor.narrow(i, 0, 1)
                if (mode := proxy_tensor.get_proxy_mode()) is not None:
                    tracer = mode.tracer
                    proxy_tensor.set_proxy_slot(
                        view, tracer, proxy_tensor.get_proxy_slot(tensor, tracer)
                    )
                tensor = view
    return (tensor, physical, *args[2:]), torch.Size(requested)


def broadcast_length(left: sympy.Expr, right: sympy.Expr) -> sympy.Expr:
    """A selected length can be one even on a wider backing (e.g. n // 4).
    If it is, the other operand supplies the logical result length.
    """
    if left == right or right == 1:
        return left
    if left == 1 or isinstance(right, sympy.Integer):
        return right
    env = CompileEnvironment.current()
    if isinstance(left, sympy.Integer) or logical_bounds(env, left).lower > 1:
        return left
    if isinstance(left, sympy.Add):
        # Keep a configured block outside the select. In the Triton
        # interpreter a leading constexpr can wrap a tensor comparison.
        selected = left.free_symbols.intersection(env.logical_widths)
        base, varying = left.as_independent(*selected)
        if selected and base.free_symbols:
            delta = sympy.Mul(-1, base)
            return sympy.Add(
                base,
                Where(
                    sympy.Eq(varying, sympy.Add(1, delta)),
                    sympy.Add(right, delta),
                    varying,
                ),
            )
    return cast("sympy.Expr", Where(sympy.Eq(left, 1), right, left))


def _pointwise_length(
    env: CompileEnvironment,
    args: tuple[object, ...],
    axis: int,
    length: torch.SymInt,
) -> int | torch.SymInt:
    from .compile_environment import _to_sympy
    from .inductor_lowering import to_symint

    if not _to_sympy(length).free_symbols.intersection(env.logical_widths):
        return length
    size = sympy.Integer(1)
    for arg in args:
        if isinstance(arg, torch.Tensor) and arg.ndim >= axis:
            other = env.logical_factory_shapes.get(arg, arg.shape)[-axis]
            size = broadcast_length(size, _to_sympy(other))
    return to_symint(size)


def _propagate_logical_shape(
    env: CompileEnvironment, op: object, args: tuple[object, ...], result: torch.Tensor
) -> None:
    """Type a size read before Python uses it to pick a branch."""
    if not args:
        return
    shapes = env.logical_factory_shapes
    if op is torch.ops.aten.gather.default:
        index = args[2]
        if isinstance(index, torch.Tensor) and index in shapes:
            shapes[result] = shapes[index]
        return
    first = args[0]
    if op is torch.ops.aten.stack.default:
        assert isinstance(first, (tuple, list))
        first = first[0]
    if isinstance(first, torch.Tensor) and (logical := shapes.get(first)) is not None:
        shape = list(result.shape)
        if op is torch.ops.aten.permute.default:
            order = args[1]
            assert isinstance(order, (tuple, list))
            shape = [logical[i] for i in order]
        elif op is torch.ops.aten.stack.default:
            shape = list(logical)
            dim = args[1] if len(args) > 1 else 0
            assert isinstance(dim, int) and isinstance(args[0], (list, tuple))
            shape.insert(dim % result.ndim, len(args[0]))
        elif op in PADDED_VIEWS or op in (
            torch.ops.aten.slice.Tensor,
            torch.ops.aten.empty_like.default,
        ):
            positions = view_axis_positions(op, first.shape, result.shape)
            if positions is None:
                return
            for i, pos in enumerate(positions):
                if pos >= 0:
                    shape[pos] = logical[i]
        elif (
            reduced := reduction_axes(
                op, args[1] if len(args) > 1 else None, first.ndim
            )
        ) is not None:
            shape = [
                1 if i in reduced else size
                for i, size in enumerate(logical)
                if result.ndim == first.ndim or i not in reduced
            ]
        else:
            shape = []
        if shape:
            shapes[result] = torch.Size(shape)
            return
    if isinstance(op, torch._ops.OpOverload) and torch.Tag.pointwise in op.tags:
        # A derived address such as idx + delta has the same live axes.
        pointwise: list[int | torch.SymInt] | None = None
        for arg in args:
            if (
                isinstance(arg, torch.Tensor)
                and (logical := shapes.get(arg)) is not None
            ):
                if pointwise is None:
                    pointwise = list(result.shape)
                for axis, length in enumerate(reversed(logical), 1):
                    if axis <= len(pointwise) and (
                        isinstance(length, torch.SymInt) or length > 1
                    ):
                        if isinstance(length, torch.SymInt) and env.logical_widths:
                            length = _pointwise_length(env, args, axis, length)
                        pointwise[-axis] = length
        if pointwise is not None:
            shapes[result] = torch.Size(cast("list[int]", pointwise))


def logical_bounds(env: CompileEnvironment, expr: sympy.Expr) -> ValueRanges:
    # Use the lower endpoint too. A positive divisor such as n in
    # 32 // n would otherwise give an unbounded range.
    ranges = {}
    for s in expr.free_symbols.intersection(env.logical_widths):
        width = env.logical_widths[s]
        assert isinstance(width, int)
        ranges[cast("sympy.Symbol", s)] = ValueRanges(
            min(env.logical_choices.get(s, (0, width))), width
        )
    return bound_sympy(expr, ranges)


def _constant_factory_term(
    env: CompileEnvironment, term: sympy.Expr
) -> sympy.Integer | None:
    """Prove that all choices give the same result as the old backing."""
    if isinstance(term, sympy.Symbol):
        return None
    possible = {term}
    for symbol in sorted(term.free_symbols, key=str):
        choices = env.logical_choices.get(symbol)
        if not choices or env.logical_widths[symbol] not in choices:
            return None
        # Share identical partial expressions. Fall back to the safe
        # interval bound before independent choices grow exponentially.
        possible = {
            value.xreplace({symbol: sympy.Integer(n)})
            for value in possible
            for n in choices
        }
        if len(possible) > 64:
            return None
    if len(possible) == 1 and isinstance(result := possible.pop(), sympy.Integer):
        return result
    return None


def _factory_width(
    env: CompileEnvironment, expr: sympy.Expr
) -> int | sympy.Expr | None:
    """Allocate a fixed backing for a size computed from selected lengths.

    For 2*n or n+1 the upper bound uses n's backing width. Substituting
    that width alone could underallocate a decreasing size like 16-n.
    Keep the expression itself for shape reads, masks and divisors.
    """
    widths = env.logical_widths
    if expr in widths:
        return widths[expr]
    size = env.specialize_expr(expr)
    selected = size.free_symbols.intersection(widths)
    if not selected:
        return None
    # Keep a configured offset or scale such as tile.block_size in
    # the constexpr. Only the part that reads live lengths varies.
    configured = size.free_symbols - selected
    constant = None
    if configured:
        if not all(env.get_block_id(s) is not None for s in configured):
            return None
        constant, varying = size.as_independent(*selected)
        if varying.free_symbols.intersection(configured):
            return None
    else:
        varying = size
    bounds = logical_bounds(env, varying)
    upper = bounds.upper
    if not isinstance(upper, sympy.Integer):
        return None
    # An interval can include values no arm takes. For n in (5, 8),
    # BLOCK + (n + 1) % 3 - 2 keeps BLOCK - 2 and its reduction_loops
    # slot instead of becoming the tile itself.
    fixed = _constant_factory_term(env, varying)
    if fixed is not None and (
        fixed > 0 or (constant is not None and isinstance(size, sympy.Add))
    ):
        upper = fixed
    if constant is not None and isinstance(size, sympy.Add):
        # Round the entire sum once the block size is known. Keep its
        # expression so the factory and all its consumers use that width.
        width = sympy.Add(constant, upper)
        widths[expr] = width
        # BLOCK + 8 - n needs BLOCK + 3 lanes for n=5. On the n=8
        # path a reduction still clips the factory to the live tile.
        offset, base = constant.as_coeff_Add()
        if (
            (block := env.get_block_id(base)) is not None
            and not env.block_sizes[block].reduction
            and bounds.lower <= -int(offset) < int(upper)
        ):
            env.widened_block_ids[width] = block
    elif upper <= 0:
        return None
    elif constant is not None:
        widths[expr] = sympy.Mul(constant, next_power_of_2(int(upper)))
    else:
        widths[expr] = next_power_of_2(int(upper))
    return widths[expr]


def factory_backing_shape(shape: list[int | torch.SymInt]) -> list[int | torch.SymInt]:
    env = CompileEnvironment.current()
    if not env.logical_widths:
        return shape
    from .inductor_lowering import to_symint

    physical = shape
    for axis, n in enumerate(shape):
        if not isinstance(n, torch.SymInt):
            continue
        expr = n._sympy_()
        if (
            not isinstance(expr, sympy.Expr)
            or (width := _factory_width(env, expr)) is None
        ):
            continue
        if physical is shape:
            physical = list(shape)
        physical[axis] = to_symint(width)
    return physical


def record_factory_axes(node: torch.fx.Node, shape: Sequence[object]) -> None:
    """Preserve the logical sizes on both Helion and ATen factory nodes."""
    from ..language.tile_ops import _EXPLICIT_BLOCK_SIZE

    env = CompileEnvironment.current()
    # Preserve the explicit block on every backend. A store can need
    # to distinguish it from a live tile even without logical widths.
    # full([tile]) and full(x[tile].shape) both name live tile axes.
    node.meta["full_block_axes"] = tuple(
        axis
        for axis, dim in enumerate(shape)
        if isinstance(dim, torch.SymInt)
        and getattr(
            dim.node if env.codegen_name == "triton" else dim,
            _EXPLICIT_BLOCK_SIZE,
            False,
        )
    )
    if node.target in (torch.ops.aten.expand.default, torch.ops.prims.iota.default):
        return
    if env.codegen_name == "triton" and env.logical_widths:
        from .indexing_strategy import LiveLength

        def length(size: object) -> int | LiveLength | None:
            if isinstance(size, int) and size > 0 and size.bit_count() != 1:
                return size
            if isinstance(size, torch.SymInt) and isinstance(
                expr := size._sympy_(), sympy.Expr
            ):
                if (width := _factory_width(env, expr)) is not None:
                    return LiveLength(expr, width)
                # A fixed BLOCK + c can share the rounded allocation of
                # a selected size. Its declared length still masks padding.
                if not isinstance(expr, sympy.Symbol) and env.rounds_factory_width(
                    expr
                ):
                    return LiveLength(expr, expr)
            return None

        lengths = tuple(map(length, shape))
        if any(isinstance(n, LiveLength) for n in lengths):
            node.meta["live_axes"] = lengths


class _PadTensorFactoryMode(TorchDispatchMode):
    """Dispatch mode that pads tensor factory size arguments."""

    _RANGE_END: ClassVar[dict[Callable[..., torch.Tensor], int]] = {
        torch.ops.aten.arange.default: 0,
        torch.ops.aten.arange.start: 1,
        torch.ops.aten.arange.start_step: 1,
    }
    _SIZE_ARG_INDEX: ClassVar[dict[Callable[..., torch.Tensor], int]] = {
        torch.ops.aten.zeros.default: 0,
        torch.ops.aten.ones.default: 0,
        torch.ops.aten.empty.memory_format: 0,
        torch.ops.aten.full.default: 0,
        torch.ops.aten.new_empty.default: 1,
        torch.ops.aten.new_full.default: 1,
        torch.ops.aten.new_zeros.default: 1,
        torch.ops.aten.new_ones.default: 1,
    }
    # The initialized twin of each uninitialized factory, which takes the
    # same arguments but ``memory_format``.
    _INITIALIZED: ClassVar[
        dict[Callable[..., torch.Tensor], Callable[..., torch.Tensor]]
    ] = {
        torch.ops.aten.empty.memory_format: torch.ops.aten.zeros.default,
        torch.ops.aten.new_empty.default: torch.ops.aten.new_zeros.default,
    }

    # pyrefly: ignore [bad-override]
    def __torch_dispatch__(
        self,
        func: Callable[..., torch.Tensor],
        types: tuple[type, ...],
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> torch.Tensor:
        joined = False
        declared: torch.Size | None = None
        factory_shape: Sequence[object] | None = None
        kwargs = dict(kwargs or {})
        # A joined extent turns an uninitialized tensor into its zeros twin
        # (below), which takes no ``memory_format``: a tensor that asks for
        # another format than the contiguous default keeps its padded
        # literal, and with it its strides.
        joinable = kwargs.get("memory_format") in (None, torch.contiguous_format)

        def _pad_shape(shape: object) -> object:
            """Pad positive integer dimension sizes to the next power of 2."""

            nonlocal declared, factory_shape
            leaves: list[int | torch.SymInt] = []
            tree_map(lambda leaf: leaves.append(leaf), shape)
            if env.codegen_name == "triton" and any(
                isinstance(n, torch.SymInt) for n in leaves
            ):
                factory_shape = leaves
                backing = factory_backing_shape(leaves)
                if backing is not leaves:
                    declared = torch.Size(cast("list[int]", leaves))
                    shape = leaves = backing
            fully_concrete = bool(leaves) and all(
                isinstance(leaf, int) for leaf in leaves
            )

            def _pad_dim(dim_size: object) -> object:
                nonlocal joined
                if not isinstance(dim_size, int) or dim_size <= 0:
                    return dim_size
                if fully_concrete:
                    if joinable and dim_size in env.factory_joined_extents:
                        # Device IR types the full slices of this extent on
                        # one dim, which the tensor shares
                        # (``renew_factory_pinned_extents``).
                        joined = True
                        return env.padded_extent_dim(dim_size)
                    return next_power_of_2(dim_size)
                if dim_size < 16:
                    return dim_size
                # The padded dim of a tile is the full-slice reduction dim of
                # the same size (``hl.zeros([tile, 400])`` and ``y[tile, :]``
                # over 400 columns): its var keeps the padded tile and its mask
                # hides the padding columns.
                return env.padded_extent_dim(dim_size)

            if (
                declared is None
                and fully_concrete
                and any(
                    isinstance(n, int) and n > 0 and n.bit_count() != 1 for n in leaves
                )
            ):
                declared = torch.Size(n for n in leaves if isinstance(n, int))
            return tree_map(_pad_dim, shape)

        env = CompileEnvironment.current()
        size_index = None if _EXACT_SIZES.get() else self._SIZE_ARG_INDEX.get(func)
        if size_index is not None:
            if "size" in kwargs:
                kwargs["size"] = _pad_shape(kwargs["size"])
            elif size_index < len(args):
                args_list = list(args)
                args_list[size_index] = _pad_shape(args_list[size_index])
                args = tuple(args_list)
        if joined and func in self._INITIALIZED:
            # An uninitialized tensor is lowered from a literal size, which
            # a joined extent is not: its zeros are lowered as any tensor of
            # the dim.
            func = self._INITIALIZED[func]
            kwargs.pop("memory_format", None)
        if (
            env.codegen_name == "triton"
            and func in _VIEWS_WITH_SHAPE
            and len(args) >= 2
        ):
            args, declared = _physical_view(func, args)
            # A gather can take its index shape from a range or an
            # expanded scalar. Keep an explicit block distinct from
            # the live width of an input with the same block symbol.
            if func is torch.ops.aten.expand.default and env.typing_root_id is None:
                assert isinstance(args[1], (tuple, list))
                factory_shape = args[1]
        elif (
            env.typing_root_id is None
            and (end := self._RANGE_END.get(func)) is not None
        ):
            factory_shape = args[end : end + 1]
        result = func(*args, **kwargs)
        if env.codegen_name == "triton" and (
            declared is not None or factory_shape is not None
        ):
            if env.typing_root_id is not None:
                if declared is not None:
                    env.logical_factory_shapes[result] = declared
            elif (mode := proxy_tensor.get_proxy_mode()) is not None:
                slot = mode.tracer.tensor_tracker.get(result)
                if isinstance(slot, proxy_tensor._ProxyTensor):
                    if declared is not None:
                        slot.proxy.node.meta["declared_shape"] = tuple(declared)
                    if factory_shape is not None:
                        record_factory_axes(slot.proxy.node, factory_shape)
        elif env.typing_root_id is not None and env.logical_factory_shapes:
            if isinstance(result, torch.Tensor):
                _propagate_logical_shape(env, func, args, result)
            elif isinstance(result, tuple) and func in _DIM_REDUCTIONS:
                for item in result:
                    if isinstance(item, torch.Tensor):
                        _propagate_logical_shape(env, func, args, item)
        return result


patch_tensor_factories = _PadTensorFactoryMode

# Set inside ``exact_tensor_factories``.
_EXACT_SIZES: contextvars.ContextVar[bool] = contextvars.ContextVar(
    "_EXACT_SIZES", default=False
)


@contextlib.contextmanager
def exact_tensor_factories() -> Iterator[None]:
    """Inside the block tensor factories take their sizes as given, also
    while ``patch_tensor_factories`` pads them.  The padding is for the
    factories that a kernel calls.  A fake value that the compiler makes for
    a buffer it computed has the buffer's own size."""
    token = _EXACT_SIZES.set(True)
    try:
        yield
    finally:
        _EXACT_SIZES.reset(token)


def logical_shape(shape: torch.Size, lengths: Padding) -> torch.Size:
    """Apply the same logical lengths in type propagation and FX tracing."""
    from .indexing_strategy import LiveLength
    from .inductor_lowering import to_symint

    sizes: list[int | torch.SymInt] = [*shape]
    for axis, length in enumerate(lengths):
        if isinstance(length, int) and isinstance(sizes[axis], int):
            # A symbolic reduction axis already names the live
            # positions. Replacing it by a literal severs that link.
            sizes[axis] = length
        elif isinstance(length, LiveLength):
            sizes[axis] = to_symint(length.expr)
    # torch.Size accepts SymInts as well as Python ints.
    return torch.Size(cast("list[int]", sizes))


SHAPE_ATTRIBUTES = frozenset(
    {"shape", "size", "numel", "nelement", "__len__", "nbytes"}
)


def tensor_for_shape_read(value: object) -> object:
    """Give a source-level size query the live dimensions before Python
    folds it into a constant. The actual fake tensor keeps its physical
    dimensions for lowering and saved reduction loop slots.
    """
    if not isinstance(value, torch.Tensor):
        return value
    env = CompileEnvironment.current()
    if env.codegen_name != "triton":
        return value
    shape = env.logical_factory_shapes.get(value)
    if (
        shape is None
        and not env.logical_widths
        and not any(isinstance(n, int) and n >= 4 for n in value.shape)
    ):
        # No static axis wide enough to back a padded length.
        return value
    if shape is None and (mode := proxy_tensor.get_proxy_mode()) is not None:
        slot = mode.tracer.tensor_tracker.get(value)
        if isinstance(slot, proxy_tensor._ProxyTensor):
            from .indexing_strategy import padding_lengths

            lengths = padding_lengths(slot.proxy.node)
            if lengths is not None and len(lengths) == value.ndim and any(lengths):
                shape = logical_shape(value.shape, lengths)
    if shape is None:
        return value
    with proxy_tensor.disable_proxy_modes_tracing(), exact_tensor_factories():
        return value.new_empty(shape)


def shape_attribute(value: object, attr: str) -> object:
    tensor = tensor_for_shape_read(value)
    if attr == "nbytes" and tensor is not value:
        # The native getter uses a concrete-only numel, even when the
        # backing has a logical length selected by a device branch.
        assert isinstance(tensor, torch.Tensor)
        return tensor.numel() * tensor.element_size()
    return getattr(tensor, attr)


def broadcast_positions(
    env: CompileEnvironment,
    source: Sequence[int | torch.SymInt],
    result: Sequence[int | torch.SymInt],
) -> list[int]:
    """Place a lower-rank operand before coalescing flattened tile axes.

    PyTorch aligns from the right, including explicit unit axes. A size (or
    its reduction block) can occur more than once and cannot identify an
    axis. Some internal rewrites elide unit axes, leaving a tile that no
    longer fits at the right. Preserve placement by block for those operands.
    """
    offset = len(result) - len(source)

    def block(size: int | torch.SymInt) -> int | None:
        bid = env.resolve_block_id(size)
        return None if bid is None else env.canonical_block_id(bid)

    blocks = [block(size) for size in result]
    # Symbolic tile widths can be equal because the tensor operation
    # constrained them during tracing. That does not turn one tile into
    # another. Use trailing positions only when they respect the tiles.
    if all(
        (isinstance(size, int) and size == 1)
        or (
            block(size) == blocks[offset + i]
            and env.known_equal(size, result[offset + i])
        )
        for i, size in enumerate(source)
    ):
        return list(range(offset, len(result)))
    positions: list[int] = []
    for size in source:
        bid = block(size)
        free = [i for i in range(len(result)) if i not in positions]
        positions.append(
            next(
                (
                    i
                    for i in free
                    if blocks[i] == bid
                    and (bid is not None or env.known_equal(size, result[i]))
                ),
                free[-1],
            )
        )
    return sorted(positions)


__all__ = [
    "broadcast_positions",
    "exact_tensor_factories",
    "patch_tensor_factories",
    "tensor_for_shape_read",
    "view_axis_positions",
]
