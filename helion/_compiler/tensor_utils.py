from __future__ import annotations

import contextlib
import contextvars
import inspect
from typing import TYPE_CHECKING
from typing import Callable
from typing import ClassVar

import torch
from torch._ops import _len_torch_dispatch_stack_pre_dispatch
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.utils._device import DeviceContext
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack
from torch.utils._pytree import tree_map

from .._utils import next_power_of_2
from .compile_environment import CompileEnvironment

if TYPE_CHECKING:
    from collections.abc import Iterator
    from collections.abc import Sequence

    from torch.overrides import TorchFunctionMode

# Dispatch modes Helion pushes around host code (fake tensors and peer-view
# capture while binding, its CPU codegen harness's CUDA guard), each with the
# __torch_dispatch__ it had when registered: their Python changes no existing
# tensor's layout (host_modes_trusted).
HOST_DISPATCH_MODES: dict[type[TorchDispatchMode], object] = {
    FakeTensorMode: inspect.getattr_static(FakeTensorMode, "__torch_dispatch__")
}
_DEVICE_CONTEXT_HOOK = DeviceContext.__dict__["__torch_function__"]
HOST_FUNCTION_MODES: dict[type[TorchFunctionMode], object] = {
    DeviceContext: _DEVICE_CONTEXT_HOOK
}


def host_dispatch_mode(kind: type[TorchDispatchMode]) -> type[TorchDispatchMode]:
    """Register ``kind`` in HOST_DISPATCH_MODES."""
    HOST_DISPATCH_MODES[kind] = inspect.getattr_static(kind, "__torch_dispatch__")
    return kind


def host_function_mode(kind: type[TorchFunctionMode]) -> type[TorchFunctionMode]:
    """Register ``kind`` in HOST_FUNCTION_MODES."""
    HOST_FUNCTION_MODES[kind] = inspect.getattr_static(kind, "__torch_function__")
    return kind


def function_modes_trusted() -> bool:
    """Whether every active torch function mode is a stock torch.device context
    or a registered harness function mode: its class keeps its import-time
    __torch_function__ and the instance holds none of its own. Dynamo traces
    this: it keeps the function mode stack symbolically (without torch.device
    contexts)."""
    return (
        all(
            (kind := type(mode := torch._C._get_function_stack_at(i)))
            in HOST_FUNCTION_MODES
            and kind.__dict__.get("__torch_function__") is HOST_FUNCTION_MODES[kind]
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


def _registered_function(kind: type) -> object:
    """The ``__torch_function__`` that a class of HOST_FUNCTION_MODES was
    registered with, None for any other class, looked up by identity."""
    return next(
        (hook for known, hook in HOST_FUNCTION_MODES.items() if known is kind), None
    )


def call_modes_held() -> bool:
    """Whether no torch mode around the caller of a bind can run Python of
    the caller's inside a host torch call: what a bind that reasons from the
    tensors its host code makes asks where it begins. It asks builtin
    objects alone, so that the question itself runs none, and calls nothing
    of host_modes_trusted, which asks a mode's class and ``__dict__`` by
    their own answers.

    The pre-dispatch stack is empty; every function mode is an instance of
    exactly a class of HOST_FUNCTION_MODES (the stock torch.device context,
    or a mode of Helion's CPU codegen harness, whose hook calls no method of
    the instance), by identity, that keeps its registered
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
            (hook := _registered_function(kind := type(mode))) is not None
            and inspect.getattr_static(kind, "__torch_function__") is hook
            and _holds_none_of_its_own(mode, "__torch_function__")
            for i in range(torch._C._len_torch_function_stack())
            for mode in (torch._C._get_function_stack_at(i),)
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
    and Helion's own function and dispatch modes pass."""
    return (
        not (
            torch._C._len_torch_function_stack()
            or torch._C._len_torch_dispatch_stack()
            or _len_torch_dispatch_stack_pre_dispatch()
        )
        or call_modes_held()
    )


class _PadTensorFactoryMode(TorchDispatchMode):
    """Dispatch mode that pads tensor factory size arguments."""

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
        kwargs = dict(kwargs or {})
        # A joined extent turns an uninitialized tensor into its zeros twin
        # (below), which takes no ``memory_format``: a tensor that asks for
        # another format than the contiguous default keeps its padded
        # literal, and with it its strides.
        joinable = kwargs.get("memory_format") in (None, torch.contiguous_format)

        def _pad_shape(shape: object) -> object:
            """Pad positive integer dimension sizes to the next power of 2."""

            leaves: list[object] = []
            tree_map(lambda leaf: leaves.append(leaf), shape)
            fully_concrete = bool(leaves) and all(
                isinstance(leaf, int) for leaf in leaves
            )

            def _pad_dim(dim_size: object) -> object:
                nonlocal joined
                if not isinstance(dim_size, int) or dim_size <= 0:
                    return dim_size
                if fully_concrete:
                    env = CompileEnvironment.current()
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
                return CompileEnvironment.current().padded_extent_dim(dim_size)

            return tree_map(_pad_dim, shape)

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
        return func(*args, **kwargs)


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


def sizes_tell_dims_apart(sizes: Sequence[object]) -> bool:
    """Whether no literal size above one stands at two dims of a shape.

    The block of a literal dim is found by the dim's size, a power of two
    or not.  Two dims of one size are therefore one block's, and an operand
    of lower rank that broadcasting aligns with the last of them is placed
    at the first (KNOWN_GAPS.md,
    ``lower-rank-operand-placed-at-the-first-dim-of-its-size``): a value of
    such a shape may not be what its sizes say."""
    literal = [size for size in sizes if isinstance(size, int) and size > 1]
    return len(literal) == len(set(literal))


__all__ = [
    "exact_tensor_factories",
    "patch_tensor_factories",
    "sizes_tell_dims_apart",
]
