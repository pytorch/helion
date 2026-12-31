from __future__ import annotations

import functools
from types import CellType
from types import FunctionType
import weakref

import torch
from torch._dynamo.utils import make_cell
from torch.fx.experimental.proxy_tensor import disable_proxy_modes_tracing
from torch.fx.experimental.proxy_tensor import get_proxy_mode

from .. import exc
from .._utils import _read_cell
from .compile_environment import CompileEnvironment
from .host_function import HostFunction
from .variable_origin import ClosureOrigin
from .variable_origin import Origin


class CaptureGlobals(dict[str, object]):
    """Globals of a lifted function: every read registers the value as a fake.

    A global is registered once per host function and per bound object, like
    a closure cell is registered once at lift time.  The lifted function runs
    again while the device body is traced; re-registering there would create
    a fresh fake under the tracer, which records its allocation as a device
    ``empty_strided`` node that carries no host origin (the lowering then
    cannot name the tensor), so a value first seen under tracing is
    registered with proxy tracing disabled.
    """

    def __init__(
        self,
        _globals: dict[str, object],
        captures: dict[torch.Tensor, list[Origin]],
    ) -> None:
        super().__init__(_globals)
        self._globals = _globals
        self._captures = captures
        self._fakes: weakref.WeakKeyDictionary[
            HostFunction, dict[str, tuple[object, object]]
        ] = weakref.WeakKeyDictionary()

    def __getitem__(self, key: str) -> object:
        if key == "__builtins__":
            return self._globals[key]
        value = self._globals[key]
        host_function = HostFunction.current()
        fakes = self._fakes.setdefault(host_function, {})
        cached = fakes.get(key)
        if cached is not None and cached[0] is value:
            return cached[1]
        with disable_proxy_modes_tracing():
            fake = host_function.register_fake(
                value,
                host_function.import_from_module(self._globals, key),
                captures=self._captures,
            )
        fakes[key] = (value, fake)
        return fake

    def __delitem__(self, key: str) -> None:
        raise exc.GlobalMutation(key)

    def __setitem__(self, key: str, value: object) -> None:
        raise exc.GlobalMutation(key)


def lift_closures(func: FunctionType, origin: Origin) -> FunctionType:
    # The dispatch walk includes dataclass fields that pytree leaves closed.
    from ..runtime.kernel import _index_tensors

    @functools.wraps(func)
    def wrapper(*args: object, **kwargs: object) -> object:
        nonlocal new_func, closure_contents
        if new_func is None:
            host_function = HostFunction.current()
            closure = None
            if func.__closure__ is not None:
                closure_cells = []
                for i, cell in enumerate(func.__closure__):
                    filled, value = _read_cell(cell)
                    if filled:
                        value = host_function.register_fake(
                            value,
                            ClosureOrigin(origin, i),
                            captures=captures if origin.is_argument() else None,
                        )
                    closure_contents.append((filled, value))
                    closure_cells.append(make_cell(value) if filled else CellType())
                closure = tuple(closure_cells)
            new_func = FunctionType(
                code=func.__code__,
                globals=CaptureGlobals(func.__globals__, captures),
                name=func.__name__,
                argdefs=func.__defaults__,
                closure=closure,
            )
            # FunctionType only accepts positional defaults. Keep keyword-only
            # defaults by reference too, including shared mutable default objects.
            new_func.__kwdefaults__ = func.__kwdefaults__
        # A second helper can introduce an alias after this one was lifted.
        # Resolve sharing at the call, including for the first path.
        env = CompileEnvironment.current() if captures else None
        if env is not None and get_proxy_mode() is not None:
            host = HostFunction.current()
            state = host.compiler_state
            previous = state.capture_operand

            def capture_operand(tensor: torch.Tensor) -> torch.Tensor:
                cells = captures.get(tensor)
                if not cells or not env.is_shared_capture(tensor):
                    return previous(tensor) if previous is not None else tensor
                # Another leaf, an explicit argument or a nested helper's
                # result can supply the same fake. Check identity only for
                # a device data access, leaving layout reads independent.
                passed = any(tensor is arg for arg in _index_tensors((args, kwargs)))
                pending = state.pending_capture_guards
                if len(cells) > 1 or passed or tensor in pending:
                    pending.setdefault(tensor, []).extend(cells)
                    # An explicit argument may come from the caller's cells.
                    if passed and previous is not None:
                        return previous(tensor)
                    return tensor
                if env.data_source(tensor) == cells[0].to_source():
                    return tensor
                # Give the cell its own FX slot while keeping the storage
                # and layout. Python still sees the original object.
                if tensor not in operands:
                    with disable_proxy_modes_tracing():
                        alias = torch.ops.aten.alias.default(tensor)
                    host.tensor_to_origin[alias] = cells[0]
                    operands[tensor] = alias
                return operands[tensor]

            state.capture_operand = capture_operand
            try:
                result = new_func(*args, **kwargs)
            finally:
                state.capture_operand = previous
        else:
            result = new_func(*args, **kwargs)
        if captures:
            # A later load has left this helper's scope. Another source
            # (including a global) can be lifted between return and load.
            # Check for sharing only when the tracer needs the data.
            pending = HostFunction.current().compiler_state.pending_capture_guards
            for tensor in _index_tensors(result):
                if tensor in captures:
                    pending.setdefault(tensor, []).extend(captures[tensor])
        if closure_contents:
            for cell, expected, varname in zip(
                new_func.__closure__ or (),
                closure_contents,
                new_func.__code__.co_freevars,
                strict=True,
            ):
                filled, value = _read_cell(cell)
                if filled != expected[0] or value is not expected[1]:
                    raise exc.ClosureMutation(varname)
        return result

    new_func: FunctionType | None = None
    closure_contents: list[tuple[bool, object]] = []
    captures: dict[torch.Tensor, list[Origin]] = {}
    operands: dict[torch.Tensor, torch.Tensor] = {}
    return wrapper
