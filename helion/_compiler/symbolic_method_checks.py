"""Replacements of torch's functions for the time of a trace, which neither another
thread nor guard provenance sees.

``ShapeEnv`` records with each guard the innermost frame outside torch's own
shape machinery (``uninteresting_files()``), and Helion tells a comparison
that the kernel's code makes from one that torch or the compiler makes by
that frame (``compile_environment._recorded_by_compiler``).  A function that
stands between a caller and, say, ``torch.SymBool.__bool__`` would be that
frame for every guard the method records: a test of a tunable in a helper
defined outside the kernel would read as the compiler's, and the kernel
would compile with the answer at the tunable's hint for every config.

The functions here make such go-betweens.  This file is registered with
torch's ``uninteresting_files()``, so the search for a guard's frame passes
over them to their caller, as if the method had been called directly.
"""

from __future__ import annotations

import contextlib
import functools
import threading
import types
from typing import TYPE_CHECKING
from unittest.mock import patch

from torch._dynamo.convert_frame import compile_lock
from torch.fx.experimental.symbolic_shapes import uninteresting_files

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator


def _itself(function: Callable[..., object]) -> Callable[..., object]:
    return function


class _Replaced:
    """``replacement`` for one thread, until ``end``.  Else what was there ``before``.

    References to it outlive the block: a module that is imported meanwhile can have
    ``from torch import matmul``.  They do what ``before`` does then, also under
    ``torch.compile`` and as an attribute of a class, and a copy or a pickle is ``before``.
    (No Python function has a pickle while another block replaces it, even if it was taken
    before: ``pickle`` looks for it by its name.)"""

    def __init__(
        self, before: Callable[..., object], replacement: Callable[..., object]
    ) -> None:
        # (Helion reads the ``__name__`` of what a kernel calls.  First, as it also copies
        # the attributes of ``before``, which can be such an object itself.)
        functools.update_wrapper(self, before)
        self._before, self._replacement = before, replacement
        self._thread: int | None = threading.get_ident()
        self._function: Callable[..., object] = (
            before._function if isinstance(before, _Replaced) else before
        )
        # A builtin function does not, such as ``torch.matmul``.
        self._binds = hasattr(type(self._function), "__get__")

    def end(self) -> None:
        # (The replacement can hold the state of the trace, with its tensors.)
        self._thread, self._replacement = None, self._before

    def __call__(self, /, *args: object, **kwargs: object) -> object:
        # (Dynamo cannot trace ``get_ident``, and does not get there behind the block.)
        if self._thread is None or self._thread != threading.get_ident():
            return self._before(*args, **kwargs)
        return self._replacement(*args, **kwargs)

    def __get__(self, instance: object, owner: type | None = None) -> object:
        if instance is None or not self._binds:
            return self
        return types.MethodType(self, instance)

    def __reduce__(self) -> str | tuple[object, ...]:
        if self._thread is None or not isinstance(self._function, types.FunctionType):
            return _itself, (self._function,)
        # ``pickle`` looks for a function by its name, and finds this object there now.
        return self._function.__qualname__


@contextlib.contextmanager
def replaced_in_this_thread(
    owner: object, name: str, replacement: Callable[..., object]
) -> Iterator[None]:
    """``patch.object(owner, name, replacement)``, but another thread gets what was there.

    Dynamo's ``compile_lock`` keeps other traces out.  It does not hold a thread that runs
    PyTorch meanwhile, or generates the code of another kernel.  Under ``patch.object``::

        torch.matmul(x, y)  # of two 4-D tensors, while a kernel is compiled
        # NotImplementedError: torch.matmul with input tensor dim <2 or >3 is not
        # supported in Helion kernel
    """
    # torch builds the set once and hands out the same object.
    uninteresting_files().add(__file__)
    with compile_lock:
        replaced = _Replaced(getattr(owner, name), replacement)
        with patch.object(owner, name, replaced):
            try:
                yield
            finally:
                replaced.end()


def checked_first(
    method: Callable[..., object], check: Callable[..., None]
) -> Callable[..., object]:
    """``method`` of a symbolic value behind ``check``, which is called with
    the method's arguments first: it raises to refuse them, and returns for
    the method to run."""

    def checked(*args: object) -> object:
        check(*args)
        return method(*args)

    # torch builds the set once and hands out the same object.
    uninteresting_files().add(checked.__code__.co_filename)
    return checked
