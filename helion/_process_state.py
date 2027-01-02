"""What a search of the autotuner changes outside of itself.

Two threads can search at once: different kernels, or one kernel at different bindings."""

from __future__ import annotations

import contextlib
import copy
import functools
import itertools
import os
import random
import sys
import tempfile
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeVar
from typing import cast
import weakref

import torch

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Hashable
    from collections.abc import Iterator
    from collections.abc import Mapping

    from .runtime.settings import Settings

_T = TypeVar("_T")
_Autotune = TypeVar("_Autotune", bound="Callable[..., object]")


class _Here(threading.local):
    """What the searches of this thread have for themselves, the inner one's first."""

    def __init__(self) -> None:
        self.values: dict[Hashable, object] = {}


# (No context variable: ``asyncio.to_thread`` hands those to another thread.)
_here = _Here()


@contextlib.contextmanager
def _with_values(values: dict[Hashable, object]) -> Iterator[None]:
    before, _here.values = _here.values, values
    try:
        yield
    finally:
        _here.values = before


@contextlib.contextmanager
def _with_value(key: Hashable, value: object) -> Iterator[None]:
    """Beside what a search around this one has, but for the seed that its ranks agreed on
    last.  This one starts from PyTorch's, or two searches in a row inside of another one
    would draw the same."""
    values = {**_here.values, key: value}
    values.pop("synced seed", None)
    with _with_values(values):
        yield


def settings_here(settings: Settings) -> Settings:
    """``settings`` of a kernel, or the copy of them that a search of this thread has."""
    return cast("Settings", _here.values.get(id(settings), settings))


@contextlib.contextmanager
def own_settings(settings: Settings) -> Iterator[None]:
    """The search in this block has a copy of ``settings``.

    It changes some: it narrows ``autotune_compile_timeout``, CuTe sets a budget, and
    best-of-K a seed for each trial.  All bindings of a kernel share them, and another
    thread can search one of those meanwhile."""
    if any(value is settings for value in _here.values.values()):
        # (``Backend.autotune`` runs an autotune cache, and that runs a search.)
        yield
    else:
        with _with_value(id(settings), copy.copy(settings)):
            yield


def with_own_settings(autotune: _Autotune) -> _Autotune:
    """Of ``Backend.autotune``."""

    @functools.wraps(autotune)
    def autotune_with_a_copy(
        self: object,
        bound_kernel: Any,  # noqa: ANN401
        *args: object,
        **kwargs: object,
    ) -> object:
        with own_settings(bound_kernel.settings):
            return autotune(self, bound_kernel, *args, **kwargs)

    return cast("_Autotune", autotune_with_a_copy)


def variable_here(name: str) -> str | None:
    """What the search of this thread has in place of the variable of the environment."""
    return cast("str | None", _here.values.get(name))


@contextlib.contextmanager
def temporary_cache_directory(variable: str, prefix: str) -> Iterator[str]:
    """Compile to a temporary directory in this thread, not to that of ``variable``.

    Were it in the environment, another thread would compile to it as well, and raise when
    the search ends and deletes it."""
    with (
        tempfile.TemporaryDirectory(prefix=prefix) as directory,
        _with_value(variable, directory),
    ):
        yield directory


@contextlib.contextmanager
def outside_of_searches() -> Iterator[None]:
    """For a function of the application, which can compile and tune kernels, too.

    What it compiles goes to the cache of the user.  ``torch.compile`` has other processes
    compile to where the variable points, and looks for the code there."""
    with _with_values({}):
        yield


def with_variables_here(target: Callable[..., _T]) -> Callable[..., _T]:
    """``target`` of a process that is spawned for the search of this thread.  (A forked
    one has them.)"""
    variables = {k: v for k, v in _here.values.items() if isinstance(v, str)}
    return functools.partial(_call_with_variables, variables, target)


def _call_with_variables(
    variables: Mapping[str, Any], target: Callable[..., _T], *args: object
) -> _T:
    os.environ.update(variables)
    return target(*args)


_lock = threading.Lock()
if sys.platform != "win32":
    # Another thread can hold it while this one forks.
    os.register_at_fork(after_in_child=_lock._at_fork_reinit)  # pyrefly: ignore[missing-attribute]


class Saved:
    """A value of the process as a search has found it, which the search then changes.

    The searches of two threads can overlap::

        search 1: finds A, sets B ....... ends
        search 2:          finds B, sets C ....... ends

    Search 1 must not restore A while search 2 runs, and search 2 must not leave B for
    good.  So search 1 hands A on, and search 2 restores it."""

    def __init__(
        self,
        key: Hashable,
        read: Callable[[], object],
        write: Callable[..., object],
        change: Callable[[], object],
    ) -> None:
        self._key, self._write = key, write
        with _lock:
            self._value, self._number = read(), next(_numbers)
            _saved[self._number] = self
            change()

    def restore(self) -> None:
        with _lock:
            del _saved[self._number]
            for number, other in _saved.items():
                if number > self._number and other._key == self._key:
                    other._value = self._value
                    return
            self._write(self._value)

    def __enter__(self) -> None:
        pass

    def __exit__(self, *_: object) -> None:
        self.restore()


_numbers = itertools.count()
# The oldest first, and without those of a search that was dropped before its end.
_saved: weakref.WeakValueDictionary[int, Saved] = weakref.WeakValueDictionary()


class _RandomHere(random.Random):
    """Python's ``random``, or the generator of the search that this thread runs.

    With the one of the process, the draws of two searches mix, and neither follows its
    seed.  (``choice``, ``sample`` and the others draw through these.)"""

    def __init__(self) -> None:
        # (``Random()`` seeds itself, which would be the process's here.)
        pass

    def _generator(self) -> Any:  # noqa: ANN401
        return _here.values.get("random", random)

    def random(self) -> float:
        return self._generator().random()

    def getrandbits(self, k: int, /) -> int:
        return self._generator().getrandbits(k)

    def seed(self, *args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        self._generator().seed(*args, **kwargs)

    def getstate(self) -> tuple[Any, ...]:
        return self._generator().getstate()

    def setstate(self, state: tuple[Any, ...]) -> None:
        self._generator().setstate(state)


random_here = _RandomHere()


class _SeededRandom(Saved):
    """Also the ``random`` of the process, for what the application draws in a search."""

    def __init__(self, seed: int) -> None:
        change = functools.partial(random.seed, seed)
        super().__init__("random", random.getstate, random.setstate, change)
        self._of_search = _here.values
        self._before = self._of_search.get("random")
        if self._of_search:
            self._of_search["random"] = random.Random(seed)
            # Before another search sets that of PyTorch.  (Best-of-K goes on from the
            # last one of its earlier trials.)
            self._of_search.setdefault("synced seed", torch.initial_seed())

    def restore(self) -> None:
        if self._before is not None:
            self._of_search["random"] = self._before
        else:
            self._of_search.pop("random", None)
        super().restore()


def seeded_random(seed: int) -> Saved:
    """In the block of ``own_settings``, this thread has a generator of its own."""
    return _SeededRandom(seed)


def synced_seed_here() -> int | None:
    """The one that ``sync_seed`` has set last in the search of this thread, or PyTorch's
    at its start."""
    return cast("int | None", _here.values.get("synced seed"))


def keep_synced_seed(seed: int) -> None:
    if _here.values:
        _here.values["synced seed"] = seed


def changed_variable(name: str, value: str) -> Saved:
    """Of the environment.  (It restores this one alone: other threads can set others.)"""

    def write(before: str | None) -> None:
        if before is None:
            os.environ.pop(name, None)
        else:
            os.environ[name] = before

    return Saved(
        ("environment", name),
        functools.partial(os.environ.get, name),
        write,
        functools.partial(os.environ.__setitem__, name, value),
    )
