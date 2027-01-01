"""Cache identity and graph capture of search callbacks and AOT keys."""

from __future__ import annotations

import enum
import functools
import hashlib
import logging
import struct
import sys
import types
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast
import weakref

import torch

from ..runtime.config import Config
from .base_search import _code_digest
from .base_search import _file_sha256
from .base_search import _global_reads

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from typing import Protocol

    from ..runtime.settings import Settings

    SearchCallbacks = tuple[
        Callable[[Config], Config | None] | None,
        Callable[..., list[float]] | None,
    ]

    class _PartialState(Protocol):
        def __setstate__(self, state: tuple[object, ...], /) -> None: ...


_T = TypeVar("_T")
_log = logging.getLogger(__name__)
_warned: weakref.WeakValueDictionary[int, object] = weakref.WeakValueDictionary()


class _Opaque(Exception):
    pass


def _warn_once(callback: object, error: Exception) -> None:
    # Don't hash or compare user callables, or keep a closure alive just to
    # suppress a warning. Some callable instances don't support weakrefs.
    if _warned.get(id(callback)) is callback:
        return
    try:
        _warned[id(callback)] = callback
    except TypeError:
        _warn_once(type(callback), error)
        return
    _log.warning(
        "Cannot fingerprint autotune callback (%s). Cache reuse is disabled.",
        error,
    )


def _set_sort_key(item: object) -> str:
    """Order immutable members before assigning reference numbers."""
    kind = type(item)
    if type(kind) is enum.EnumMeta:
        return repr(
            (kind.__module__, kind.__qualname__, cast("enum.Enum", item)._name_)
        )
    if type(kind) is type:
        if kind in (types.NoneType, bool, int, str, bytes, torch.dtype, torch.device):
            return repr((kind.__name__, item))
        if kind is float:
            return repr(("float", struct.pack("!d", cast("float", item))))
        if kind is tuple or kind is frozenset:
            keys = [_set_sort_key(v) for v in cast("Iterable[object]", item)]
            return repr((kind.__name__, sorted(keys) if kind is frozenset else keys))
    raise _Opaque("unsupported set member")


def _code_names(code: types.CodeType) -> Iterable[str]:
    yield from code.co_names
    for const in code.co_consts:
        if type(const) is types.CodeType:
            yield from _code_names(const)
        elif type(const) is str:
            yield const


class _CallbackState:
    """Walk the functions together so that aliases, even across callbacks,
    have one identity. A graph can lower much later. Copy the state it will
    need in the same walk that builds the digest, without user copy hooks.
    """

    def __init__(self, capture: bool, *, read_files: bool = True) -> None:
        self.capture = capture
        self.read_files = read_files
        self.parts: list[object] = []
        self.seen: dict[int, tuple[int, object]] = {}
        self.namespaces: dict[int, tuple[int, dict[str, object]]] = {}
        self.files: dict[str, str | None] = {}
        self.functions: list[tuple[types.FunctionType, types.FunctionType]] = []
        self.names: set[str] = set()
        self.callback: object | None = None

    def _source(self, filename: str | None) -> str | None:
        if not self.read_files or filename is None:
            return None
        if filename not in self.files:
            self.files[filename] = _file_sha256(filename)
        return self.files[filename]

    def visit(self, value: _T) -> _T:
        kind = type(value)
        # Config is a Mapping, with ABCMeta as its metaclass. Accept
        # precisely this class and its instances, not arbitrary ABCs.
        if value is Config:
            self.parts.append(("type", "helion.Config"))
            return value
        if (
            kind is not Config
            and type(kind) is not type
            and type(kind) is not enum.EnumMeta
        ):
            raise _Opaque("custom metaclass")
        if value is None or kind in (bool, int, str, bytes, torch.dtype, torch.device):
            self.parts.append((kind.__name__, value))
            return value
        if kind is float:
            self.parts.append(("float", struct.pack("!d", cast("float", value))))
            return value
        if kind is type and cast("type", value).__module__ == "builtins":
            self.parts.append(("type", cast("type", value).__qualname__))
            return value
        if id(value) in self.seen:
            index, snapshot = self.seen[id(value)]
            if index < 0:
                raise _Opaque("recursive callback state")
            self.parts.append(("reference", index))
            return cast("_T", snapshot)
        index = len(self.seen)
        self.seen[id(value)] = (-1, None)
        self.parts.append(("begin", index))
        snapshot = self._describe(value)
        self.parts.append(("end", index))
        self.seen[id(value)] = index, snapshot
        return cast("_T", snapshot)

    def _describe(self, value: object) -> object:
        kind = type(value)
        if kind is types.FunctionType:
            return self._function(cast("types.FunctionType", value))
        if kind is types.CellType:
            self.parts.append("cell")
            cell = self.visit(cast("types.CellType", value).cell_contents)
            return types.CellType(cell) if self.capture else value
        if kind is functools.partial:
            self.parts.append("partial")
            partial = cast("functools.partial", value)
            fn = self.visit(partial.func)
            args = self.visit(partial.args)
            kwargs = self.visit(partial.keywords)
            attrs = self.visit(vars(partial))
            if self.capture:
                # Construction alone copies the keyword dictionary. It
                # may itself be shared with the other callback.
                result = functools.partial(fn)
                cast("_PartialState", result).__setstate__((fn, args, kwargs, attrs))
                return result
            return value
        if kind is types.ModuleType:
            module = vars(cast("types.ModuleType", value))
            version = module.get("__version__")
            self.parts.append(
                ("module", module["__name__"], self._source(module.get("__file__")))
            )
            self.visit(str.__str__(version) if isinstance(version, str) else version)
            return value
        if kind is types.BuiltinFunctionType:
            builtin = cast("types.BuiltinFunctionType", value)
            if (
                builtin.__self__ is not None
                and type(builtin.__self__) is not types.ModuleType
            ):
                # A bound builtin (such as set.__contains__) also reads its receiver.
                raise _Opaque("bound builtin")
            self.parts.append(("builtin", builtin.__module__, builtin.__qualname__))
            return value
        if kind is Config:
            self.parts.append("config")
            options = self.visit(vars(value))
            if self.capture:
                config = object.__new__(Config)
                config.__dict__ = options
                return config
            return value
        if kind is set or kind is frozenset:
            # A membership test must be portable across hash seeds. Take
            # the visited copies so a member shared elsewhere keeps its identity.
            self.parts.append(kind.__name__)
            members = cast("set[object] | frozenset[object]", value)
            items = [self.visit(item) for item in sorted(members, key=_set_sort_key)]
            if self.capture:
                return frozenset(items) if kind is frozenset else set(items)
            return value
        if kind in (list, tuple):
            self.parts.append(kind.__name__)
            # The root tuple holds the filter and timer. Attribute a
            # failure to the callback whose state we are walking.
            root = len(self.seen) == 1
            items = []
            for item in cast("Iterable[object]", value):
                if root:
                    self.callback = item
                items.append(self.visit(item))
            if self.capture:
                return cast("Callable[..., object]", kind)(items)
            return value
        if kind is dict:
            self.parts.append("dict")
            mapping = cast("dict[object, object]", value)
            if self.capture:
                return {self.visit(k): self.visit(v) for k, v in mapping.items()}
            for k, v in mapping.items():
                self.visit(k)
                self.visit(v)
            return value
        if kind is enum.EnumMeta:
            cls = cast("type[enum.Enum]", value)
            self.parts.append(("enum class", cls.__module__, cls.__qualname__))
            for name, member in cls.__members__.items():
                self.parts.append(name)
                self.visit(member)
            return value
        if type(kind) is enum.EnumMeta:
            member = cast("enum.Enum", value)
            raw = member._value_
            if type(raw) not in (str, int, float, bool, bytes, types.NoneType):
                raise _Opaque("non-scalar enum value")
            module = sys.modules.get(kind.__module__)
            source = (
                self._source(vars(module).get("__file__"))
                if module is not None
                else None
            )
            self.parts.append(
                ("enum", kind.__module__, kind.__qualname__, member._name_, source)
            )
            self.visit(raw)
            return value
        raise _Opaque(f"unsupported {kind.__module__}.{kind.__qualname__}")

    def _function(self, fn: types.FunctionType) -> types.FunctionType:
        code = fn.__code__
        self.names.update(_code_names(code))
        self.parts.append(
            (
                "function",
                fn.__module__,
                fn.__name__,
                fn.__qualname__,
                _code_digest(code),
                self._source(code.co_filename),
            )
        )
        # A filter can assign a global that the timer then reads.
        scope = id(fn.__globals__)
        if scope not in self.namespaces:
            self.namespaces[scope] = (
                len(self.namespaces),
                {
                    "__builtins__": dict.copy(fn.__builtins__)
                    if self.capture
                    else fn.__builtins__,
                    "__name__": fn.__module__,
                    "__package__": fn.__globals__.get("__package__"),
                },
            )
        index, namespace = self.namespaces[scope]
        self.parts.append(("namespace", index))
        for name in sorted(set(_global_reads(code))):
            if name in fn.__globals__:
                self.parts.append(("global", name))
                namespace[name] = self.visit(fn.__globals__[name])
            elif name in fn.__builtins__:
                if name in ("globals", "eval", "exec"):
                    raise _Opaque("reflective global lookup")
                self.parts.append(("builtin", name))
                builtin = self.visit(fn.__builtins__[name])
                if self.capture:
                    cast("dict[str, object]", namespace["__builtins__"])[name] = builtin
            else:
                self.parts.append(("unbound", name))
        closure = self.visit(fn.__closure__)
        defaults = self.visit(fn.__defaults__)
        kwdefaults = self.visit(fn.__kwdefaults__)
        attrs = self.visit(vars(fn))
        doc = self.visit(fn.__doc__)
        result = fn
        if self.capture:
            result = types.FunctionType(code, namespace, fn.__name__, defaults, closure)
            result.__module__ = fn.__module__
            result.__qualname__ = fn.__qualname__
            result.__kwdefaults__ = kwdefaults
            result.__dict__ = attrs
            result.__doc__ = doc
            if sys.version_info >= (3, 12):
                result.__type_params__ = fn.__type_params__
            if sys.version_info >= (3, 14) and fn.__annotate__ is not None:
                result.__annotate__ = fn.__annotate__
            else:
                result.__annotations__ = dict.copy(fn.__annotations__)
        self.functions.append((fn, result))
        return result

    def walk(self, callbacks: _T) -> _T:
        snapshot = self.visit(callbacks)
        # A function can inspect a helper, including one visited before
        # it. Don't evaluate lazy annotations (which can execute user
        # code) or require ordinary annotations to be serializable.
        if self.names.intersection(
            (
                "__annotations__",
                "__annotate__",
                "__type_params__",
                "get_annotations",
                "get_type_hints",
                "signature",
            )
        ):
            for fn, result in self.functions:
                if sys.version_info >= (3, 14) and fn.__annotate__ is not None:
                    raise _Opaque("lazy annotation introspection")
                annotations = self.visit(fn.__annotations__)
                if self.capture:
                    result.__annotations__ = annotations
                if sys.version_info >= (3, 12):
                    params = self.visit(fn.__type_params__)
                    if self.capture:
                        result.__type_params__ = params
        return snapshot


def callback_policy(
    callbacks: _T, *, capture: bool = False, warn: bool = True
) -> tuple[str | None, _T]:
    """Return the digest and, for a graph, the callable state it describes."""
    state = _CallbackState(capture)
    try:
        snapshot = state.walk(callbacks)
        digest = hashlib.sha256(
            repr(state.parts).encode("utf-8", "backslashreplace")
        ).hexdigest()
    except (
        _Opaque,
        OSError,
        TypeError,
        ValueError,
        KeyError,
        RuntimeError,
    ) as error:
        if warn:
            _warn_once(callbacks if state.callback is None else state.callback, error)
        return None, callbacks
    return digest, snapshot


def copy_callback_state(snapshot: _T) -> _T:
    """Give each lowering its own mutable containers and cells. The
    snapshot already passed the policy walk at capture."""
    return _CallbackState(capture=True, read_files=False).walk(snapshot)


def search_callbacks(settings: Settings) -> SearchCallbacks:
    return settings.autotune_config_filter, settings.autotune_benchmark_fn
