from __future__ import annotations
import __future__

import ast
import collections
import contextlib
import dataclasses
import errno
import functools
import importlib.util
import inspect
from itertools import starmap
import linecache
import multiprocessing as mp
from multiprocessing import connection
import operator
import os
from pathlib import Path
import pickle
import signal
import sys
import time
import traceback
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import Iterable
from typing import Literal
from typing import NoReturn
from typing import cast
import uuid

import torch
from torch.utils._pytree import tree_flatten

from .. import exc
from .._compiler.zero_fill_kernels import helper_kernel_names
from .._process_state import with_variables_here
from ..runtime.precompile_shim import already_compiled
from ..runtime.precompile_shim import already_compiled_fail
from ..runtime.precompile_shim import cached_compile_failure_error
from ..runtime.precompile_shim import make_precompiler
from . import process_utils
from .benchmarking import clear_jit_fast_path_caches
from .benchmarking import synchronize_device
from .kernel_args import load_trusted_kernel_args
from .logger import SUPPRESSED_TRITON_CODE_MSG
from .logger import capture_output
from .logger import classify_triton_exception
from .logger import format_triton_compile_failure
from .logger import log_generated_triton_code_debug
from .logger import match_unrecoverable_runtime_error
from .logger import maybe_dump_triton_failure
from .process_utils import PidfdWorker
from .process_utils import SupervisedWorker
from .process_utils import WorkerGroup
from .process_utils import WorkerOutcome
from .process_utils import isolate_forked_worker
from .progress_bar import iter_with_progress

if os.name == "posix":
    import resource

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel
    from ..runtime.kernel import CompiledConfig
    from ..runtime.settings import Settings
    from .base_search import _AutotunableKernel
    from .logger import AutotuningLogger


@dataclasses.dataclass
class PrecompileContext:
    """Narrow context that PrecompileFuture uses instead of a back-reference
    to the full search object.

    Attributes:
        settings: Autotuning settings (compile timeout, ignore_errors, etc.).
        log: Logger for warnings/debug messages.
        kernel: The kernel being autotuned (used for error reporting).
        args: The kernel arguments (used for repro logging on failure).
        jobs: Maximum number of concurrent precompile processes.
        report_failures: Whether a failed precompile is reported: logged,
            dumped, a repro printed, an unexpected error raised. Off for a
            caller that compiles the config in-process next and reports its
            failure there (the accuracy baseline): whether the compile
            finished, outran the timeout, crashed its child or left no
            result (``PrecompileFuture.exit_signal``,
            ``died_without_result``), whether a failed child's result
            could not be read (``result_unreadable``) and the child's error
            (``failure_error()``, which the baseline checks for an
            unrecoverable one) are left, and an unrecoverable runtime error
            from the fork precompile's host code is still raised.
    """

    settings: Settings
    log: AutotuningLogger
    kernel: _AutotunableKernel
    args: Sequence[object]
    jobs: int
    report_failures: bool = True


def _write_result_file(result_path: str, message: dict[str, object]) -> None:
    tmp_path = f"{result_path}.tmp"
    with open(tmp_path, "wb") as f:
        pickle.dump(message, f)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, result_path)


def _remove_result_file(result_path: str) -> None:
    """Remove a worker's result, and what a worker that was killed while
    writing it left."""
    for path in (result_path, f"{result_path}.tmp"):
        with contextlib.suppress(OSError):
            os.remove(path)


class _ExtractedLaunchArgs(Exception):
    """Exception that carries kernel launch arguments for precompiler extraction."""

    def __init__(
        self,
        kernel: object,
        grid: tuple[int, ...],
        args: tuple[object, ...],
        kwargs: dict[str, object],
    ) -> None:
        super().__init__()
        self.kernel = kernel
        self.grid = grid
        self.args = args
        self.kwargs = kwargs


@dataclasses.dataclass
class SerializedCompiledFunction:
    function_name: str
    source_code: str
    filename: str | None
    module_name: str | None
    source_hash: str | None = None
    # (origin_module_name, origin_file_path) for every kernel-source module the
    # generated code imports (e.g. `import <origin> as _source_module` for a
    # module-global like a dtype constant). The worker re-registers these from
    # their files before exec so the import resolves even when the origin module
    # name is not importable in a fresh process (notebook / exec / import-by-path
    # kernels, whose synthetic module name only exists in the parent).
    source_modules: list[tuple[str, str]] = dataclasses.field(default_factory=list)
    # The module globals that carry ``source_hash`` in the parent beside the
    # kernel named after the function (the zero-fill kernels a host zero fill
    # launches, which a backend annotates with the module's hash). The worker
    # gives them the hash again, so each has the on-disk compile-cache key it
    # has in the parent.
    source_hash_globals: tuple[str, ...] = ()
    # (origin_module_name, origin_filename, source_code, compile_flags) for
    # in-memory ``linecache``-backed synthetic kernel-origin modules (e.g.
    # ``exec`` / dynamic-codegen modules whose ``__file__`` is not on disk).
    # Empty ``source_code`` registers a bare stub when the generated code
    # imports the module without referencing any attribute on it.
    inline_source_modules: list[tuple[str, str, str, int]] = dataclasses.field(
        default_factory=list
    )
    # The default dtype of the parent, which the kernel was compiled under: the
    # process that loads it takes it, so that ``torch.ones(n)`` in the wrapper
    # makes there what the loop was traced with. None leaves the process's own.
    default_dtype: torch.dtype | None = None


@dataclasses.dataclass
class RemoteError:
    exc_type: str
    exc_module: str | None
    # The exception's str(), which to_exception() rebuilds it from. Its args
    # would read as their tuple when its class formats its own message
    # (Triton's CompilationError: source, AST node and error), and a child's
    # args that pickle cannot serialize would lose its whole result.
    message: str
    traceback: str | None
    classification: str | None
    captured_output: str | None = None

    def to_exception(self) -> Exception:
        exc_cls = types.new_class(self.exc_type, (Exception,))
        exc_cls.__module__ = self.exc_module or __name__
        exc_obj = exc_cls(self.message)
        exc_obj.remote_traceback = self.traceback
        # The child's classification of the real error, which no type rule
        # can match on this stand-in of its class.
        exc_obj.remote_classification = self.classification
        return exc_obj


def _serialize_compiled_fn(fn: CompiledConfig) -> SerializedCompiledFunction:
    if "<locals>" in getattr(fn, "__qualname__", ""):
        raise RuntimeError("Unable to serialize nested compiled functions")
    module_name = getattr(fn, "__module__", None)
    module = sys.modules.get(module_name) if module_name is not None else None
    filename: str | None = None
    source_code: str | None = None
    if module is not None:
        filename = getattr(module, "__file__", None)
        if filename is not None and os.path.exists(filename):
            source_code = Path(filename).read_text(encoding="utf-8")
        if source_code is None:
            with contextlib.suppress(OSError, TypeError):
                source_code = inspect.getsource(module)
    if source_code is None:
        raise RuntimeError("Unable to capture source for compiled kernel")
    source_hash = getattr(fn, "_helion_cute_source_hash", None)
    if not isinstance(source_hash, str):
        source_hash = None
    fn_globals = getattr(fn, "__globals__", None)
    if isinstance(fn_globals, dict) and not isinstance(
        getattr(fn, "_helion_cute_kernels", None), tuple
    ):
        # A conditional bundle can retain the legacy primary kernel name for
        # its fallback. That kernel has its own hash; it is not the host
        # bundle's source identity.
        kernel = fn_globals.get(f"_helion_{fn.__name__}")
        value = getattr(kernel, "_helion_cute_source_hash", None)
        if isinstance(value, str):
            source_hash = value
        source_hash_globals = _source_hash_globals(fn, fn_globals, source_hash)
    else:
        source_hash_globals = ()
    source_modules, inline_source_modules = _collect_origin_modules(module, source_code)
    return SerializedCompiledFunction(
        function_name=fn.__name__,
        source_code=source_code,
        filename=filename,
        module_name=module_name,
        source_hash=source_hash,
        source_modules=source_modules,
        source_hash_globals=source_hash_globals,
        inline_source_modules=inline_source_modules,
        default_dtype=torch.get_default_dtype(),
    )


def _source_hash_globals(
    fn: CompiledConfig, fn_globals: dict[str, object], source_hash: str | None
) -> tuple[str, ...]:
    """The names of the helper kernels of ``fn``'s module
    (``helper_kernel_names``) that carry ``source_hash``: the kernels the
    backend gave the module's hash when it annotated the module. One with a
    hash of its own, or with none, keeps what the module gave it."""
    if source_hash is None:
        return ()
    return tuple(
        name
        for name in helper_kernel_names(fn_globals, fn.__name__)
        if getattr(fn_globals[name], "_helion_cute_source_hash", None) == source_hash
    )


def _module_alias_is_referenced(source_code: str, target_module_name: str) -> bool:
    """Whether ``source_code`` reads any alias bound to ``target_module_name``
    by a top-level ``import`` statement.

    When ``False`` (e.g. codegen emitted ``import <origin> as _source_module``
    but every reference was folded away before rendering), registering an empty
    stub module in the worker satisfies the import without re-executing any
    user code.
    """
    try:
        tree = ast.parse(source_code)
    except SyntaxError:
        return True
    aliases: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == target_module_name:
                    aliases.add(alias.asname or alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom):
            if node.module == target_module_name:
                return True
    if not aliases:
        return False
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
            if node.id in aliases:
                return True
    return False


_SAFE_INLINE_LITERAL_TYPES = (int, float, bool, str, bytes, type(None))
_MODULE_METADATA_KEYS = frozenset(
    {
        "__name__",
        "__doc__",
        "__file__",
        "__builtins__",
        "__loader__",
        "__spec__",
        "__package__",
        "__cached__",
        "__annotations__",
    }
)

_INLINE_STUB_MODULES: dict[str, types.ModuleType] = {}
# Inline source modules registered by ``_register_inline_source_module``:
# ``name -> (module, file, source, compile_flags)``. Tracking the exact spec
# lets a long-lived worker reuse an identical module while re-executing when a
# later job ships changed source or flags under the same synthetic module name.
_INLINE_SOURCE_MODULES: dict[str, tuple[types.ModuleType, str, str, int]] = {}
_FUTURE_FLAGS_MASK: int = functools.reduce(
    operator.or_,
    (
        int(getattr(__future__, feature).compiler_flag)
        for feature in __future__.all_feature_names
    ),
    0,
)


def _is_immutable_literal(value: object) -> bool:
    if isinstance(value, _SAFE_INLINE_LITERAL_TYPES):
        return True
    if isinstance(value, tuple):
        return all(_is_immutable_literal(elem) for elem in value)
    return False


def _exact_literal_equal(actual: object, expected: object) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, tuple):
        assert isinstance(expected, tuple)
        return len(actual) == len(expected) and all(
            starmap(_exact_literal_equal, zip(actual, expected, strict=True))
        )
    return bool(actual == expected)


def _eval_immutable_literal(node: ast.AST) -> tuple[bool, object]:
    try:
        val = ast.literal_eval(node)
    except (ValueError, TypeError):
        return False, None
    if not _is_immutable_literal(val):
        return False, None
    return True, val


def _extract_pure_def_defaults(
    stmt: ast.FunctionDef | ast.AsyncFunctionDef,
    *,
    allow_annotations: bool,
) -> tuple[bool, tuple[object, ...] | None, dict[str, object] | None]:
    if stmt.decorator_list:
        return False, None, None
    args = stmt.args
    if not allow_annotations:
        if stmt.returns is not None:
            return False, None, None
        all_args = [
            *args.posonlyargs,
            *args.args,
            *args.kwonlyargs,
            *([args.vararg] if args.vararg is not None else []),
            *([args.kwarg] if args.kwarg is not None else []),
        ]
        if any(a.annotation is not None for a in all_args):
            return False, None, None
    defaults_list: list[object] = []
    for d in args.defaults:
        ok, val = _eval_immutable_literal(d)
        if not ok:
            return False, None, None
        defaults_list.append(val)
    kwdefaults: dict[str, object] = {}
    for arg, d in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if d is None:
            continue
        ok, val = _eval_immutable_literal(d)
        if not ok:
            return False, None, None
        kwdefaults[arg.arg] = val
    return (
        True,
        tuple(defaults_list) if defaults_list else None,
        kwdefaults or None,
    )


def _inline_source_compile_flags(
    module: types.ModuleType, name: str, file: str, source: str
) -> int | None:
    """Return the validated ``__future__`` compiler flags to re-execute
    ``source`` in a fresh ``ModuleType`` so it faithfully reconstructs
    ``module``'s current live state with no top-level side effects, or ``None``
    when the module cannot be rebuilt faithfully.

    Accepts only top-level imports, undecorated function definitions with
    immutable-literal defaults (and no runtime-evaluated annotations unless
    ``from __future__ import annotations`` is active), immutable-literal
    assignments, and docstrings — refusing classes, top-level calls, control
    flow, mutated/rebound globals, and externally injected globals (including
    custom dunder names) so those continue to fall back via
    ``CompiledFunctionLoadError``.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    has_future_annotations = False
    defined_names: set[str] = set()
    literal_bindings: dict[str, object] = {}
    def_bindings: dict[
        str, tuple[tuple[object, ...] | None, dict[str, object] | None]
    ] = {}
    import_bindings: dict[str, tuple[str, str | None]] = {}
    for stmt in tree.body:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound in defined_names:
                    return None
                target_mod = alias.name if alias.asname else alias.name.split(".")[0]
                defined_names.add(bound)
                import_bindings[bound] = (target_mod, None)
        elif isinstance(stmt, ast.ImportFrom):
            if stmt.level != 0 or not stmt.module:
                return None
            for alias in stmt.names:
                if alias.name == "*":
                    return None
                bound = alias.asname or alias.name
                if bound in defined_names:
                    return None
                if stmt.module == "__future__" and alias.name == "annotations":
                    has_future_annotations = True
                defined_names.add(bound)
                import_bindings[bound] = (stmt.module, alias.name)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if stmt.name in defined_names:
                return None
            ok, expected_defaults, expected_kwdefaults = _extract_pure_def_defaults(
                stmt, allow_annotations=has_future_annotations
            )
            if not ok:
                return None
            defined_names.add(stmt.name)
            def_bindings[stmt.name] = (expected_defaults, expected_kwdefaults)
        elif isinstance(stmt, ast.Assign):
            if not all(isinstance(t, ast.Name) for t in stmt.targets):
                return None
            ok, val = _eval_immutable_literal(stmt.value)
            if not ok:
                return None
            for t in stmt.targets:
                assert isinstance(t, ast.Name)
                if t.id in defined_names:
                    return None
                defined_names.add(t.id)
                literal_bindings[t.id] = val
        elif isinstance(stmt, ast.AnnAssign):
            if not has_future_annotations or not isinstance(stmt.target, ast.Name):
                return None
            if stmt.value is not None:
                ok, val = _eval_immutable_literal(stmt.value)
                if not ok:
                    return None
                if stmt.target.id in defined_names:
                    return None
                defined_names.add(stmt.target.id)
                literal_bindings[stmt.target.id] = val
        elif (
            isinstance(stmt, ast.Expr)
            and isinstance(stmt.value, ast.Constant)
            and isinstance(stmt.value.value, str)
        ):
            # Module docstring.
            continue
        else:
            return None

    live = vars(module)
    for k in live:
        if k in _MODULE_METADATA_KEYS:
            continue
        if k not in defined_names:
            return None
    for k, expected in literal_bindings.items():
        if k not in live or not _exact_literal_equal(live[k], expected):
            return None
    compile_flags = 0
    top_level_codes: dict[str, types.CodeType] = {}
    if def_bindings:
        live_future_flags: int | None = None
        for k in def_bindings:
            obj = live.get(k)
            if not isinstance(obj, types.FunctionType):
                return None
            fn_flags = obj.__code__.co_flags & _FUTURE_FLAGS_MASK
            if live_future_flags is None:
                live_future_flags = fn_flags
            elif fn_flags != live_future_flags:
                return None
        assert live_future_flags is not None
        compile_flags = live_future_flags
        declared_flags = (
            __future__.annotations.compiler_flag if has_future_annotations else 0
        )
        if live_future_flags & ~(declared_flags | __future__.annotations.compiler_flag):
            return None
        try:
            compiled_mod = compile(
                source, file, "exec", flags=live_future_flags, dont_inherit=True
            )
        except SyntaxError:
            return None
        for const in compiled_mod.co_consts:
            if isinstance(const, types.CodeType) and const.co_name in def_bindings:
                if const.co_name in top_level_codes:
                    return None
                top_level_codes[const.co_name] = const
    for k, (expected_defaults, expected_kwdefaults) in def_bindings.items():
        obj = live.get(k)
        if not isinstance(obj, types.FunctionType):
            return None
        expected_code = top_level_codes.get(k)
        if (
            expected_code is None
            or obj.__globals__ is not live
            or obj.__module__ != name
            or obj.__qualname__ != k
            or obj.__code__.co_filename != file
            or obj.__code__ != expected_code
            or obj.__closure__
            or obj.__dict__
        ):
            return None
        if expected_defaults is None:
            if obj.__defaults__ is not None:
                return None
        elif obj.__defaults__ is None or not _exact_literal_equal(
            obj.__defaults__, expected_defaults
        ):
            return None
        if expected_kwdefaults is None:
            if obj.__kwdefaults__ is not None:
                return None
        else:
            if obj.__kwdefaults__ is None or set(obj.__kwdefaults__) != set(
                expected_kwdefaults
            ):
                return None
            if not all(
                _exact_literal_equal(obj.__kwdefaults__[kw], ev)
                for kw, ev in expected_kwdefaults.items()
            ):
                return None
    for k, (mod_name, attr_name) in import_bindings.items():
        if k not in live:
            return None
        imported_mod = sys.modules.get(mod_name)
        if imported_mod is None:
            return None
        if attr_name is None:
            if live[k] is not imported_mod:
                return None
        else:
            sentinel = object()
            expected_attr = getattr(imported_mod, attr_name, sentinel)
            if expected_attr is sentinel:
                expected_attr = sys.modules.get(f"{mod_name}.{attr_name}", sentinel)
            if live[k] is not expected_attr:
                return None
    return compile_flags


def _collect_origin_modules(
    module: types.ModuleType | None,
    source_code: str,
) -> tuple[list[tuple[str, str]], list[tuple[str, str, str, int]]]:
    """Capture kernel-origin modules imported into ``module``'s globals.

    Helion codegen emits ``import <origin> as _source_module`` (and
    ``_global_source<N>`` for other modules) whenever the kernel references a
    module-global. The worker re-execs the generated source in a fresh process,
    so any such import must resolve there.

    Returns ``(file_modules, inline_modules)``:
    - ``file_modules``: ``(name, file)`` for synthetic on-disk modules loaded
      by path that a fresh worker cannot import by name.
    - ``inline_modules``: ``(name, file, source, compile_flags)`` for synthetic
      in-memory ``exec`` / dynamic-codegen modules whose ``__file__`` is not on
      disk (e.g. ``<...>``), where ``compile_flags`` carries the validated
      ``__future__`` flags (``0`` for a stub): empty ``source`` when the
      generated code never reads the imported alias, or the ``linecache``
      source when it is pure side-effect-free definitions matching the
      module's current live state.
    """
    if module is None:
        return [], []
    file_out: list[tuple[str, str]] = []
    inline_out: list[tuple[str, str, str, int]] = []
    seen: set[str] = set()
    for value in vars(module).values():
        if not isinstance(value, types.ModuleType):
            continue
        name = getattr(value, "__name__", None)
        file = getattr(value, "__file__", None)
        if not isinstance(name, str) or name in seen:
            continue
        if not isinstance(file, str):
            continue
        if _is_freshly_importable(name, file):
            continue
        if os.path.exists(file):
            seen.add(name)
            file_out.append((name, file))
            continue
        if "." in name:
            continue
        if not _module_alias_is_referenced(source_code, name):
            seen.add(name)
            inline_out.append((name, file, "", 0))
            continue
        if file not in linecache.cache:
            continue
        lines = linecache.getlines(file)
        if not lines:
            continue
        origin_source = "".join(lines)
        compile_flags = _inline_source_compile_flags(value, name, file, origin_source)
        if compile_flags is None:
            continue
        seen.add(name)
        inline_out.append((name, file, origin_source, compile_flags))
    return file_out, inline_out


def _is_freshly_importable(name: str, loaded_file: str) -> bool:
    """Would a fresh process import ``name`` and get the file we actually loaded?

    ``importlib.util.find_spec`` normally returns the cached ``sys.modules``
    entry, which would mask synthetic by-path or ``exec`` modules. Temporarily
    drop the cached entry (restoring it afterwards) so the lookup reflects what
    a worker -- with an empty module cache -- would resolve.
    """
    saved = sys.modules.pop(name, None)
    try:
        spec = importlib.util.find_spec(name)
    except Exception:
        spec = None
    finally:
        if saved is not None:
            sys.modules[name] = saved
    origin = getattr(spec, "origin", None)
    if origin in ("built-in", "frozen"):
        return True
    if not isinstance(origin, str):
        return False
    return os.path.realpath(origin) == os.path.realpath(loaded_file)


def _register_source_module(name: str, file: str) -> None:
    """Re-register a kernel-origin module from its file under ``name`` so the
    generated code's ``import <name> as _source_module`` resolves in the worker.

    No-op if the name is already present (e.g. a real importable package the
    serializer chose not to ship, or a sibling job already loaded it)."""
    if name in sys.modules:
        return
    spec = importlib.util.spec_from_file_location(name, file)
    if spec is None or spec.loader is None:
        return
    module = importlib.util.module_from_spec(spec)
    # Register BEFORE exec so self-references / decorators resolve by name.
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        # Never leave a partially initialized module behind.  A long-lived
        # benchmark worker may otherwise let a later generated wrapper import
        # the broken module successfully and fail only when it reads a missing
        # global, incorrectly making a valid candidate look broken.
        sys.modules.pop(name, None)
        raise


def _register_inline_source_module(
    name: str, file: str, source: str, compile_flags: int = 0
) -> None:
    """Re-register an in-memory ``linecache``-backed origin module under
    ``name`` so ``import <name> as _source_module`` resolves in the worker.

    An empty ``source`` registers a stub module tracked in
    ``_INLINE_STUB_MODULES``; ``_load_compiled_fn`` clears prior stubs before
    loading each spec so a later job that does not ship a stub for ``name``
    never binds to a stale empty stub. A non-empty inline module is tracked in
    ``_INLINE_SOURCE_MODULES`` by ``(file, source, compile_flags)`` so a later
    spec shipping changed source or flags under the same name re-executes into
    a fresh module instead of binding to stale globals.
    """
    existing = sys.modules.get(name)
    prev_inline = _INLINE_SOURCE_MODULES.get(name)
    if existing is not None:
        if prev_inline is None or prev_inline[0] is not existing:
            return
        if prev_inline[1:] == (file, source, compile_flags):
            return
    module = types.ModuleType(name)
    module.__file__ = file
    if not source:
        sys.modules[name] = module
        _INLINE_STUB_MODULES[name] = module
        _INLINE_SOURCE_MODULES.pop(name, None)
        return
    prev_linecache = linecache.cache.get(file)
    lines = source.splitlines(True)
    linecache.cache[file] = (len(source), None, lines, file)
    sys.modules[name] = module
    try:
        exec(
            compile(source, file, "exec", flags=compile_flags, dont_inherit=True),
            module.__dict__,
        )
    except BaseException:
        if existing is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = existing
        if prev_linecache is None:
            linecache.cache.pop(file, None)
        else:
            linecache.cache[file] = prev_linecache
        raise
    _INLINE_SOURCE_MODULES[name] = (module, file, source, compile_flags)


def _load_compiled_fn(fn_spec: SerializedCompiledFunction) -> CompiledConfig:
    if fn_spec.default_dtype is not None:
        torch.set_default_dtype(fn_spec.default_dtype)
    # Drop tracked inline stubs and any previously registered inline full
    # modules not shipped by this spec (never inspecting arbitrary sys.modules
    # entries, whose __getattr__ hooks such as torch.ops / torch.classes mutate
    # state on unknown attributes). Dropping unshipped inline modules ensures a
    # later spec whose origin became unserializable raises
    # CompiledFunctionLoadError instead of silently binding to stale globals.
    for stub_name, stub_mod in list(_INLINE_STUB_MODULES.items()):
        if sys.modules.get(stub_name) is stub_mod:
            sys.modules.pop(stub_name, None)
        _INLINE_STUB_MODULES.pop(stub_name, None)
    shipped_inline_names = {
        origin_name for origin_name, *_ in fn_spec.inline_source_modules
    }
    for inline_name, (inline_mod, inline_file, _src, _flags) in list(
        _INLINE_SOURCE_MODULES.items()
    ):
        if inline_name in shipped_inline_names:
            continue
        if sys.modules.get(inline_name) is inline_mod:
            sys.modules.pop(inline_name, None)
        linecache.cache.pop(inline_file, None)
        _INLINE_SOURCE_MODULES.pop(inline_name, None)
    for origin_name, origin_file in fn_spec.source_modules:
        _register_source_module(origin_name, origin_file)
    for (
        origin_name,
        origin_file,
        origin_source,
        origin_flags,
    ) in fn_spec.inline_source_modules:
        _register_inline_source_module(
            origin_name, origin_file, origin_source, origin_flags
        )
    module_name = f"_helion_autotune_subprocess_{uuid.uuid4().hex}"
    module = types.ModuleType(module_name)
    module.__file__ = fn_spec.filename or "<helion-autotune-subprocess>"
    module.__loader__ = None
    module.__package__ = None
    sys.modules[module_name] = module
    try:
        exec(
            compile(fn_spec.source_code, module.__file__, "exec"),
            module.__dict__,
        )
        fn = getattr(module, fn_spec.function_name, None)
        if fn is None:
            raise RuntimeError(
                f"Unable to locate compiled kernel '{fn_spec.function_name}' "
                "in generated module"
            )
        cute_kernel = module.__dict__.get(f"_helion_{fn_spec.function_name}")
        if (
            cute_kernel is not None
            and fn_spec.source_hash is not None
            and not isinstance(getattr(fn, "_helion_cute_kernels", None), tuple)
        ):
            # Backend annotation is runtime metadata and is not present in the
            # generated source. Carry the parent's exact value because
            # PyCodeCache treats strip-equivalent source as one file key.
            with contextlib.suppress(AttributeError, TypeError):
                cute_kernel._helion_cute_source_hash = fn_spec.source_hash
        if fn_spec.source_hash is not None:
            with contextlib.suppress(AttributeError, TypeError):
                fn._helion_cute_source_hash = fn_spec.source_hash
            # The module's other kernels that carried the hash in the parent
            # (a host zero fill's kernel): without it such a kernel has no
            # on-disk compile-cache key and is compiled afresh in every job.
            for name in fn_spec.source_hash_globals:
                with contextlib.suppress(AttributeError, TypeError):
                    module.__dict__[name]._helion_cute_source_hash = fn_spec.source_hash
        return fn
    except BaseException:
        sys.modules.pop(module_name, None)
        raise


def _module_kernels(fn: CompiledConfig, module: types.ModuleType) -> list[object]:
    """The kernel objects of the temporary ``module`` that ``fn`` launches,
    each once: the bundle a multi-stage module declares, the kernel named
    after ``fn`` (the only kernel of a module without a bundle, and the
    fallback a conditional bundle keeps beside its stages) and the module's
    helper kernels (``helper_kernel_names``)."""
    kernels = getattr(fn, "_helion_cute_kernels", None)
    if not isinstance(kernels, tuple):
        kernels = ()
    module_globals = module.__dict__
    candidates = (
        *kernels,
        module_globals.get(f"_helion_{fn.__name__}"),
        *(
            module_globals[name]
            for name in helper_kernel_names(module_globals, fn.__name__)
        ),
    )
    found = {id(kernel): kernel for kernel in candidates if kernel is not None}
    return list(found.values())


def _unload_compiled_fn(fn: CompiledConfig) -> None:
    """Release caches, loaded device code and the temporary module created by
    ``_load_compiled_fn``.

    A compiled launcher that loaded device code of its own (the CuTe
    runtime's CUDA libraries) releases it here, with the kernel's relaunch
    state that refers to it, rather than leave it to the launcher's
    finalizers: the dropped module is cyclic garbage, so those would run
    wherever the collector next runs, and inside the CUDA graph capture of a
    later job the unload invalidates that capture. What a launcher releases
    of a kernel is the launcher's to know (its ``release_kernel``, found by
    name); it keeps its code when unloading is not safe. Every kernel of the
    module is released that way (``_module_kernels``), not only the one
    named after ``fn``.

    The caller must be done with what the module launched: no launch of
    these kernels may be underway, and no CUDA graph that captured their
    launches may be replayed afterwards, since its nodes refer to the
    unloaded code. A kernel object can outlive the module: a stage kernel
    that two temporary modules share (its source is loaded once in the
    process) loses its libraries, its launchers and its relaunch state
    when the first of them is released, and the other compiles or reloads
    it at its next launch. The handoff evaluation holds one copy at a
    time. Outside a phase-cached measurement the benchmark worker holds
    one candidate at a time; during a phase-cached measurement
    (``BenchmarkJob.phase_cache_key``), the worker retains every
    candidate of that phase together and releases them when the phase
    ends, clearing ``_PHASE_WARMED_FNS`` if a failing candidate is
    unloaded mid-phase so surviving siblings re-warm (reloading any
    shared stage kernel) outside CUDA graph capture. For as long as it
    lives, the worker also holds the steps of a benchmark prelude
    (``benchmark_prelude.load_prelude``), which its timing jobs run ahead
    of their candidate: a step that shares a stage kernel with a candidate
    loads it again in the next job.
    """
    clear_jit_fast_path_caches(fn)
    module_name = getattr(fn, "__module__", "")
    if module_name.startswith("_helion_autotune_subprocess_"):
        module = sys.modules.get(module_name)
        if module is not None:
            for cute_kernel in _module_kernels(fn, module):
                launchers = getattr(
                    cute_kernel, "_helion_cute_compiled_launchers", None
                )
                if isinstance(launchers, dict):
                    for launcher in launchers.values():
                        jit_func = getattr(launcher, "_jit_func", None)
                        wrapped = getattr(jit_func, "__wrapped__", jit_func)
                        code = getattr(wrapped, "__code__", None)
                        filename = getattr(code, "co_filename", "")
                        if filename.startswith("<helion_cute_launcher:"):
                            linecache.cache.pop(filename, None)
                        release_kernel = getattr(launcher, "release_kernel", None)
                        if release_kernel is not None:
                            release_kernel(cute_kernel)
                for cache_name in (
                    "_helion_cute_compiled_launchers",
                    "_helion_cute_launch_arg_cache",
                ):
                    cache = getattr(cute_kernel, cache_name, None)
                    if isinstance(cache, dict):
                        cache.clear()
        sys.modules.pop(module_name, None)


def _detach_error(error: BaseException, outer: BaseException | None) -> None:
    """Drop what ``error`` keeps alive of the code that raised it: the
    tracebacks along its chain, whose frames hold the host code's tensors,
    and an ``_ExtractedLaunchArgs`` in it, which holds the launch's
    arguments (a bind error raised while handling one). Follow explicit
    causes and implicit contexts, even those hidden by ``from None``, but
    stop at the error the caller was handling before the attempt."""
    seen: set[int] = set()
    pending: list[BaseException] = [error]
    while pending:
        node = pending.pop()
        if node is outer or id(node) in seen:
            continue
        seen.add(id(node))
        # An exception can be a frozen dataclass. Avoid its __setattr__.
        BaseException.with_traceback(node, None)
        if isinstance(node.__cause__, _ExtractedLaunchArgs):
            BaseException.__setattr__(node, "__cause__", None)
        if isinstance(node.__context__, _ExtractedLaunchArgs):
            BaseException.__setattr__(node, "__context__", None)
        pending += [
            link for link in (node.__cause__, node.__context__) if link is not None
        ]


def _write_error_result(
    result_path: str, exc: Exception, decorator: str, captured_output: str
) -> None:
    """Report a precompile child's error to the parent: its type, its str()
    (its arguments may not pickle; an exception that formats its own message
    reads as a tuple of them) and its classification."""
    with contextlib.suppress(Exception):
        try:
            classification = classify_triton_exception(exc)
        except Exception:
            classification = None
        _write_result_file(
            result_path,
            {
                "status": "error",
                "traceback": "".join(traceback.format_exception(exc)),
                "decorator": decorator,
                "exc_type": type(exc).__name__,
                "exc_module": type(exc).__module__,
                "message": str(exc),
                "classification": classification,
                "captured_output": captured_output or None,
            },
        )


def _stage_passes() -> tuple[str, ...]:
    """The Helion compiler stage passes this process compiles under, in install
    order (``helion.runtime.triton.stage_hooks``: ``hl.prefetch_code``'s, the
    TMA cache policies' and Gluon's SLP switch, imported by the first kernel
    that needs one); a spawned child installs them only when told."""
    from triton import knobs

    from ..runtime.triton.stage_hooks import stage_passes

    return stage_passes(knobs.runtime.add_stages_inspection_hook)


def _run_kernel_in_subprocess_spawn(
    fn_spec: SerializedCompiledFunction,
    args_path: str,
    result_path: str,
    decorator: str,
    stage_passes: tuple[str, ...] = (),
) -> None:
    # The supervisor establishes the worker's process group. Keep the
    # original restriction on starting multiprocessing children in the kernel.
    mp.current_process().daemon = True
    # Exit status 0 only after the "ok" result (see the fork child below).
    status = 1
    _cap: list[str] = [""]
    try:
        # The parent compiles under these passes' stages hook, which keys every
        # kernel; compile the specialization it will look up (in the parent's
        # order: the key's).
        for name in stage_passes:
            importlib.import_module(name)

        fn = _load_compiled_fn(fn_spec)
        args = load_trusted_kernel_args(args_path)
        assert isinstance(args, (tuple, list))
        # On the arguments' device: this process's current device is cuda:0,
        # where a Triton candidate whose arguments are on cuda:1 fails to
        # launch ("Pointer argument cannot be accessed from Triton"), which
        # fails the search. A forked child keeps its parent's current device.
        device = next(
            (
                leaf.device
                for leaf in tree_flatten(list(args))[0]
                if isinstance(leaf, torch.Tensor) and leaf.device.type == "cuda"
            ),
            None,
        )
        with (
            torch.cuda.device(device)
            if device is not None
            else contextlib.nullcontext()
        ):
            synchronize_device()
            with capture_output() as _cap:
                # Keep asynchronous device buffers alive until execution
                # completes.
                _output = fn(*args)
            synchronize_device()
        _write_result_file(result_path, {"status": "ok"})
        status = 0
    except Exception as exc:
        _write_error_result(result_path, exc, decorator, _cap[0])
    finally:
        os._exit(status)


def _prepare_precompiler_for_fork(
    fn: CompiledConfig,
    args: Sequence[object],
    config: Config,
    kernel: _AutotunableKernel,
) -> Callable[[], bool]:
    def extract_launcher(
        triton_kernel: object,
        grid: tuple[int, ...],
        *launch_args: object,
        **launch_kwargs: object,
    ) -> NoReturn:
        raise _ExtractedLaunchArgs(triton_kernel, grid, launch_args, launch_kwargs)

    try:
        fn(*args, _launcher=extract_launcher)
        raise RuntimeError("Expected _ExtractedLaunchArgs to be raised")
    except _ExtractedLaunchArgs as extracted:
        return make_precompiler(
            cast("Any", extracted.kernel),
            config,
            cast("BoundKernel", kernel),
        )(*extracted.args, **extracted.kwargs)


def _run_kernel_in_subprocess_fork(
    precompiler: Callable[[], bool],
    config: Config,
    kernel: _AutotunableKernel,
    result_path: str,
    decorator: str,
) -> None:
    isolate_forked_worker()
    # Exit status 0 tells the parent the config compiled, so it is set only
    # once the "ok" result is written: an exception the handler below does
    # not catch (SystemExit, KeyboardInterrupt) still exits nonzero.
    status = 1
    _cap: list[str] = [""]
    try:
        with capture_output() as _cap:
            precompiler()
        _write_result_file(result_path, {"status": "ok"})
        status = 0
    except Exception as exc:
        _write_error_result(result_path, exc, decorator, _cap[0])
    finally:
        os._exit(status)


class _PrecompileWorkerUnkillable(exc.AutotuneError):
    """A spawned precompile may still be using the device."""


def _precompile_launch_budget(
    queued: collections.deque[PrecompileFuture], running: int
) -> int:
    """Bound new launches until the queue next checks its open files."""
    if not queued or os.name != "posix":
        return len(queued)
    limit, _ = resource.getrlimit(resource.RLIMIT_NOFILE)
    if limit == resource.RLIM_INFINITY:
        return len(queued)
    # A supervisor and a direct fork awaiting its pidfd both hold four
    # descriptors. A spawn supervisor trades one sentinel for its
    # launch pipe.
    per_worker = 4
    # Count the actual usage, including earlier supervisors
    # awaiting release and files unrelated to precompilation.
    used = per_worker * running
    for directory in ("/proc/self/fd", "/dev/fd"):
        try:
            # Recent Linux kernels report the count without a directory walk.
            used = (
                os.stat(directory).st_size
                if sys.platform == "linux" and directory == "/proc/self/fd"
                else 0
            ) or len(os.listdir(directory))
            break
        except OSError as error:
            if error.errno == errno.EMFILE:
                used = limit
                break
    # A fork briefly needs three more (the child's socket and pipe
    # ends). Spawn also needs its payload and the exec error pipe.
    # Leave room for the pidfd, result files and compiler I/O too.
    slots = max(0, (limit - used - 8) // per_worker)
    if not slots and not running:
        # No active worker can free a slot. Give the last supervisors a
        # chance to exit, then try one launch even under a very low limit.
        process_utils.release_retired_supervisors()
        return 1
    return slots


class _WindowsSpawnWorker(SupervisedWorker):
    """Windows has no fork or POSIX groups. Keep the direct spawn and
    use the process handle for both waiting and termination. The common
    finish/discard paths still bound every wait and retire the process.
    """

    def start(self, *, collection_paused: bool = False) -> None:
        process = mp.get_context("spawn").Process(
            target=self._target, args=self._args, daemon=True
        )
        self._process = process
        try:
            process.start()
        finally:
            self.pid = process.pid
            if self.pid is None:
                self._process = None

    def fileno(self) -> int:
        assert self._process is not None
        return self._process.sentinel

    def wait(self, timeout: float = 0.0) -> bool:
        if self.state == "running":
            assert self._process is not None
            if timeout > 0:
                connection.wait([self.fileno()], timeout)
            self.exitcode = self._process.exitcode
        return self.state != "running"

    def kill(self) -> None:
        if self._process is not None and self._process.is_alive():
            self._process.kill()

    terminate = kill


@dataclasses.dataclass
class PrecompileFuture:
    """
    Wraps a child process where we are precompiling a kernel.

    Attributes:
        ctx (PrecompileContext): What the future needs of the search that
            started the precompilation.
        config (Config): The configuration to be precompiled.
        process: The worker until the queue releases it, or None for a
            future that never had one (``skip``).
        timeout (float): The timeout for the precompilation.
        start_time (float): The time when the precompilation started.
        end_time (float | None): The time when the precompilation ended.
        ok (bool | None): The result of the precompilation (True if successful, False otherwise).
        exitcode (int | None): The child's exit code, kept when its process
            object is released.
    """

    ctx: PrecompileContext
    config: Config
    process: SupervisedWorker | None
    timeout: float
    # Monotonic times. The deadline starts at launch, not while queued.
    start_time: float | None = None
    end_time: float | None = None
    ok: bool | None = None
    result_path: str | None = None
    _result_received: bool = False
    remote_error: RemoteError | None = None
    _remote_error_handled: bool = False
    # The error that rejected the config before a child started: preparing
    # the fork precompile (running the host code to find the kernel's launch,
    # binding its arguments) raised it, detached (``_detach_error``), or a
    # kernel an earlier compile in this process failed to load
    # (``cached_compile_failure_error``).
    prepare_error: Exception | None = None
    failure_reason: Literal["ok", "error", "timeout"] | None = None
    # The signal that ended the child when it died before writing a result:
    # a crash in the backend compiler (an LLVM or MLIR abort, a segfault)
    # rather than an error it reported or the deadline.
    exit_signal: int | None = None
    # The child failed without a result: it exited with a status of its
    # own (the backend compiler's ``exit``, or a result it could not
    # write), another reaper took its status, the supervisor was lost,
    # or it died from a signal, which
    # ``exit_signal`` then names. What an in-process compile would do is
    # unknown in each case.
    died_without_result: bool = False
    # The child's result was there and this process could not read it (no
    # descriptor left, an I/O error, a damaged file): what the child
    # reported is not known.
    result_unreadable: bool = False
    # A released future holds no descriptors or authority to signal a group.
    _outcome: WorkerOutcome | None = None
    # The baseline can compile in-process if the system refused the start
    # of either the supervisor or the worker.
    start_refused: bool = False

    @property
    def exitcode(self) -> int | None:
        return self._outcome.exitcode if self._outcome is not None else None

    @property
    def elapsed(self) -> float:
        """Return the elapsed time since the start of the precompilation."""
        if self.start_time is None:
            return 0.0
        if self.end_time is not None:
            return self.end_time - self.start_time
        return time.monotonic() - self.start_time

    def seconds_left(self) -> float:
        """Return the number of seconds left before the timeout."""
        if self.end_time is not None:
            return 0
        if self.start_time is None:
            return self.timeout
        return self.timeout - (time.monotonic() - self.start_time)

    def is_alive(self) -> bool:
        """Check if the precompilation process is still alive."""
        if (p := self.process) is None:
            return False
        return not p.wait()

    def _next_deadline(self) -> float:
        assert self.start_time is not None and self.process is not None
        if self.process.cleanup_deadline is not None:
            return self.process.cleanup_deadline
        return self.start_time + self.timeout

    def _ready_to_finish(self, now: float) -> bool:
        if not self.started:
            return False
        if not self.is_alive():
            return True
        if now < self._next_deadline():
            return False
        if self.end_time is None:
            # Exclude TERM grace and KILL wait from the compile time.
            self.end_time = now
        assert self.process is not None
        return self.process.advance_timeout(now)

    @property
    def started(self) -> bool:
        """Whether the process has been started."""
        return self.start_time is not None

    @property
    def phase(self) -> Literal["queued", "running", "released", "done"]:
        """Where the future is in its life, read off its fields.

        - ``queued``: no launch of its child was attempted.
        - ``running``: the launch was attempted (``start_time`` is set) and
          the future holds the process object. The child may have exited
          since it was last asked, or never have started: a launch that
          raised leaves the future here until it is completed.
        - ``released``: the queue has the outcome and has let the worker
          go. It completes and reports the future in its turn.
        - ``done``: the result is known (``ok``), also for a future that
          never had a child (``skip``).
        """
        if self.ok is not None:
            return "done"
        if self.start_time is None:
            return "queued"
        if self.process is None:
            return "released"
        return "running"

    @property
    def ran_child(self) -> bool:
        """Whether the worker started and the queue released it."""
        return self._outcome is not None and self._outcome.pid is not None

    def start(self, *, wait_for_launch: bool = True) -> None:
        """Start the underlying process and set the timer if not already started."""
        if self.process is None or self.started:
            return
        self.start_time = time.monotonic()
        self.process.start()
        if wait_for_launch and isinstance(self.process, PidfdWorker):
            self.process.launch(self.seconds_left())

    @staticmethod
    def skip(
        ctx: PrecompileContext,
        config: Config,
        ok: bool,
        prepare_error: Exception | None = None,
    ) -> PrecompileFuture:
        """Dummy precompile future that is already done; ``prepare_error`` is
        the error that rejected the config, when known."""
        ts = time.monotonic()
        return PrecompileFuture(
            ctx=ctx,
            config=config,
            process=None,
            timeout=0,
            ok=ok,
            start_time=ts,
            end_time=ts,
            result_path=None,
            _result_received=True,
            remote_error=None,
            _remote_error_handled=True,
            prepare_error=prepare_error,
            failure_reason="ok" if ok else "error",
        )

    @staticmethod
    def create(
        ctx: PrecompileContext,
        config: Config,
        fn: CompiledConfig,
        args: Sequence[object],
        result_path: str,
        args_path: str | None,
    ) -> PrecompileFuture:
        """Create a PrecompileFuture by spawning or forking a subprocess.

        Handles fork-vs-spawn mode selection, serialization, and process
        construction.  Returns a done ``skip`` future when no child runs: in
        fork mode when the outcome is known without one -- a kernel an earlier
        compile in this process cached, compiled or not
        (``cached_compile_failure_error``), or an error that keeps the child
        from starting (``prepare_error``) -- and in spawn mode, without
        ``report_failures``, for a kernel that cannot be serialized, which the
        caller compiles in-process.
        """
        mode = ctx.settings.autotune_precompile
        decorator = ctx.kernel.format_kernel_decorator(config, ctx.settings)

        if mode == "spawn":
            assert args_path is not None
            try:
                fn_spec = _serialize_compiled_fn(fn)
            except RuntimeError as err:
                if not ctx.report_failures:
                    # The caller compiles the config in-process next.
                    return PrecompileFuture.skip(ctx, config, False)
                raise exc.AutotuneError(
                    "Failed to serialize compiled kernel for spawn precompile."
                    ' Set HELION_AUTOTUNE_PRECOMPILE="fork" to fall back to fork mode.'
                ) from err
            worker = (
                process_utils.SupervisedPrecompile
                if os.name == "posix"
                else _WindowsSpawnWorker
            )
            process = worker(
                "spawn",
                with_variables_here(_run_kernel_in_subprocess_spawn),
                (fn_spec, args_path, result_path, decorator, _stage_passes()),
            )
        else:
            outer = sys.exc_info()[1]
            try:
                precompiler = _prepare_precompiler_for_fork(
                    fn, args, config, ctx.kernel
                )
            except Exception as e:
                action = classify_triton_exception(e)
                if ctx.report_failures:
                    maybe_dump_triton_failure(ctx.kernel, config, e)
                    if not ctx.settings.autotune_ignore_errors:
                        log_generated_triton_code_debug(
                            ctx.log,
                            ctx.kernel,
                            config,
                            prefix=f"Generated Triton code for {decorator}:",
                        )
                        log = ctx.log.debug if action == "debug" else ctx.log.warning
                        log(
                            f"Helion autotuner precompile error for {decorator}.",
                            SUPPRESSED_TRITON_CODE_MSG,
                            exc_info=True,
                        )
                _detach_error(e, outer)
                if match_unrecoverable_runtime_error(e):
                    raise
                if (
                    action == "raise"
                    and ctx.report_failures
                    and not ctx.settings.autotune_ignore_errors
                ):
                    raise
                return PrecompileFuture.skip(ctx, config, False, prepare_error=e)
            if precompiler is already_compiled or precompiler is already_compiled_fail:
                # Compiled earlier in this process, so the outcome is known
                # (failed: a kernel ``_triton_compile`` compiled but could not
                # load). A child would ignore the sentinel's result and report
                # success.
                return PrecompileFuture.skip(
                    ctx,
                    config,
                    precompiler is already_compiled,
                    prepare_error=(
                        cached_compile_failure_error()
                        if precompiler is already_compiled_fail
                        else None
                    ),
                )
            process = process_utils.fork_precompile_worker(
                _run_kernel_in_subprocess_fork,
                (precompiler, config, ctx.kernel, result_path, decorator),
            )
        return PrecompileFuture(
            ctx=ctx,
            config=config,
            process=process,
            timeout=ctx.settings.autotune_compile_timeout,
            result_path=result_path,
        )

    def __call__(self) -> bool:
        """Wait for the precompilation to finish and return true on success."""
        if self.ok is not None:
            return self.ok
        return self.wait_for_all([self])[0]

    def failure_error(self) -> Exception | None:
        """Why the precompile rejected the config, for the compile-failure
        summaries: the deadline it outran, the signal its child died from, the
        child's error, or the error that kept a child from starting or that a
        kernel compiled earlier in this process failed with
        (``prepare_error``); None when none is known (a spawn-mode kernel
        that cannot be serialized, without ``report_failures``)."""
        if self.failure_reason == "timeout":
            return TimeoutError(
                f"compile exceeded autotune_compile_timeout={self.timeout}s "
                "(HELION_AUTOTUNE_COMPILE_TIMEOUT) in the precompile subprocess"
            )
        if self.exit_signal is not None:
            return ChildProcessError(
                f"the precompile subprocess died from signal {self.exit_signal} "
                f"({signal.strsignal(self.exit_signal) or 'unknown'}) before "
                "reporting a result"
            )
        if self.died_without_result:
            status = (
                "its exit status was unavailable"
                if self.exitcode is None
                else f"exit status {self.exitcode}"
            )
            return ChildProcessError(
                f"the precompile subprocess exited before reporting a result ({status})"
            )
        if self.remote_error is not None:
            return self.remote_error.to_exception()
        return self.prepare_error

    @staticmethod
    def wait_for_all(
        futures: list[PrecompileFuture],
        desc: str | None = None,
    ) -> list[bool]:
        """
        Wait for all precompile futures to complete.

        Args:
            futures: A list of PrecompileFuture objects.
            desc: Optional description used for the progress display.

        Returns:
            A list of boolean values indicating completion status.
        """
        progress = iter_with_progress(
            range(len(futures)),
            total=len(futures),
            description=desc,
            enabled=desc is not None,
        )
        progress_left = len(futures)
        remaining = [f for f in futures if f.ok is None]
        try:
            next(progress, None)  # display the progress bar immediately
            while remaining:
                remaining = PrecompileFuture._wait_for_all_step(remaining)
                while progress_left > len(remaining):
                    next(progress, None)
                    progress_left -= 1
        except BaseException:
            PrecompileFuture._cancel_all(futures)
            raise
        # Closing a worker polls its supervisor without holding up the
        # queue. Give the last supervisors one bounded wait for the batch.
        process_utils.release_retired_supervisors()
        result = []
        for f in futures:
            assert f.ok is not None
            if f.failure_reason is None:
                f.failure_reason = "ok" if f.ok else "error"
            result.append(f.ok)
        return result

    @staticmethod
    def _wait_for_all_step(
        futures: list[PrecompileFuture],
    ) -> list[PrecompileFuture]:
        """Start up to the concurrency cap, wait for progress, and return remaining futures."""
        cap = max(1, futures[0].ctx.jobs) if futures else 1
        running = []
        for f in futures:
            if f.phase != "running":
                continue
            if f.is_alive():
                running.append(f)
            else:
                # Close the control socket before starting a replacement.
                # The loop below reports results in queue order.
                f._release_process()

        # Charge even a worker that exits immediately until we recount:
        # its supervisor can still hold two descriptors after release.
        queued = collections.deque(f for f in futures if f.phase == "queued")
        launches = _precompile_launch_budget(queued, len(running))
        while len(running) < cap and queued and launches:
            launches -= 1
            job = queued.popleft()
            try:
                job.start(wait_for_launch=False)
            except OSError:
                job.start_refused = True
                raise
            # Start compiling already-forked jobs while the next fork
            # is in progress. A launch that still needs its handle is
            # polled again below, alongside the active compilers.
            for index in reversed(range(len(running))):
                earlier = running[index]
                if (
                    isinstance(earlier.process, PidfdWorker)
                    and earlier.process.pid is None
                ):
                    earlier.process.launch(0)
                    if earlier.process.start_error is not None:
                        earlier._release_process()
                        # A refusal during timeout cleanup settles as a
                        # timeout. It has no handle or deadline left.
                        running.pop(index)
            if job.is_alive():
                running.append(job)
            else:
                # Exited already: closed here as well, so that a queue of
                # children that exit at once does not hold every one's
                # descriptors until the loop below.
                job._release_process()

        # A pidfd replaces the launch socket when the worker starts. A
        # worker in its TERM grace or KILL wait keeps its slot, but never
        # delays another worker's deadline.
        while running:
            timeout = min(f._next_deadline() for f in running) - time.monotonic()
            if timeout <= 0:
                break
            handles = {
                f.process.fileno(): f.process for f in running if f.process is not None
            }
            ready = cast("list[int]", connection.wait(list(handles), timeout))
            if not ready or any(handles[fd].wait() for fd in ready):
                break
        # Signal every expired worker before reporting results. Reading
        # a result or logging its traceback can itself take time.
        finished: list[PrecompileFuture] = []
        remaining: list[PrecompileFuture] = []
        now = time.monotonic()
        for f in futures:
            if f.ok is not None:
                continue
            if f._ready_to_finish(now):
                finished.append(f)
            else:
                remaining.append(f)
        for f in finished:
            f._mark_complete()
            f._consume_result(raise_on_raise=True)
        return remaining

    @staticmethod
    def _cancel_all(futures: Iterable[PrecompileFuture]) -> None:
        """Kill all active workers first and share one bounded wait."""
        active = [future for future in futures if future.ok is None]
        workers = WorkerGroup(
            f.process for f in active if f.process is not None and f.started
        )
        cancelled = []
        try:
            workers.close()
        finally:
            for future in active:
                if future.end_time is None:
                    future.end_time = time.monotonic()
                if future.process is not None:
                    future._outcome = future.process.outcome
                    future.process = None
                    cancelled.append(future)
                future.ok = False
                future.failure_reason = "error"
                with contextlib.suppress(Exception):
                    future._consume_result(raise_on_raise=False)
            # Even a failed close discards the other workers before
            # raising. A recoverable error must not hide a spawn that
            # could still be using the device.
            for future in cancelled:
                future._check_cleanup()

    def cancel(self) -> None:
        """Cancel this future, including a worker that has not yet started."""
        self._cancel_all([self])

    def _check_cleanup(self) -> None:
        outcome = self._outcome
        # An interrupted discard can leave a worker running without
        # exhausting the SIGKILL wait. Its exit is just as uncertain.
        if outcome is None or outcome.state not in ("lost", "running"):
            return
        # A spawn precompile runs the kernel. As for a benchmark worker,
        # do not launch a replacement alongside an unaccounted-for device
        # context. Fork precompiles only compile, like render workers.
        if self.ctx.settings.autotune_precompile == "spawn":
            reason = (
                "lost its supervisor"
                if outcome.state == "lost"
                else "did not confirm exit after SIGKILL"
            )
            raise _PrecompileWorkerUnkillable(
                f"A spawned precompile worker {reason} and may still hold device "
                "memory. Refusing to start another worker."
            )
        if outcome.state == "lost":
            self.ctx.log.warning(
                "Lost the supervisor of a precompile worker. The worker or "
                "its descendants may still be running."
            )
        if outcome.outlived_kill and outcome.pid is None:
            self.ctx.log.warning(
                "A precompile worker was still starting after it was to be killed. "
                "The search closed its launch connection and will continue without it."
            )
            return
        warning = process_utils.outlived_kill_warning(outcome, "precompile worker")
        if warning is not None:
            self.ctx.log.warning(warning)

    def _release_process(self) -> None:
        """Let go of an exited worker or one at its deadline. The pidfd
        or supervisor owns the group through its final signal, even if
        another reaper took the status. Keep the worker attached
        until finish returns so cancellation can retry an interrupted close.
        """
        process = self.process
        assert process is not None
        if self.end_time is None:
            self.end_time = time.monotonic()
        outcome = self._outcome = process.finish(0)
        self.process = None
        if outcome.state == "not_started" and not outcome.timed_out:
            # Failure after start() returned. Cancelling startup at the
            # deadline is itself a timeout, handled in _mark_complete.
            self.start_refused = outcome.start_refused
            message = f"Could not start precompile worker: {outcome.start_error}"
            if self.start_refused:
                raise OSError(message)
            raise RuntimeError(message)
        self._check_cleanup()

    def _mark_complete(self) -> bool:
        """Settle a worker's outcome and result in queue order."""
        if self.process is not None:
            self._release_process()
        outcome = self._outcome
        assert outcome is not None
        if outcome.timed_out:
            self.ok = False
            self.failure_reason = "timeout"
            if (
                self.ctx.report_failures
                and not self.ctx.settings.autotune_ignore_errors
            ):
                msg = f"Timeout after {self.elapsed:.0f}s compiling {self.config}"
                if outcome.killed:
                    self.ctx.log.warning(msg, "(SIGKILL required)")
                else:
                    self.ctx.log.warning(msg)
        else:
            # A worker exits zero only after writing its success. If its
            # exit status was lost, trust only a complete result file.
            reported = self._result_received or (
                self.result_path is not None and os.path.exists(self.result_path)
            )
            if outcome.exitcode is not None:
                self.ok = outcome.exitcode == 0
                if not reported and outcome.exitcode < 0:
                    self.exit_signal = -outcome.exitcode
            self.died_without_result = not self.ok and not reported
        self._consume_result(raise_on_raise=False)
        self.ok = self.ok is True
        if self.failure_reason is None:
            self.failure_reason = "ok" if self.ok else "error"
        return self.ok

    def _consume_result(self, *, raise_on_raise: bool) -> None:
        if not self._result_received and self.result_path is not None:
            message_data: dict[str, object] | None = None
            try:
                with open(self.result_path, "rb") as f:
                    message_data = pickle.load(f)
            except FileNotFoundError:
                message_data = None
            except Exception as err:
                self.result_unreadable = True
                if self.remote_error is None:
                    self.remote_error = RemoteError(
                        exc_type=type(err).__name__,
                        exc_module=type(err).__module__,
                        message=str(err),
                        traceback=None,
                        classification="warn",
                    )
            finally:
                _remove_result_file(self.result_path)
            if message_data is None:
                if self.failure_reason == "timeout":
                    # Timeout warnings have already been emitted; suppress secondary EOF logs.
                    self.remote_error = None
                    self._remote_error_handled = True
                elif self.remote_error is None:
                    self.remote_error = RemoteError(
                        exc_type="EOFError",
                        exc_module=__name__,
                        message="No result received from subprocess.",
                        traceback=None,
                        classification="debug",
                    )
            elif message_data["status"] == "ok":
                if self.ok is None:
                    self.ok = True
                assert self.remote_error is None
            else:
                self.remote_error = RemoteError(
                    exc_type=cast("str", message_data["exc_type"]),
                    exc_module=cast("str | None", message_data["exc_module"]),
                    message=cast("str", message_data["message"]),
                    traceback=cast("str | None", message_data["traceback"]),
                    classification=cast("str | None", message_data["classification"]),
                    captured_output=cast(
                        "str | None", message_data.get("captured_output")
                    ),
                )
                self.ok = False
            self.result_path = None
            self._result_received = True

        error = self.remote_error
        if error is None or self._remote_error_handled:
            return
        if not self.ctx.report_failures:
            # The caller compiles the config in-process next and reports it.
            self._remote_error_handled = True
            return
        exc_obj = error.to_exception()
        maybe_dump_triton_failure(
            self.ctx.kernel,
            self.config,
            exc_obj,
            remote_traceback=error.traceback,
            captured_output=error.captured_output,
        )
        classification = error.classification or classify_triton_exception(exc_obj)
        ignore_errors = self.ctx.settings.autotune_ignore_errors
        if ignore_errors:
            classification = "debug"
        # A fork child only compiles the kernel, so an error there, even one
        # the classifier does not expect ("raise", such as Triton's frontend
        # CompilationError), fails only this config: it is logged as a warning
        # and the config skipped, as the benchmark worker skips a config it
        # cannot compile. A spawned child also runs the generated host code
        # and the kernel; an unexpected error there still raises.
        if (
            classification == "raise"
            and self.ctx.settings.autotune_precompile == "spawn"
        ):
            if raise_on_raise:
                self._remote_error_handled = True
                decorator = self.ctx.kernel.format_kernel_decorator(
                    self.config, self.ctx.settings
                )
                log_generated_triton_code_debug(
                    self.ctx.log,
                    self.ctx.kernel,
                    self.config,
                    prefix=f"Generated Triton code for {decorator}:",
                )
                self.ctx.kernel.maybe_log_repro(
                    self.ctx.log.error, self.ctx.args, self.config
                )
                raise exc.TritonError(
                    error=f"{type(exc_obj).__qualname__}: {exc_obj}",
                    decorator=decorator,
                    code=SUPPRESSED_TRITON_CODE_MSG,
                ) from exc_obj
            return

        decorator = self.ctx.kernel.format_kernel_decorator(
            self.config, self.ctx.settings
        )
        log_generated_triton_code_debug(
            self.ctx.log,
            self.ctx.kernel,
            self.config,
            prefix=f"Generated Triton code for {decorator}:",
        )
        if not ignore_errors:
            # A fork child's unexpected error (above) is shown by default; the
            # traceback, through Triton's frames, stays at debug level.
            log = (
                self.ctx.log.warning
                if classification == "raise"
                else self.ctx.log.debug
            )
            log(format_triton_compile_failure(self.config, exc_obj, self.ctx.kernel))
            if error.traceback:
                self.ctx.log.debug(f"Remote traceback (subprocess):\n{error.traceback}")
            # The repro of a compile error ("warn": ptxas, PassManager) is a
            # warning too, as on the in-process path, so HELION_PRINT_REPRO=1
            # shows it although the error itself is logged at debug level.
            self.ctx.kernel.maybe_log_repro(
                self.ctx.log.warning
                if classification in ("raise", "warn")
                else self.ctx.log.debug,
                self.ctx.args,
                self.config,
            )
        self._remote_error_handled = True
