"""Search the configs of helion.inductor's kernels in a tuner process.

A Helion kernel searches its config on its first call (autotune_effort
"quick" or "full"), and the search times its candidates in a benchmark
worker that multiprocessing's spawn starts, which reruns the parent's main
module first. In the process that runs a compiled graph that is the user's
script: one that calls the compiled function at its top level, without an
``if __name__ == "__main__":`` guard, calls it again in the worker, and the
kernel fails with NoConfigFound.

So helion.inductor's kernels name this module's ``autotuner_fn``
(helion.inductor.codegen.kernel)::

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="quick",
                   autotuner_fn=helion.inductor.tuner.autotuner_fn)

and their searches run in a process of their own, ``python -m
helion.inductor.tuner``, which the first search starts with
``subprocess.Popen`` and every later one reuses. Its main module is the
package's ``__main__``, which spawn reruns nothing of in the workers. A
search there goes:

1. here, the default autotuner's cache layer answers a hit in the autotune
   cache, as it does for a search that runs here;
2. on a miss, the kernel's arguments are saved to a temporary file, with the
   kernel call the search is timed behind, if any (``kernel_sequence``'s
   prelude: ``BenchmarkPrelude.save``), and the tuner process is sent that
   file, the kernel's module (the file PyCodeCache loaded it from), this
   process's environment as it is now and whether a kernel of the sequence
   runs right behind this one (``followed_in_sequence``);
3. there, in that environment, the kernel is loaded from its module, bound
   to the arguments and searched as BoundKernel.autotune searches it here:
   by ``default_autotuner_fn``'s autotuner, behind the prelude
   (``read_prelude_and_args``) and under the mark. The mark is read by the final
   verification of a search that ends in it (``final_rebenchmark_best``:
   LFBOTreeSearch and the other searches whose tail is ``_finalize``), and
   by no step of HeuristicSearch. On CuTe at "quick" effort it therefore
   decides the default search (``Backend.default_autotuner``): a kernel
   under the mark keeps LFBOTreeSearch, and a kernel without it gets
   HeuristicSearch (of the kernels that the wrapper code does not call
   back to back, the last or only kernel of a graph, and also a kernel
   whose successor's first call the wrapper code tunes alone, not behind
   it: ``codegen.sequence``). The mark is set around
   ``default_autotuner_fn`` here as in the tuner process, so both build
   the same search, which a flash kernel's key names.
   The autotuner's cache layer writes the winner under the key that a later
   process computes here, the prelude's fingerprint included (a kernel whose
   config space differs there is searched here instead);
4. here, the winner comes back and the kernel compiles and runs with it in
   this process only: the tuner process never runs a kernel on this
   process's tensors, only on its copies.

The tuner process starts in this process's environment, so a CUDA device has
the same index in both (checked by the GPU's PCI location). It exits when
this process closes the connection or dies, after a minute without a
search, which frees the memory of its CUDA context, or behind a search that
ended that context; the next search starts another.
"""

from __future__ import annotations

import contextlib
import contextvars
import copy
import dataclasses
import gc
import logging
from multiprocessing.connection import Connection
from multiprocessing.reduction import ForkingPickler
import os
import pickle
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import traceback
from typing import TYPE_CHECKING

import torch
from torch._inductor.codecache import PyCodeCache
from torch._inductor.utils import python_subprocess_env
from torch.utils._pytree import tree_flatten

from ...autotuner.base_cache import AutotuneCacheBase
from ...autotuner.base_cache import _UncachedAutotuneCache
from ...autotuner.base_cache import is_search_off
from ...autotuner.base_cache import should_skip_cache
from ...autotuner.base_search import BaseAutotuner
from ...autotuner.benchmark_prelude import BenchmarkPrelude
from ...autotuner.benchmark_prelude import PreludeRefused
from ...autotuner.benchmark_prelude import PreludeUnsupported
from ...autotuner.benchmark_prelude import active_prelude
from ...autotuner.benchmark_prelude import followed_in_sequence
from ...autotuner.benchmark_prelude import is_followed_in_sequence
from ...autotuner.benchmark_prelude import read_prelude_and_args
from ...autotuner.benchmark_prelude import timed_behind
from ...autotuner.benchmark_provider import _baseline_failure_is_oom
from ...autotuner.benchmark_worker import _set_pdeathsig
from ...autotuner.precompile_future import _unload_compiled_fn
from ...runtime.settings import default_autotuner_fn
from ...runtime.settings import register_default_search
from ...runtime.structural_policy import StructuralPolicyError

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel
    from ...runtime.settings import Settings

log = logging.getLogger(__name__)

# Seconds the tuner process waits for a search before it exits.
_IDLE_SECONDS = 60.0
# Seconds a tuner process that closed its connection has to exit.
_EXIT_SECONDS = 30.0
# True in the tuner process: its kernels name autotuner_fn too, which there
# is the default autotuner.
_in_tuner = False
# In the tuner process, during a search: the key the parent's autotuner has
# in the autotune cache (_cache_key), which the search's autotuner must have.
_parent_cache_key: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "helion_tuner_parent_cache_key", default=None
)


@register_default_search
def autotuner_fn(
    bound_kernel: BoundKernel, args: Sequence[object], **kwargs: object
) -> BaseAutotuner:
    """``default_autotuner_fn``'s autotuner, whose search runs in the tuner
    process (module docstring). In the tuner process, for arguments on no
    CUDA device or an automatic hand-off it is that autotuner, which
    searches in this process."""
    autotuner = default_autotuner_fn(bound_kernel, args, **kwargs)
    if _in_tuner:
        expected = _parent_cache_key.get()
        if (
            expected is not None
            and isinstance(autotuner, AutotuneCacheBase)
            and _cache_key(autotuner) != expected
        ):
            raise _KeyMismatch
        return autotuner
    if bound_kernel.settings.autotune_handoff or is_search_off.get():
        return autotuner
    assert isinstance(autotuner, AutotuneCacheBase)
    device = next(
        (
            leaf.device
            for leaf in tree_flatten(list(args))[0]
            if isinstance(leaf, torch.Tensor) and leaf.device.type == "cuda"
        ),
        None,
    )
    if device is None:
        return autotuner
    return _TunedElsewhere(autotuner, bound_kernel, args, kwargs, device)


class _TunedElsewhere(BaseAutotuner):
    """``autotuner``, ``default_autotuner_fn``'s autotuner of
    ``bound_kernel`` for ``args``, with its search run in the tuner process
    (module docstring) on the copies of ``args`` it loads to ``device``."""

    def __init__(
        self,
        autotuner: AutotuneCacheBase,
        bound_kernel: BoundKernel,
        args: Sequence[object],
        kwargs: dict[str, object],
        device: torch.device,
    ) -> None:
        self.autotuner = autotuner
        self.bound_kernel = bound_kernel
        self.args = args
        self.kwargs = kwargs
        self.device = device

    def autotune(self, *, skip_cache: bool = False) -> Config:
        autotuner = self.autotuner
        if (
            not skip_cache
            and not should_skip_cache()
            and autotuner._search_policy_allows_cache_io()
            and autotuner._get_usable_config() is not None
        ):
            # A hit, which the cache layer returns and reports as always.
            return autotuner.autotune()
        search = _tuner_process()
        try:
            config = search.run(
                autotuner,
                self.bound_kernel,
                self.args,
                self.kwargs,
                self.device,
                skip_cache,
            )
        except _CannotSend as error:
            log.warning(
                "Searching %s in this process, not in helion.inductor's tuner "
                "process: %s",
                self.bound_kernel.kernel.name,
                error,
            )
            return autotuner.autotune(skip_cache=skip_cache)
        # (the tuner process saved it for the search it ran, and does not see
        # this process's mark of a search that stands in for another)
        autotuner._save_for_replaced_search(config)
        return config


class _CannotSend(Exception):
    """A search whose kernel or arguments cannot reach the tuner process."""


class _KeyMismatch(Exception):
    """In the tuner process: a search whose autotuner has another key in the
    autotune cache than the parent's."""


def _cache_key(autotuner: AutotuneCacheBase) -> str | None:
    """The stable hash of ``autotuner``'s key in the autotune cache, None
    where its search reads and writes no cache entry."""
    if (
        isinstance(autotuner, _UncachedAutotuneCache)
        or not autotuner._search_policy_allows_cache_io()
    ):
        return None
    return autotuner._get_cache_key().stable_hash()


@dataclasses.dataclass(frozen=True)
class _Search:
    """A search for the tuner process: of kernel ``name`` of the module that
    PyCodeCache loaded under ``key`` from ``path``, on the arguments and
    behind the prelude of ``behind`` kernel calls in file ``job``, on CUDA
    device ``device``, the GPU at PCI location ``pci``, in the parent's
    environment ``environ`` and under its default dtype ``default_dtype``, with
    the data fields ``settings`` of the parent's
    kernel's Settings, and marked ``followed`` where a kernel of its sequence
    runs right behind it (``followed_in_sequence``). In the parent the bound
    kernel's config space has the persistent caches' fingerprint
    ``config_space``, and its autotuner the key ``cache_key`` in the autotune
    cache (None for a search that keeps no entry)."""

    key: str
    path: str
    name: str
    job: str
    behind: int
    device: int
    pci: str
    environ: dict[str, str]
    default_dtype: torch.dtype
    settings: dict[str, object]
    config_space: str
    cache_key: str | None
    skip_cache: bool
    followed: bool
    kwargs: dict[str, object]


def _settings_data(settings: Settings) -> dict[str, object]:
    """The fields of ``settings`` that are data, no callables, and pickle:
    all but autotuner_fn in a generated kernel's."""
    data = {}
    for field in dataclasses.fields(settings):
        value = getattr(settings, field.name)
        if callable(value):
            continue
        try:
            pickle.dumps(value)
        except Exception:
            continue
        data[field.name] = value
    return data


def _config_space(bound_kernel: BoundKernel) -> str:
    """The fingerprint of ``bound_kernel``'s config space that its autotune
    cache key holds (``config_spec_hash``)."""
    return bound_kernel.config_spec.cache_fingerprint_hash(
        advanced_controls_files=bound_kernel.settings.autotune_search_acf or None
    )


def _pci_location(device: int) -> str:
    """The PCI location of CUDA device ``device``, as nvidia-smi writes it
    without the function (``00000000:06:00``)."""
    properties = torch.cuda.get_device_properties(device)
    return (
        f"{properties.pci_domain_id:08x}:{properties.pci_bus_id:02x}:"
        f"{properties.pci_device_id:02x}"
    )


@dataclasses.dataclass(frozen=True)
class _Found:
    config: Config


@dataclasses.dataclass(frozen=True)
class _Declined:
    """A search the tuner process cannot run for the parent: ``reason``."""

    reason: str


class _TunerTraceback(Exception):
    """The traceback of an exception in the tuner process, the cause of the
    exception raised here in its place."""

    def __str__(self) -> str:
        return str(self.args[0])


@dataclasses.dataclass(frozen=True)
class _Failed:
    """An exception of a search in the tuner process: pickled where it
    pickles, its type's name, message and traceback."""

    payload: bytes | None
    type_name: str
    message: str
    traceback: str

    @classmethod
    def capture(cls, error: Exception) -> _Failed:
        try:
            payload: bytes | None = pickle.dumps(error)
        except Exception:
            payload = None
        return cls(
            payload,
            type(error).__qualname__,
            str(error),
            "".join(
                traceback.format_exception(type(error), error, error.__traceback__)
            ),
        )

    def restore(self) -> Exception:
        error: object = None
        if self.payload is not None:
            with contextlib.suppress(Exception):
                error = pickle.loads(self.payload)
        if not isinstance(error, Exception):
            error = RuntimeError(f"{self.type_name}: {self.message}")
        elif str(error) != self.message:
            # An exception that formats its message from its constructor's
            # arguments formats it again when unpickling hands it the text:
            # it would read "bad config: bad config: ..." here. (Helion's
            # own keep their text: ``exc._FixedMessage.__reduce__``.)
            error.args = (self.message,)
        error.__cause__ = _TunerTraceback(self.traceback)
        return error


class _TunerProcess:
    """This process's tuner process, started by its first search and again
    by the first search after it exits."""

    def __init__(self) -> None:
        self.parent = os.getpid()
        self.lock = threading.Lock()
        self.popen: subprocess.Popen[bytes] | None = None
        self.connection: Connection | None = None

    def run(
        self,
        autotuner: AutotuneCacheBase,
        bound_kernel: BoundKernel,
        args: Sequence[object],
        kwargs: dict[str, object],
        device: torch.device,
        skip_cache: bool,
    ) -> Config:
        """The winner of the search of ``autotuner``, the autotuner of
        ``bound_kernel`` for ``args``, which the tuner process runs behind the
        active prelude (``timed_behind``)."""
        prelude = active_prelude()
        if prelude is None:
            prelude = BenchmarkPrelude((), tuple(args))
        directory = tempfile.mkdtemp(prefix="helion-tuner-")
        try:
            job = os.path.join(directory, "job.pt")
            try:
                prelude.save(job, search_args=args)
            except PreludeUnsupported as error:
                raise _CannotSend(str(error)) from error
            fn = bound_kernel.kernel.fn
            index = device.index
            assert index is not None
            search = _Search(
                # PyCodeCache's key, after which the tuner process names its
                # copy of the module as it is named here: the code generated
                # for a kernel that reads a module global imports that name.
                key=sys.modules[fn.__module__].key,
                path=fn.__code__.co_filename,
                name=bound_kernel.kernel.name,
                job=job,
                behind=len(prelude.steps),
                device=index,
                pci=_pci_location(index),
                # As this process has it now: a search here reads it (the
                # autotune cache's directory and HELION_SKIP_CACHE, the
                # temporary compile-cache directories of BoundKernel.autotune
                # around this call), not as it was when the tuner process
                # started.
                environ=dict(os.environ),
                default_dtype=torch.get_default_dtype(),
                # As the search here would read them: the kernel object's,
                # which code may have changed since the module was loaded, in
                # the backend's autotune, which may set defaults (CuTe's
                # budget).
                settings=_settings_data(bound_kernel.settings),
                config_space=_config_space(bound_kernel),
                cache_key=_cache_key(autotuner),
                skip_cache=skip_cache,
                # The mark of KernelSequence's harness, a context variable of
                # this process that the tuner process would not see.
                followed=is_followed_in_sequence(),
                kwargs=kwargs,
            )
            try:
                request = bytes(ForkingPickler.dumps(search))
            except Exception as error:
                raise _CannotSend(f"{type(error).__name__}: {error}") from error
            log.debug(
                "Searching %s in helion.inductor's tuner process on cuda:%d "
                "(the GPU at %s), behind %d kernel call(s)",
                search.name,
                search.device,
                search.pci,
                search.behind,
            )
            with self.lock:
                reply = self._request(request, search.name)
        finally:
            shutil.rmtree(directory, ignore_errors=True)
        if isinstance(reply, _Failed):
            raise reply.restore()
        if isinstance(reply, _Declined):
            raise _CannotSend(reply.reason)
        assert isinstance(reply, _Found)
        return reply.config

    def _request(self, request: bytes, name: str) -> object:
        # A tuner process that exited idle as the search was sent (status 0)
        # leaves it to the next one.
        for retry in (False, True):
            popen, connection = self._started()
            try:
                connection.send_bytes(request)
                while not connection.poll(1.0):
                    if popen.poll() is not None:
                        raise EOFError
                return connection.recv()
            except (EOFError, OSError):
                status = self._stop()
                if status == 0 and not retry:
                    continue
                raise RuntimeError(
                    f"helion.inductor's tuner process exited with status {status} "
                    f"while searching {name}"
                ) from None
            except BaseException:
                # An interrupt: nobody waits for the search any more.
                self._stop(kill=True)
                raise
        raise AssertionError("unreachable")

    def _started(self) -> tuple[subprocess.Popen[bytes], Connection]:
        if self.popen is not None and self.popen.poll() is None:
            assert self.connection is not None
            return self.popen, self.connection
        self._stop()
        parent, child = socket.socketpair()
        try:
            self.popen = subprocess.Popen(
                [sys.executable, "-m", "helion.inductor.tuner", str(child.fileno())],
                pass_fds=(child.fileno(),),
                # sys.path on PYTHONPATH, as Inductor's compile workers get it:
                # the tuner process imports this Helion and these modules.
                env=python_subprocess_env(),
            )
        except BaseException:
            parent.close()
            raise
        finally:
            child.close()
        self.connection = Connection(parent.detach())
        log.debug("Started helion.inductor's tuner process, pid %d", self.popen.pid)
        return self.popen, self.connection

    def _stop(self, *, kill: bool = False) -> int | None:
        """Close the connection, which ends the tuner process's wait for a
        search, and reap the process, killed at once (``kill``) or when it
        has not exited after _EXIT_SECONDS; its exit status, None without
        one."""
        if self.connection is not None:
            self.connection.close()
            self.connection = None
        popen, self.popen = self.popen, None
        if popen is None:
            return None
        if kill:
            popen.kill()
        try:
            return popen.wait(_EXIT_SECONDS)
        except subprocess.TimeoutExpired:
            popen.kill()
            return popen.wait()


_lock = threading.Lock()
_process: _TunerProcess | None = None


def _tuner_process() -> _TunerProcess:
    """This process's tuner process (a fork's own, not its parent's)."""
    global _process
    with _lock:
        if _process is None or _process.parent != os.getpid():
            _process = _TunerProcess()
        return _process


def serve(fd: int) -> None:
    """The tuner process: run the searches its parent sends on the
    connection ``fd`` until the parent closes it or dies, _IDLE_SECONDS
    pass without one, or a search leaves no usable CUDA context."""
    global _in_tuner
    _in_tuner = True
    _set_pdeathsig()
    connection = Connection(fd)
    while connection.poll(_IDLE_SECONDS):
        try:
            search = connection.recv()
        except EOFError:
            return
        except Exception as error:
            # A search that pickles in the parent but does not load here: a
            # value of a class of the parent's main module (the user's
            # script, not this process's main) among its settings or kwargs.
            connection.send(
                _Declined(
                    "it does not load in the tuner process "
                    f"({type(error).__name__}: {error})"
                )
            )
            continue
        assert isinstance(search, _Search)
        reply = _reply(search)
        gc.collect()
        is_usable = True
        try:
            # A launch may have ended this process's CUDA context (a check in the
            # kernel that failed), which the next use of it reports.
            torch.cuda.synchronize()
            # The memory of the search's copies goes back to the GPU, for the
            # parent, which runs the kernel next: this process's allocator would
            # keep it until the next search.
            torch.cuda.empty_cache()
        except Exception as error:
            is_usable = False
            if not isinstance(reply, _Failed):
                reply = _Failed.capture(error)
        try:
            connection.send(reply)
        except OSError:
            # (the parent is gone)
            return
        if not is_usable:
            return


def _reply(search: _Search) -> _Found | _Declined | _Failed:
    """The reply to ``search``, which runs in the parent's environment and under
    its default dtype."""
    saved, default_dtype = dict(os.environ), torch.get_default_dtype()
    os.environ.clear()
    os.environ.update(search.environ)
    torch.set_default_dtype(search.default_dtype)
    try:
        try:
            return _search(search)
        except PreludeRefused:
            raise
        except Exception as error:
            if search.behind and _baseline_failure_is_oom(error):
                # This process holds copies of both calls' arguments. Alone, the
                # kernel needs its own only.
                raise PreludeRefused(
                    "the search ran out of GPU memory with copies of the arguments "
                    "of this kernel and of the call before it"
                ) from error
            raise
    except Exception as error:
        return _Failed.capture(error)
    finally:
        torch.set_default_dtype(default_dtype)
        os.environ.clear()
        os.environ.update(saved)


def _search(search: _Search) -> _Found | _Declined:
    """The winner of ``search``, as the parent's BoundKernel.autotune would
    find it, in the parent's environment (module docstring)."""
    torch.cuda.set_device(search.device)
    # The two processes number the GPUs alike unless the parent changed
    # CUDA_VISIBLE_DEVICES after it started using CUDA, which only the tuner
    # process would follow: its cuda:1 would be another GPU.
    pci = _pci_location(search.device)
    if pci != search.pci:
        raise RuntimeError(
            f"cuda:{search.device} is the GPU at {pci} in helion.inductor's "
            f"tuner process and the one at {search.pci} in the process it "
            "searches for, which changed CUDA_VISIBLE_DEVICES after it started "
            "using CUDA"
        )
    kernel = getattr(PyCodeCache.load_by_key_path(search.key, search.path), search.name)
    # The kernel's settings here are the decorator's in the environment of
    # this process's first load of the module; the search runs with the
    # parent's, on a copy that the kernel holds for the search only (its
    # module stays loaded here for later searches), and on a binding made
    # for it (the finally's reset: a binding keeps the Settings it was made
    # with, CompileEnvironment.settings, which code generation reads). Only
    # the fields that differ are assigned: an assignment of a CuTe
    # structural setting is an explicit request, as it was in the parent.
    settings = copy.copy(kernel.settings)
    for name, value in search.settings.items():
        if getattr(settings, name) != value:
            setattr(settings, name, value)
    prelude, args = read_prelude_and_args(search.job)
    log.debug(
        "Searching %s on cuda:%d (the GPU at %s), behind %d kernel call(s), in pid %d",
        search.name,
        search.device,
        pci,
        len(prelude.steps),
        os.getpid(),
    )
    own_settings, kernel.settings = kernel.settings, settings
    token = _parent_cache_key.set(search.cache_key)
    try:
        with timed_behind(prelude), followed_in_sequence(search.followed):
            bound_kernel = kernel.bind(args)
            # The config space can depend on the GPU that was current where
            # it was built (KNOWN_GAPS.md,
            # grid-floors-use-the-current-gpu), here the
            # kernel's, in the parent maybe another: a winner from another
            # space might be no config of the parent's.
            if _config_space(bound_kernel) != search.config_space:
                return _Declined(
                    "its config space in the tuner process differs from the one "
                    "it has here, built for another current GPU"
                )
            # As BoundKernel.autotune searches in the parent: in the
            # temporary compile-cache directories of the candidates, with the
            # backend's search defaults (CuTe's budget for efforts other than
            # "full"; its search at "quick" effort, the effort of these
            # kernels unless the config says another, which
            # default_autotuner_fn asks the backend for here as in the
            # parent, under the same mark: LFBOTreeSearch for a kernel that
            # another runs right behind, else HeuristicSearch), by the hook,
            # which is default_autotuner_fn's autotuner here, its key the
            # parent's (_KeyMismatch). Its cache layer writes the winner's
            # entry; the parent compiles the winner.
            ephemeral = bound_kernel.env.backend.make_ephemeral_cache()
            with ephemeral if ephemeral is not None else contextlib.nullcontext():
                config = bound_kernel.env.backend.autotune(
                    bound_kernel, args, force=search.skip_cache, **search.kwargs
                )
    except StructuralPolicyError as error:
        # The kernel loaded here took a CuTe structural policy (one its
        # environment here allows, which the parent's did not) that the
        # parent's structural settings contradict: binding refuses them.
        return _Declined(
            "its kernel in the tuner process cannot take the settings it has "
            f"here ({error})"
        )
    except _KeyMismatch:
        # A search here that differs from the parent's in what its key holds
        # (something this process derives otherwise): its winner would be
        # cached under a key the parent never reads.
        return _Declined(
            "its autotune cache key in the tuner process differs from the one "
            "it has here"
        )
    finally:
        _parent_cache_key.reset(token)
        kernel.settings = own_settings
        kernel.reset()
        # The temporary modules of the prelude's functions, and the device
        # code they loaded.
        for step in prelude.steps:
            _unload_compiled_fn(step.fn)
    return _Found(config)
