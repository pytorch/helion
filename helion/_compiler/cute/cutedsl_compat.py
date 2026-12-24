"""Compatibility probes for the installed CuTe DSL and CUDA toolchain.

Role: analysis (environment facts).  ``check_cute_backend_requirements``
raises ``CuteBackendUnavailable`` when the backend cannot run (missing or old
``nvidia-cutlass-dsl``, missing tvm-ffi, CUDA < 13); ``installed_cute_dsl_version``
and the ``*_supported`` predicates (``cp_async_supported``,
``readonly_packet_load_supported``, ``fixed_l2_evict_last_store_policy_supported``,
``hinted_cp_async_available``) gate emitter choices on the version and the
target; ``emit_pipeline_advance`` / ``emit_producer_tail_tma_umma`` spell DSL
calls whose names changed between versions.  Listed in
``runtime/cute/source_dependencies._COMMON_DEPENDENCIES``: an edit here changes
every kernel's disk-cache key, not its render.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
from functools import lru_cache
import importlib.metadata
import logging
import subprocess
from typing import TYPE_CHECKING

from packaging.version import InvalidVersion
from packaging.version import Version

if TYPE_CHECKING:
    import torch

log = logging.getLogger(__name__)

# The cute backend hard-requires the CuTe DSL 4.8.1 API generation, the
# apache-tvm-ffi package, and CUDA >= 13. ``check_cute_backend_requirements``
# (wired through ``CuteBackend.validate_environment``) enforces this up front so
# the rest of the backend can assume the modern APIs unconditionally rather than
# carry per-build compatibility shims and inline workarounds.
CUTE_MIN_CUDA_VERSION = "13"
# Central validated CuTe compatibility generation. A bump must revalidate the
# raw tcgen05 runtime-N PTX fallback in ``cute_mma`` alongside the typed APIs;
# the pin-consistency test makes every checked-in DSL upgrade pass this line.
CUTE_VALIDATED_VERSION = Version("4.8.1")
CUTE_MIN_VERSION = CUTE_VALIDATED_VERSION
CUTE_TCGEN05_RUNTIME_N_PTX_VALIDATED_VERSION = CUTE_VALIDATED_VERSION
L2_EVICT_LAST_STORE_ABI_VERSION = 1
# Minimum CUDA driver whose PTX JIT accepts static ``.shared`` arrays > 48 KiB.
CUTE_DYNAMIC_SMEM_MIN_STATIC_DRIVER_VERSION = (13, 3)


@lru_cache(maxsize=1)
def cuda_driver_version() -> tuple[int, int] | None:
    """Return the installed CUDA driver ``(major, minor)`` via
    ``cuDriverGetVersion`` without creating a CUDA context, or ``None``."""
    for lib_name in ("libcuda.so.1", "libcuda.so", "nvcuda.dll"):
        try:
            libcuda = ctypes.CDLL(lib_name)
        except OSError:
            continue
        try:
            get_version = libcuda.cuDriverGetVersion
        except AttributeError:
            continue
        get_version.argtypes = [ctypes.POINTER(ctypes.c_int)]
        get_version.restype = ctypes.c_int
        version = ctypes.c_int(0)
        rc = get_version(ctypes.byref(version))
        if rc == 0 and version.value > 0:
            return (version.value // 1000, (version.value % 1000) // 10)
    return None


def requires_dynamic_tcgen05_smem(device: torch.device) -> bool:
    """Whether tcgen05 shared-memory allocations must use ``SmemAllocator``.

    Static ``cute.arch.alloc_smem`` allocations exceeding 48 KiB (``0xc000``)
    fail PTX JIT on CUDA <= 13.2 drivers even on SM100 targets with 227 KiB
    opt-in dynamic shared memory. Returns ``False`` for non-CUDA targets (such
    as offline CPU codegen) and for drivers >= 13.3.
    """
    if device.type != "cuda":
        return False
    driver_version = cuda_driver_version()
    return (
        driver_version is not None
        and driver_version < CUTE_DYNAMIC_SMEM_MIN_STATIC_DRIVER_VERSION
    )


def cp_async_supported(
    target_device_capability: tuple[int, int] | None,
) -> bool:
    """Whether the target can execute PTX ``cp.async`` instructions."""

    return target_device_capability is not None and target_device_capability >= (8, 0)


def fixed_l2_evict_last_store_policy_supported(
    target_device_capability: tuple[int, int] | None,
    cuda_version: str | None,
) -> bool:
    """Whether the validated opaque store-policy descriptor is safe to emit.

    The descriptor was obtained from CUDA 13 for SM103.  Keep this probe free
    of CuTe imports so config normalization can use it before backend setup.
    """

    return target_device_capability == (10, 3) and bool(
        cuda_version and cuda_version.split(".", 1)[0] == "13"
    )


def readonly_packet_load_supported(
    target_device_capability: tuple[int, int] | None,
    cuda_version: str | None,
) -> bool:
    """Whether the ``nc_l2_first`` packet loads are legal for this target.

    PTX 256-bit ``ld.global.v8.b32`` loads need SM100+ and CUDA 13 or newer.
    """
    major = cuda_version.split(".", 1)[0] if cuda_version else ""
    return (
        target_device_capability is not None
        and target_device_capability >= (10, 0)
        and major.isdigit()
        and int(major) >= 13
    )


@dataclass(frozen=True)
class _CuteDSLVersionProbe:
    version: Version | None = None
    missing: bool = False
    invalid: str | None = None


@lru_cache(maxsize=1)
def _installed_cute_dsl_version() -> _CuteDSLVersionProbe:
    """Probe and cache the installed DSL version, including failure states."""
    try:
        return _CuteDSLVersionProbe(
            version=Version(importlib.metadata.version("nvidia-cutlass-dsl"))
        )
    except importlib.metadata.PackageNotFoundError:
        return _CuteDSLVersionProbe(missing=True)
    except InvalidVersion as error:
        return _CuteDSLVersionProbe(invalid=str(error))


def installed_cute_dsl_version() -> Version | None:
    """The installed ``nvidia-cutlass-dsl`` version; None when missing or invalid."""
    return _installed_cute_dsl_version().version


def tcgen05_runtime_n_ptx_compatible() -> bool:
    """Whether the installed DSL matches the raw runtime-N PTX validation."""

    installed = _installed_cute_dsl_version().version
    if installed is None:
        return False
    return installed == CUTE_TCGEN05_RUNTIME_N_PTX_VALIDATED_VERSION


@lru_cache(maxsize=1)
def warn_tcgen05_runtime_n_ptx_fallback() -> None:
    """Warn once when a grouped worklist needs the newer-DSL fallback.

    This is intentionally separate from the side-effect-free compatibility
    probe. Callers invoke the warning only after proving a grouped N,M worklist
    candidate or selecting its explicit runtime-direct codegen path.
    """

    installed = _installed_cute_dsl_version().version
    if installed is None:
        return
    if installed > CUTE_TCGEN05_RUNTIME_N_PTX_VALIDATED_VERSION:
        log.warning(
            "Installed nvidia-cutlass-dsl %s is newer than the exact %s version "
            "validated for grouped tcgen05 runtime-N PTX. Grouped runtime-N "
            "compiler seeds and promoted defaults are disabled; explicit "
            "runtime-direct worklist configs fall back to typed static-width "
            "MMA, including for ragged source-M tails. Use %s for the validated "
            "narrow runtime-N path.",
            installed,
            CUTE_TCGEN05_RUNTIME_N_PTX_VALIDATED_VERSION,
            CUTE_TCGEN05_RUNTIME_N_PTX_VALIDATED_VERSION,
        )


@lru_cache(maxsize=1)
def _cute_backend_requirement_error() -> str | None:
    """Return why the cute backend cannot run here, or ``None`` if it can.

    Cached because the answer is fixed for the lifetime of the process.
    """
    probe = _installed_cute_dsl_version()
    installed_version = probe.version
    if probe.missing:
        return (
            "the CuTe DSL is not installed "
            f"(need nvidia-cutlass-dsl >= {CUTE_MIN_VERSION})"
        )
    if probe.invalid is not None:
        return (
            "the installed CuTe DSL version is invalid "
            f"(need >= {CUTE_MIN_VERSION}): {probe.invalid}"
        )
    assert installed_version is not None
    if installed_version < CUTE_MIN_VERSION:
        return (
            "the installed CuTe DSL is too old "
            f"(need >= {CUTE_MIN_VERSION}, found {installed_version})"
        )

    try:
        import cutlass.cute as cute  # noqa: F401
    except ImportError as e:
        return (
            "the CuTe DSL is not importable "
            f"(need nvidia-cutlass-dsl >= {CUTE_MIN_VERSION}): {e}"
        )

    try:
        import tvm_ffi  # noqa: F401
    except ImportError:
        return (
            "the apache-tvm-ffi package is required by the cute backend "
            "(install it via `pip install apache-tvm-ffi`)"
        )

    from ..._compat import requires_cuda_version

    if not requires_cuda_version(CUTE_MIN_CUDA_VERSION):
        import torch

        return (
            f"the cute backend requires CUDA >= {CUTE_MIN_CUDA_VERSION}, "
            f"but torch.version.cuda is {torch.version.cuda!r}"
        )
    return None


def check_cute_backend_requirements() -> None:
    """Raise :class:`helion.exc.CuteBackendUnavailable` if the cute backend
    cannot run in the current environment (missing/old CuTe DSL, missing
    tvm-ffi, or CUDA < 13)."""
    reason = _cute_backend_requirement_error()
    if reason is not None:
        from ... import exc

        raise exc.CuteBackendUnavailable(reason)


def emit_pipeline_advance(state_expr: str, *, indent: str = "") -> str:
    """Emit code equivalent to ``<state_expr>.advance()``.

    The leading ``indent`` is applied so the caller can splice the returned
    string into an existing block without further reflowing.
    """
    return f"{indent}{state_expr}.advance()"


def emit_producer_tail_tma_umma(
    pipeline_expr: str,
    state_expr: str,
    *,
    indent: str = "",
) -> str:
    """Emit ``<pipeline>.producer_tail(<state>)`` for a ``PipelineTmaUmma``
    (sm100 TMA->UMMA) pipeline."""
    return f"{indent}{pipeline_expr}.producer_tail({state_expr})"


@lru_cache(maxsize=1)
def _nvdisasm_binary() -> str | None:
    """The ``nvdisasm`` binary installed here: the one the
    ``nvidia-cuda-nvdisasm`` wheel ships (installed by Helion's cute extra
    and installer through the DSL libraries' SASS extra), else one on ``PATH`` or under
    ``CUDA_HOME``; None when there is none."""
    import os
    import shutil

    try:
        dist = importlib.metadata.distribution("nvidia-cuda-nvdisasm")
    except importlib.metadata.PackageNotFoundError:
        dist = None
    if dist is not None and dist.files is not None:
        for entry in dist.files:
            if entry.name == "nvdisasm":
                path = str(dist.locate_file(entry))
                if os.path.isfile(path):
                    return path
    found = shutil.which("nvdisasm")
    if found is not None:
        return found
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home:
        candidate = os.path.join(cuda_home, "bin", "nvdisasm")
        if os.path.isfile(candidate):
            return candidate
    return None


# Seconds ``nvdisasm --version`` may take (it answers in milliseconds).
_NVDISASM_PROBE_TIMEOUT_S = 30


@lru_cache(maxsize=1)
def nvdisasm_unusable_reason() -> str | None:
    """Why the SASS checks have no disassembler here (None: they have one).

    An installed binary counts only if it runs: the aarch64 build of the CUDA
    13 wheel's ``nvidia/cu13/bin/nvdisasm`` dies at startup on the GB300
    hosts, whatever it is asked,

        $ .../site-packages/nvidia/cu13/bin/nvdisasm --version
        Segmentation fault                       # exit status 139

    and with it taken for a disassembler, every hinted kernel was refused at
    its launch instead of rendering plain (``hinted_cp_async_available``):

        CuteSassCheckFailed: The SASS check hinted_cp_async refused kernel
        '_helion__head_sum_logits_batched': could not disassemble: nvdisasm
        failed (-11)
    """
    tool = _nvdisasm_binary()
    if tool is None:
        return "no nvdisasm binary"
    try:
        # (bounded: the probe runs on the compile path, the normalizer's and
        # the seeds', where a disassembler that hangs would hang every
        # compile that reaches mma_dag)
        result = subprocess.run(
            [tool, "--version"],
            capture_output=True,
            check=False,
            timeout=_NVDISASM_PROBE_TIMEOUT_S,
        )
    except OSError as error:
        return f"{tool} does not start: {error}"
    except subprocess.TimeoutExpired:
        return f"{tool} --version does not answer within {_NVDISASM_PROBE_TIMEOUT_S} s"
    if result.returncode != 0:
        return f"{tool} --version exits with status {result.returncode}"
    return None


def nvdisasm_path() -> str | None:
    """The ``nvdisasm`` binary the SASS checks disassemble with
    (``_nvdisasm_binary``), or None when there is none or it does not run
    (``nvdisasm_unusable_reason``)."""
    if nvdisasm_unusable_reason() is not None:
        return None
    return _nvdisasm_binary()


def hinted_cp_async_available() -> bool:
    """Whether the mma_dag emitter may hint its staged operand packets
    (``cp.async.cg.shared.global.L2::cache_hint``).

    The DSL's assembler has misencoded that form (``sass_check.py``), so the
    launcher verifies every hinted kernel's SASS before it runs; without a
    disassembler nothing can be verified and the packets stay plain (the
    normalizer pins every ``load_eviction_policies`` slot to "").
    """
    return nvdisasm_path() is not None
