"""Binds and compiles of rendered CuTe kernels without a device.

``compile_offline`` compiles a render of a kernel bound on CPU the way a
launch does, through the launcher's own compile function and the CuTe DSL's
assembler, and returns the PTX the assembler was given and the SASS it
produced: no CUDA context is created. ``compile_sm120_offline`` binds,
renders and compiles a kernel the same way for the modelled RTX 5090
(sm_120a), whose launch may hold several kernels (an SM120 plan's
preparation and its GEMM), and ``compile_entry_sm120_offline`` a hand-built
host entry. ``partition_bound`` is the paged attention partition fixture's
kernel bound for the modelled device, which the CPU tests of the paired
schedule's options render and compile.
``offline_cubins`` compiles every launch of a generated module for a named
architecture, under the render target of the device it was generated for,
and returns the cubins themselves: a test reads what ptxas emitted for a
kernel no local device runs (``sass_check.disassemble``,
``cute_sass.cubin_frame_sizes``).
"""

from __future__ import annotations

import dataclasses
import functools
import math
from pathlib import Path
import re
import struct
import tempfile
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

# pyrefly: ignore [missing-import]
import cuda.bindings.driver as cuda
from cutlass.base_dsl.compiler import DumpDir
from cutlass.base_dsl.compiler import KeepPTX
import cutlass.cute as cute
from cutlass.cutlass_dsl import CuTeDSL

from . import cpu_render_target
from .cute_codegen import cpu_bind
from .cute_codegen import cpu_target
from .cute_codegen import forbid_cuda_work
from .cute_codegen import load_generated_module
from .cute_paged_partition import partition_attention_args
from .cute_paged_partition import partition_attention_kernel
from .cute_sm120 import SM120_NUM_SM
from .cute_sm120 import sm120_render_target
import helion
from helion.runtime.cute import launcher
from helion.runtime.cute import sass_check
from helion.runtime.cute.compile_cache import compile_with_options
from helion.runtime.cute.compile_cache import merge_default_compile_options

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from contextlib import AbstractContextManager

    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

# The host launch function is named after a hash of the wrapper's source.
_LAUNCH_NAME = re.compile(r"_helion_cute_launch_[0-9a-f]{64}")
_PTX_SETMAXNREG = re.compile(r"setmaxnreg\.(inc|dec)\.sync\.aligned\.u32\s+(\d+);")


@dataclasses.dataclass(frozen=True)
class OfflineKernel:
    """What one offline compile was given and what it produced."""

    source: str
    # The PTX handed to the assembler, the host launch name masked.
    ptx: str
    # Threads of the CTA the recorded launch asks for.
    threads: int
    # Registers per thread the assembler has the kernel launch with.
    launch_registers: int
    # ``nvdisasm -c`` of the cubin, or None without the disassembler.
    sass: str | None
    # The assembler the cubin names (``sass_check.assembler``): the CuTe
    # DSL's embedded ptxas, or None where the cubin names none.
    assembler: str | None

    def ptx_quotas(self) -> list[tuple[str, int]]:
        """``setmaxnreg`` directions and counts in program order."""
        return [(kind, int(count)) for kind, count in _PTX_SETMAXNREG.findall(self.ptx)]


def cubin_launch_registers(cubin: bytes) -> list[int]:
    """Registers per thread each kernel of ``cubin`` launches with: the
    ``EIATTR_REGCOUNT`` entries of its ``.nv.info`` section (what
    ``cuobjdump --dump-resource-usage`` prints as ``REG``)."""
    section_table = struct.unpack_from("<Q", cubin, 0x28)[0]
    entry_size, entries, names_index = struct.unpack_from("<HHH", cubin, 0x3A)

    def section(index: int) -> tuple[int, int, int]:
        name, _kind, _flags, _address, offset, size = struct.unpack_from(
            "<IIQQQQ", cubin, section_table + index * entry_size
        )
        return name, offset, size

    _, names, _ = section(names_index)
    counts = []
    for index in range(entries):
        name, offset, size = section(index)
        if cubin[names + name : cubin.index(b"\0", names + name)] != b".nv.info":
            continue
        position = offset
        while position < offset + size:
            form, attribute, value = struct.unpack_from("<BBH", cubin, position)
            position += 4
            if form == 4:  # A value of ``value`` bytes follows the entry.
                if attribute == 0x2F:  # Register count: symbol index, count.
                    counts.append(struct.unpack_from("<II", cubin, position)[1])
                position += value
    return counts


class _OfflineCompile:
    """``cute.compile`` as the launcher's compile function indexes it: the
    option objects that function chose, plus the PTX dump, compiled without
    the DSL's JIT engine or cache."""

    def __init__(self, compile_callable: object, dump_dir: Path) -> None:
        self._compile = cast("Any", compile_callable)
        self._dump_dir = dump_dir

    def __getitem__(self, options: tuple[object, ...]) -> Callable[..., object]:
        kept = self._compile[(*options, KeepPTX(True), DumpDir(str(self._dump_dir)))]
        return functools.partial(kept, no_jit_engine=True, no_cache=True)


def _compile_launch(
    bound: BoundKernel[object],
    args: tuple[object, ...],
    source: str,
    dump_dir: Path,
    *,
    render: Callable[[], AbstractContextManager[None]],
    assemble: Callable[[], AbstractContextManager[None]],
    num_sm: int,
) -> tuple[Any, str, tuple[int, int, int]]:
    """The one launch ``source``'s host code makes for ``args`` (run under
    ``render``) compiled the way the launcher compiles it, under ``assemble``
    (the SDK's target) for a device of ``num_sm`` SMs: (the compiled function,
    the PTX the assembler was given with the host launch name masked, the
    launch's block)."""
    dump_dir.mkdir(parents=True, exist_ok=True)
    path = dump_dir / "kernel.py"
    path.write_text(source)
    calls: list[tuple[object, tuple[int, ...], tuple[object, ...], dict]] = []

    def record(
        entry: object, grid: tuple[int, ...], *launch_args: object, **kwargs: object
    ) -> None:
        calls.append((entry, grid, launch_args, kwargs))

    with render():
        module = load_generated_module(path)
        getattr(module, bound.kernel.name)(*args, _launcher=record)
    ((entry, grid, launch_args, kwargs),) = calls
    block = cast("tuple[int, int, int]", kwargs.pop("block"))
    compile_options = cast("str | None", kwargs.pop("cute_compile_options", None))
    assert not kwargs, kwargs
    grid3 = cast("tuple[int, int, int]", tuple(int(g) for g in (*grid, 1, 1)[:3]))
    # The wrapper is compiled, never called: CPU addresses stand in for the ABI.
    with patch.object(launcher, "_validate_cute_launcher_tensor", lambda tensor: None):
        built = launcher._build_cute_schema_and_args(entry, tuple(launch_args), grid3)
    wrapper = launcher._create_cute_wrapper(
        entry, built.schema, block, num_sm=num_sm, device=None
    )
    with (
        assemble(),
        patch.object(cute, "compile", _OfflineCompile(cute.compile, dump_dir)),
    ):
        compiled = cast(
            "Any",
            compile_with_options(
                wrapper, (*built.launch_args, cuda.CUstream(0)), compile_options
            ),
        )
    (ptx_path,) = dump_dir.glob("*.ptx")
    ptx = _LAUNCH_NAME.sub("_helion_cute_launch", ptx_path.read_text())
    return compiled, ptx, block


def compile_offline(
    bound: BoundKernel[object],
    args: tuple[object, ...],
    source: str,
    dump_dir: Path,
) -> OfflineKernel:
    """Compile ``source`` (a render of ``bound``) the way a launch does,
    without a device: the launcher's own wrapper for the recorded launch,
    through the launcher's compile function (``compile_with_options``) and so
    under its options, the FFI bridge and its division. The DSL's own
    defaults assemble another kernel."""
    compiled, ptx, block = _compile_launch(
        bound,
        args,
        source,
        dump_dir,
        render=lambda: cpu_render_target(fake_device_sm_count=148, forbid_native=False),
        assemble=lambda: cpu_target(forbid_native=False),
        num_sm=148,
    )
    (cubin,) = sass_check._cubin_blobs(compiled.ir_module)
    (launch_registers,) = cubin_launch_registers(cubin)
    sass = None
    if sass_check.cutedsl_compat.nvdisasm_path() is not None:
        sass = sass_check.disassemble(cubin)
    return OfflineKernel(
        source,
        ptx,
        math.prod(block),
        launch_registers,
        sass,
        sass_check.assembler(cubin),
    )


@dataclasses.dataclass(frozen=True)
class OfflineModule:
    """What the offline compile of a launch whose module holds several
    kernels produced (an SM120 plan's preparation kernels and its GEMM)."""

    source: str
    # The PTX handed to the assembler, the host launch name masked.
    ptx: str
    # The static shared memory ptxas allocated, per kernel of the cubin (its
    # ``.nv.shared.<kernel>`` section): what a launch of the kernel needs.
    shared_bytes: dict[str, int]

    def instructions(self, prefix: str) -> set[str]:
        """The distinct PTX instructions (opcode and modifiers) starting with
        ``prefix``, e.g. ``"mma.sync"``, inline assembly's included."""
        return set(
            re.findall(
                rf"(?:^|[{{;]) *\t*(?:@!?%\w+\s+)?({re.escape(prefix)}[^\s;]*)",
                self.ptx,
                re.MULTILINE,
            )
        )


def cubin_shared_bytes(cubin: bytes) -> dict[str, int]:
    """The static shared memory of each kernel of ``cubin``, by name: the
    sizes of its ``.nv.shared.<kernel>`` sections (a kernel without static
    shared memory has none)."""
    section_table = struct.unpack_from("<Q", cubin, 0x28)[0]
    entry_size, entries, names_index = struct.unpack_from("<HHH", cubin, 0x3A)
    names = struct.unpack_from(
        "<Q", cubin, section_table + names_index * entry_size + 24
    )[0]
    prefix = b".nv.shared."
    found = {}
    for index in range(entries):
        name, _kind, _flags, _address, _offset, size = struct.unpack_from(
            "<IIQQQQ", cubin, section_table + index * entry_size
        )
        label = cubin[names + name : cubin.index(b"\0", names + name)]
        if label.startswith(prefix) and not label.startswith(prefix + b"reserved."):
            found[label[len(prefix) :].decode()] = size
    return found


def compile_sm120_offline(
    kernel: Kernel[object], args: tuple[object, ...], **config: object
) -> OfflineModule:
    """Bind ``kernel`` for the modelled RTX 5090 (``cute_sm120.sm120_render_target``),
    render it under its own config (or the default one) updated by ``config``, and
    compile the launch for sm_120a the way a launch on that device does
    (``compile_offline``'s path): an SM120 plan's host entry, its preparation
    kernels and its GEMM or attention kernel, through NVVM and ptxas, without
    a device. ptxas rejects a kernel that needs more shared memory than an
    SM120 CTA has (99 KiB)."""
    with sm120_render_target():
        bound = kernel._bind_isolated(args)
        base = (
            kernel.configs[0] if kernel.configs else bound.config_spec.default_config()
        )
        source = bound.to_code(helion.Config.from_dict(base.config | config))
    with tempfile.TemporaryDirectory() as dump_dir:
        compiled, ptx, _block = _compile_launch(
            bound,
            args,
            source,
            Path(dump_dir),
            render=lambda: sm120_render_target(forbid_native=False),
            assemble=lambda: sm120_render_target(forbid_native=False),
            num_sm=SM120_NUM_SM,
        )
    (cubin,) = sass_check._cubin_blobs(compiled.ir_module)
    return OfflineModule(source, ptx, cubin_shared_bytes(cubin))


def compile_entry_sm120_offline(entry: object, *args: object) -> OfflineModule:
    """``cute.compile`` of a hand-built ``@cute.jit`` entry for sm_120a, without
    a device or the DSL's JIT engine and cache; ``args`` are its arguments
    (pointers at any address stand in for the ABI)."""
    with (
        tempfile.TemporaryDirectory() as dump_dir,
        sm120_render_target(forbid_native=False),
    ):
        compiled = cast("Any", cute.compile)[(KeepPTX(True), DumpDir(dump_dir))](
            entry, *args, no_jit_engine=True, no_cache=True
        )
        (ptx_path,) = Path(dump_dir).glob("*.ptx")
        ptx = ptx_path.read_text()
    (cubin,) = sass_check._cubin_blobs(compiled.ir_module)
    return OfflineModule("", ptx, cubin_shared_bytes(cubin))


# The partition fixture's units in ``partition_bound``: seventeen head pairs.
# On the modelled 148 SMs a persistent launch runs one CTA per unit.
PARTITION_UNITS = 17


@functools.cache
def partition_bound() -> tuple[BoundKernel[object], tuple[object, ...]]:
    """The partition fixture's kernel bound on CPU for the modelled device."""
    args = partition_attention_args(units=PARTITION_UNITS)
    with cpu_render_target(fake_device_sm_count=148, num_sm=148):
        bound = cpu_bind(
            cast("Kernel[object]", partition_attention_kernel()), args, num_sm=148
        )
    return bound, args


def offline_cubins(
    source: Path,
    entry: str,
    args: Sequence[object],
    *,
    target: Callable[..., AbstractContextManager[None]],
    arch: str,
    num_sm: int,
) -> list[bytes]:
    """The cubins of every kernel ``entry(*args)`` of the module ``source``
    launches, compiled for ``arch`` without a JIT engine or a CUDA context.

    ``target(forbid_native=...)`` is the CPU render target the source was
    generated under (``cpu_render_target`` and its facts); it must not be
    active already, since an enclosing one forbids the compile.  ``args`` are
    the CPU operands the kernel was bound with.
    """
    module = load_generated_module(source)
    launches: list[
        tuple[object, tuple[int, ...], tuple[object, ...], tuple[int, ...], str | None]
    ] = []

    def record(
        kernel: object,
        grid: tuple[int, ...],
        *tensors: object,
        block: tuple[int, ...],
        cute_compile_options: str | None = None,
    ) -> None:
        launches.append((kernel, grid, tensors, block, cute_compile_options))

    with target():
        getattr(module, entry)(*args, _launcher=record)

    compile_ = cute.compile

    class Offline:
        def __getitem__(self, options: object) -> Callable[..., object]:
            return lambda function, *values: compile_[options](
                function, *values, no_jit_engine=True, no_cache=True
            )

    cubins: list[bytes] = []
    for kernel, grid, tensors, block, options in launches:
        grid3 = cast("tuple[int, int, int]", (*grid, *(1,) * (3 - len(grid))))
        block3 = cast("tuple[int, int, int]", (*block, *(1,) * (3 - len(block))))
        with (
            target(forbid_native=False),
            patch("helion._compat._supports_tensor_descriptor", return_value=True),
            patch.object(CuTeDSL._get_dsl().envar, "_arch", arch),
        ):
            pack = launcher._build_cute_schema_and_args(
                kernel,
                tensors,
                grid3,
                signature=launcher._cute_arg_signature(kernel, tensors, validate=False),
            )
            wrapper = launcher._create_cute_wrapper(
                kernel, pack.schema, block3, num_sm=num_sm
            )
            with (
                forbid_cuda_work(forbid_native=False),
                patch.object(cute, "compile", Offline()),
            ):
                executable = compile_with_options(
                    wrapper,
                    (*pack.launch_args, cuda.CUstream(0)),
                    merge_default_compile_options(options),
                )
        cubins.extend(sass_check._cubin_blobs(cast("Any", executable).ir_module))
    return cubins
