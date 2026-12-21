"""The SASS of the kernel a compiled CuTe host function launches.

For tests that read the instructions ptxas emitted
(``test/test_cute_exact_division.py``'s load and MUFU.EX2 counts,
``test/test_cute_mma_dag.py``'s hinted-decode checks).  The SASS checker
itself (``helion.runtime.cute.sass_check``) enters the disk-cache key of every
kernel that declares a check, so these test-only readers live here.
"""

from __future__ import annotations

import struct
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch

from cutlass.base_dsl import env_manager as cute_dsl_env
from cutlass.base_dsl.common import DSLUserCodeError
import pytest

from .._compiler.cute import cutedsl_compat
from ..runtime.cute import sass_check

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator


def cute_launcher_cubins(compiled: Callable[..., object]) -> list[bytes]:
    """The cubins of the kernel the host function ``compiled`` launches.

    ``compiled`` is ``BoundKernel.compile_config``'s host function, called at
    least once.  Its kernel is ``_helion_<name>`` in its globals (as
    ``CuteBackend._compiled_kernels`` finds it), with one compiled launcher.
    """
    name = compiled.__name__  # pyrefly: ignore[missing-attribute]
    kernel = compiled.__globals__[f"_helion_{name}"]  # pyrefly: ignore[missing-attribute]
    (launcher,) = kernel._helion_cute_compiled_launchers.values()
    return sass_check._cubin_blobs(launcher._compiled.ir_module)


def skip_unless_nvdisasm_runs() -> None:
    """Skip a test that reads SASS on a host where no installed ``nvdisasm``
    runs and is recent enough (``cutedsl_compat.nvdisasm_unusable_reason``:
    the aarch64 wheel's binary on the GB300 hosts dies at startup, and a host
    may have no other, or only one older than CUDA 13).  For SASS that the
    SASS checks' disassembler writes (``sass_check.disassemble``,
    ``cute_launcher_sass``); SASS the DSL dumps is
    ``skip_unless_cute_dsl_dumps_sass``'s."""
    reason = cutedsl_compat.nvdisasm_unusable_reason()
    if reason is not None:
        raise unittest.SkipTest(f"nvdisasm cannot run on this host: {reason}")


def skip_unless_cute_dsl_dumps_sass() -> None:
    """Skip a test that has the CuTe DSL write the SASS itself
    (``CUTE_DSL_KEEP=sass``, in a child process) on a host where the DSL
    refuses to.

    The DSL disassembles with a binary of its own choosing, not the SASS
    checks' (``skip_unless_nvdisasm_runs``): the ``nvidia-cuda-nvdisasm``
    wheel's when the wheel is installed, else the CUDA toolkit's it finds
    (``CUDA_HOME``, ``CUDA_PATH``, ``nvcc`` on ``PATH``, ``/usr/local/cuda*``),
    and only if that one's ``--version`` names a release no older than the
    CUDA the DSL was built with (13.4 for the validated cu13 libraries);
    otherwise importing the DSL with ``CUTE_DSL_KEEP=sass`` raises, and the
    child dies before it compiles anything.  On the aarch64 GB300 hosts the
    wheel's binary dies at startup, so the DSL dumps no SASS there even
    where the SASS checks disassemble with a CUDA 13.0 toolkit's binary
    (which the DSL would refuse too, as older than 13.4).  So the DSL's own
    lookup decides, in the environment the test hands its child."""
    try:
        cute_dsl_env._find_nvdisasm_binary()
    except DSLUserCodeError as error:
        major, minor = cute_dsl_env._min_nvdisasm_version()
        raise unittest.SkipTest(
            "the CuTe DSL cannot dump SASS on this host (CUTE_DSL_KEEP=sass): "
            f"{error.message} It requires nvdisasm >= {major}.{minor}."
        ) from None


@pytest.fixture
def hinted_packets_render() -> Iterator[None]:
    """Render hinted cp.async packets whatever the host's disassembler.

    For CPU tests of the emitted packets and seeds, which the launcher's SASS
    check verifies at launch: a host where no installed ``nvdisasm`` runs
    (the aarch64 GB300 wheel's dies at startup) renders plain packets instead
    (``test_cute_mma_dag.py::test_hinted_packets_fall_back_where_nvdisasm_cannot_run``).
    Import it into a test module and name it in ``pytest.mark.usefixtures``.
    """
    with patch.object(cutedsl_compat, "nvdisasm_path", return_value="nvdisasm"):
        yield


def cute_launcher_sass(compiled: Callable[..., object]) -> str:
    """``nvdisasm -c`` of every cubin of the kernel ``compiled`` launches."""
    skip_unless_nvdisasm_runs()
    return "\n".join(
        sass_check.disassemble(cubin) for cubin in cute_launcher_cubins(compiled)
    )


# ``.nv.info`` records: a format byte, an attribute byte and a 16-bit value,
# which for ``EIFMT_SVAL`` is the size of the payload that follows.
_EIFMT_SVAL = 0x04
_EIATTR_FRAME_SIZE = 0x11


def cubin_frame_sizes(cubin: bytes) -> dict[str, int]:
    """The stack frame of every function of ``cubin``, by function name: the
    ``EIATTR_FRAME_SIZE`` attributes of its ``.nv.info`` section, which
    ``cuobjdump -elf`` prints as ``frame size``.  A kernel that keeps every
    value in registers has a frame of 0."""
    # ELF64 little-endian: e_shoff at 0x28, e_shentsize / e_shnum /
    # e_shstrndx at 0x3a; a section header is name, type, flags, address,
    # offset, size, link, info, alignment, entry size.
    (section_table,) = struct.unpack_from("<Q", cubin, 0x28)
    entry_size, count, names_index = struct.unpack_from("<HHH", cubin, 0x3A)
    headers = [
        struct.unpack_from("<IIQQQQIIQQ", cubin, section_table + index * entry_size)
        for index in range(count)
    ]
    names = headers[names_index][4]

    def string(offset: int) -> str:
        return cubin[offset : cubin.index(b"\0", offset)].decode()

    sections = {string(names + header[0]): header for header in headers}
    info = sections[".nv.info"]
    symbols = sections[".symtab"]
    strings = sections[".strtab"][4]
    frames: dict[str, int] = {}
    position, end = info[4], info[4] + info[5]
    while position < end:
        record_format, attribute, value = struct.unpack_from("<BBH", cubin, position)
        position += 4
        if record_format != _EIFMT_SVAL:
            continue
        if attribute == _EIATTR_FRAME_SIZE:
            symbol, frame = struct.unpack_from("<II", cubin, position)
            (name,) = struct.unpack_from("<I", cubin, symbols[4] + symbol * symbols[9])
            frames[string(strings + name)] = frame
        position += value
    return frames
