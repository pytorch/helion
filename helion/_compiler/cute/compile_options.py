"""The compiler options of a launch: those that its config and settings name, which
auxiliary launches (a fill, a reducer) share, and those of persistent tcgen05 kernels."""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

from .tcgen05_constants import TCGEN05_CUBIN_LINEINFO_CONFIG_KEY
from .tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ...runtime.config import Config


CUTE_COMPILER_PIPELINE_KEY = "cute_compiler_pipeline"
CUTE_COMPILER_PIPELINE_OPTIONS = {"default": "", "opt2": "--opt-level 2"}
CUTE_COMPILER_PIPELINE_CHOICES = tuple(CUTE_COMPILER_PIPELINE_OPTIONS)


# What ptxas gets for a tcgen05 kernel whose CTAs take tile after tile. The TMA
# warp of such a kernel issues two loads for each K block. Their addresses hold
# little that depends on the block, but at ptxas's default level, 5, all of this
# is in the loop:
#
#     S2UR UR8, SR_CgaCtaId                    // the CTA's number in its cluster
#     ULEA UR4, UR8, UR4, 0x18                 // a's ring
#     S2UR UR11, SR_SWINHI                     // the upper half of its address
#     LDCU.64 UR12, c[0x0][0x348]              // the kernel's parameters
#     UIADD3 UR6, UP0, UPT, UR12, 0x40, URZ    // a's tensor map
#     ULEA UR24, UR16, UR4, 0xd                // + 8192 bytes * the block's stage
#     UTMALDG.2D.2CTA [UR24], [UR6], desc[URZ]
#
# At level 6 only the ULEA before the load stays there, and 8 loads take 136
# instructions, not 185. On a GB300, 512 x 512 x 8192 in tiles of 128 x 64 then
# takes 11.9 us, not 16.4. Levels 7 to 10 give that kernel the code of level 6.
#
# At level 5 ptxas moves the same code out of the loop of a kernel with "cutlass"
# in its name. ``standalone_launcher._standalone_compile`` says why Helion's
# kernels have another name, and when they can have that one again. Then this
# option can go as well.
#
# The CTA of a flat kernel runs one tile, so it saves these instructions once.
# Of 187 flat kernels five ran at 0.81 to 0.88 times the speed at level 6, and
# all of them at 1.005 times (geomean). They keep level 5.
TCGEN05_PERSISTENT_PTXAS_OPTIONS = "--register-usage-level=6"


class _ConfigCompileOption(NamedTuple):
    key: str
    format_value: Callable[[object], str]
    ptxas: bool = False


_CONFIG_COMPILE_OPTIONS = (
    _ConfigCompileOption(
        CUTE_COMPILER_PIPELINE_KEY,
        lambda value: CUTE_COMPILER_PIPELINE_OPTIONS.get(cast("str", value), ""),
    ),
    _ConfigCompileOption(
        "advanced_controls_file",
        lambda value: f"--apply-controls {value}" if value else "",
        ptxas=True,
    ),
    _ConfigCompileOption(
        TCGEN05_CUBIN_LINEINFO_CONFIG_KEY,
        lambda value: "--generate-line-info" if value is True else "",
    ),
    _ConfigCompileOption(
        TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY,
        lambda value: "--enable-tvm-ffi" if value is True else "",
    ),
)
CONFIG_COMPILE_OPTION_KEYS = tuple(option.key for option in _CONFIG_COMPILE_OPTIONS)


def config_compile_options(config: Config, *, ptxas_options: Sequence[str] = ()) -> str:
    """The options of ``config``, behind the ones the kernel's settings choose:
    under ``Settings.cute_exact_division`` ``/`` is the IEEE division, where
    the launcher's default is Triton's ``div.full.f32``, under
    ``Settings.fp_contraction=False`` libNVVM contracts no multiply and add
    into an FMA (``-fma=0``), and ``Settings.cute_ptxas_opt_level`` is
    ptxas's ``-O`` level, ``--ptxas-options='-O2'`` where ptxas would
    assemble at its own -O3."""
    # Both modules import the backends, which import this one.
    from ...runtime.cute.compile_cache import IEEE_DIVISION_COMPILE_OPTION
    from ...runtime.cute.compile_cache import NO_FP_CONTRACTION_COMPILE_OPTION
    from ..compile_environment import CompileEnvironment

    settings = CompileEnvironment.current().settings
    values = [
        (option, option.format_value(config.get(option.key)))
        for option in _CONFIG_COMPILE_OPTIONS
    ]
    level = settings.cute_ptxas_opt_level
    ptxas = [
        *([f"-O{level}"] if level is not None else []),
        # Without contraction, libNVVM (-fma=0) writes every multiply and add
        # rounded (mul.rn.f32, add.rn.f32), which ptxas never contracts;
        # --fmad=false also keeps ptxas from contracting the unrounded ones
        # inline assembly can write (mul.f32x2), as Triton's
        # enable_fp_fusion=False does.
        *(["--fmad=false"] if not settings.fp_contraction else []),
        *ptxas_options,
        *(value for option, value in values if option.ptxas and value),
    ]
    options = []
    if settings.cute_exact_division:
        options.append(IEEE_DIVISION_COMPILE_OPTION)
    if not settings.fp_contraction:
        options.append(NO_FP_CONTRACTION_COMPILE_OPTION)
    for option, value in values:
        if option.ptxas:
            if ptxas:
                options.append(f"--ptxas-options='{' '.join(ptxas)}'")
                ptxas.clear()
        elif value:
            options.append(value)
    return " ".join(options)


def compile_options_keyword(options: str) -> str:
    """Append a literal launch keyword, retaining the legacy call when empty."""
    return f", cute_compile_options={options!r}" if options else ""
