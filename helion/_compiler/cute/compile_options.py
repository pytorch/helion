"""Config-wide compiler options shared by ordinary and auxiliary launches."""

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
