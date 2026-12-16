"""Generate, read and run host functions on the CPU, for the tests of the
checks that a host function makes before a launch."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from . import cpu_render_target
from .cute_codegen import cpu_bind
from .cute_codegen import cpu_target
from .cute_codegen import cuda_metadata_trace
from .cute_codegen import load_generated_module
import helion

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path


def cute_code(fn: Callable[..., object], *args: object) -> str:
    """The module that the CuTe backend generates for the kernel function
    ``fn`` bound to ``args`` on the CPU, with static shapes and the default
    config."""
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        return bound.to_code(bound.config_spec.default_config())


def cute_code_for_cuda(fn: Callable[..., object], *args: object) -> str:
    """As ``cute_code``, with the kernel traced for a CUDA device: the
    checks that only eager's CUDA kernels make."""
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(kernel, args)
        return bound.to_code(bound.config_spec.default_config())


# The raise of a host check: the builtin RuntimeError, named through the
# generated module's import of ``builtins`` under an alias of its own
# (``import builtins as <alias>``); group 1 is the alias.
CHECK_RAISE = re.compile(r"raise (\w+)\.RuntimeError\(")


def host_checks(code: str) -> list[str]:
    """The conditions on which the host function of generated module
    ``code`` raises a RuntimeError, in order."""
    return re.findall(
        r"^    if (.*):\n        raise \w+\.RuntimeError\(",
        code,
        flags=re.MULTILINE,
    )


def check_raises(code: str) -> list[int]:
    """The offsets in generated module ``code`` of its host checks' raises,
    in order."""
    return [match.start() for match in CHECK_RAISE.finditer(code)]


def count_launches(
    code: str, fn: Callable[..., object], directory: Path, *args: object
) -> int:
    """Call the host function that generated module ``code`` has for the
    kernel function ``fn``, on the CPU and with a launcher that only counts,
    and return the number of launches.  The module is written into
    ``directory``."""
    path = directory / f"{fn.__name__}_generated.py"
    path.write_text(code)
    launched: list[tuple[object, ...]] = []

    def record(*launch: object, **options: object) -> None:
        launched.append(launch)

    getattr(load_generated_module(path), fn.__name__)(*args, _launcher=record)
    return len(launched)
