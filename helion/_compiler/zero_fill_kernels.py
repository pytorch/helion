"""The helper kernels of a generated module: zero fills and staging copies.

A backend may launch a kernel's host zero fills as kernels of their own, and
the copies that re-lay out an operand ahead of it (its staging copies), which
the generated module then holds beside the kernel named after its function.
The code generator names them after that kernel with ``zero_fill_kernel_name``
and ``stage_copy_kernel_name``, and everything that handles a module's kernels
finds them by the names those functions build (``helper_kernel_names``), so
the generator and the rule are one definition. This module imports nothing,
so the generator, the backend and the benchmark worker can all share it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Mapping

# The prefix of the names a generated module gives its zero-fill kernels.
ZERO_FILL_KERNEL_PREFIX = "_helion_zero_fill_"
# The prefix of the names a generated module gives its staging-copy kernels.
STAGE_COPY_KERNEL_PREFIX = "_helion_stage_copy_"
HELPER_KERNEL_PREFIXES = (ZERO_FILL_KERNEL_PREFIX, STAGE_COPY_KERNEL_PREFIX)


def zero_fill_kernel_name(index: int, device_kernel: str) -> str:
    """The name of zero-fill kernel number ``index`` of the device kernel
    named ``device_kernel``. A kernel ``<kernel>`` has the device kernel
    ``_helion_<kernel>``, whose fill kernels are therefore
    ``_helion_zero_fill_<index>_helion_<kernel>``."""
    return _numbered_name(ZERO_FILL_KERNEL_PREFIX, str(index), device_kernel)


def stage_copy_kernel_name(index: int, device_kernel: str) -> str:
    """The name of staging-copy kernel number ``index`` of the device kernel
    named ``device_kernel``: ``_helion_stage_copy_<index>_helion_<kernel>``,
    numbered as ``zero_fill_kernel_name`` numbers the fill kernels."""
    return _numbered_name(STAGE_COPY_KERNEL_PREFIX, str(index), device_kernel)


def _numbered_name(prefix: str, number: str, device_kernel: str) -> str:
    """The helper kernel name under ``prefix`` for the number written as
    ``number``."""
    return f"{prefix}{number}_{device_kernel.lstrip('_')}"


def _helper_number(prefix: str, name: str) -> str | None:
    """The number a helper kernel's name under ``prefix`` would carry, as
    written: the text between the prefix and the next underscore where it is
    a number in the form ``zero_fill_kernel_name`` writes one, ASCII decimal
    digits without a leading zero; else None. The digits are compared as
    text, so a name with any count of them is answered."""
    if not name.startswith(prefix):
        return None
    digits = name[len(prefix) :].partition("_")[0]
    if digits.isascii() and digits.isdigit() and (digits == "0" or digits[0] != "0"):
        return digits
    return None


def _named_helpers(
    prefixes: tuple[str, ...], module_globals: Mapping[str, object], kernel_name: str
) -> list[str]:
    device_kernel = f"_helion_{kernel_name}"
    return sorted(
        name
        for name in module_globals
        for prefix in prefixes
        if (number := _helper_number(prefix, name)) is not None
        and name == _numbered_name(prefix, number, device_kernel)
    )


def zero_fill_kernel_names(
    module_globals: Mapping[str, object], kernel_name: str
) -> list[str]:
    """The names of the zero-fill kernels of the kernel ``kernel_name`` among
    a generated module's globals, sorted: exactly the names
    ``zero_fill_kernel_name`` builds for its device kernel,
    ``_helion_zero_fill_<n>_helion_<kernel_name>`` with ``n`` in decimal.
    A global under any other name is no zero-fill kernel of ``kernel_name``,
    whatever it carries: a kernel without the prefix, the fill kernel of
    another kernel in the same globals (for a kernel ``add``,
    ``_helion_zero_fill_0_helion_helion_add`` belongs to a kernel
    ``helion_add``), or a name with anything but a number in its place.
    """
    return _named_helpers((ZERO_FILL_KERNEL_PREFIX,), module_globals, kernel_name)


def helper_kernel_names(
    module_globals: Mapping[str, object], kernel_name: str
) -> list[str]:
    """The names of the helper kernels of the kernel ``kernel_name`` among a
    generated module's globals, sorted: its zero-fill kernels
    (``zero_fill_kernel_names``) and its staging-copy kernels, the names
    ``stage_copy_kernel_name`` builds for its device kernel under the same
    rule.

    The one rule for everything that has to find them: the backend, which
    gives a module's kernels its source hash and reads their compile-cache
    keys; the record of the kernels that carried that hash in the parent
    process (``precompile_future._source_hash_globals``); the release of a
    job's kernels (``precompile_future._module_kernels``); and the release
    analysis, to which a helper kernel says nothing about the release of
    the kernel it runs for (``pdl_release.device_kernels``).
    """
    return _named_helpers(HELPER_KERNEL_PREFIXES, module_globals, kernel_name)
