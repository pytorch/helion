"""Expose the guarded GB300 MLA preset to pretuned benchmark discovery."""

from __future__ import annotations

from pretuned_kernels.megakernels.flash_mla.flash_mla import (
    _GB300_CUTE_CONFIG as CONFIG,
)
from pretuned_kernels.megakernels.flash_mla.flash_mla import (
    _cute_key_gb300 as key_flash_mla_cute,
)


def autotune_flash_mla_cute(*args) -> dict[str, object]:
    """Use the same input contract and sole fixed config as the GB300 entry."""
    key_flash_mla_cute(*args)
    return CONFIG.config.config
