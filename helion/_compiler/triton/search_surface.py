"""Triton-specific configuration keys and search dimensions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...autotuner.search_surface import BackendSearchSurface
from ...exc import InvalidConfig

if TYPE_CHECKING:
    from ...autotuner.config_spec import ConfigSpec


class TritonSearchSurface(BackendSearchSurface):
    config_keys = frozenset({"dot_subtile_size"})
    implicit_default_keys = config_keys

    def normalize_knobs(
        self, config_spec: ConfigSpec, config: dict[str, object], *, fix_invalid: bool
    ) -> None:
        width = config.get("dot_subtile_size")
        if width is None or width is False:
            config.pop("dot_subtile_size", None)
        elif type(width) is not int or width < 16 or width & (width - 1):
            if not fix_invalid:
                raise InvalidConfig(
                    "dot_subtile_size must be None or a power-of-two "
                    f"integer >= 16, got {width!r}"
                )
            config.pop("dot_subtile_size")


TRITON_SEARCH_SURFACE = TritonSearchSurface()
