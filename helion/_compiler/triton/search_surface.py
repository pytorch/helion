"""Triton-specific configuration keys and search dimensions."""

from __future__ import annotations

from typing import TYPE_CHECKING

from ...autotuner.config_fragment import EnumFragment
from ...autotuner.search_surface import BackendSearchSurface
from ...exc import InvalidConfig
from .backend import TritonSearchFacts

if TYPE_CHECKING:
    from ...autotuner.config_fragment import ConfigSpecFragment
    from ...autotuner.config_spec import ConfigSpec


def search_subtile_sizes(extent: int, widths: tuple[int, ...]) -> tuple[int, ...]:
    """Limit automatic search to at most eight pieces of at least 32 elements."""
    return tuple(w for w in widths if w >= 32 and extent // w <= 8)


class TritonSearchSurface(BackendSearchSurface):
    config_keys = frozenset({"dot_subtile_size"})
    implicit_default_keys = config_keys

    def extra_fields(self, config_spec: ConfigSpec) -> dict[str, ConfigSpecFragment]:
        facts = config_spec.backend_facts
        if not isinstance(facts, TritonSearchFacts) or not facts.dot_subtile_sizes:
            return {}
        return {"dot_subtile_size": EnumFragment((None, *facts.dot_subtile_sizes))}

    def flatten_missing_field_default(
        self, config_spec: ConfigSpec, key: str, config: dict[str, object]
    ) -> tuple[bool, object]:
        return key == "dot_subtile_size", None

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
