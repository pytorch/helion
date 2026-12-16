"""Triton-specific configuration keys and search dimensions."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from ...autotuner.config_fragment import EnumFragment
from ...autotuner.search_surface import BackendSearchSurface
from ...exc import InvalidConfig

if TYPE_CHECKING:
    from ...autotuner.config_fragment import ConfigSpecFragment
    from ...autotuner.config_spec import ConfigSpec


@dataclass(frozen=True)
class TritonKernelFacts:
    # A width can apply to some dot pairs while leaving others intact.
    dot_subtile_sizes: tuple[int, ...]


class TritonSearchSurface(BackendSearchSurface):
    config_keys = frozenset({"dot_subtile_size"})
    implicit_default_keys = config_keys

    def extra_fields(self, config_spec: ConfigSpec) -> dict[str, ConfigSpecFragment]:
        facts = config_spec.backend_facts
        if not isinstance(facts, TritonKernelFacts):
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
