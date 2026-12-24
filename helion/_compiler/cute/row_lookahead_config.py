"""The config-level conditions of ``cute_row_lookahead_stages``.

``row_lookahead`` is the pass; this module holds what config normalization
reads (``search_surface._normalize_cute_row_lookahead_stages``) and imports
nothing heavier than the target probes, so the search surface can import it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .cutedsl_compat import cp_async_supported

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ...autotuner.config_spec import ConfigSpec

# The values of the key: 0 (no lookahead) and one stage.
ROW_LOOKAHEAD_STAGES = (0, 1)
# The CTAs per SM a launch must declare (``cute_min_blocks_per_mp``): from 2
# up the launcher passes the driver's carveout preference
# (``launch_descriptor.preferred_smem_carveout``); below it the DSL sizes the
# carveout from the dynamic shared memory alone and a static buffer can cap
# the CTAs per SM below what the registers allow.
MIN_DECLARED_BLOCKS = 2


def row_lookahead_config_refusal(
    config_spec: ConfigSpec, config: Mapping[str, object]
) -> str | None:
    """What a config that sets the key to 1 lacks that its normalization can
    see, or None: the target, the matmul facts, the launch's ``pid_type`` and
    explicit PDL markers, and the declared CTAs per SM.  The loop itself is
    checked when the kernel renders (``row_lookahead.stage_row_lookahead``)."""
    if not cp_async_supported(config_spec.target_device_capability):
        return "a target with cp.async (SM80 or newer)"
    if config_spec.matmul_facts:
        return "a kernel without a matmul"
    pid_type = config.get("pid_type", config_spec.allowed_pid_types[0])
    if pid_type != "flat":
        return (
            "pid_type='flat': a persistent program loop is no row loop of the "
            "kernel's own"
        )
    if config_spec.has_explicit_pdl:
        return (
            "a kernel without hl.pdl_* markers: they are placed after the "
            "rewrite, and a wait could fall behind the first trip's copies"
        )
    blocks = config.get("cute_min_blocks_per_mp", 0)
    if type(blocks) is not int or blocks < MIN_DECLARED_BLOCKS:
        return (
            f"cute_min_blocks_per_mp of at least {MIN_DECLARED_BLOCKS}: the launch "
            "then passes the driver's shared-memory carveout preference, without "
            "which the static slot buffer could cut the CTAs per SM below what "
            "the registers allow"
        )
    return None
