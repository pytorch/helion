"""Starting configs for whole-array programs: wide CTAs.

A kernel such as ``for _ in hl.grid(1)`` over a list of 2048 blocks (prefix sums
of their sizes, a share of the work for each unit) runs in one CTA, which
computes every stage over the full arrays (``computed_fragment``).  The worker
count (``cute_fragment_threads``) is then all the parallelism there is, and its
default of 128 leaves seven eighths of the CTA's lanes unused.  Prefix sums of
8192 spans on a GB300: 40.5 us at the default, 17.0 us with warp prefixes, 7.4 us
with 1024 threads as well.  The order of 64 requests by expert: 3.7 us at the
default, 3.5 us with 1024 threads, 3.0 us where warps also share each sum.  The
best kernel needs the settings together, and a short search that varies one knob
after the other often stops before it has them.  A kernel that runs untuned keeps
its default.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...cute_mma_dag import _static_int
from .cute_fragment_reduction import KEY as REDUCTION_KEY
from .cute_fragment_threads import KEY as THREADS_KEY
from .cute_fragment_warp_scan import KEY as WARP_SCAN_KEY
from .cute_fragment_warp_scan import warp_scan_has_effect

if TYPE_CHECKING:
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _launches_one_cta(env: CompileEnvironment, device_ir: DeviceIR) -> bool:
    """Whether one launch of one CTA is all the kernel makes.

    A launch of more CTAs keeps a multiprocessor busy with several narrow ones.
    Several launches share one persistent program by default, whose thread count is
    no knob of the fragments."""
    return len(device_ir.root_ids) == 1 and all(
        _static_int(env.block_sizes[block_id].size) == 1
        for block_id in env.config_spec.grid_block_ids
    )


class CuteFragmentWideCtaHeuristic(AutotunerHeuristic):
    name = "cute_fragment_wide_cta"
    backend = "cute"
    priority = 117

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        # (The roots, not whether the search varies the knob: the backend decides
        # that with the coverage groups, once the seeds are made.)
        spec = env.config_spec
        return (
            bool(spec.cute_fragment_thread_root_ids)
            and spec.cute_mma_dag is None
            and _launches_one_cta(env, device_ir)
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        return cls.get_seed_configs(env, device_ir)[0]

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        shared: dict[str, object] = {}
        # (The seeds name no block size, so a scan over a tile of the CTA has the
        # extent that the reference config gives it.)
        host = device_ir.host_function
        assert host is not None
        with host:
            reference = env.config_spec.autotune_reference_config()
            if warp_scan_has_effect(env, device_ir, reference):
                shared[WARP_SCAN_KEY] = True
        if env.config_spec.cute_fragment_reduction_root_ids:
            # (One thread sums a whole array otherwise.)
            shared[REDUCTION_KEY] = "warp"
        return [
            Config.from_dict({**shared, THREADS_KEY: threads})
            for threads in (1024, 512, 256)
        ]
