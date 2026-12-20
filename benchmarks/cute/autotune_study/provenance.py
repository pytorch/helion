# ruff: noqa: ANN401
"""Record which compiler heuristic plants which seed config.

A plugin of ``instrument.py`` (``--plugin provenance.py``) for jobs that time
nothing: after Helion builds a kernel's compiler seeds, the heuristics that
are eligible for the kernel are asked for their seeds once more, one by one,
and ``AUTOTUNE_STUDY_OUT/provenance-<n>.json`` keeps each heuristic's name with
the configs it returned, next to the seed list the kernel ended up with (after
deduplication and the backend's post-processing).

The second pass calls the heuristics' hooks again in the kernel's compile
environment. Nothing the kernel was bound with is replaced, but a hook that
registers facts as it goes registers them twice, so the plugin is for
jobs whose timings are not used.
"""

from __future__ import annotations

import importlib
import itertools
import json
import os
from pathlib import Path
import sys
import traceback
from typing import Any

_ordinals = itertools.count()


def register() -> None:
    from helion._compiler import autotuner_heuristics

    # ``helion.runtime.kernel`` the attribute is the decorator; the module
    # that binds kernels is only reachable through the import system.
    kernel_module: Any = importlib.import_module("helion.runtime.kernel")
    original = kernel_module.compiler_seed_configs

    def recording(env: Any, device_ir: Any) -> Any:
        configs = original(env, device_ir)
        ordinal = next(_ordinals)
        record: dict[str, Any] = {
            "ordinal": ordinal,
            "kernel": None,
            "final_seeds": [config.config for config in configs],
            "fired": list(env.config_spec.autotuner_heuristics),
            "by_heuristic": [],
        }
        try:
            bound: Any = sys._getframe(1).f_locals.get("self")
            record["kernel"] = bound.kernel.name
        except Exception:
            record["kernel_error"] = traceback.format_exc()
        promoted = env.config_spec.compiler_default_config
        record["promoted_default"] = None if promoted is None else promoted.config
        saved = (
            list(env.config_spec.autotuner_heuristics),
            env.config_spec.compiler_default_config,
            env.config_spec.compiler_seed_timeout_retry_repetitions,
        )
        if not env.settings.disable_autotuner_heuristics:
            for heuristic in autotuner_heuristics.get_heuristics(env.backend_name):
                entry: dict[str, Any] = {"name": heuristic.name}
                try:
                    if not heuristic.is_eligible(env, device_ir):
                        continue
                    ranked = heuristic.get_seed_configs(env, device_ir)
                    if ranked is None:
                        config = heuristic.get_seed_config(env, device_ir)
                        ranked = [config] if config is not None else []
                    entry["configs"] = [c.config for c in ranked if c is not None]
                    entry["promotes"] = bool(heuristic.should_promote(env))
                except Exception:
                    entry["error"] = traceback.format_exc()
                record["by_heuristic"].append(entry)
        (
            env.config_spec.autotuner_heuristics,
            env.config_spec.compiler_default_config,
            env.config_spec.compiler_seed_timeout_retry_repetitions,
        ) = saved
        out = os.environ.get("AUTOTUNE_STUDY_OUT")
        if out:
            path = Path(out) / f"provenance-{ordinal:03d}.json"
            path.write_text(json.dumps(record, indent=1, default=repr))
        return configs

    kernel_module.compiler_seed_configs = recording
