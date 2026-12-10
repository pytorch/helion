# ruff: noqa: ANN401
"""Run a script with every autotune search described on disk.

    python instrument.py --out DIR -- script.py [args...]

Helion's own logs (``HELION_AUTOTUNE_LOG`` with ``HELION_AUTOTUNE_LOG_DETAILS=1``)
record every config a search times. This wrapper adds what the study needs to
read those rows without the kernel at hand: for each search, one
``DIR/space-<n>.json`` written before the search starts (the flat coordinates
with their values and neighbours, the default config, the compiler's seed
configs, each with the ``config_id`` its trial rows carry) and one
``DIR/result-<n>.json`` written when it ends (the search's metrics and
selected config, or the exception that ended it).

The searches of one process are numbered in the order they start, which is
the order of their ``run_start`` events in the trace.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
from pathlib import Path
import runpy
import sys
import time
import traceback
from typing import TYPE_CHECKING
from typing import Any

if TYPE_CHECKING:
    from helion.autotuner.config_fragment import ConfigSpecFragment


def _jsonable(value: object) -> object:
    if value is None or isinstance(value, (bool, int, float, str)):
        return value
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    return repr(value)


def _write(path: Path, record: dict[str, Any]) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_jsonable(record), indent=1))
    tmp.replace(path)


def _fragment_fallback(spec: ConfigSpecFragment) -> dict[str, object]:
    """A fragment's values where the coordinate catalog cannot list them."""
    described: dict[str, object] = {"fragment_type": type(spec).__name__}
    for name in (
        "low",
        "high",
        "choices",
        "search_choices",
        "default_val",
        "length",
    ):
        if hasattr(spec, name):
            described[name] = getattr(spec, name)
    if hasattr(spec, "inner"):
        described["inner"] = _fragment_fallback(spec.inner)
    values = spec.search_values(limit=64)
    if values is not None:
        described["search_values"] = list(values)
    return described


def describe_search(search: Any) -> dict[str, Any]:
    """The search surface of ``search``'s kernel, before any config is timed."""
    from helion.autotuner.search_space_logger import canonical_config_id

    record: dict[str, Any] = {"algorithm": type(search).__name__}
    settings = search.settings
    record["settings"] = {
        "autotune_effort": settings.autotune_effort,
        "autotune_random_seed": settings.autotune_random_seed,
        "backend": settings.backend,
    }
    gen = search.config_spec.create_config_generation(
        overrides=settings.autotune_config_overrides or None,
        advanced_controls_files=settings.autotune_search_acf or None,
        process_group_name=search.kernel.env.process_group_name,
    )
    identities = gen._flat_coordinate_identities()
    try:
        record["catalog"] = gen.coordinate_surface_catalog(radius=1)
    except Exception as error:
        record["catalog_error"] = repr(error)
    record["flat_spec"] = [
        {
            "flat_index": index,
            "key": identities[index][0],
            "sequence_index": identities[index][1],
            "default": spec.default(),
            **_fragment_fallback(spec),
        }
        for index, spec in enumerate(gen.flat_spec)
    ]
    try:
        default_flat = gen.default_flat()
        default = gen.unflatten(list(default_flat))
        record["default"] = {
            "flat": default_flat,
            "config": default.config,
            "config_id": canonical_config_id(default),
        }
    except Exception as error:
        record["default_error"] = repr(error)
    seeds = []
    try:
        for flat, config in gen.seed_flat_config_pairs():
            seeds.append(
                {
                    "flat": flat,
                    "config": config.config,
                    "config_id": canonical_config_id(config),
                }
            )
    except Exception as error:
        record["seeds_error"] = repr(error)
    record["compiler_seeds"] = seeds
    # The config a kernel runs with when nothing is tuned (a compiler seed the
    # backend promoted, else the spec's default), as this search would time it.
    try:
        execution_default = search.config_spec.default_config()
        record["execution_default"] = execution_default.config
        pair = gen.transfer_seed(execution_default)
        if pair is not None:
            record["execution_default_id"] = canonical_config_id(pair[1])
    except Exception as error:
        record["execution_default_error"] = repr(error)
    spec = search.config_spec
    record["fired_heuristics"] = list(spec.autotuner_heuristics)
    promoted = spec.compiler_default_config
    record["promoted_default"] = None if promoted is None else promoted.config
    return record


def install(out_dir: Path) -> None:
    from helion.autotuner import base_search

    out_dir.mkdir(parents=True, exist_ok=True)
    counter = itertools.count()
    original = base_search.BaseSearch._autotune_and_log

    def instrumented(self: Any, *, skip_cache: bool) -> Any:
        index = next(counter)
        started = time.time()
        space: dict[str, Any] = {"index": index, "started": started}
        try:
            space.update(describe_search(self))
        except Exception:
            space["describe_error"] = traceback.format_exc()
        _write(out_dir / f"space-{index:03d}.json", space)
        result: dict[str, Any] = {"index": index, "started": started}
        try:
            best = original(self, skip_cache=skip_cache)
        except BaseException as error:
            result["error"] = repr(error)[:2000]
            raise
        else:
            result["selected"] = best.config
            return best
        finally:
            result["elapsed_s"] = time.time() - started
            try:
                result["metrics"] = self._autotune_metrics.to_dict()
            except Exception:
                result["metrics_error"] = traceback.format_exc()
            _write(out_dir / f"result-{index:03d}.json", result)

    base_search.BaseSearch._autotune_and_log = instrumented


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument(
        "--plugin",
        type=Path,
        default=None,
        help="a module whose register() adds search classes to "
        "helion.autotuner.search_algorithms (HELION_AUTOTUNER names them)",
    )
    parser.add_argument("script")
    parser.add_argument("args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    install(args.out)
    if args.plugin is not None:
        spec = importlib.util.spec_from_file_location(
            "autotune_study_plugin", args.plugin
        )
        assert spec is not None and spec.loader is not None
        plugin = importlib.util.module_from_spec(spec)
        sys.modules["autotune_study_plugin"] = plugin
        spec.loader.exec_module(plugin)
        plugin.register()
    script_args = args.args[1:] if args.args[:1] == ["--"] else args.args
    sys.argv = [args.script, *script_args]
    runpy.run_path(args.script, run_name="__main__")


if __name__ == "__main__":
    main()
