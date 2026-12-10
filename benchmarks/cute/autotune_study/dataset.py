"""Load the searches a ``collect.py`` run recorded.

One :class:`Search` per autotune search: the kernel's search surface
(``space-<n>.json``), the search's outcome (``result-<n>.json``) and its rows of
the trace (``search.trace.jsonl``): every config the search timed, the configs
it found to generate code it had already timed (``deduplicated``), and the
later readings of configs it timed again.
"""

from __future__ import annotations

import dataclasses
import json
import math
import pickle
import statistics
from typing import TYPE_CHECKING
from typing import Any
from typing import Iterator

if TYPE_CHECKING:
    from pathlib import Path


@dataclasses.dataclass
class Trial:
    order: int  # position among the search's trial rows, from 0
    config_id: str
    config: dict[str, Any]
    status: str  # "ok" (timed), "deduplicated" (code already timed) or a failure
    perf_ms: float | None
    compile_s: float | None
    generation: int
    elapsed_s: float
    source_hash: str | None

    @property
    def timed(self) -> bool:
        return self.status == "ok" and self.perf_ms is not None


@dataclasses.dataclass
class Search:
    arm: str
    job: str
    index: int
    kind: str
    family: str
    kernel: str
    algorithm: str
    space: dict[str, Any]
    result: dict[str, Any]
    trials: list[Trial]
    # Later readings of a config, in order, by config id.
    rereadings: dict[str, list[float]]
    selected_id: str | None
    selected_config: dict[str, Any] | None
    elapsed_s: float
    job_status: dict[str, Any]

    @property
    def name(self) -> str:
        return f"{self.job}#{self.index}:{self.kernel}"

    @property
    def ok(self) -> bool:
        return self.selected_id is not None and "error" not in self.result

    def timed_trials(self) -> list[Trial]:
        return [t for t in self.trials if t.timed]

    def first_reading(self) -> dict[str, float]:
        """Each config's first reading (deduplicated rows take their code's)."""
        readings: dict[str, float] = {}
        for trial in self.trials:
            if trial.perf_ms is not None and trial.status in ("ok", "deduplicated"):
                readings.setdefault(trial.config_id, trial.perf_ms)
        return readings

    def regime_factors(self) -> tuple[float, float]:
        """What a later reading of a config is as a multiple of its first.

        A search reads a candidate in a short window and re-reads the configs
        in contention in longer, interleaved windows, which read the same
        kernel 9-18% slower once it runs for more than about 64 us;
        a search that moves to the trace timer after its initial population
        re-reads that population on another timer altogether. So first and
        later readings are not on one scale. The factor is the median ratio
        over the configs that have both, separately for the configs of the
        initial population (generation 0) and for the later ones.
        """
        generation: dict[str, int] = {}
        first: dict[str, float] = {}
        for trial in self.trials:
            if trial.timed and trial.perf_ms and trial.config_id not in first:
                first[trial.config_id] = trial.perf_ms
                generation[trial.config_id] = trial.generation
        ratios: tuple[list[float], list[float]] = ([], [])
        for config_id, later in self.rereadings.items():
            if config_id in first and later:
                group = 0 if generation[config_id] == 0 else 1
                ratios[group].append(statistics.median(later) / first[config_id])
        factors = [statistics.median(r) if len(r) >= 2 else None for r in ratios]
        fallback = next((f for f in factors if f is not None), 1.0)
        return (factors[0] or fallback, factors[1] or fallback)

    def calibrated_readings(self) -> dict[str, list[float]]:
        """Every reading of each config on the scale of the later readings
        (``regime_factors``); deduplicated rows carry their code's reading."""
        initial, later_factor = self.regime_factors()
        readings: dict[str, list[float]] = {}
        seen: set[str] = set()
        for trial in self.trials:
            if trial.perf_ms is None or trial.status not in ("ok", "deduplicated"):
                continue
            if trial.config_id in seen:
                continue
            seen.add(trial.config_id)
            factor = initial if trial.generation == 0 else later_factor
            readings[trial.config_id] = [trial.perf_ms * factor]
        for config_id, later in self.rereadings.items():
            if config_id in readings:
                readings[config_id].extend(later)
        return readings

    def best_reading(self) -> dict[str, float]:
        """Each config's settled reading: the median of its readings on one
        scale (``calibrated_readings``)."""
        return {
            config_id: statistics.median(values)
            for config_id, values in self.calibrated_readings().items()
        }

    def best_perf(self) -> float:
        return min(self.best_reading().values(), default=math.inf)

    def noise(self) -> float | None:
        """How far two readings of one config are apart: the median, over the
        configs the search read again at least twice, of the relative
        difference of the first two of those readings (the search's own
        re-timings; a final selection's steady windows, which come last, are
        another regime)."""
        spreads = []
        for later in self.rereadings.values():
            if len(later) >= 2:
                spreads.append(abs(later[1] - later[0]) / min(later[:2]))
        return statistics.median(spreads) if spreads else None

    def default_id(self) -> str | None:
        return self.space.get("default", {}).get("config_id")

    def seed_ids(self) -> list[str]:
        return [seed["config_id"] for seed in self.space.get("compiler_seeds", [])]


def flatten_config(config: dict[str, Any]) -> dict[str, Any]:
    """``{"block_sizes": [8, 16], "x": 1}`` as ``{"block_sizes[0]": 8, ...}``.

    Nested lists become tuples, so that every value is hashable.
    """
    flat: dict[str, Any] = {}
    for key, value in config.items():
        if isinstance(value, list):
            for position, item in enumerate(value):
                flat[f"{key}[{position}]"] = (
                    tuple(item) if isinstance(item, list) else item
                )
        else:
            flat[key] = value
    return flat


def _trace_runs(path: Path) -> list[list[dict[str, Any]]]:
    runs: list[list[dict[str, Any]]] = []
    by_id: dict[str, list[dict[str, Any]]] = {}
    if not path.exists():
        return runs
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except ValueError:
                continue  # the last line of a search that is still running
            rows = by_id.get(row["run_id"])
            if rows is None:
                rows = by_id[row["run_id"]] = []
                runs.append(rows)
            rows.append(row)
    return runs


def _load_job(job: dict[str, Any], directory: Path) -> Iterator[Search]:
    status_path = directory / "status.json"
    job_status = json.loads(status_path.read_text()) if status_path.exists() else {}
    spaces = {}
    for path in sorted(directory.glob("space-[0-9]*.json")):
        space = json.loads(path.read_text())
        spaces[space["index"]] = space
    results = {}
    for path in sorted(directory.glob("result-[0-9]*.json")):
        result = json.loads(path.read_text())
        results[result["index"]] = result
    runs = _trace_runs(directory / "search.trace.jsonl")
    # A trace run belongs to the search that started last before it.
    starts = sorted((space["started"], index) for index, space in spaces.items())
    for rows in runs:
        began = rows[0]["timestamp_s"]
        index = None
        for started, candidate in starts:
            if started <= began + 1.0:
                index = candidate
        if index is None:
            continue
        space = spaces[index]
        result = results.get(index, {})
        trials: list[Trial] = []
        rereadings: dict[str, list[float]] = {}
        selected_id = None
        selected_config = None
        for row in rows:
            event = row["event"]
            if event == "trial":
                trials.append(
                    Trial(
                        order=len(trials),
                        config_id=row["config_id"],
                        config=row["config"],
                        status=row["status"],
                        perf_ms=row.get("perf_ms"),
                        compile_s=row.get("compile_time_s"),
                        generation=row.get("generation", 0),
                        elapsed_s=row["elapsed_s"],
                        source_hash=row.get("source_hash"),
                    )
                )
            elif event == "rebenchmark":
                if row.get("perf_ms") is not None:
                    rereadings.setdefault(row["config_id"], []).append(row["perf_ms"])
            elif event == "selected":
                # The config the search returns can be a simpler config of the
                # kernel it timed; the trial rows are under the timed one's id.
                selected_id = row.get("measured_config_id") or row["config_id"]
                selected_config = row.get("config")
        metrics = result.get("metrics", {})
        yield Search(
            arm=job["arm"],
            job=job["name"],
            index=index,
            kind=job.get("kind", ""),
            family=job.get("family", ""),
            kernel=metrics.get("kernel_name", "") or "",
            algorithm=space.get("algorithm", ""),
            space=space,
            result=result,
            trials=trials,
            rereadings=rereadings,
            selected_id=selected_id,
            selected_config=selected_config,
            elapsed_s=rows[-1]["elapsed_s"],
            job_status=job_status,
        )


def finished_job_dirs(run_dir: Path, arm: str) -> list[Path]:
    """The directories of the jobs of ``arm`` that finished cleanly, for the
    tables that read a job's own records (``load_run`` says why the failed
    ones are left out)."""
    return [
        status_path.parent
        for status_path in sorted((run_dir / "jobs" / arm).glob("*/status.json"))
        if not json.loads(status_path.read_text()).get("returncode")
    ]


def load_run(
    run_dir: Path,
    arms: list[str] | None = None,
    *,
    cache: bool = True,
    failed: bool = False,
) -> list[Search]:
    """Every search of the jobs of ``run_dir`` (of ``arms``) that finished
    cleanly. A job that failed (a nonzero return code: a crash, a timeout, a
    harness whose verdict was not a pass) can hold searches that completed
    before it did, and readings of a config that failed validation:
    ``failed`` loads those jobs too, to look at what went wrong."""
    jobs = [
        json.loads(line)
        for line in (run_dir / "jobs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    cache_dir = run_dir / "dataset-cache"
    searches: list[Search] = []
    for job in jobs:
        if arms and job["arm"] not in arms:
            continue
        directory = run_dir / "jobs" / job["arm"] / job["name"]
        status_path = directory / "status.json"
        if not status_path.exists():
            continue
        if not failed and json.loads(status_path.read_text()).get("returncode"):
            continue
        cached = cache_dir / job["arm"] / f"{job['name']}.pkl"
        if (
            cache
            and cached.exists()
            and cached.stat().st_mtime > status_path.stat().st_mtime
        ):
            with cached.open("rb") as stream:
                searches.extend(pickle.load(stream))
            continue
        loaded = list(_load_job(job, directory))
        if cache:
            cached.parent.mkdir(parents=True, exist_ok=True)
            with cached.open("wb") as stream:
                pickle.dump(loaded, stream)
        searches.extend(loaded)
    return searches
