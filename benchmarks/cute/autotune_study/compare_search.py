"""Time the configs several searches selected for one kernel, together.

A plugin of ``instrument.py`` (``--plugin compare_search.py``, with
``HELION_AUTOTUNER=CompareSearch``). Two searches that ran in two processes
cannot be compared by the readings each reported: the GPU's state differs,
and a search's candidate window and its re-timings are not on one scale. This
class times the configs named in the plan in one process and reads them
again, interleaved, a few rounds.

``AUTOTUNE_STUDY_PLAN`` names, search by search of the process,
``{"kernel": NAME, "configs": {LABEL: config, ...}}``. The kernel's compiler
seeds join them (``seed:<i>``, at most ``COMPARE_MAX_SEEDS``, most different
first) with the config the kernel runs with untuned (``untuned``), so that
the best seed and the untuned kernel are read on the same scale.
``AUTOTUNE_STUDY_OUT/compare-<n>.json`` keeps every label's config id, first
reading and re-readings. The search returns the config that read fastest
among the ones it read again, by the median of those re-readings.
"""

from __future__ import annotations

import itertools
import json
import math
import os
from pathlib import Path
import statistics
from typing import TYPE_CHECKING
from typing import Any

import helion
from helion import autotuner
from helion.autotuner.base_search import PopulationBasedSearch
from helion.autotuner.search_space_logger import canonical_config_id

if TYPE_CHECKING:
    from helion.autotuner.base_search import PopulationMember
    from helion.autotuner.config_generation import FlatConfig
    from helion.runtime.config import Config

_ordinals = itertools.count()
COMPARE_MAX_SEEDS = int(os.environ.get("COMPARE_MAX_SEEDS", "32"))
COMPARE_ROUNDS = int(os.environ.get("COMPARE_ROUNDS", "3"))
# Seeds read again with the named configs (the fastest by their first reading).
COMPARE_SEED_FINALISTS = 3


def most_different_first(flats: list[FlatConfig], limit: int) -> list[int]:
    """The positions of at most ``limit`` of ``flats``: the first, then each
    time the one that differs most, in its number of coordinates, from the
    nearest one taken. One pass over the rest per position: a kernel can
    have thousands of seeds (examples/matmul_split_k.py: 2956)."""
    if not flats:
        return []
    taken = [0]
    rest = list(range(1, len(flats)))
    # Each remaining config's distance to the nearest one taken.
    nearest = [len(flats[0])] * len(rest)
    while rest and len(taken) < limit:
        last = flats[taken[-1]]
        nearest = [
            min(known, sum(a != b for a, b in zip(flats[i], last, strict=True)))
            for known, i in zip(nearest, rest, strict=True)
        ]
        chosen = nearest.index(max(nearest))
        taken.append(rest.pop(chosen))
        nearest.pop(chosen)
    return taken


class CompareSearch(PopulationBasedSearch):
    """Times the plan's named configs, the compiler's seeds and the untuned
    config in one process (module docstring)."""

    def _algorithm_cache_policy(self) -> dict[str, object]:
        return {"compare_version": 1, "plan": os.environ.get("AUTOTUNE_STUDY_PLAN")}

    def _final_selection_enabled(self) -> bool:
        return False

    def _first(self, member: PopulationMember) -> float:
        own = member.perfs[member.timer_readings_from :] or member.perfs
        return own[0] if own and math.isfinite(own[0]) else math.inf

    def _autotune(self) -> Config:
        ordinal = next(_ordinals)
        path = os.environ.get("AUTOTUNE_STUDY_PLAN")
        searches = json.loads(Path(path).read_text())["searches"] if path else []
        entry: dict[str, Any] = searches[ordinal] if ordinal < len(searches) else {}
        record: dict[str, Any] = {
            "ordinal": ordinal,
            "plan_kernel": entry.get("kernel"),
            "configs": {},
        }
        labelled: list[tuple[str, FlatConfig]] = []
        for label, config in entry.get("configs", {}).items():
            failures: list[str] = []
            pair = self.config_gen.transfer_seed(
                helion.Config.from_dict(config),
                log_func=failures.append,
                label=f"config {label}",
            )
            if pair is None:
                record["configs"][label] = {"error": failures[0]}
                continue
            labelled.append((label, pair[0]))
        seeds = [flat for flat, _config in self.config_gen.seed_flat_config_pairs()]
        for position in most_different_first(seeds, COMPARE_MAX_SEEDS):
            labelled.append((f"seed:{position}", seeds[position]))
        untuned = self.config_gen.transfer_seed(self.config_spec.default_config())
        if untuned is not None:
            labelled.append(("untuned", untuned[0]))
        record["seeds"] = len(seeds)

        members: list[PopulationMember] = []
        of_label: dict[str, PopulationMember] = {}
        for label, flat in labelled:
            member = self.make_unbenchmarked(flat)
            if member is None:
                record["configs"][label] = {"error": "invalid config"}
                continue
            same = next((m for m in members if m.config == member.config), None)
            if same is None:
                members.append(member)
                same = member
            of_label[label] = same
        self.log(f"CompareSearch: {len(of_label)} labels, {len(members)} configs")
        self.population = list(members)
        self.benchmark_initial_population(self.population)
        alive = [m for m in self.population if math.isfinite(self._first(m))]
        named = {
            id(member): member
            for label, member in of_label.items()
            if not label.startswith("seed:") and any(member is m for m in alive)
        }
        seed_members = [
            member
            for label, member in of_label.items()
            if label.startswith("seed:") and any(member is m for m in alive)
        ]
        for member in sorted(seed_members, key=self._first)[:COMPARE_SEED_FINALISTS]:
            named.setdefault(id(member), member)
        again = list(named.values())
        rereads: dict[int, list[float]] = {id(member): [] for member in again}
        for _ in range(COMPARE_ROUNDS):
            before = [len(member.perfs) for member in again]
            self.rebenchmark(again, desc="Compare", allow_single=True)
            for member, count in zip(again, before, strict=True):
                if len(member.perfs) > count and math.isfinite(member.perfs[-1]):
                    rereads[id(member)].append(member.perfs[-1])
        for label, member in of_label.items():
            readings = rereads.get(id(member), [])
            record["configs"][label] = {
                "config_id": canonical_config_id(member.config),
                "status": member.status,
                "first": self._first(member),
                "readings": readings,
                "reading": statistics.median(readings) if readings else None,
            }
        record["traces_candidates"] = self.traces_candidates
        out = os.environ.get("AUTOTUNE_STUDY_OUT")
        if out:
            Path(out, f"compare-{ordinal:03d}.json").write_text(
                json.dumps(record, indent=1, default=repr)
            )

        if not alive:
            raise helion.exc.NoConfigFound
        # First readings and re-readings are not on one scale, so the pick is
        # among the members read again, by their re-readings alone. Where no
        # re-reading succeeded, every live member has its first reading only.
        confirmed = [member for member in again if rereads[id(member)]]
        if not confirmed:
            return min(alive, key=self._first).config
        return min(
            confirmed, key=lambda member: statistics.median(rereads[id(member)])
        ).config


def register() -> None:
    autotuner.search_algorithms["CompareSearch"] = CompareSearch
