"""Choose configs with a config model, without running any.

``rank_configs`` searches a bound kernel's config space against a
``ConfigModel``: it scores the kernel's default config, its compiler seeds
and random configs, then repeatedly scores the single-knob neighbours of
those of the best few it has not expanded yet (the moves ``PatternSearch``
makes, from ``ConfigGeneration``'s flat space, so every candidate is a
normalized config of the kernel), until a round finds nothing better.
Scoring a config computes its features and evaluates the model,
microseconds where timing one takes a compile and a benchmark; computing
the features is most of that cost.

The search stays near the seeds on purpose: a model is wrong most often
where it saw no data, and an unconstrained optimizer finds exactly the
configs it wrongly scores well. ``rank_configs`` returns the configs it
scored, best first, so a caller can take the first (no timing) or
time the first few and keep the fastest.

``ConfigModelSearch`` is that as an autotuner (the kernel's
``autotune_config_model`` setting, or ``HELION_AUTOTUNER=ConfigModelSearch``):
it ranks the kernel's configs with the model it is given, else the one the
setting names, else the one Helion ships for the backend, and times the best
``top_k`` (moving down the ranking past configs that fail), or with
``top_k=0`` returns the first that the config filters pass without
timing it.
"""

from __future__ import annotations

import dataclasses
import math
import random
from typing import TYPE_CHECKING
from typing import cast

from ... import exc
from ...exc import InvalidConfig
from ...runtime.config_cache import ConfigCache
from ...runtime.config_cache import ConfigSet
from ..base_search import BaseSearch
from .features import kernel_features
from .model import ConfigModel
from .shipped import BUILTIN
from .shipped import find_config_model

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel
    from ...runtime.settings import Settings
    from ..base_search import _AutotunableKernel
    from ..config_generation import ConfigGeneration
    from ..config_generation import FlatConfig
    from ..effort_profile import AutotuneEffortProfile


@dataclasses.dataclass
class RankedConfig:
    config: Config
    # Predicted log2 slowdown over the kernel's best config (lower is better).
    score: float
    # Where the candidate came from: "default", "seed", "random" or "neighbor".
    origin: str


def rank_configs(
    bound_kernel: BoundKernel,
    model: ConfigModel,
    *,
    random_configs: int = 64,
    beam: int = 8,
    max_rounds: int = 8,
    seed: int = 0,
    generation: ConfigGeneration | None = None,
) -> list[RankedConfig]:
    """Every config the search scored for ``bound_kernel``, best first
    (empty when the spec admits none). ``generation`` is the config space to
    search (the spec's own by default)."""
    env = bound_kernel.env
    spec = env.config_spec
    with env:
        host_function = bound_kernel.host_function
        assert host_function is not None
        features = kernel_features(host_function.device_ir, env)
        if generation is None:
            generation = spec.create_config_generation()
        # The backend's own config features when the model trained with them.
        surface = spec.search_surface if model.uses_surface else None
        model.check_compatible(features, surface)
        # Keyed as compiled configs are, so 1 and True stay distinct.
        scored: ConfigCache[RankedConfig] = ConfigCache()
        flats: ConfigCache[FlatConfig] = ConfigCache()

        def add(candidates: list[tuple[FlatConfig, Config]], origin: str) -> None:
            fresh = [(f, c) for f, c in candidates if c not in scored]
            if not fresh:
                return
            scores = model.score(features, [c.config for _, c in fresh], surface)
            for (flat, config), score in zip(fresh, scores, strict=True):
                scored[config] = RankedConfig(config, float(score), origin)
                flats[config] = flat

        default = generation.default_flat_config_pair()
        add([default] if default is not None else [], "default")
        add(generation.seed_flat_config_pairs(), "seed")
        # Half the draws from the backend's value priors, as a search's
        # starting population takes them.
        state = random.getstate()
        random.seed(seed)
        try:
            draws = [
                generation.biased_random_flat() if i % 2 else generation.random_flat()
                for i in range(random_configs)
            ]
        finally:
            random.setstate(state)
        add(
            [p for f in draws if (p := _canonical(generation, f)) is not None], "random"
        )
        if not scored:
            return []

        best = min(r.score for r in scored.values())
        expanded = ConfigSet()
        for _ in range(max_rounds):
            top = [
                r
                for r in sorted(scored.values(), key=lambda r: r.score)[:beam]
                if r.config not in expanded
            ]
            neighbors: list[tuple[FlatConfig, Config]] = []
            for ranked in top:
                expanded.add(ranked.config)
                for move in generation.coordinate_neighbor_projections(
                    flats[ranked.config]
                ):
                    if move.outcome == "invalid":
                        generation.invalid_config_count += 1
                    elif (
                        move.outcome == "candidate"
                        and move.flat_values is not None
                        and move.config is not None
                    ):
                        neighbors.append((move.flat_values, move.config))
            add(neighbors, "neighbor")
            round_best = min(r.score for r in scored.values())
            if round_best >= best:
                break
            best = round_best
    return sorted(scored.values(), key=lambda r: r.score)


def _canonical(
    generation: ConfigGeneration, flat: FlatConfig
) -> tuple[FlatConfig, Config] | None:
    """The normalized flat config and config of ``flat``, or None (counted
    as an invalid config of the search) when the spec rejects it."""
    try:
        return generation.canonicalize_flat(flat)
    except InvalidConfig:
        generation.invalid_config_count += 1
        return None


class ConfigModelSearch(BaseSearch):
    """Rank a kernel's configs with a ``ConfigModel`` (``rank_configs``) and
    time them best first, ``top_k`` at a time, keeping the fastest of the
    first batch with a config that runs and passes the accuracy check; with
    ``top_k=0``, return the model's first choice that the config filters
    (the user's ``autotune_config_filter`` and the backend's) pass, untimed
    (the search still compiles the default config for its baseline
    output)."""

    # Batches of ``top_k`` timed before giving up on the ranking.
    max_batches = 4
    # Its winners are a model's choices: keyed apart from the default
    # search's, and by the model's contents and top_k.
    keys_cache_by_algorithm = True

    def __init__(
        self,
        kernel: _AutotunableKernel,
        args: Sequence[object],
        *,
        model: ConfigModel | str | None = None,
        top_k: int = 1,
    ) -> None:
        super().__init__(kernel, args)
        if top_k < 0:
            raise ValueError(f"top_k must be at least 0, got {top_k}")
        if model is None:
            # The model the kernel's settings name, else the one Helion ships.
            name = self.settings.autotune_config_model or BUILTIN
            model, reason = find_config_model(name, self.settings.backend)
            if model is None:
                raise ValueError(
                    f"ConfigModelSearch needs a model: autotune_config_model={name!r} "
                    f"names none for this kernel ({reason})"
                )
        elif isinstance(model, str):
            model = ConfigModel.load(model)
        self.model_digest = model.digest
        self.model = model
        self.top_k = top_k
        self.config_gen: ConfigGeneration = self.config_spec.create_config_generation(
            overrides=self.settings.autotune_config_overrides or None,
            advanced_controls_files=self.settings.autotune_search_acf or None,
            process_group_name=kernel.env.process_group_name,
        )

    @classmethod
    def get_kwargs_from_profile(
        cls, profile: AutotuneEffortProfile, settings: Settings
    ) -> dict[str, object]:
        """``top_k`` from the kernel's ``autotune_config_model_top_k``."""
        return {"top_k": settings.autotune_config_model_top_k}

    def _algorithm_cache_policy(self) -> dict[str, object] | None:
        return {
            "config_model_search_version": 1,
            "model": self.model_digest,
            "top_k": self.top_k,
        }

    def _generation_invalid_config_count(self) -> int:
        return self.config_gen.invalid_config_count

    def _autotune(self) -> Config:
        ranked = rank_configs(
            cast("BoundKernel", self.kernel),
            self.model,
            generation=self.config_gen,
            seed=self.settings.autotune_random_seed,
        )
        if not ranked:
            raise exc.NoConfigFound
        if self.top_k == 0:
            for r in ranked:
                passing, _ = self._apply_config_filter([r.config], record_trace=False)
                if passing:
                    self.log(
                        f"config model choice (untimed): score {r.score:.3f} "
                        f"({r.origin}) {passing[0]}"
                    )
                    return passing[0]
            raise exc.NoConfigFound
        for batch_index in range(self.max_batches):
            start = batch_index * self.top_k
            batch = ranked[start : start + self.top_k]
            if not batch:
                break
            for i, r in enumerate(batch, start + 1):
                self.log(
                    f"config model rank {i}: score {r.score:.3f} ({r.origin}) "
                    f"{r.config}"
                )
            best_config = None
            best_time = math.inf
            results = self.benchmark_batch(
                [r.config for r in batch],
                desc="Benchmarking",
                raise_if_no_viable_config=False,
            )
            for result in results:
                if math.isfinite(result.perf) and result.perf < best_time:
                    best_time = result.perf
                    best_config = result.config
            if best_config is not None:
                return best_config
            self.log(
                f"config model: no viable config among ranks {start + 1}-"
                f"{start + len(batch)}"
            )
        raise exc.NoConfigFound
