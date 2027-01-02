from __future__ import annotations

from typing import TYPE_CHECKING

from .._process_state import own_settings
from .._process_state import seeded_random
from .base_search import normalize_autotune_seed_configs
from .effort_profile import RANDOM_SEARCH_DEFAULTS
from .finite_search import FiniteSearch

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..autotuner.effort_profile import AutotuneEffortProfile
    from .base_search import _AutotunableKernel
    from helion.runtime.settings import Settings


class RandomSearch(FiniteSearch):
    """
    Implements a random search algorithm for kernel autotuning.

    This class generates a specified number of random configurations
    for a given kernel and evaluates their performance.

    Inherits from:
        FiniteSearch: A base class for finite configuration searches.

    Attributes:
        kernel: The kernel to be tuned (any ``_AutotunableKernel``).
        args: The arguments to be passed to the kernel.
        count: The number of random configurations to generate.
    """

    def __init__(
        self,
        kernel: _AutotunableKernel,
        args: Sequence[object],
        count: int = RANDOM_SEARCH_DEFAULTS.count,
    ) -> None:
        self.count = count
        config_gen = kernel.config_spec.create_config_generation(
            overrides=kernel.settings.autotune_config_overrides or None,
            advanced_controls_files=kernel.settings.autotune_search_acf or None,
            process_group_name=kernel.env.process_group_name,
        )
        seed_configs = list(normalize_autotune_seed_configs(kernel.settings))
        # Drawn from ``autotune_random_seed``, as every other search draws its
        # configs (``BaseSearch._prepare``), and with the caller's stream put
        # back: a search built only to look its result up in the cache draws
        # nothing from it.
        with (
            own_settings(kernel.settings),
            seeded_random(kernel.settings.autotune_random_seed),
        ):
            configs = config_gen.random_population(
                count,
                user_seed_configs=seed_configs,
            )
        super().__init__(kernel, args, configs=configs)
        # ``config_gen`` above is a throwaway generator used only to build the
        # random population; FiniteSearch created ``self.config_gen`` separately.
        # Carry over the count of configs it rejected as InvalidConfig so the
        # search-space logger reports them as explored-invalid.
        self.config_gen.invalid_config_count += config_gen.invalid_config_count

    @classmethod
    def get_kwargs_from_profile(
        cls, profile: AutotuneEffortProfile, settings: Settings
    ) -> dict[str, object]:
        assert profile.random_search is not None
        return {
            "count": profile.random_search.count,
        }

    def _algorithm_cache_policy(self) -> dict[str, object] | None:
        # The generated configs are a stochastic realization, not policy.
        return {"random_version": 1, "count": self.count}
