from __future__ import annotations

import contextlib
import functools
import math
import time
from typing import TYPE_CHECKING
from typing import Any

from .. import exc
from .._process_state import own_settings
from .benchmark_provider import _baseline_failure_is_unrecoverable
from .benchmark_provider import _MultiShapeAutotuneArgs
from .effort_profile import get_effort_profile
from .finite_search import FiniteSearch
from .kernel_args import _clone_args
from .surrogate_pattern_search import LFBOTreeSearch

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..runtime.config import Config
    from ..runtime.kernel import BoundKernel
    from .base_search import _AutotunableKernel


# What starting a benchmark worker and timing the kernel's few configs take, and what a
# search takes beyond its budget: the start of its worker and its last batch.
_COMPARISON_SECONDS = 8.0
_SEARCH_OVERHEAD_SECONDS = 6.0
# One launch for all loops is tuned as well, unless it has many elements and takes this
# many times as long as the launches of the loops, all of them untuned,
_FAR_BEHIND = 2.0
# or the budget leaves each search fewer seconds than this.
_SHORTEST_SEARCH_SECONDS = 20
# No search starts with fewer seconds than this.
_LEAST_SECONDS = 5


class LoopSearch(FiniteSearch):
    """Tune each top-level loop of a kernel alone, as the kernel that holds only it.

    The loops of such a kernel can launch one after another, each with a config of its
    own (``Backend.separate_loops``). The time of a call is the sum of theirs, so the best
    config of a loop does not depend on those of the others, and a search over the knobs
    of all of them would have to find the good values of one loop together with those of
    the next.

    Each loop is tuned by the default search of its kernel, on the arguments that the call
    passes to it: the loops before it have run. Small loops can be faster in one launch,
    which is tuned as well then, or alone where the seconds do not suffice for both. The
    searches share ``autotune_budget_seconds``, and what they chose is timed side by side
    at last, with the fastest of the starting configs and the user's seeds.

    Args:
        options: What the default search of each loop is asked for, by the names of its
            arguments.
    """

    @classmethod
    def takes(cls, bound_kernel: BoundKernel, args: Sequence[object]) -> bool:
        return (
            not isinstance(args, _MultiShapeAutotuneArgs)
            and bound_kernel.env.backend.separate_loops(bound_kernel) is not None
        )

    def __init__(
        self, kernel: _AutotunableKernel, args: Sequence[object], **options: object
    ) -> None:
        bound = _bound(kernel)
        parts = bound.env.backend.separate_loops(bound)
        if parts is None:
            raise exc.BackendUnsupported(
                bound.env.backend.name, "a launch for each top-level loop"
            )
        self._parts = parts
        self._options: dict[str, Any] = options
        self._defaults = parts.defaults
        apart, together = parts.joined(self._defaults), parts.shared()
        # (Where no launch takes all loops, the search still compares two configs.)
        super().__init__(kernel, args, configs=[apart, together or apart])

    def _algorithm_cache_policy(self) -> dict[str, object] | None:
        # (What the kernel's own fingerprint says of its compiler's defaults and seeds.)
        loops = [
            loop.config_spec.cache_fingerprint_hash() for loop in self._parts.loops
        ]
        return {"loop_version": 1, "loops": loops}

    def _autotune(self) -> Config:
        seeds = self.config_gen.user_seed_flat_config_pairs(
            self._autotune_seed_configs(), self.log
        )
        self.configs += [config for _flat, config in seeds]
        results = self.benchmark_batch(
            self.configs, desc="Loops", raise_if_no_viable_config=False
        )
        times = [
            result.perf if math.isfinite(result.perf) else math.inf
            for result in results
        ]
        together, apart = self._searches(*times[:2])
        # (Each config meets the user's filter, which may change it, once. That of a loop
        # alone has met none.)
        finalists: list[Config] = []
        if apart:
            tuned = self._tuned_apart(len(self._parts.loops) + together)
            finalists += self._apply_config_filter(tuned)[0]
        if together:
            finalists += self._tuned_together()
        if (fastest := min(times)) < math.inf:
            start = results[times.index(fastest)].config
            if not finalists:
                # No search ran, or none found a config.
                return start
            finalists.append(start)
        if not finalists:
            raise exc.NoConfigFound
        self.configs = finalists
        # These few are timed whatever the searches left of the budget, and side by side:
        # the reading that a starting config has is from before the searches.
        with (
            self._with_settings(
                autotune_budget_seconds=None, autotune_config_filter=None
            ),
            self.benchmark_provider.fresh_source_timings(),
        ):
            return super()._autotune()

    def _tuned_apart(self, searches: int) -> list[Config]:
        """The config with the best launch of each loop, if every loop has one that runs and
        there was time to tune the first.  ``searches`` are still to come, those of the
        loops first."""
        chosen = list(self._defaults)
        tuned = 0
        for index, loop in enumerate(self._parts.loops):
            args = None
            if self._has_time(self._next_budget(searches - index)):
                # The loops ahead of it run here, each with a config that ran in its
                # search.
                args = self._parts.arguments(chosen, index, self._candidate_args())
            # (That took time as well.)
            budget = self._next_budget(searches - index)
            if args is None or not self._has_time(budget):
                self.log(f"no time to tune {loop.kernel.name} and the loops after it")
                break
            start = time.perf_counter()
            with own_settings(loop.settings):
                loop.settings.autotune_budget_seconds = budget
                loop.settings.autotune_random_seed = self.settings.autotune_random_seed
                found = _found(functools.partial(loop.autotune, args, **self._options))
            if found is None:
                self.log(f"{loop.kernel.name}: no config runs alone")
                return []
            chosen[index] = found
            tuned += 1
            self.log(f"{loop.kernel.name}: tuned in {time.perf_counter() - start:.0f}s")
        return [self._parts.joined(chosen)] if tuned else []

    def _candidate_args(self) -> Sequence[object]:
        """What every candidate of the kernel gets: the arguments of the call, and copies of
        those that it writes.  The user's ``autotune_baseline_fn`` may leave such an argument
        alone, and the loops ahead of one would leave it half done for all that run later."""
        written = {
            *self.benchmark_provider.mutated_arg_indices,
            *self.kernel.written_arg_indices(self.args),
        }
        return (
            _clone_args(self.args, None, idx_to_clone=sorted(written))
            if written
            else self.args
        )

    def _searches(self, apart: float, together: float) -> tuple[bool, bool]:
        """Whether to tune one launch for all loops, and whether to tune the loops, which
        take ``together`` and ``apart`` untuned."""
        if self._parts.shared() is None:
            return False, True
        # (Rows of 256 x 256 elements divided by their norms: after a search one launch
        # takes 3.1 us on a GB300 and two take 5.7, untuned 24.6 and 6.7.)
        few = self._parts.few_elements
        budget = self._next_budget(len(self._parts.loops) + 1)
        if budget is not None and budget < _SHORTEST_SEARCH_SECONDS:
            one_launch = few or together < apart
            return one_launch, not one_launch
        return few or together <= _FAR_BEHIND * apart, True

    def _next_budget(self, searches: int) -> int | None:
        """The seconds for the next of ``searches`` searches: an equal part of those left
        ahead of the last comparison, less what a search takes to start and to stop."""
        left = self._autotune_budget_left_seconds()
        if left is None:
            return None
        return int((left - _COMPARISON_SECONDS) / searches - _SEARCH_OVERHEAD_SECONDS)

    @staticmethod
    def _has_time(budget: int | None) -> bool:
        return budget is None or budget >= _LEAST_SECONDS

    def _tuned_together(self) -> list[Config]:
        """The best config of one launch for all loops, if any ran."""
        overrides = {
            **(self.settings.autotune_config_overrides or {}),
            **self._parts.one_launch,
        }
        budget = self._next_budget(1)
        if not self._has_time(budget):
            return []
        with self._with_settings(
            autotune_config_overrides=overrides, autotune_budget_seconds=budget
        ):
            profile = get_effort_profile(self.settings.autotune_effort)
            arguments = LFBOTreeSearch.get_kwargs_from_profile(profile, self.settings)
            arguments |= self._options
            # pyrefly: ignore [bad-argument-type]
            search = LFBOTreeSearch(self.kernel, self.args, **arguments)
            found = _found(search.autotune)
            return [] if found is None else [found]

    @contextlib.contextmanager
    def _with_settings(self, **values: object) -> Iterator[None]:
        """``values`` as fields of this search's copy of the settings, which the one that
        it starts for one launch of all loops reads as well."""
        before = {name: getattr(self.settings, name) for name in values}
        for name, value in values.items():
            setattr(self.settings, name, value)
        try:
            yield
        finally:
            for name, value in before.items():
                setattr(self.settings, name, value)


def _found(search: Callable[[], Config]) -> Config | None:
    """What ``search`` returns, or None where no config ran: of its candidates, or of those
    it takes the baseline's results from."""
    try:
        return search()
    except (exc.NoConfigFound, exc.InvalidConfig) as error:
        if _baseline_failure_is_unrecoverable(error):
            # The device may be in a bad state.
            raise
        return None


def _bound(kernel: _AutotunableKernel) -> BoundKernel:
    from ..runtime.kernel import BoundKernel

    assert isinstance(kernel, BoundKernel)
    return kernel
