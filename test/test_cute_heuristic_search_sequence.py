"""``HeuristicSearch`` on a CuTe kernel that runs behind another one, on a
device: where the search reads its candidates from the CUDA activity trace
behind the kernel before them, a reading holds the gap between the two
launches, and the first config after the seeds is the incumbent launched as
a programmatic dependent. A search that keeps CUDA events behind the same
kernel, one that is timed behind it in back-to-back cycles, and one that is
timed alone, spend that trial on the policy's other moves. (What the policy
holds and when the search asks for its sequence moves, on scripted readings:
``test_cute_heuristic_search_policy.py`` and ``test_heuristic_search.py``.)"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.autotune.flash_surface import pdl_searched
from helion._testing import DEVICE
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfRocm
from helion.autotuner.benchmark_prelude import KernelSequence
from helion.autotuner.benchmark_prelude import timed_behind
from helion.autotuner.heuristic_search import HeuristicSearch
import helion.language as hl

if TYPE_CHECKING:
    from helion.autotuner.base_search import PopulationMember
    from helion.runtime.kernel import BoundKernel

# DEVICE names "cuda" without asking whether a device is visible, so ask.
pytestmark = pytest.mark.skipif(
    DEVICE.type != "cuda" or not torch.cuda.is_available(), reason="requires CUDA"
)

PDL = "cute_pdl"
SEEDS = 3


@helion.kernel(static_shapes=True, autotune_effort="none")
def _work(x: torch.Tensor) -> torch.Tensor:
    """The kernel before the searched one: arithmetic on operands that stay
    in L2 (24 us untuned on a B200), so that the device is still running it
    when the host has queued the next launch, and runs it alike every time
    (the trace timer reads the next kernel from where this one ends)."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        value = x[tile]
        for _ in range(24):
            value = torch.sin(value) * 0.75 + 0.25
        out[tile] = value
    return out


@helion.kernel(static_shapes=True, autotune_prelude_regime="flush")
def _short(y: torch.Tensor) -> torch.Tensor:
    """A kernel of a few microseconds: its launch gap is as long as it is.
    Behind ``_work`` its searches flush before every timed call, whatever
    ``HELION_AUTOTUNE_PRELUDE_REGIME`` says."""
    out = torch.empty_like(y)
    for tile in hl.tile(y.size()):
        out[tile] = y[tile] * 2.0 + 1.0
    return out


# ``_short`` for a search that is timed behind ``_work`` in back-to-back
# cycles of the two (``autotune_prelude_regime``), set before the kernel is
# bound as helion.inductor sets it.
_short_in_cycles = helion.kernel(static_shapes=True, autotune_prelude_regime="cycle")(
    _short.fn
)


@pytest.mark.slow
@pytest.mark.timeout(300)
@skipIfRocm("the benchmark worker's CUDA timers")
@skipIfRefEagerMark("ref mode runs no autotuner search")
def test_a_search_on_the_trace_behind_a_kernel_tries_the_dependent_launch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Four searches of ``_short`` that time its seeds and one config more.
    Behind ``_work`` and on the trace, that config is the incumbent as a
    programmatic dependent. Behind ``_work`` with a worker that cannot
    trace, the search keeps CUDA events and times no dependent launch, and
    neither does the search alone, nor the one behind ``_work`` in the
    ``cycle`` regime, whose worker reads CUDA-graph replays of cycles of
    the two kernels, including its initial population. (On a B200 the
    dependent launch starts under the tail of ``_work``, reads shorter by
    the launch gap and is returned. The test does not ask for that: the
    search decides by readings of separate windows, which the scripted
    tests script.)"""
    for name in (
        "HELION_AUTOTUNE_L2_FLUSH",
        "HELION_AUTOTUNE_FINAL_L2_FLUSH",
        "HELION_AUTOTUNE_TARGET_REGIME",
        "HELION_BENCHMARK_CUDAGRAPH",
    ):
        monkeypatch.delenv(name, raising=False)
    x = torch.rand(1 << 20, device=DEVICE)
    produced = _work(x)
    work = _work.bind((x,))
    sequence = KernelSequence()
    sequence.record(
        work.compile_config(work._config, allow_print=False), (x,), produced
    )
    args = (produced,)
    bound = _short.bind(args)
    if not pdl_searched(bound.config_spec):
        pytest.skip("no search flips cute_pdl on this device (it needs sm_90)")
    # The seeds a search times before its first move: at most SEEDS of the
    # kernel's compiler seeds. (Without any, a search starts from the
    # default config and walks the loop geometry before most of its moves:
    # another search than the one this test is of.)
    compiler_seeds = HeuristicSearch(bound, args).config_gen.seed_flat_config_pairs()
    if not compiler_seeds:
        pytest.skip("the kernel has no compiler seeds")
    seeds = min(SEEDS, len(compiler_seeds))

    def searched(
        kernel: BoundKernel[object] = bound,
    ) -> tuple[HeuristicSearch, helion.Config]:
        search = HeuristicSearch(
            kernel, args, max_trials=seeds + 1, seed_trials=seeds, restart_batch=0
        )
        return search, search.autotune()

    def dependents(search: HeuristicSearch) -> list[PopulationMember]:
        return [m for m in search.population if m.config.config.get(PDL) is True]

    def but_for_the_launch(member: PopulationMember) -> dict[str, object]:
        return {
            key: value
            for key, value in member.config.config.items()
            if not key.startswith(PDL)
        }

    alone, _best = searched()
    assert alone._benchmark_prelude is None
    assert not dependents(alone)
    assert not alone._reads_launch_gaps()

    with timed_behind(sequence.prelude(args)):
        behind, best = searched()
        in_cycles, _best = searched(_short_in_cycles.bind(args))
        with monkeypatch.context() as untraced:
            # (as in a build without CUDA activity, or with another tool
            # holding the activity API)
            untraced.setattr(
                HeuristicSearch, "_kernel_timer_usable", lambda self: False
            )
            on_events, _best = searched()
    assert on_events._benchmark_prelude is not None
    assert not on_events.traces_candidates
    assert not dependents(on_events)
    assert not on_events._reads_launch_gaps()

    assert in_cycles._benchmark_prelude is not None
    assert in_cycles.settings.autotune_prelude_regime == "cycle"
    assert not in_cycles.reads_kernel_durations
    assert not dependents(in_cycles)
    assert not in_cycles._reads_launch_gaps()

    assert behind._benchmark_prelude is not None
    if not behind.traces_candidates:
        pytest.skip(
            "the CUDA activity trace did not read the kernel's first configs "
            "behind its predecessor (another tool holds it, or a busy device): "
            "the search kept CUDA events"
        )
    assert behind._reads_launch_gaps()
    plain = [m for m in behind.population if m.config.config.get(PDL) is False]
    (move,) = behind.policy.sequence_moves
    assert move.below_us is not None
    readings_us = [1000.0 * behind._first(m) for m in plain]
    if any(math.isfinite(us) and us >= move.below_us for us in readings_us):
        # (the move is due while the incumbent, one of these with a
        # reading, reads under its bound)
        pytest.skip(
            "a config read 100 us or more behind the kernel's predecessor (a "
            "stalled device): the launch move may not have been due"
        )
    # The config after the seeds is the launch move's: a config the search
    # timed with the launch off, as a programmatic dependent. (Where a
    # seed cost no trial, a move after it may have timed one more config,
    # made from this one if it won.)
    assert any(
        but_for_the_launch(member) == but_for_the_launch(dependent)
        for dependent in dependents(behind)
        for member in plain
    )
    # Whichever of the two launches the search's readings chose, the
    # kernel computes what it computes.
    out = bound.compile_config(best, allow_print=False)(*args)
    torch.testing.assert_close(out, produced * 2.0 + 1.0)
