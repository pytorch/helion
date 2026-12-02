"""The CuTe policy of ``HeuristicSearch``: the module in the tree is what the
generator prints from its policy file, and its moves are timed where their
gates say. The searches run on kernels bound on CPU with scripted readings,
so nothing compiles and no GPU is needed."""

from __future__ import annotations

import ast
import dataclasses
import functools
import json
import logging
import os
from pathlib import Path
from typing import TYPE_CHECKING
from unittest.mock import patch

from benchmarks.cute.autotune_study import policy_module
import pytest
import torch

import helion
from helion._compiler.cute.autotune import heuristic_search_policy
from helion._compiler.cute.autotune.heuristic_search_policy import CUTE_BURST_MOVES
from helion._compiler.cute.autotune.heuristic_search_policy import CUTE_HEURISTIC_POLICY
from helion._compiler.cute.autotune.heuristic_search_policy import cute_heuristic_policy
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.search_harness import skip_accuracy_baseline
from helion.autotuner.base_search import BenchmarkResult
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.benchmarking import times_replay_bursts
from helion.autotuner.heuristic_policy import HeuristicMove
from helion.autotuner.heuristic_search import HeuristicSearch
import helion.language as hl

if TYPE_CHECKING:
    from helion.autotuner.base_search import PopulationMember
    from helion.runtime.config import Config
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

POLICY_FILE = (
    Path(policy_module.__file__).parent / "policies/b200-bb33-budget100-round5.json"
)
# The switch of the policy's first move and the ones it turns on with it,
# and the launch knob.
SWITCHES = ("cute_warp_fp32_redux", "cute_tail_peel", "cute_defer_tile_reduce")
PDL = "cute_pdl"
# The environment of a search that times bursts of back-to-back calls.
BURSTS = {"HELION_AUTOTUNE_L2_FLUSH": "replay", "HELION_BENCHMARK_CUDAGRAPH": "1"}
SEEDS = 3
# The prelude of a search that is timed behind one earlier kernel call.
SEQUENCE = BenchmarkPrelude((PreludeStep(lambda: None, ()),), ())


# The row kernels have static shapes: the tail peel is offered on a static
# extent only.
@helion.kernel(autotune_log_level=logging.CRITICAL, static_shapes=True)
def _row_softmax(x: torch.Tensor) -> torch.Tensor:
    """Rows reduced twice and stored: a kernel that offers the three
    switches."""
    n, m = x.size()
    out = torch.empty_like(x)
    block_m = hl.register_block_size(m)
    for tile_n in hl.tile(n):
        peak = hl.full([tile_n], float("-inf"), dtype=torch.float32)
        for tile_m in hl.tile(m, block_size=block_m):
            peak = torch.maximum(peak, torch.amax(x[tile_n, tile_m], dim=1))
        total = hl.zeros([tile_n], dtype=torch.float32)
        for tile_m in hl.tile(m, block_size=block_m):
            total = total + torch.exp(x[tile_n, tile_m] - peak[:, None]).sum(dim=1)
        for tile_m in hl.tile(m, block_size=block_m):
            out[tile_n, tile_m] = (
                torch.exp(x[tile_n, tile_m] - peak[:, None]) / total[:, None]
            )
    return out


@helion.kernel(autotune_log_level=logging.CRITICAL, static_shapes=True)
def _row_sum(x: torch.Tensor) -> torch.Tensor:
    """Rows summed: a kernel that offers the tail peel and the deferred
    reduce, and has no reduction for the first switch."""
    n, m = x.size()
    out = torch.empty([n], dtype=x.dtype, device=x.device)
    block_m = hl.register_block_size(m)
    for tile_n in hl.tile(n):
        total = hl.zeros([tile_n], dtype=torch.float32)
        for tile_m in hl.tile(m, block_size=block_m):
            total = total + x[tile_n, tile_m].sum(dim=1)
        out[tile_n] = total
    return out


@helion.kernel(autotune_log_level=logging.CRITICAL)
def _pointwise(x: torch.Tensor) -> torch.Tensor:
    """A pointwise kernel: it offers none of the switches."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.exp(x[tile])
    return out


@functools.cache
def _bound(
    name: str, in_cycles: bool = False
) -> tuple[BoundKernel[object], tuple[torch.Tensor, ...]]:
    """``name``'s kernel, bound on CPU, with its searches behind a sequence
    timed in the ``flush`` regime, or with ``in_cycles`` in the ``cycle``
    regime (``autotune_prelude_regime``), whatever
    ``HELION_AUTOTUNE_PRELUDE_REGIME`` said when the module was imported:
    set before the kernel is bound, as helion.inductor sets it."""
    kernel, args = {
        "row_softmax": (_row_softmax, (torch.zeros(64, 512),)),
        "row_sum": (_row_sum, (torch.zeros(64, 512),)),
        "pointwise": (_pointwise, (torch.zeros(4096),)),
    }[name]
    regime = "cycle" if in_cycles else "flush"
    if kernel.settings.autotune_prelude_regime != regime:
        settings = dataclasses.replace(kernel.settings, autotune_prelude_regime=regime)
        kernel = helion.kernel(settings=settings)(kernel.fn)
    with cpu_target():
        return cpu_bind(kernel, args), args


def _search(
    name: str,
    reading_ms: float,
    environ: dict[str, str],
    *,
    dead_switches: bool = False,
    behind_sequence: bool = False,
    traced: bool = False,
    in_cycles: bool = False,
) -> tuple[list[Config], Config]:
    """The configs a search of ``name`` asks the benchmark for, in order
    (``SEEDS`` seeds, then what one more trial reaches), and the config it
    chooses. Every config reads about ``reading_ms`` and the first seed is
    the fastest. With ``dead_switches`` the switches change no code: a
    config that differs only in them from one asked for before comes back
    as the benchmark provider reports a source alias, deduplicated, with
    that config's compiled function and reading. ``behind_sequence`` and
    ``traced`` are what the search's first batch leaves it with: a prelude
    it is timed behind, and the CUDA activity trace as the timer of its
    candidates (a search behind a sequence takes its readings in the
    benchmark worker, which these searches do not start). ``in_cycles`` is
    the kernel's setting (``_bound``)."""
    asked: list[Config] = []
    # What each compiled config is but for the switches, and its result.
    compiled: list[tuple[dict[str, object], BenchmarkResult]] = []

    def benchmark_batch(
        self: HeuristicSearch,
        configs: list[Config],
        *,
        desc: str = "Benchmarking",
        raise_if_no_viable_config: bool = True,
    ) -> list[BenchmarkResult]:
        results = []
        for config in configs:
            asked.append(config)
            code = {
                key: value
                for key, value in config.config.items()
                if key not in SWITCHES
            }
            first = next(
                (
                    result
                    for other, result in compiled
                    if dead_switches and other == code
                ),
                None,
            )
            if first is not None:
                results.append(
                    BenchmarkResult(
                        config=config,
                        fn=first.fn,
                        perf=first.perf,
                        status="deduplicated",
                        compile_time=None,
                    )
                )
                continue
            result = BenchmarkResult(
                config=config,
                fn=lambda *args, **kwargs: None,
                perf=reading_ms * (1 + 0.01 * len(asked)),
                status="ok",
                compile_time=0.01,
            )
            compiled.append((code, result))
            results.append(result)
        return results

    def rebenchmark(
        self: HeuristicSearch,
        members: list[PopulationMember],
        *,
        desc: str = "Rebenchmarking",
        **kwargs: object,
    ) -> None:
        for member in members:
            member.perfs.append(member.perfs[0])

    def settle(
        self: HeuristicSearch,
        members: list[PopulationMember],
        visited: object = None,
    ) -> None:
        self._benchmark_prelude = SEQUENCE if behind_sequence else None
        self.traces_candidates = traced

    bound, args = _bound(name, in_cycles)
    cleared = {key: "" for key in BURSTS if key not in environ}
    with (
        cpu_target(),
        patch.dict(os.environ, {**cleared, **environ}),
        patch.object(
            HeuristicSearch,
            "benchmark_batch",
            autospec=True,
            side_effect=benchmark_batch,
        ),
        patch.object(
            HeuristicSearch, "rebenchmark", autospec=True, side_effect=rebenchmark
        ),
        patch.object(
            HeuristicSearch,
            "_settle_candidate_timer",
            autospec=True,
            side_effect=settle,
        ),
        skip_accuracy_baseline(),
    ):
        search = HeuristicSearch(bound, args, max_trials=SEEDS + 1, seed_trials=SEEDS)
        best = search.autotune()
    return asked, best


def _first_move(
    name: str, reading_ms: float, environ: dict[str, str], **timer: bool
) -> tuple[Config, Config]:
    """The incumbent after the seeds and the first config a search of
    ``name`` times after them (``_search``)."""
    timed, _best = _search(name, reading_ms, environ, **timer)
    assert len(timed) == SEEDS + 1
    return timed[0], timed[SEEDS]


def _changed(before: Config, after: Config) -> dict[str, object]:
    return {
        key: after.config.get(key)
        for key in (*SWITCHES, PDL)
        if after.config.get(key) != before.config.get(key)
    }


def test_the_module_is_what_the_generator_prints_from_its_policy_file() -> None:
    policy = json.loads(POLICY_FILE.read_text())
    generated = ast.parse(policy_module.module_source(policy, "a policy file"))
    module = ast.parse(Path(heuristic_search_policy.__file__).read_text())
    # (everything but the docstring, which names where the policy is from)
    assert [ast.dump(node) for node in generated.body[1:]] == [
        ast.dump(node) for node in module.body[1:]
    ]
    assert POLICY_FILE.name in (heuristic_search_policy.__doc__ or "")


def test_the_launch_move_leads_where_bursts_are_timed() -> None:
    launch = HeuristicMove(PDL, to=True, below_us=5.0)
    assert (launch,) == CUTE_BURST_MOVES
    assert cute_heuristic_policy(bursts=False) is CUTE_HEURISTIC_POLICY
    assert cute_heuristic_policy(bursts=True).moves == (
        launch,
        *CUTE_HEURISTIC_POLICY.moves,
    )
    keys = [move.key for move in CUTE_HEURISTIC_POLICY.moves]
    assert PDL not in keys
    # every seed has it: a move to it never changed a config
    assert "cute_pair_lane_math" not in keys
    assert CUTE_HEURISTIC_POLICY.moves[0] == HeuristicMove(
        SWITCHES[0], to=True, together=SWITCHES[1:], keep=True
    )


@pytest.mark.parametrize(
    ("environ", "bursts"),
    [
        (BURSTS, True),
        # no graph: every call is flushed and timed alone
        ({"HELION_AUTOTUNE_L2_FLUSH": "replay"}, False),
        # graphs, but a flush before every call
        ({"HELION_BENCHMARK_CUDAGRAPH": "1"}, False),
        # back to back without any flush: not measured, so no launch move
        ({"HELION_AUTOTUNE_L2_FLUSH": "0", "HELION_BENCHMARK_CUDAGRAPH": "1"}, False),
        ({}, False),
    ],
)
def test_a_kernels_policy_follows_how_the_search_times(
    environ: dict[str, str], bursts: bool
) -> None:
    cleared = {key: "" for key in BURSTS if key not in environ}
    bound, _args = _bound("pointwise")
    with patch.dict(os.environ, {**cleared, **environ}):
        assert times_replay_bursts() is bursts
        policy = bound.config_spec.search_surface.heuristic_search_policy(
            bound.config_spec
        )
    assert (policy.moves[0].key == PDL) is bursts


def test_the_first_switch_takes_the_others_a_kernel_offers_along() -> None:
    seed, move = _first_move("row_softmax", 0.02, {})
    assert _changed(seed, move) == dict.fromkeys(SWITCHES, True)
    # a kernel that lacks the first switch spends no trial on the others
    offered = {
        key
        for key, _position in _bound("row_sum")[0]
        .config_spec.create_config_generation()
        ._flat_coordinate_identities()
    }
    assert set(SWITCHES[1:]) <= offered
    for name in ("row_sum", "pointwise"):
        seed, move = _first_move(name, 0.02, {})
        assert _changed(seed, move) == {}, name


def test_switches_that_change_no_code_are_on_for_the_move_after_them() -> None:
    """Where the three switches change none of the incumbent's code, a
    search that drops source aliases gets the joint config back as the
    incumbent's kernel, at no trial. The move stays all the same: the
    incumbent keeps the config it was timed with, and the next move changes
    the config with the switches on."""
    asked, best = _search("row_softmax", 0.02, {}, dead_switches=True)
    # the seeds, the joint config at no trial, and the trial that is left
    assert len(asked) == SEEDS + 2
    seed, joint, after = asked[0], asked[SEEDS], asked[SEEDS + 1]
    assert _changed(seed, joint) == dict.fromkeys(SWITCHES, True)
    assert _changed(seed, after) == dict.fromkeys(SWITCHES, True)
    assert after.config != joint.config
    assert best.config == seed.config


def test_a_short_kernel_in_bursts_tries_a_dependent_launch_first() -> None:
    seed, move = _first_move("pointwise", 0.002, BURSTS)
    assert seed.config[PDL] is False
    assert _changed(seed, move) == {PDL: True}
    # A search keeps the release off for a threaded resident or reload
    # reduction sequence (``_repair_reduction_sequence``), which the row
    # softmax's incumbent is: its launch move comes back as the
    # incumbent, costs no trial, and the switches are the first move.
    seed, move = _first_move("row_softmax", 0.002, BURSTS)
    assert seed.config["cute_reduction_sequence"] == "resident"
    assert seed.config[PDL] is False
    assert _changed(seed, move) == dict.fromkeys(SWITCHES, True)
    # not from 5 us on, and not behind a flush before every call
    seed, move = _first_move("pointwise", 0.005, BURSTS)
    assert _changed(seed, move) == {}
    seed, move = _first_move("row_softmax", 0.005, BURSTS)
    assert _changed(seed, move) == dict.fromkeys(SWITCHES, True)
    seed, move = _first_move("row_softmax", 0.002, {})
    assert _changed(seed, move) == dict.fromkeys(SWITCHES, True)
    seed, move = _first_move("pointwise", 0.002, {})
    assert _changed(seed, move) == {}


def test_the_dependent_launch_is_the_sequence_move_under_100_us() -> None:
    launch = HeuristicMove(PDL, to=True, below_us=100.0)
    assert CUTE_HEURISTIC_POLICY.sequence_moves == (launch,)
    # whichever way the search times: it is the search that says when they
    # are due
    assert cute_heuristic_policy(bursts=True).sequence_moves == (launch,)
    bound, _args = _bound("pointwise")
    with patch.dict(os.environ, dict.fromkeys(BURSTS, "")):
        policy = bound.config_spec.search_surface.heuristic_search_policy(
            bound.config_spec
        )
    assert policy.sequence_moves == (launch,)
    assert PDL not in [move.key for move in policy.moves]


# The readings of 20 us are the trace's or the events', as the case says.
@pytest.mark.parametrize(
    ("behind_sequence", "traced", "in_cycles", "reading_ms", "launched"),
    [
        (True, True, False, 0.02, True),
        (True, True, False, 0.099, True),
        # the bound: 1.0 to 3.1 us of launch gap are 1 to 3.1% of 100 us
        (True, True, False, 0.1, False),
        # behind the sequence on CUDA events: the gap does not show
        (True, False, False, 0.02, False),
        # behind the sequence in cycles: the worker reads CUDA-graph
        # replays there, whichever timer the search settled on
        (True, True, True, 0.02, False),
        # timed alone, on either timer
        (False, True, False, 0.02, False),
        (False, False, False, 0.02, False),
    ],
)
def test_a_search_on_the_trace_behind_a_sequence_tries_a_dependent_launch_first(
    behind_sequence: bool,
    traced: bool,
    in_cycles: bool,
    reading_ms: float,
    launched: bool,
) -> None:
    timer = {
        "behind_sequence": behind_sequence,
        "traced": traced,
        "in_cycles": in_cycles,
    }
    for name, others, released in (
        ("pointwise", {}, True),
        # a search keeps the release off for the row softmax's resident
        # sequence: its launch move costs no trial and the switches are next
        ("row_softmax", dict.fromkeys(SWITCHES, True), False),
    ):
        seed, move = _first_move(name, reading_ms, {}, **timer)
        assert seed.config[PDL] is False
        expected = {PDL: True} if launched and released else others
        assert _changed(seed, move) == expected, name
