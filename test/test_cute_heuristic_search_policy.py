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
from typing import Any
from unittest.mock import patch

from benchmarks.cute.autotune_study import policy_module
import pytest
import torch

import helion
from helion._compiler.cute.autotune import heuristic_search_policy
from helion._compiler.cute.autotune.heuristic_search_policy import CUTE_BURST_MOVES
from helion._compiler.cute.autotune.heuristic_search_policy import CUTE_HEURISTIC_POLICY
from helion._compiler.cute.autotune.heuristic_search_policy import cute_heuristic_policy
from helion._compiler.cute.autotune.loop_axes import cute_loop_axes
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_fragment_kernels import chunk_cumsum
from helion._testing.search_harness import skip_accuracy_baseline
from helion.autotuner.base_search import BenchmarkResult
from helion.autotuner.benchmark_prelude import BenchmarkPrelude
from helion.autotuner.benchmark_prelude import PreludeStep
from helion.autotuner.benchmarking import times_replay_bursts
from helion.autotuner.config_fragment import ListOf
from helion.autotuner.heuristic_policy import UNSET
from helion.autotuner.heuristic_policy import HeuristicMove
from helion.autotuner.heuristic_search import HeuristicSearch
import helion.language as hl

if TYPE_CHECKING:
    from helion.autotuner.base_search import PopulationMember
    from helion.runtime.config import Config
    from helion.runtime.kernel import BoundKernel

# (Module-wide: the tests share their bound kernels.)
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.usefixtures("seeds_by_structure"),
]

POLICY_FILE = Path(policy_module.__file__).parent / "policies/b200-fullset-round7.json"
# The switch of the policy's first move and the ones it turns on with it,
# and the launch knob.
SWITCHES = ("cute_warp_fp32_redux", "cute_tail_peel", "cute_defer_tile_reduce")
PDL = "cute_pdl"
MMA_DAG_WARPS = "cute_mma_dag_warps"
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


@helion.kernel(autotune_log_level=logging.CRITICAL)
def _running_logsumexp(x: torch.Tensor) -> torch.Tensor:
    """Three nested tile loops with a running reduction over the innermost:
    a kernel without a compiler seed whose config sizes every loop."""
    b, n, v = x.size()
    out = torch.empty([b, n], dtype=torch.float32, device=x.device)
    for tile_b, tile_n in hl.tile([b, n]):
        peak = hl.full([tile_b, tile_n], float("-inf"), dtype=torch.float32)
        total = hl.zeros([tile_b, tile_n], dtype=torch.float32)
        for tile_v in hl.tile(v):
            part = x[tile_b, tile_n, tile_v]
            new_peak = torch.maximum(peak, torch.amax(part, dim=-1))
            total = total * torch.exp(peak - new_peak) + torch.sum(
                torch.exp(part - new_peak[:, :, None]), dim=-1
            )
            peak = new_peak
        out[tile_b, tile_n] = peak + torch.log(total)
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
        # two loops in one tile: a kernel that offers ``flatten_loops``
        "pointwise_2d": (_pointwise, (torch.zeros(64, 512),)),
        # an fp32 dot that tf32 computes exactly, with no compiler seed: a
        # kernel that offers the knob of every lead move
        "chunk_cumsum": (
            chunk_cumsum,
            (torch.ones(4, 64, 128, dtype=torch.bfloat16),),
        ),
        # three sized loops and no compiler seed
        "running_logsumexp": (_running_logsumexp, (torch.zeros(4, 16, 4096),)),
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
    max_trials: int = SEEDS + 1,
    stages: list[str] | None = None,
) -> tuple[list[Config], Config]:
    """The configs a search of ``name`` asks the benchmark for, in order
    (``SEEDS`` seeds, then what one more trial reaches, or what
    ``max_trials`` allows), and the config it chooses; ``stages`` takes the
    batch each was asked in. Every config reads about ``reading_ms`` and the
    first seed is the fastest. With ``dead_switches`` the switches change no
    code: a config that differs only in them from one asked for before comes
    back as the benchmark provider reports a source alias, deduplicated, with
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
            if stages is not None:
                stages.append(desc)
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
        search = HeuristicSearch(bound, args, max_trials=max_trials, seed_trials=SEEDS)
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


def _printed(policy: dict[str, object]) -> dict[str, Any]:
    """The names of the module the generator prints from ``policy``, run as
    a module of the package the tree's own is in."""
    names: dict[str, Any] = {
        "__name__": f"{heuristic_search_policy.__name__}_printed",
        "__package__": heuristic_search_policy.__package__,
    }
    source = policy_module.module_source(policy, "a policy file")
    exec(compile(source, "<printed policy module>", "exec"), names)
    return names


def test_the_module_is_what_the_generator_prints_from_its_policy_file() -> None:
    policy = json.loads(POLICY_FILE.read_text())
    # What the module's docstring has for the generator's ``--source``: the
    # text between the two parts of the docstring that the generator prints
    # around it from this policy.
    mark = "<the source>"
    printed = ast.get_docstring(
        ast.parse(policy_module.module_source(policy, mark)), clean=False
    )
    assert printed is not None
    before, after = printed.split(mark)
    doc = heuristic_search_policy.__doc__ or ""
    assert doc.startswith(before)
    assert doc.endswith(after)
    source = doc[len(before) : len(doc) - len(after)]
    assert POLICY_FILE.name in source
    # With it, the generator prints the module: its docstring and its code.
    generated = ast.parse(policy_module.module_source(policy, source))
    module = ast.parse(Path(heuristic_search_policy.__file__).read_text())
    assert [ast.dump(node) for node in generated.body] == [
        ast.dump(node) for node in module.body
    ]


def test_the_generator_prints_a_policys_lead_moves() -> None:
    """``lead_moves`` of a policy file take the fields its ``moves`` take
    and become the module's ``lead_moves``, which the burst moves lead; a
    file without them prints a module that has none. A step that the file
    says not to repeat while it helps (``follow`` false, which the study's
    search honours) is one the module's move does not repeat either."""
    policy = json.loads(POLICY_FILE.read_text())
    lead = [
        {"key": "cute_fp32_dot", "to": "tf32_mma", "measured": "21 attempts"},
        {"key": "load_eviction_policies", "fill": "streaming"},
        {"key": "cute_min_blocks_per_mp", "to": 2, "below_us": 30.0},
        {"key": SWITCHES[0], "to": True, "together": SWITCHES[1:], "keep": True},
        {"key": "num_threads", "step": -1, "follow": False, "below_us": 30.0},
        {"key": "block_sizes", "step": 1, "follow": True},
    ]
    moves = (
        HeuristicMove("cute_fp32_dot", to="tf32_mma"),
        HeuristicMove("load_eviction_policies", fill="streaming"),
        HeuristicMove("cute_min_blocks_per_mp", to=2, below_us=30.0),
        HeuristicMove(SWITCHES[0], to=True, together=SWITCHES[1:], keep=True),
        HeuristicMove("num_threads", step=-1, follow=False, below_us=30.0),
        HeuristicMove("block_sizes", step=1),
    )
    assert not moves[4].follow and moves[5].follow
    printed = _printed({**policy, "lead_moves": lead})
    assert printed["CUTE_HEURISTIC_POLICY"] == dataclasses.replace(
        CUTE_HEURISTIC_POLICY, lead_moves=moves
    )
    doc = " ".join(printed["__doc__"].split())
    assert "``num_threads`` by a step of ``-1``, taken once, while the" in doc
    assert "``block_sizes`` by a step of ``1``." in doc
    # in the other lists as well
    once = {"key": "num_threads", "step": 1, "follow": False}
    others = _printed({**policy, "moves": [once], "burst_moves": [once]})
    move = HeuristicMove("num_threads", step=1, follow=False)
    assert others["CUTE_HEURISTIC_POLICY"].moves == (move,)
    assert others["CUTE_BURST_MOVES"] == (move,)
    assert printed["CUTE_BURST_MOVES"] == CUTE_BURST_MOVES
    in_bursts = printed["cute_heuristic_policy"](bursts=True)
    assert in_bursts.lead_moves == (*CUTE_BURST_MOVES, *moves)
    assert in_bursts.moves == CUTE_HEURISTIC_POLICY.moves

    without = {
        key: value for key, value in policy.items() if not key.startswith("lead_moves")
    }
    printed = _printed(without)
    assert printed["CUTE_HEURISTIC_POLICY"] == dataclasses.replace(
        CUTE_HEURISTIC_POLICY, lead_moves=()
    )
    in_bursts = printed["cute_heuristic_policy"](bursts=True)
    assert in_bursts.lead_moves == CUTE_BURST_MOVES


def test_the_policy_file_says_what_its_lead_moves_measured() -> None:
    """The policy file round-trips: what it lists as lead moves and as the
    burst move is what the module has, and each says what was measured."""
    policy = json.loads(POLICY_FILE.read_text())
    assert _printed(policy)["CUTE_HEURISTIC_POLICY"] == CUTE_HEURISTIC_POLICY
    assert CUTE_HEURISTIC_POLICY.lead_moves == (
        HeuristicMove("cute_fp32_dot", to="tf32_mma"),
        HeuristicMove("cute_fragment_padded_rows", to=True),
        HeuristicMove("cute_fragment_vector_io", to=True),
        HeuristicMove(MMA_DAG_WARPS, to=4),
        HeuristicMove("cute_fragment_unrolled_loops", to=True),
        HeuristicMove("cute_fragment_packet_loads", to=True),
    )
    assert [move["key"] for move in policy["lead_moves"]] == [
        move.key for move in CUTE_HEURISTIC_POLICY.lead_moves
    ]
    (launch,) = policy["burst_moves"]
    assert (launch["key"], launch["to"], launch["below_us"]) == (PDL, True, 20.0)
    for move in policy["lead_moves"]:
        assert "attempts" in move["measured"], move
    assert "pairs" in launch["measured"]


def test_the_docstring_says_of_lead_and_burst_moves_what_the_policy_says() -> None:
    """What the lead moves and the burst move measured is held once, in the
    policy file: the generator prints it into the module's docstring. So
    the module in the tree says what its file says, and one printed from
    another policy says what that one says of its moves, with its bound,
    and claims no move it lacks."""

    def words(text: str) -> str:
        return " ".join(text.split())

    policy = json.loads(POLICY_FILE.read_text())
    doc = words(heuristic_search_policy.__doc__ or "")
    assert words(policy["lead_moves_measured"]) in doc
    for move in (*policy["lead_moves"], *policy["burst_moves"]):
        assert words(move["measured"]) in doc, move["key"]
    assert '``cute_fp32_dot`` to ``"tf32_mma"``: 21 attempts' in doc
    bound = "``cute_pdl`` to ``True``, while the incumbent reads under {} us"
    assert bound.format(20) in doc

    # the policy the module was generated from before: a bound of 5 us and
    # no lead moves
    older = json.loads(
        (POLICY_FILE.parent / "b200-bb33-budget100-round5.json").read_text()
    )
    printed = _printed(older)
    assert printed["CUTE_BURST_MOVES"] == (HeuristicMove(PDL, to=True, below_us=5.0),)
    assert printed["CUTE_HEURISTIC_POLICY"].lead_moves == ()
    doc = words(printed["__doc__"])
    assert bound.format(5) in doc
    assert words(older["burst_moves"][0]["measured"]) in doc
    assert bound.format(20) not in doc
    assert f"- {words(policy_module.LEAD_MOVES)} This policy has none. -" in doc
    assert "cute_fp32_dot" not in doc

    # a policy without burst moves, and text that a docstring has to escape
    text = 'read "as is", with """three""" quotes and a back\\slash'
    lead = [{"key": "cute_min_blocks_per_mp", "to": 2, "measured": text}]
    printed = _printed({**older, "lead_moves": lead, "burst_moves": []})
    assert printed["CUTE_BURST_MOVES"] == ()
    doc = words(printed["__doc__"])
    assert f"``cute_min_blocks_per_mp`` to ``2``: {text}." in doc
    assert f"{words(policy_module.BURST_MOVES)} This policy has none." in doc


def test_every_move_is_of_the_kind_of_its_knob() -> None:
    """A move that fills names a per-site list, and one that sets or steps
    a knob names one that is no list: the search passes over a move of the
    other kind without a word, on every kernel (``_move_target``), so the
    policy would list a move that no search tries. ``flatten_loops`` is one
    switch per block: a move that fills it changes no config. Checked on
    the kernels of this module, which between them offer the knob of every
    lead, burst and sequence move but ``cute_mma_dag_warps``: a kernel has
    that one where its matmuls run on the warp DAG, and the spec holds it as
    one enum (``ConfigSpec.cute_mma_dag_warps``), which a move sets."""
    policy = CUTE_HEURISTIC_POLICY
    first = (*CUTE_BURST_MOVES, *policy.sequence_moves, *policy.lead_moves)
    offered: dict[str, set[bool]] = {}
    for name in ("row_softmax", "row_sum", "pointwise", "pointwise_2d", "chunk_cumsum"):
        generation = _bound(name)[0].config_spec.create_config_generation()
        for (key, _position), fragment in zip(
            generation._flat_coordinate_identities(), generation.flat_spec, strict=True
        ):
            offered.setdefault(key, set()).add(isinstance(fragment, ListOf))
    assert offered["flatten_loops"] == {False}
    assert offered["load_eviction_policies"] == {True}
    for move in (*first, *policy.moves):
        for key in (move.key, *move.together):
            if key in offered:
                assert offered[key] == {move.fill is not UNSET}, move
    assert {move.key for move in first} - {MMA_DAG_WARPS} <= set(offered)
    (warps,) = (move for move in policy.lead_moves if move.key == MMA_DAG_WARPS)
    assert (warps.to, warps.fill, warps.step) == (4, UNSET, 0)
    assert _bound("row_sum")[0].config_spec.cute_mma_dag_warps is None


def test_a_kernel_without_seeds_tries_every_lead_move_inside_ten_configs() -> None:
    """``chunk_cumsum`` has no compiler seed and offers the knob of every
    lead move but the warp DAG's, which costs it nothing. A ten-config search
    tries each of the others as a single change of
    the untuned config, in the policy's order, before the walk of the loop
    geometry that such a kernel starts with: that walk used to take the ten
    configs, and nothing proposed ``cute_fp32_dot="tf32_mma"``. A lead move
    that changes no config (the wrong kind of knob, a value the knob does
    not search) is missing from the configs asked for here."""
    lead = tuple(
        move for move in CUTE_HEURISTIC_POLICY.lead_moves if move.key != MMA_DAG_WARPS
    )
    assert len(lead) == len(CUTE_HEURISTIC_POLICY.lead_moves) - 1
    assert lead[0] == HeuristicMove("cute_fp32_dot", to="tf32_mma")

    def difference(before: Config, after: Config) -> dict[str, object]:
        return {
            key: value
            for key, value in after.config.items()
            if before.config.get(key) != value
        }

    stages: list[str] = []
    asked, _best = _search("chunk_cumsum", 0.02, {}, max_trials=10, stages=stages)
    moves = slice(1, 1 + len(lead))
    assert stages == [
        "Initial population",
        *["Moves"] * len(lead),
        *["Walk"] * (9 - len(lead)),
    ]
    assert [difference(asked[0], config) for config in asked[moves]] == [
        {move.key: move.to} for move in lead
    ]
    # the walk goes on from the untuned config, which no move replaced
    for config in asked[moves.stop :]:
        assert not {move.key for move in lead} & set(difference(asked[0], config))

    # in bursts the dependent launch leads them, for an incumbent under its
    # bound of 20 us
    for reading_ms, launched in ((0.012, True), (0.02, False)):
        stages = []
        asked, _best = _search(
            "chunk_cumsum", reading_ms, BURSTS, max_trials=10, stages=stages
        )
        assert asked[0].config[PDL] is False
        keys = [PDL] * launched + [move.key for move in lead]
        assert stages[1 : 2 + len(keys)] == [*["Moves"] * len(keys), "Walk"]
        assert [
            difference(asked[0], config)[key]
            for key, config in zip(keys, asked[1:], strict=False)
        ] == [True] * launched + [move.to for move in lead]
        assert len(asked) == 10


def test_a_kernel_without_seeds_lays_its_loops_out_before_it_walks_them() -> None:
    """``running_logsumexp`` has three nested tile loops (4 x 16 x 4096
    elements), no compiler seed and the knob of no lead move, as the kernel
    the loop layouts were measured on. Its search times the four layouts
    right after the untuned config, ahead of the walk of the loop geometry:
    each loop whole in a block and read in lanes, with the others at one
    element, and the two inner loops whole. Each is a config of the
    kernel's spec: the backend settles only the threads of the last one,
    whose 16 x 256 are more than a block has."""
    bound, _args = _bound("running_logsumexp")
    generation = bound.config_spec.create_config_generation()
    assert generation.seed_flat_config_pairs() == []
    sized = [
        axis
        for axis in cute_loop_axes(bound.config_spec)
        if axis.size is not None and axis.size[0] == "block_sizes"
    ]
    assert len(sized) == 3

    stages: list[str] = []
    asked, _best = _search("running_logsumexp", 0.02, {}, max_trials=10, stages=stages)
    assert stages == ["Initial population", *["Layouts"] * 4, *["Walk"] * 5]
    untuned, layouts = asked[0], asked[1:5]
    assert untuned.config["block_sizes"] == [4, 16, 16]
    assert "num_threads" not in untuned.config
    assert [
        (
            config.config["block_sizes"],
            config.config["num_threads"],
            config.config["cute_vector_widths"],
        )
        for config in layouts
    ] == [
        ([4, 1, 1], [1, 0, 0], [4, 1, 1]),
        ([1, 16, 1], [0, 1, 0], [1, 16, 1]),
        ([1, 1, 4096], [0, 0, 256], [1, 1, 16]),
        ([1, 16, 4096], [0, 0, 64], [1, 1, 16]),
    ]
    for config in layouts:
        # a layout changes the loop geometry alone
        assert {
            key
            for key in {*config.config, *untuned.config}
            if config.config.get(key) != untuned.config.get(key)
        } == {"block_sizes", "num_threads", "cute_vector_widths"}
    for config in asked:
        # every config of the search is one the spec takes as it is: it
        # flattens and normalizes to itself (an invalid one raises)
        flat = generation.flatten(config)
        assert generation.canonicalize_flat(flat)[1].config == config.config


def test_the_launch_move_leads_where_bursts_are_timed() -> None:
    launch = HeuristicMove(PDL, to=True, below_us=20.0)
    assert (launch,) == CUTE_BURST_MOVES
    assert cute_heuristic_policy(bursts=False) is CUTE_HEURISTIC_POLICY
    # it leads the lead moves, which every search tries ahead of the others
    # (a search that starts from no seed ahead of its loop geometry as
    # well), and the policy is otherwise the one of any other search
    in_bursts = cute_heuristic_policy(bursts=True)
    assert in_bursts.lead_moves == (launch, *CUTE_HEURISTIC_POLICY.lead_moves)
    assert in_bursts == dataclasses.replace(
        CUTE_HEURISTIC_POLICY, lead_moves=in_bursts.lead_moves
    )
    keys = [
        move.key
        for move in (*CUTE_HEURISTIC_POLICY.lead_moves, *CUTE_HEURISTIC_POLICY.moves)
    ]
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
    assert (policy.lead_moves[0].key == PDL) is bursts
    assert PDL not in [move.key for move in policy.moves]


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
    # (at 5 us too, which was the bound once)
    for reading_ms in (0.002, 0.005, 0.019):
        seed, move = _first_move("pointwise", reading_ms, BURSTS)
        assert seed.config[PDL] is False
        assert _changed(seed, move) == {PDL: True}, reading_ms
        # A search keeps the release off for a threaded resident or reload
        # reduction sequence (``_repair_reduction_sequence``), which the row
        # softmax's incumbent is: its launch move comes back as the
        # incumbent, costs no trial, and the switches are the first move.
        seed, move = _first_move("row_softmax", reading_ms, BURSTS)
        assert seed.config["cute_reduction_sequence"] == "resident"
        assert seed.config[PDL] is False
        assert _changed(seed, move) == dict.fromkeys(SWITCHES, True), reading_ms
    # not from 20 us on, and not behind a flush before every call
    seed, move = _first_move("pointwise", 0.02, BURSTS)
    assert _changed(seed, move) == {}
    seed, move = _first_move("row_softmax", 0.02, BURSTS)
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
