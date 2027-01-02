"""The moves and the accept rule of the cache-hint polish
(``benchmarks/cute/better_benchmark/polish.py``), on a fake bench: one test
per cell of the rule."""

from __future__ import annotations

import collections
import copy
import random
import re
from typing import TYPE_CHECKING
from typing import Any

from benchmarks.cute.better_benchmark import polish
import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import codegen_skip_reason
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_spec import MemoryOpFact
import helion.language as hl
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

pytestmark = pytest.mark.cpu_only

MB = 1 << 20
LOAD, STORE = polish.LOAD_KEY, polish.STORE_KEY
STANDARD, SWEPT = polish.STANDARD, polish.SWEPT
POLICIES = ("", "first", "last", "l2_last")
STORES = ("default", "streaming")


def fact(
    kind: str,
    tensor: str,
    nbytes: int,
    slot: int | None = None,
    dtype: torch.dtype | None = torch.float32,
) -> MemoryOpFact:
    """A memory fact of a load (at policy slot ``slot``) or a store of
    ``nbytes`` of ``tensor``."""
    return MemoryOpFact(
        indexing_index=0,
        kind=kind,
        eviction_index=slot,
        tensor_name=tensor,
        dtype=dtype,
        ndim=2,
        num_reuses=0,
        matmul_operand=None,
        accessed_numel=nbytes // (4 if dtype is None else dtype.itemsize),
    )


# -- kernels and moves ---------------------------------------------------------


def test_a_load_or_a_store_is_large_from_the_bound_on() -> None:
    bound = polish.MIN_BYTES
    facts = [
        fact("load", "at_bound", bound, 0),
        fact("load", "under", bound - 4, 1),
        # two facts of one slot: the largest counts
        fact("load", "small_view", MB, 2),
        fact("load", "whole", 3 * bound, 2),
        # a load that takes no policy slot, and two beyond the list's five
        fact("load", "unslotted", 2 * bound, None),
        fact("load", "at_end", 2 * bound, 5),
        fact("load", "beyond", 2 * bound, 7),
        # the facts give no size: no dtype, no element count
        fact("load", "untyped", 2 * bound, 3, dtype=None),
        fact("load", "uncounted", 0, 4),
        # two stores of one tensor: once, at the largest; one at the bound
        fact("store", "out", bound),
        fact("store", "out", 2 * bound),
        fact("store", "at_bound_out", bound),
        fact("store", "scratch", bound - 4),
        fact("store", "untyped_out", 2 * bound, dtype=None),
    ]
    assert polish.large_loads(facts, slots=5) == (
        polish.LargeLoad(0, "at_bound", bound),
        polish.LargeLoad(2, "whole", 3 * bound),
    )
    assert polish.large_stores(facts) == (
        polish.LargeStore("out", 2 * bound),
        polish.LargeStore("at_bound_out", bound),
    )
    # another bound
    assert [load.tensor for load in polish.large_loads(facts, 5, min_bytes=MB)] == [
        "at_bound",
        "under",
        "whole",
    ]


def test_a_kernels_moves_are_every_offered_policy_but_its_own() -> None:
    facts = [
        fact("load", "x", 64 * MB, 0),
        fact("load", "bias", MB, 1),
        fact("load", "y", 32 * MB, 2),
        fact("store", "out", 64 * MB),
    ]
    config = {"block_sizes": [64], LOAD: ["first", "l2_last", "first"]}
    hints = polish.kernel_hints(
        "k", facts, config, load_slots=3, load_choices=POLICIES, store_choices=STORES
    )
    assert hints.keys == (LOAD, STORE) and not hints.skipped
    moves = polish.kernel_moves(hints, config)
    # loads first, in the offered order, without the policy both large loads
    # have; then the store policies but the pick's (a config without the key
    # stores with the default)
    assert [move.label for move in moves] == [
        "k: loads -> none",
        "k: loads -> last",
        "k: loads -> l2_last",
        "k: store -> streaming",
    ]
    # a load move goes to the large loads only and leaves the rest alone
    moved = moves[2].apply(config)
    assert moved == {"block_sizes": [64], LOAD: ["l2_last", "l2_last", "l2_last"]}
    assert moves[1].apply(config)[LOAD] == ["last", "l2_last", "last"]
    assert moves[3].apply(config) == {**config, STORE: "streaming"}
    assert config == {"block_sizes": [64], LOAD: ["first", "l2_last", "first"]}
    # large loads with different policies: every offered policy is a move
    mixed = {LOAD: ["first", "", "last"], STORE: "streaming"}
    assert [move.value for move in polish.kernel_moves(hints, mixed)] == [
        *POLICIES,
        "default",
    ]
    # a config without the list hints no load
    assert [move.value for move in polish.kernel_moves(hints, {})] == [
        "first",
        "last",
        "l2_last",
        "streaming",
    ]
    assert polish.kernel_moves(hints, {})[0].apply({}) == {LOAD: ["first", "", "first"]}


def test_a_key_that_cannot_be_moved_is_left_out_with_its_reason() -> None:
    facts = [fact("load", "x", 64 * MB, 0), fact("store", "out", 64 * MB)]
    config = {LOAD: ["first"]}
    no_loads = polish.kernel_hints(
        "k", facts, config, load_slots=None, load_choices=None, store_choices=STORES
    )
    assert no_loads.keys == (STORE,)
    assert no_loads.skipped == {LOAD: "not in the kernel's search space"}
    no_store = polish.kernel_hints(
        "k", facts, config, load_slots=1, load_choices=POLICIES, store_choices=None
    )
    assert no_store.keys == (LOAD,)
    assert no_store.skipped == {STORE: "not in the kernel's search space"}
    # the pick's policies are not one per slot
    short = polish.kernel_hints(
        "k", facts, config, load_slots=2, load_choices=POLICIES, store_choices=STORES
    )
    assert short.keys == (STORE,)
    assert "not one per slot (2)" in short.skipped[LOAD]
    # nothing large: nothing to move and nothing to explain
    small = [fact("load", "x", MB, 0), fact("store", "out", MB)]
    nothing = polish.kernel_hints(
        "k", small, config, load_slots=None, load_choices=None, store_choices=None
    )
    assert nothing.keys == () and not nothing.skipped
    assert polish.kernel_moves(nothing, config) == []


def hinted_loads(code: str, policy: str) -> list[str]:
    """The tensors that the loads of generated ``code`` with the load policy
    ``policy`` read, in the code's order: a hinted load names its policy on
    the line of its address, which starts with the tensor (``x.iterator +``
    in CuTe's code, ``tl.load(x +`` in Triton's)."""
    tensors = []
    for line in code.splitlines():
        if f"{policy}'" not in line:
            continue
        loaded = re.search(r"\(([A-Za-z_]\w*)(?:\.iterator)? \+", line)
        assert loaded is not None, line
        tensors.append(loaded.group(1))
    return tensors


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEagerMark("ref eager mode binds no config spec")
def test_a_pick_that_rolls_a_reduction_is_moved_by_its_own_facts() -> None:
    if reason := codegen_skip_reason(_get_backend()):
        pytest.skip(reason)

    @helion.kernel(static_shapes=True)
    def row_normalize(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tile_m in hl.tile(m):
            row = x[tile_m, :]
            mean = row.sum(dim=1) / n
            out[tile_m, :] = (row - mean[:, None]) * w[None, :]
        return out

    # 64 MiB of rows and 16 KiB of weights
    x = torch.zeros(4096, 4096)
    w = torch.zeros(4096)
    with cpu_render_target():
        bound = row_normalize.bind((x, w))
        spec = bound.config_spec
        # a pick that rolls the row sum into a loop of its own
        pick = spec.normalized_config(
            {**spec.default_config().config, "reduction_loops": [256]}
        )
        hints = polish.bound_hints("row_normalize", bound, pick)
        moves = polish.kernel_moves(hints, pick.config)
        # A search space without a load eviction policy besides the default
        # (TileIR's and AMD CDNA's, ``get_valid_eviction_policies``) gives
        # the pick no move.
        offered = "first" in hints.load_choices
        if offered:
            moved = spec.normalized_config(moves[0].apply(pick.config))
            code = bound.to_code(moved, output_origin_lines=False)
    assert spec.load_eviction_policies.length == hints.load_slots == 5

    # The code of the pick loads the rows in its roll and again behind it,
    # then the weights: three slots. The spec's facts are those of a config
    # that rolls nothing, which loads the weights second.
    assert [
        (fact.eviction_index, fact.tensor_name)
        for fact in spec.memory_op_facts
        if fact.kind == "load"
    ] == [(0, "x"), (1, "w"), (2, "x"), (3, "x"), (4, "w")]
    assert hints.loads == (
        polish.LargeLoad(0, "x", 64 * MB),
        polish.LargeLoad(1, "x", 64 * MB),
    )
    assert hints.load_choices == polish.searched_choices(
        spec.load_eviction_policies.inner
    )
    assert hints.keys == (LOAD,)
    # no store move: the Triton backend's search space has no store policy,
    # and the CuTe backend's does not reach this pick's scalar stores
    assert hints.stores == () and list(hints.skipped) == [STORE]
    assert hints.skipped[STORE].startswith(
        "the pick's normalization keeps no other store policy"
        if _get_backend() == "cute"
        else "not in the kernel's search space"
    )
    if not offered:
        assert hints.load_choices == ("",) and moves == []
        return
    # a move sets the two loads of the rows and leaves the weights' alone,
    # in the list and in the code generated from it
    move = moves[0]
    assert move.slots == (0, 1) and move.value == "first"
    assert move.apply(pick.config)[LOAD] == ["first", "first", "", "", ""]
    assert hinted_loads(code, "first") == ["x", "x"]


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEagerMark("ref eager mode binds no config spec")
@pytest.mark.parametrize("columns", [32, 128])
def test_a_pick_places_load_moves_after_a_branch(columns: int) -> None:
    if reason := codegen_skip_reason(_get_backend()):
        pytest.skip(reason)

    @helion.kernel(static_shapes=True)
    def branchy(x: torch.Tensor, b: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile([m, n]):
            scale = b[tile_n]
            if tile_n.block_size > 64:
                scale = scale + s[tile_n]
            out[tile_m, tile_n] = (
                x[tile_m, tile_n] * scale[None, :] + b[tile_n][None, :]
            )
        return out

    x = torch.zeros(2048, 1024)
    with cpu_render_target():
        bound = branchy.bind((x, torch.zeros(1024), torch.zeros(1024)))
        spec = bound.config_spec
        pick = spec.normalized_config(
            {**spec.autotune_reference_config().config, "block_sizes": [8, columns]}
        )
        hints = polish.bound_hints("branchy", bound, pick)
        assert bound.host_function is not None
        with bound.env:
            pairs = bound.host_function.device_ir.config_memory_op_fact_pairs(pick)
        loads = [pair for pair in pairs if pair[1].kind == "load"]
        live = (
            ["b", "x", "b"]
            if _get_backend() == "cute" and columns == 32
            else ["b", "s", "x", "b"]
        )
        assert [fact.tensor_name for _, fact in loads] == live
        slot = live.index("x")
        original, lowered = loads[slot]
        assert original.eviction_index == 2
        assert lowered.eviction_index == slot
        assert [op.indexing_index for _, op in pairs] == list(range(len(live) + 1))
        # A saved vector still addresses the same emitted loads. The
        # third entry of this pick belongs to the second b on CuTe.
        if slot != original.eviction_index:
            saved = helion.Config.from_dict(pick.config | {LOAD: ["", "", "first", ""]})
            loaded = helion.Config.from_json(saved.to_json())
            assert hinted_loads(
                bound.to_code(loaded, output_origin_lines=False), "first"
            ) == ["b"]
        policies = [""] * spec.load_eviction_policies.length
        policies[slot] = "first"
        code = bound.to_code(
            spec.normalized_config({**pick.config, LOAD: policies}),
            output_origin_lines=False,
        )
    assert hinted_loads(code, "first") == ["x"]
    assert hints.loads == (polish.LargeLoad(slot, "x", 8 * MB),)


def test_a_policy_is_a_move_where_the_search_offers_it() -> None:
    # an enum's choices, or the ones it narrows its search to
    policies = EnumFragment(choices=("", "first", "nc_l2_first"))
    assert polish.searched_choices(policies) == ("", "first", "nc_l2_first")
    narrowed = EnumFragment(
        choices=("", "first", "nc_l2_first"), search_choices=("", "first")
    )
    assert polish.searched_choices(narrowed) == ("", "first")
    # the search space has no such field
    assert polish.searched_choices(None) is None


@skipUnlessBackends(["cute"])
@skipIfRefEagerMark("ref eager mode binds no config spec")
def test_a_store_policy_is_a_move_where_the_picks_normalization_keeps_it() -> None:
    if reason := codegen_skip_reason(_get_backend()):
        pytest.skip(reason)

    @helion.kernel(static_shapes=True)
    def scale(x: torch.Tensor) -> torch.Tensor:
        m, n = x.shape
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile([m, n]):
            out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
        return out

    with cpu_render_target():
        bound = scale.bind((torch.zeros(2048, 1024),))
        spec = bound.config_spec
        scalar = spec.autotune_reference_config()
        assert scalar.config["cute_vector_widths"] == [1, 1]
        # vectors of four elements: 16-byte packets, which the policy names
        packets = spec.normalized_config(
            {**scalar.config, "cute_vector_widths": [4, 4]}
        )
        streamed = spec.normalized_config({**packets.config, STORE: "streaming"})
        hints = {
            name: polish.bound_hints("scale", bound, pick)
            for name, pick in [
                ("scalar", scalar),
                ("packets", packets),
                ("streamed", streamed),
            ]
        }
    # scalar stores are the same code under every policy: normalization
    # turns the policy back, and it is no move
    assert hints["scalar"].stores == () and STORE not in hints["scalar"].keys
    assert hints["scalar"].skipped == {
        STORE: "the pick's normalization keeps no other store policy: its "
        "stores take none"
    }
    assert [m.key for m in polish.kernel_moves(hints["scalar"], scalar.config)] == [
        LOAD
    ] * 7
    # packet stores take it, from either policy
    for name, pick, other in [
        ("packets", packets, "streaming"),
        ("streamed", streamed, "default"),
    ]:
        assert hints[name].stores == (polish.LargeStore("out", 8 * MB),)
        assert hints[name].store_choices == ("default", "streaming")
        assert not hints[name].skipped
        moves = polish.kernel_moves(hints[name], pick.config)
        assert [(m.key, m.value) for m in moves][-1] == (STORE, other)
        assert streamed.config[STORE] == "streaming"


# -- the rule, on a fake bench -------------------------------------------------

# The port of the rule's tests: ``a`` reads x and writes mid, ``b`` reads mid
# (and a small w) and writes out; ``c`` is small throughout.
CONFIGS: dict[str, dict[str, Any]] = {
    "a": {"block_sizes": [64], LOAD: ["l2_last"], STORE: "streaming"},
    "b": {LOAD: ["", "first"], STORE: "default"},
    "c": {LOAD: ["last"]},
}


def port_hints(configs: Mapping[str, Mapping[str, Any]] = CONFIGS) -> list[Any]:
    facts = {
        "a": [fact("load", "x", 64 * MB, 0), fact("store", "mid", 64 * MB)],
        "b": [
            fact("load", "mid", 64 * MB, 0),
            fact("load", "w", MB, 1),
            fact("store", "out", 64 * MB),
        ],
        "c": [fact("load", "w", MB, 0), fact("store", "stats", MB)],
        # a third kernel with a large load, for the ports that have one
        "d": [fact("load", "out", 64 * MB, 0), fact("store", "last", MB)],
    }
    return [
        polish.kernel_hints(
            name,
            facts[name],
            configs[name],
            load_slots=len(configs[name][LOAD]),
            load_choices=POLICIES,
            store_choices=STORES,
        )
        for name in configs
    ]


class FakePort:
    def __init__(self, configs: Mapping[str, Mapping[str, Any]]) -> None:
        self.configs = copy.deepcopy({name: dict(c) for name, c in configs.items()})

    def value(self, kernel: str, key: str) -> str:
        """The policy of the kernel's large load (slot 0), or its store's."""
        config = self.configs[kernel]
        if key == LOAD:
            return config[LOAD][0]
        return config.get(STORE, polish.STORE_DEFAULT)


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


# A port takes 128 us; a move is worth whole or half microseconds, so every
# gain is an exact binary fraction and a margin can be met exactly. The A/A
# readings differ by up to 1 us: a spread of 1/128 and a margin of 2/128, 2 us
# of the first incumbent.
BASE_US = 128.0
AA_US = (1.0, -0.5, 0.25, -1.0)


class FakeBench:
    """``effects``: (kernel, key, value) -> the microseconds a port gains
    while it holds that value (a number for both regimes, or one per regime).
    ``time``: instead, the port's time from its configs and the regime."""

    def __init__(
        self,
        effects: Mapping[tuple[str, str, str], Any] | None = None,
        *,
        time: Callable[[FakePort, str], float] | None = None,
        aa_us: Mapping[str, list[tuple[float, ...]]] | None = None,
        noise_us: Mapping[tuple[str, str, str, str, int], float] | None = None,
        levels: Mapping[int, float] | None = None,
        refused: tuple[tuple[str, str, str], ...] = (),
        refused_together: tuple[tuple[str, str, str], ...] = (),
        aliases: Mapping[tuple[str, str, str], str] | None = None,
        unreadable: tuple[tuple[str, str, str, str, int], ...] = (),
        failing_checks: tuple[tuple[str, str, str], ...] = (),
        failing_measurement: int | None = None,
        resolution: float = 0.0,
        clock: FakeClock | None = None,
        late_after: int | None = None,
        late_now: float = 1e9,
    ) -> None:
        self.effects = dict(effects or {})
        self.time = time
        # per regime, the A/A differences of each spread measurement in
        # turn (the last one again for every later measurement)
        self.aa_us = dict(aa_us or {STANDARD: [AA_US], SWEPT: [AA_US]})
        # (kernel, key, value, regime, n): microseconds added to the gain
        # of the move's n-th reading in that regime
        self.noise_us = dict(noise_us or {})
        # n-th reading of any move: the factor on both ports' times
        self.levels = dict(levels or {})
        self.refused = refused
        # values that build each alone and not in one port
        self.refused_together = refused_together
        # (kernel, key, value) -> the value whose code it generates
        self.aliases = dict(aliases or {})
        self.unreadable = unreadable
        self.failing_checks = failing_checks
        self.failing_measurement = failing_measurement
        self.resolution = resolution
        self.clock = clock
        # the clock stands at ``late_now`` once this many calls were made
        self.late_after = late_after
        self.late_now = late_now
        self.calls: list[tuple[Any, ...]] = []
        self.self_readings = dict.fromkeys(polish.REGIMES, 0)
        self.readings = 0
        self.move_readings: dict[tuple[str, str, str, str], int] = {}

    def _called(self, *call: Any) -> None:
        self.calls.append(call)
        if self.late_after is not None and len(self.calls) >= self.late_after:
            assert self.clock is not None
            self.clock.now = self.late_now

    def _time(self, port: FakePort, regime: str) -> float:
        if self.time is not None:
            return self.time(port, regime)
        us = BASE_US
        for (kernel, key, value), effect in self.effects.items():
            if port.value(kernel, key) == value:
                us -= effect[regime] if isinstance(effect, dict) else effect
        return us

    @staticmethod
    def moves(incumbent: FakePort, candidate: FakePort) -> list[tuple[str, str, str]]:
        """The moves between two ports, in the kernels' order: (kernel, key,
        new value) of each kernel's load policy and store policy that
        differ."""
        found = []
        for kernel, config in candidate.configs.items():
            before = incumbent.configs[kernel]
            for slot, policy in enumerate(config[LOAD]):
                if policy != before[LOAD][slot]:
                    found.append((kernel, LOAD, policy))
                    break
            if candidate.value(kernel, STORE) != incumbent.value(kernel, STORE):
                found.append((kernel, STORE, candidate.value(kernel, STORE)))
        return found

    @classmethod
    def moved(cls, incumbent: FakePort, candidate: FakePort) -> tuple[str, str, str]:
        """The move between two ports. A port of several kernels' moves (a
        combined candidate) is read under its first member's: its readings,
        their noise and the ones that cannot be taken count as that move's
        next ones."""
        moves = cls.moves(incumbent, candidate)
        assert moves, "the candidate is the incumbent"
        return moves[0]

    def build(self, configs: Mapping[str, Mapping[str, Any]]) -> FakePort:
        port = FakePort(configs)
        self._called("build", copy.deepcopy(port.configs))
        for kernel, key, value in self.refused:
            if port.value(kernel, key) == value:
                raise polish.BuildError(f"{kernel} refuses {key}={value!r}")
        if self.refused_together and all(
            port.value(kernel, key) == value
            for kernel, key, value in self.refused_together
        ):
            raise polish.BuildError("the kernels do not build together")
        return port

    def code(self, port: object, kernel: str) -> str:
        assert isinstance(port, FakePort)
        config = copy.deepcopy(port.configs[kernel])
        for key in (LOAD, STORE):
            alias = self.aliases.get((kernel, key, port.value(kernel, key)))
            if alias is not None and key == LOAD:
                config[LOAD][0] = alias
            elif alias is not None:
                config[STORE] = alias
        return repr(sorted(config.items()))

    def self_reading(self, regime: str, port: object) -> polish.Reading:
        assert isinstance(port, FakePort)
        count = self.self_readings[regime]
        self.self_readings[regime] += 1
        measurement = count // polish.SPREAD_READINGS
        self._called("self_reading", regime, measurement)
        if measurement == self.failing_measurement:
            raise polish.ReadingError("the replay failed")
        sets = self.aa_us[regime]
        delta = sets[min(measurement, len(sets) - 1)][count % polish.SPREAD_READINGS]
        us = self._time(port, regime)
        return polish.Reading(us, us - delta, self.resolution)

    def reading(
        self,
        regime: str,
        incumbent: object,
        candidate: object,
        *,
        lead: str,
        fresh: bool,
    ) -> polish.Reading:
        assert isinstance(incumbent, FakePort) and isinstance(candidate, FakePort)
        move = self.moved(incumbent, candidate)
        n = self.move_readings.get((*move, regime), 0)
        self.move_readings[(*move, regime)] = n + 1
        self._called("reading", regime, move, lead, fresh)
        level = self.levels.get(self.readings, 1.0)
        self.readings += 1
        if (*move, regime, n) in self.unreadable:
            raise polish.ReadingError("the replay failed")
        noise = self.noise_us.get((*move, regime, n), 0.0)
        return polish.Reading(
            level * self._time(incumbent, regime),
            level * (self._time(candidate, regime) - noise),
            self.resolution,
        )

    def check(self, incumbent: object, candidate: object) -> dict[str, Any]:
        assert isinstance(incumbent, FakePort) and isinstance(candidate, FakePort)
        move = self.moved(incumbent, candidate)
        self._called("check", move)
        # (a port of several moves fails with any of them)
        if any(m in self.failing_checks for m in self.moves(incumbent, candidate)):
            raise polish.OutputCheckError(
                "output 1 differs from the incumbent's in 3 of 4096 elements",
                {"output": 1, "elements": 3},
            )
        return {"bit_equal": [0, 1], "checked": [], "written": True}

    # what the rule asked for, in order
    def readings_of(self, move: tuple[str, str, str]) -> list[tuple[str, str, bool]]:
        return [
            (regime, lead, fresh)
            for kind, regime, moved, lead, fresh in (
                call for call in self.calls if call[0] == "reading"
            )
            if moved == move
        ]

    def read_moves(self, regime: str | None = None) -> list[tuple[str, str, str]]:
        return [
            call[2]
            for call in self.calls
            if call[0] == "reading" and regime in (None, call[1])
        ]


def run(
    bench: FakeBench,
    configs: Mapping[str, Mapping[str, Any]] = CONFIGS,
    **options: Any,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    return polish.polish(port_hints(configs), configs, bench, **options)


def decisions(log: dict[str, Any], number: int = 1) -> dict[str, str]:
    """Every move of a pass with its decision."""
    return {
        move["move"]: move["decision"]
        for stage in log["stages"]
        if stage["pass"] == number
        for move in stage["moves"]
    }


def entry(log: dict[str, Any], label: str, number: int = 1) -> dict[str, Any]:
    return next(
        move
        for stage in log["stages"]
        if stage["pass"] == number
        for move in stage["moves"]
        if move["move"] == label
    )


A_FIRST = ("a", LOAD, "first")
A_LAST = ("a", LOAD, "last")
A_NONE = ("a", LOAD, "")
A_DEFAULT = ("a", STORE, "default")
B_L2 = ("b", LOAD, "l2_last")
THREE_READINGS = [
    (STANDARD, "incumbent", False),
    (STANDARD, "candidate", True),
    (SWEPT, "incumbent", False),
]


def test_a_port_needs_two_kernels_with_a_move() -> None:
    # one kernel with a large load, one with nothing large
    configs = {"a": CONFIGS["a"], "c": CONFIGS["c"]}
    hints = [hint for hint in port_hints() if hint.kernel in configs]
    hints[0] = polish.kernel_hints(
        "a",
        [fact("load", "x", 64 * MB, 0)],
        configs["a"],
        load_slots=1,
        load_choices=POLICIES,
        store_choices=STORES,
    )
    bench = FakeBench({A_FIRST: 8})
    after, log = polish.polish(hints, configs, bench)
    assert log["status"] == "not eligible" and after == configs
    assert "1 kernel(s)" in log["reason"] and bench.calls == []
    assert log["kernels"]["a"]["loads"] == [
        {"slot": 0, "tensor": "x", "nbytes": 64 * MB}
    ]
    # a kernel that only stores a large tensor counts
    hints[1] = polish.kernel_hints(
        "c",
        [fact("load", "w", MB, 0), fact("store", "stats", 16 * MB)],
        configs["c"],
        load_slots=1,
        load_choices=POLICIES,
        store_choices=STORES,
    )
    after, log = polish.polish(hints, configs, FakeBench({A_FIRST: 8}))
    assert log["status"] == "polished" and after["a"][LOAD] == ["first"]
    # a kernel whose search space offers its large loads the pick's policy
    # alone has no move: it does not count
    hints[1] = polish.kernel_hints(
        "c",
        [fact("load", "w", 64 * MB, 0)],
        configs["c"],
        load_slots=1,
        load_choices=("last",),
        store_choices=STORES,
    )
    assert hints[1].keys == (LOAD,)
    assert polish.kernel_moves(hints[1], configs["c"]) == []
    bench = FakeBench({A_FIRST: 8})
    after, log = polish.polish(hints, configs, bench)
    assert log["status"] == "not eligible" and after == configs
    assert log["reason"].startswith("1 kernel(s) with a move ") and bench.calls == []


def test_a_move_is_accepted_on_two_standard_readings_a_swept_one_and_the_check() -> (
    None
):
    bench = FakeBench({A_FIRST: 8})
    after, log = run(bench)
    assert log["status"] == "polished"
    # the move is made; everything else is the searched pick
    assert after == {**CONFIGS, "a": {**CONFIGS["a"], LOAD: ["first"]}}
    assert CONFIGS["a"][LOAD] == ["l2_last"]
    assert bench.readings_of(A_FIRST)[:3] == THREE_READINGS
    assert ("check", A_FIRST) in bench.calls
    (accepted,) = log["accepted"]
    assert accepted["kernel"] == "a" and accepted["move"] == "a: loads -> first"
    assert (accepted["from"], accepted["to"]) == (["l2_last"], ["first"])
    assert accepted["margins"] == {STANDARD: 2 / 128, SWEPT: 2 / 128}
    assert [
        (reading["regime"], reading["incumbent_us"], reading["candidate_us"])
        for reading in accepted["readings"]
    ] == [(STANDARD, 128.0, 120.0), (STANDARD, 128.0, 120.0), (SWEPT, 128.0, 120.0)]
    assert accepted["readings"][0]["gain"] == 8 / 128
    assert accepted["output_check"] == {
        "bit_equal": [0, 1],
        "checked": [],
        "written": True,
    }
    assert decisions(log)["a: loads -> first"] == polish.ACCEPTED
    # the spreads: of the searched picks, then of the new incumbent
    assert [spread["after"] for spread in log["spreads"]] == [
        "the searched picks",
        "a: loads -> first",
    ]
    assert log["spreads"][0][STANDARD] == {
        "gains": [1 / 128, -0.5 / 128, 0.25 / 128, -1 / 128],
        "resolution": 0.0,
        "measured": 1 / 128,
        "in_force": 1 / 128,
    }
    assert log["output_check_failures"] == [] and log["cut_by_budget"] == []


# The first reading against a spread of 1 us and a margin of 2 us.
@pytest.mark.parametrize(
    ("us", "decision", "kind"),
    [
        (-3.0, polish.REJECTED_FIRST, "slower"),
        (-1.0, polish.REJECTED_FIRST, "inside the spread"),
        (0.5, polish.REJECTED_FIRST, "inside the spread"),
        (1.0, polish.REJECTED_FIRST, "inside the spread"),
        (1.5, polish.REJECTED_FIRST, "under the margin"),
        (2.0, polish.ACCEPTED, None),
    ],
)
def test_a_first_reading_below_the_margin_rejects_the_move(
    us: float, decision: str, kind: str | None
) -> None:
    bench = FakeBench({A_FIRST: us})
    after, log = run(bench)
    move = entry(log, "a: loads -> first")
    assert move["decision"] == decision and move.get("class") == kind
    assert move["readings"][0]["gain"] == us / 128
    if kind is None:
        assert after["a"][LOAD] == ["first"]
    else:
        # one reading, and the picks stay
        assert bench.readings_of(A_FIRST) == THREE_READINGS[:1]
        assert after == CONFIGS and log["status"] == "unchanged"


def test_a_second_reading_below_the_margin_rejects_whatever_the_first_was() -> None:
    # "first" reads 6 us and then 1.5 us (their mean clears the margin);
    # "last" reads 3 us every time
    bench = FakeBench(
        {A_FIRST: 4, A_LAST: 3},
        noise_us={(*A_FIRST, STANDARD, 0): 2.0, (*A_FIRST, STANDARD, 1): -2.5},
    )
    after, log = run(bench)
    rejected = entry(log, "a: loads -> first")
    assert rejected["decision"] == polish.REJECTED_SECOND
    assert [reading["gain"] for reading in rejected["readings"]] == [6 / 128, 1.5 / 128]
    # (no swept reading; its third reading is the second pass's first)
    assert bench.readings_of(A_FIRST) == [*THREE_READINGS[:2], THREE_READINGS[0]]
    # the next by its first reading gets its second reading, and wins
    assert decisions(log)["a: loads -> last"] == polish.ACCEPTED
    assert after["a"][LOAD] == ["last"]
    assert bench.read_moves(STANDARD)[4:6] == [A_FIRST, A_LAST]


def test_a_move_that_wins_only_the_standard_windows_is_rejected_with_its_readings() -> (
    None
):
    bench = FakeBench({A_FIRST: {STANDARD: 4, SWEPT: 1.5}})
    after, log = run(bench)
    move = entry(log, "a: loads -> first")
    assert move["decision"] == polish.REJECTED_SWEPT
    assert [(r["regime"], r["gain"]) for r in move["readings"]] == [
        (STANDARD, 4 / 128),
        (STANDARD, 4 / 128),
        (SWEPT, 1.5 / 128),
    ]
    assert ("check", A_FIRST) not in bench.calls
    assert after == CONFIGS and log["status"] == "unchanged"


def test_a_move_that_wins_only_behind_the_pin_release_is_rejected_unread_there() -> (
    None
):
    bench = FakeBench({A_FIRST: {STANDARD: 1.5, SWEPT: 9}})
    after, log = run(bench)
    assert entry(log, "a: loads -> first")["decision"] == polish.REJECTED_FIRST
    assert bench.read_moves(SWEPT) == []
    assert after == CONFIGS


def test_each_regime_has_its_own_spread() -> None:
    # behind the pin release two captures differ by up to 2 us: a margin of 4
    wide = {STANDARD: [AA_US], SWEPT: [(2.0, -1.0, 0.5, 0.0)]}
    bench = FakeBench({A_FIRST: 3}, aa_us=wide)
    _after, log = run(bench)
    move = entry(log, "a: loads -> first")
    assert move["margins"] == {STANDARD: 2 / 128, SWEPT: 4 / 128}
    assert move["decision"] == polish.REJECTED_SWEPT
    bench = FakeBench({A_FIRST: 4}, aa_us=wide)
    assert entry(run(bench)[1], "a: loads -> first")["decision"] == polish.ACCEPTED
    # and the standard regime's is not the swept one's
    narrow = {STANDARD: [(2.0, -1.0, 0.5, 0.0)], SWEPT: [AA_US]}
    bench = FakeBench({A_FIRST: 3}, aa_us=narrow)
    assert (
        entry(run(bench)[1], "a: loads -> first")["decision"] == polish.REJECTED_FIRST
    )


def test_the_spread_is_the_largest_difference_of_the_port_against_itself() -> None:
    # the largest of the four, whatever its sign and place
    for differences in [(0.25, -3.0, 0.5, 1.0), (0.0, 0.0, 0.0, 3.0)]:
        bench = FakeBench({A_FIRST: 5}, aa_us={STANDARD: [differences], SWEPT: [AA_US]})
        _after, log = run(bench)
        assert log["spreads"][0][STANDARD]["in_force"] == 3 / 128
        # a margin of 6 us
        assert entry(log, "a: loads -> first")["decision"] == polish.REJECTED_FIRST
    assert [call[:2] for call in bench.calls[1:9]] == [
        ("self_reading", STANDARD)
    ] * 4 + [("self_reading", SWEPT)] * 4


def test_a_timer_that_reads_no_difference_has_its_resolution_for_a_spread() -> None:
    still = {STANDARD: [(0.0,) * 4], SWEPT: [(0.0,) * 4]}
    # steps of 1 us: a margin of 2 us
    bench = FakeBench({A_FIRST: 2, B_L2: 1.5}, aa_us=still, resolution=1 / 128)
    after, log = run(bench)
    assert log["spreads"][0][STANDARD] == {
        "gains": [0.0] * 4,
        "resolution": 1 / 128,
        "measured": 1 / 128,
        "in_force": 1 / 128,
    }
    assert decisions(log)["a: loads -> first"] == polish.ACCEPTED
    assert decisions(log)["b: loads -> l2_last"] == polish.REJECTED_FIRST
    # a resolution above the differences read is the spread too
    bench = FakeBench({A_FIRST: 5}, resolution=3 / 128)
    assert entry(run(bench)[1], "a: loads -> first")["margins"][STANDARD] == 6 / 128
    # no difference and no step: nothing can be told from noise
    bench = FakeBench({A_FIRST: 8}, aa_us=still)
    after, log = run(bench)
    assert log["status"] == "error" and after == CONFIGS
    assert "resolves no spread" in log["reason"] and bench.read_moves() == []


def test_the_spread_is_measured_again_after_a_move_and_never_shrinks() -> None:
    # two captures of the new incumbent differ less; the margin stays 2/128
    # of the port: 1.875 us of the 120 us it takes now
    calm = {STANDARD: [AA_US, (0.25, 0.0, 0.0, 0.0)], SWEPT: [AA_US]}
    bench = FakeBench({A_FIRST: 8, B_L2: 1.75}, aa_us=calm)
    after, log = run(bench)
    assert [spread[STANDARD]["measured"] for spread in log["spreads"]] == [
        1 / 128,
        1 - 119.75 / 120,
    ]
    assert [spread[STANDARD]["in_force"] for spread in log["spreads"]] == [1 / 128] * 2
    assert entry(log, "b: loads -> l2_last")["margins"][STANDARD] == 2 / 128
    assert decisions(log)["b: loads -> l2_last"] == polish.REJECTED_FIRST
    assert bench.calls.count(("self_reading", STANDARD, 1)) == 4
    # they differ more: the margin grows to 6 us of the 120
    rough = {STANDARD: [AA_US, (3.0, 0.0, 0.0, 0.0)], SWEPT: [AA_US]}
    bench = FakeBench({A_FIRST: 8, B_L2: 5}, aa_us=rough)
    after, log = run(bench)
    assert entry(log, "b: loads -> l2_last")["margins"][STANDARD] == 2 * (1 - 117 / 120)
    assert decisions(log)["b: loads -> l2_last"] == polish.REJECTED_FIRST
    assert after["b"] == CONFIGS["b"]
    # (a move of 5 us clears the first incumbent's margin)
    bench = FakeBench({A_FIRST: 8, B_L2: 5})
    assert decisions(run(bench)[1])["b: loads -> l2_last"] == polish.ACCEPTED


def test_the_incumbents_level_between_two_readings_decides_nothing() -> None:
    # the move's second reading (the fifth of the stage) finds both ports 6%
    # slower
    bench = FakeBench({A_FIRST: 4}, levels={4: 1.0625})
    after, log = run(bench)
    move = entry(log, "a: loads -> first")
    assert [reading["incumbent_us"] for reading in move["readings"]] == [
        128.0,
        136.0,
        128.0,
    ]
    assert [reading["gain"] for reading in move["readings"]] == [4 / 128] * 3
    assert move["decision"] == polish.ACCEPTED and after["a"][LOAD] == ["first"]


def test_a_move_that_does_not_build_is_an_error_of_that_move() -> None:
    bench = FakeBench({A_FIRST: 8, A_LAST: 4}, refused=(A_FIRST,))
    after, log = run(bench)
    move = entry(log, "a: loads -> first")
    assert move["decision"] == polish.ERROR_BUILD
    assert move["error"] == "a refuses load_eviction_policies='first'"
    assert "readings" not in move and bench.readings_of(A_FIRST) == []
    # the stage goes on
    assert decisions(log)["a: loads -> last"] == polish.ACCEPTED
    assert after["a"][LOAD] == ["last"]


def test_a_move_with_the_code_of_the_incumbent_or_an_earlier_move_is_skipped() -> None:
    bench = FakeBench(
        {A_FIRST: 8, A_LAST: 8, A_DEFAULT: 8},
        # "first" renders what the pick does, "last" what no hint does, and
        # the store policy reaches none of a's stores
        aliases={A_FIRST: "l2_last", A_LAST: "", A_DEFAULT: "streaming"},
    )
    _after, log = run(bench)
    first, last = entry(log, "a: loads -> first"), entry(log, "a: loads -> last")
    assert (first["decision"], first["same_as"]) == (polish.SAME_CODE, "the incumbent")
    assert (last["decision"], last["same_as"]) == (polish.SAME_CODE, "a: loads -> none")
    store = entry(log, "a: store -> default")
    assert (store["decision"], store["same_as"]) == (polish.SAME_CODE, "the incumbent")
    assert {A_FIRST, A_LAST, A_DEFAULT}.isdisjoint(bench.read_moves())
    assert A_NONE in bench.read_moves()


def test_a_reading_that_fails_is_an_error_of_its_move() -> None:
    bench = FakeBench(
        {A_FIRST: 8, A_LAST: 6, A_NONE: 4},
        unreadable=(
            (*A_NONE, STANDARD, 0),
            (*A_FIRST, STANDARD, 1),
            (*A_LAST, SWEPT, 0),
        ),
    )
    after, log = run(bench)
    for label, taken in [("none", 0), ("first", 1), ("last", 2)]:
        move = entry(log, f"a: loads -> {label}")
        assert move["decision"] == polish.ERROR_TIMING
        assert move["error"] == "the replay failed" and len(move["readings"]) == taken
    assert after == CONFIGS and log["status"] == "unchanged"
    # the stage went on to the next move each time
    assert bench.read_moves(STANDARD)[:6] == [
        A_NONE,
        A_FIRST,
        A_LAST,
        A_DEFAULT,
        A_FIRST,
        A_LAST,
    ]


def test_a_move_whose_outputs_differ_is_rejected_and_named() -> None:
    bench = FakeBench({A_FIRST: 8, A_LAST: 4}, failing_checks=(A_FIRST,))
    after, log = run(bench, passes=1)
    move = entry(log, "a: loads -> first")
    assert move["decision"] == polish.REJECTED_CHECK
    assert len(move["readings"]) == 3 and "output_check" not in move
    assert log["output_check_failures"] == [
        {
            "kernel": "a",
            "move": "a: loads -> first",
            "incumbent_config": CONFIGS["a"],
            "moved_config": {**CONFIGS["a"], LOAD: ["first"]},
            "error": "output 1 differs from the incumbent's in 3 of 4096 elements",
            "output": 1,
            "elements": 3,
        }
    ]
    # the stage goes on to the next move by its first reading
    assert decisions(log)["a: loads -> last"] == polish.ACCEPTED
    assert after["a"][LOAD] == ["last"] and log["status"] == "polished"


def test_the_moves_that_clear_are_read_on_in_the_order_of_their_first_reading() -> None:
    # all three fail the second reading, so each is read again in turn
    late = {(*move, STANDARD, 1): -9.0 for move in (A_NONE, A_FIRST, A_LAST)}
    bench = FakeBench({A_NONE: 3, A_FIRST: 5, A_LAST: 4}, noise_us=late)
    run(bench)
    assert bench.read_moves(STANDARD)[4:7] == [A_FIRST, A_LAST, A_NONE]
    # equal first readings: loads before stores, then the offered order
    late = {(*move, STANDARD, 1): -9.0 for move in (A_NONE, A_LAST, A_DEFAULT)}
    bench = FakeBench({A_NONE: 3, A_LAST: 3, A_DEFAULT: 3}, noise_us=late)
    run(bench)
    assert bench.read_moves(STANDARD)[4:7] == [A_NONE, A_LAST, A_DEFAULT]


def test_the_first_move_accepted_ends_its_stage_and_the_rest_wait_for_a_pass() -> None:
    bench = FakeBench({A_FIRST: 8, A_LAST: 6, A_DEFAULT: 3})
    after, log = run(bench)
    assert decisions(log) == {
        "a: loads -> none": polish.REJECTED_FIRST,
        "a: loads -> first": polish.ACCEPTED,
        "a: loads -> last": polish.NOT_TRIED_STAGE,
        "a: store -> default": polish.NOT_TRIED_STAGE,
        "b: loads -> first": polish.REJECTED_FIRST,
        "b: loads -> last": polish.REJECTED_FIRST,
        "b: loads -> l2_last": polish.REJECTED_FIRST,
        "b: store -> streaming": polish.REJECTED_FIRST,
    }
    assert bench.readings_of(A_LAST) == [(STANDARD, "incumbent", False)] * 2
    # the second pass reads them against the new incumbent: the store move
    # still gains 3 us of its 120, the other load policy loses 2
    assert log["passes"] == 2
    assert decisions(log, 2)["a: loads -> last"] == polish.REJECTED_FIRST
    assert entry(log, "a: loads -> last", 2)["readings"][0]["incumbent_us"] == 120.0
    assert decisions(log, 2)["a: store -> default"] == polish.ACCEPTED
    assert [accepted["pass"] for accepted in log["accepted"]] == [1, 2]
    assert after["a"] == {"block_sizes": [64], LOAD: ["first"], STORE: "default"}


def test_only_the_ports_time_is_read() -> None:
    def time(port: FakePort, regime: str) -> float:
        a = b = 64.0
        if port.value("a", LOAD) == "first":
            # a's own kernel gains 4 us and b loses 7
            a, b = a - 4, b + 7
        if port.value("a", STORE) == "default":
            # a's own kernel loses 1 us and b gains 5
            a, b = a + 1, b - 5
        return a + b

    after, log = run(FakeBench(time=time))
    first = entry(log, "a: loads -> first")
    assert (first["decision"], first["class"]) == (polish.REJECTED_FIRST, "slower")
    assert decisions(log)["a: store -> default"] == polish.ACCEPTED
    assert after["a"] == {**CONFIGS["a"], STORE: "default"}


def test_a_pass_that_accepts_nothing_is_the_last() -> None:
    bench = FakeBench({A_FIRST: 1.5})
    _after, log = run(bench)
    assert log["passes"] == 1 and log["status"] == "unchanged"
    assert {stage["pass"] for stage in log["stages"]} == {1}
    # the searched picks and every move of the two kernels, once
    assert sum(call[0] == "build" for call in bench.calls) == 1 + 4 + 4


def test_a_pass_follows_a_pass_that_accepted_a_move_up_to_the_passes_asked_for() -> (
    None
):
    def time(port: FakePort, regime: str) -> float:
        # each move is worth 8 us once the other kernel has made the one
        # before it: b's loads, a's loads, b's store, a's store
        us = BASE_US
        chain = [
            port.value("b", LOAD) == "l2_last",
            port.value("a", LOAD) == "first",
            port.value("b", STORE) == "streaming",
            port.value("a", STORE) == "default",
        ]
        for made in chain:
            if not made:
                break
            us -= 8
        return us

    def moves(passes: int | None) -> tuple[int, list[tuple[int, str]]]:
        options = {} if passes is None else {"passes": passes}
        _after, log = run(FakeBench(time=time), **options)
        return log["passes"], [
            (accepted["pass"], accepted["move"]) for accepted in log["accepted"]
        ]

    # a's stage comes first: its move waits for the pass after b's
    two = [
        (1, "b: loads -> l2_last"),
        (2, "a: loads -> first"),
        (2, "b: store -> streaming"),
    ]
    three = [*two, (3, "a: store -> default")]
    assert moves(1) == (1, two[:1])
    assert moves(None) == moves(2) == (2, two)
    assert moves(3) == (3, three)
    # the fourth pass accepts nothing and is the last, however many are asked
    assert moves(4) == moves(6) == (4, three)


def test_a_second_pass_offers_every_policy_but_the_kernels_own_again() -> None:
    # two large loads of one kernel with different policies
    configs = {
        "a": {LOAD: ["first", "", "last"], STORE: "streaming"},
        "b": dict(CONFIGS["b"]),
    }
    facts = [
        fact("load", "x", 64 * MB, 0),
        fact("load", "w", MB, 1),
        fact("load", "y", 64 * MB, 2),
    ]
    hints = [
        polish.kernel_hints(
            "a",
            facts,
            configs["a"],
            load_slots=3,
            load_choices=POLICIES,
            store_choices=None,
        ),
        port_hints()[1],
    ]
    bench = FakeBench({("a", LOAD, "l2_last"): 8})
    after, log = polish.polish(hints, configs, bench)
    assert after["a"][LOAD] == ["l2_last", "", "l2_last"]
    first = [move["value"] for move in log["stages"][0]["moves"]]
    second = [move["value"] for move in log["stages"][2]["moves"]]
    assert log["stages"][2]["pass"] == 2 and log["stages"][2]["kernel"] == "a"
    # every policy first; then all but the one it has, which never rebuilds
    # the searched list
    assert first == list(POLICIES) and second == ["", "first", "last"]
    assert ["first", "", "last"] not in [
        call[1]["a"][LOAD] for call in bench.calls[1:] if call[0] == "build"
    ]


def test_a_spent_budget_cuts_the_moves_not_read_yet() -> None:
    clock = FakeClock()
    # the searched picks, eight A/A readings, then two moves built and read
    bench = FakeBench({A_FIRST: 1.5}, clock=clock, late_after=1 + 8 + 4)
    after, log = run(bench, budget_s=600.0, clock=clock)
    cut = [
        "a: loads -> last",
        "a: store -> default",
        "b: loads -> first",
        "b: loads -> last",
        "b: loads -> l2_last",
        "b: store -> streaming",
    ]
    assert log["cut_by_budget"] == cut
    assert [decisions(log)[label] for label in cut] == [polish.NOT_TRIED_BUDGET] * 6
    assert decisions(log)["a: loads -> first"] == polish.REJECTED_FIRST
    # none of them was built, and no second pass was started
    assert sum(call[0] == "build" for call in bench.calls) == 3
    assert log["passes"] == 1 and after == CONFIGS and log["status"] == "unchanged"
    # a move whose build takes the last of the budget is cut as well, unread
    clock = FakeClock()
    bench = FakeBench({A_FIRST: 8}, clock=clock, late_after=1 + 8 + 1)
    after, log = run(bench, clock=clock)
    assert bench.calls[-1][0] == "build" and bench.read_moves() == []
    assert log["cut_by_budget"] == ["a: loads -> none", "a: loads -> first", *cut]
    assert decisions(log)["a: loads -> none"] == polish.NOT_TRIED_BUDGET
    assert "readings" not in entry(log, "a: loads -> none") and after == CONFIGS
    # the budget is the one asked for, from the polish's start, and spent
    # when the clock reaches it: 600 s behind the first call of a polish
    # that started at 100 s
    for budget_s, spent in [(600.0, True), (600.5, False)]:
        clock = FakeClock()
        clock.now = 100.0
        bench = FakeBench({A_FIRST: 1.5}, clock=clock, late_after=1, late_now=700.0)
        _after, log = run(bench, budget_s=budget_s, clock=clock)
        assert (len(log["cut_by_budget"]) == 8) == spent
        assert (log["cut_by_budget"] == []) != spent
        assert log["wall_s"] == 600.0 and log["budget_s"] == budget_s


# The budget runs out behind the n-th call of the bench: 1 + 8 for the
# searched picks and their spreads, then a's four moves built and read (8),
# then the readings of the one that cleared and its check.
@pytest.mark.parametrize(
    ("late_after", "taken"),
    [(17, 1), (18, 2), (19, 3)],
    ids=["before the second reading", "before the swept reading", "before the check"],
)
def test_a_spent_budget_accepts_no_move_between_two_of_its_readings(
    late_after: int, taken: int
) -> None:
    clock = FakeClock()
    bench = FakeBench({A_FIRST: 8}, clock=clock, late_after=late_after)
    after, log = run(bench, clock=clock)
    move = entry(log, "a: loads -> first")
    assert (
        move["decision"] == polish.NOT_TRIED_BUDGET and len(move["readings"]) == taken
    )
    assert ("check", A_FIRST) not in bench.calls
    assert log["cut_by_budget"][0] == "a: loads -> first"
    assert after == CONFIGS and log["accepted"] == []
    # one call later the move is accepted; what the pass has left is cut, and
    # no second pass follows
    clock = FakeClock()
    bench = FakeBench({A_FIRST: 8}, clock=clock, late_after=20)
    after, log = run(bench, clock=clock)
    assert after["a"][LOAD] == ["first"] and log["status"] == "polished"
    assert log["passes"] == 1 and len(log["stages"]) == 2
    assert log["cut_by_budget"] == [
        "b: loads -> first",
        "b: loads -> last",
        "b: loads -> l2_last",
        "b: store -> streaming",
    ]
    # nor is the new incumbent's spread measured: no reading needs it
    assert bench.calls[-1] == ("check", A_FIRST) and len(log["spreads"]) == 1


# a's move is accepted at the bench's 20th call (its check) and b's first
# move is built at the 21st; the eight readings of the new incumbent against
# itself are the calls 22 to 29, four in each regime.
@pytest.mark.parametrize(
    ("late_after", "taken", "measured"),
    [(21, 0, False), (22, 1, False), (25, 4, False), (29, 8, True)],
    ids=[
        "at the build",
        "at the first reading of the spread",
        "between its regimes",
        "at its last reading",
    ],
)
def test_a_spent_budget_stops_the_readings_of_a_new_incumbents_spread(
    late_after: int, taken: int, measured: bool
) -> None:
    clock = FakeClock()
    bench = FakeBench({A_FIRST: 8}, clock=clock, late_after=late_after)
    after, log = run(bench, clock=clock)
    # no reading of the spread behind the budget, and none of a move
    assert len(bench.calls) == late_after
    assert bench.calls.count(("self_reading", STANDARD, 1)) == min(taken, 4)
    assert bench.calls.count(("self_reading", SWEPT, 1)) == max(taken - 4, 0)
    assert log["cut_by_budget"] == [
        "b: loads -> first",
        "b: loads -> last",
        "b: loads -> l2_last",
        "b: store -> streaming",
    ]
    assert "readings" not in entry(log, "b: loads -> first")
    # the move accepted before stands
    assert log["status"] == "polished" and after["a"][LOAD] == ["first"]
    assert len(log["spreads"]) == (2 if taken else 1)
    if taken:
        spread = log["spreads"][1]
        assert spread["after"] == "a: loads -> first"
        # the entry says that the budget cut it, and holds the regimes read
        assert ("cut_by_budget" in spread) != measured
        assert (STANDARD in spread) == (taken >= 4)
        assert (SWEPT in spread) == measured


class ScheduledBench(FakeBench):
    """A ``FakeBench`` on a simulated clock: every call the rule makes takes
    time (``cost(kind)`` seconds, drawn per call), and ``starts`` holds each
    call's kind and the clock at its start."""

    def __init__(
        self, cost: Callable[[str], float], simulated: FakeClock, **options: Any
    ) -> None:
        super().__init__(clock=simulated, **options)
        self.cost = cost
        self.simulated = simulated
        self.starts: list[tuple[str, float]] = []
        self.longest = 0.0
        self.code_s = 0.0
        # the places, among the calls, of the output checks that passed
        self.passed: list[int] = []

    def _spend(self, kind: str) -> None:
        self.starts.append((kind, self.simulated.now))
        seconds = self.cost(kind)
        if kind == "code":
            self.code_s += seconds
        else:
            self.longest = max(self.longest, seconds)
        self.simulated.now += seconds

    def _called(self, *call: Any) -> None:
        super()._called(*call)
        self._spend(call[0])

    def code(self, port: object, kernel: str) -> str:
        self._spend("code")
        return super().code(port, kernel)

    def check(self, incumbent: object, candidate: object) -> dict[str, Any]:
        # (which of the calls were checks that passed: a combined port
        # fails with any of its members' moves)
        call = len(self.calls)
        checked = super().check(incumbent, candidate)
        self.passed.append(call)
        return checked


def test_no_call_starts_behind_the_budget_on_random_schedules() -> None:
    """The budget and the limits of a stage and a pass, by construction: the
    rule runs on a clock that every build, reading, spread reading, output
    check and code read advances by a random time, over ports with random
    picks and random gains, against random budgets."""
    seen: collections.Counter[str] = collections.Counter()
    for seed in range(400):
        rng = random.Random(seed)
        configs: dict[str, dict[str, Any]] = {
            "a": {LOAD: [rng.choice(POLICIES)], STORE: rng.choice(STORES)},
            "b": {LOAD: [rng.choice(POLICIES), "first"], STORE: rng.choice(STORES)},
            "c": {LOAD: ["last"]},
        }
        # what a value is worth, around the margin of 2 us; one move in
        # three reads another gain behind the pin release
        effects: dict[tuple[str, str, str], Any] = {}
        values = [(LOAD, policy) for policy in POLICIES]
        values += [(STORE, store) for store in STORES]
        worth = (0.0, 0.0, 0.5, 1.5, 1.5, 2.5, 3.0, 4.0, 8.0)
        if rng.random() < 0.3:
            # a port whose moves gain little: several clear the spread and
            # not the margin
            worth = (0.0, 1.5, 1.5, 1.5)
        for kernel in "ab":
            for key, value in values:
                standard = rng.choice(worth)
                swept = rng.choice(worth) if rng.random() < 0.33 else standard
                effects[(kernel, key, value)] = {STANDARD: standard, SWEPT: swept}
        picks = FakePort(configs)
        # (the values the picks do not hold: the picks build)
        moves = sorted(move for move in effects if picks.value(*move[:2]) != move[2])
        refused = tuple(rng.sample(moves, 1)) if rng.random() < 0.2 else ()
        failing = tuple(rng.sample(moves, 2)) if rng.random() < 0.4 else ()
        longest = {
            "build": rng.uniform(0.5, 6.0),
            "reading": rng.uniform(0.2, 5.0),
            "self_reading": rng.uniform(0.1, 3.0),
            "check": rng.uniform(0.1, 2.0),
            "code": rng.choice([0.0, 0.01]),
        }
        budget_s = rng.choice([rng.uniform(0.5, 30.0), rng.uniform(30.0, 150.0), 1e6])
        # One schedule in three runs on whole seconds, calls and budget, so
        # that the clock stands on the budget exactly when a call would
        # start.
        whole_seconds = rng.random() < 0.33
        if whole_seconds:
            longest["code"] = 0.0
            budget_s = float(rng.randint(1, 150))

        def cost(
            kind: str,
            rng: random.Random = rng,
            longest: dict[str, float] = longest,
            whole_seconds: bool = whole_seconds,
        ) -> float:
            if whole_seconds:
                return 0.0 if kind == "code" else float(rng.randint(1, 3))
            return rng.uniform(0.0, longest[kind])

        passes = rng.choice([1, 2, 3])
        clock = FakeClock()
        # (the budget counts from the polish's start, wherever the clock is)
        clock.now = t0 = rng.choice([0.0, 1000.0])
        bench = ScheduledBench(
            cost,
            clock,
            effects=effects,
            refused=refused,
            failing_checks=failing,
        )
        hints = port_hints(configs)
        after, log = polish.polish(
            hints, configs, bench, budget_s=budget_s, passes=passes, clock=clock
        )
        why = f"seed {seed}"
        assert log["status"] in ("polished", "unchanged"), why

        # 1. Nothing is built, read or checked from the budget's end on, and
        #    the polish ends within its longest call of it (and the reads of
        #    generated code, which no check precedes).
        for kind, at in bench.starts:
            assert kind == "code" or at - t0 < budget_s, (why, kind, at - t0)
        assert clock.now - t0 <= budget_s + bench.longest + bench.code_s, why
        assert log["wall_s"] == round(clock.now - t0, 1), why

        # 2. A pass is every kernel with a move once, in launch order, then
        #    at most one candidate of several kernels; at most `passes`
        #    passes, each behind one that accepted a move.
        assert 1 <= log["passes"] <= passes, why
        accepted_in: dict[int, int] = {}
        for number in range(1, log["passes"] + 1):
            stages = [stage for stage in log["stages"] if stage["pass"] == number]
            single = [stage for stage in stages if not stage.get("combined")]
            assert [stage["kernel"] for stage in single] == ["a", "b"], why
            assert stages[: len(single)] == single, why
            assert len(stages) - len(single) <= 1, why
            accepted_in[number] = 0
            for stage in stages:
                # 3. one accepted move a stage, and a decision for every move
                made = [move["decision"] for move in stage["moves"]]
                assert made.count(polish.ACCEPTED) <= 1, why
                accepted_in[number] += made.count(polish.ACCEPTED)
            if number > 1:
                assert accepted_in[number - 1] > 0, why
            if number < log["passes"]:
                # no pass follows one that the budget cut a move of
                assert polish.NOT_TRIED_BUDGET not in [
                    move["decision"] for stage in stages for move in stage["moves"]
                ], why
        assert {stage["pass"] for stage in log["stages"]} == set(accepted_in), why
        if budget_s == 1e6 and log["passes"] < passes:
            # with time left, only a pass without a move is the last
            assert accepted_in[log["passes"]] == 0, why
        records = [move for stage in log["stages"] for move in stage["moves"]]
        assert len(log["accepted"]) == sum(accepted_in.values()), why

        # 4. What the budget cut is what the log names, and an accepted move
        #    has its three readings and its output check.
        cut = [
            move["move"]
            for move in records
            if move["decision"] == polish.NOT_TRIED_BUDGET
        ]
        assert sorted(cut) == sorted(log["cut_by_budget"]), why
        for move in records:
            if move["decision"] != polish.ACCEPTED:
                continue
            assert [
                (reading["regime"], reading["lead"], reading["fresh"])
                for reading in move["readings"]
            ] == THREE_READINGS, why
            assert all(
                reading["gain"] >= move["margins"][reading["regime"]]
                for reading in move["readings"]
            ), why
            assert move["output_check"]["written"], why

        # 5. The configs returned are the picks with the accepted moves.
        expected = copy.deepcopy(configs)
        for accepted in log["accepted"]:
            for item in accepted.get("members", [accepted]):
                expected[item["kernel"]][item["key"]] = item["to"]
        assert after == expected, why
        assert (log["status"] == "polished") == bool(log["accepted"]), why

        # 6. A new incumbent's spread is measured before the first reading
        #    against it: the eight readings between the check that accepted
        #    the move and the next reading of a move. A measurement the
        #    budget cut is the last, and no reading of a move follows it.
        calls = [call[0] for call in bench.calls]
        checks = bench.passed
        assert len(checks) == len(log["accepted"]), why
        measured = [spread["after"] for spread in log["spreads"]]
        assert measured[0] == "the searched picks", why
        needed = []
        ends = [*checks[1:], len(calls)][: len(checks)]
        for check, end, accepted in zip(checks, ends, log["accepted"], strict=True):
            # (the calls up to the next accepted move)
            behind = calls[check + 1 : end]
            if "reading" in behind:
                before = behind[: behind.index("reading")]
                assert before.count("self_reading") == 2 * polish.SPREAD_READINGS, why
            if "self_reading" in behind:
                needed.append(accepted["move"])
        assert measured[1:] == needed, why
        for index, spread in enumerate(log["spreads"]):
            whole = all(regime in spread for regime in polish.REGIMES)
            assert whole != spread.get("cut_by_budget", False), why
            if not whole:
                assert index == len(log["spreads"]) - 1, why
                taken = [at for at, call in enumerate(calls) if call == "self_reading"]
                assert "reading" not in calls[taken[-1] if taken else 0 :], why

        # what the schedules covered
        seen["cut"] += bool(log["cut_by_budget"])
        seen["whole"] += not log["cut_by_budget"]
        seen["accepted"] += bool(log["accepted"])
        seen["second pass"] += log["passes"] > 1
        seen["third pass"] += log["passes"] > 2
        seen["spread measured again"] += len(log["spreads"]) > 1
        seen["spread cut"] += any("cut_by_budget" in s for s in log["spreads"])
        seen["cut between two readings"] += any(
            move["decision"] == polish.NOT_TRIED_BUDGET and move.get("readings")
            for move in records
        )
        seen["cut unbuilt"] += any(
            move["decision"] == polish.NOT_TRIED_BUDGET and "readings" not in move
            for move in records
        )
        seen["refused build"] += any(
            move["decision"] == polish.ERROR_BUILD for move in records
        )
        seen["failed check"] += bool(log["output_check_failures"])
        seen["rejected behind the release"] += any(
            move["decision"] == polish.REJECTED_SWEPT for move in records
        )
        together = [
            stage["moves"][0]["decision"]
            for stage in log["stages"]
            if stage.get("combined")
        ]
        seen["combined candidate accepted"] += polish.ACCEPTED in together
        seen["combined candidate rejected"] += any(
            decision in polish._REJECTED_BY_A_READING for decision in together
        )
        seen["combined candidate cut"] += polish.NOT_TRIED_BUDGET in together
    for what in (
        "combined candidate accepted",
        "combined candidate rejected",
        "combined candidate cut",
        "cut",
        "whole",
        "accepted",
        "second pass",
        "third pass",
        "spread measured again",
        "spread cut",
        "cut between two readings",
        "cut unbuilt",
        "refused build",
        "failed check",
        "rejected behind the release",
    ):
        assert seen[what] >= 5, (what, seen)


def test_picks_that_do_not_build_or_cannot_be_read_end_the_polish_as_an_error() -> None:
    bench = FakeBench({A_FIRST: 8}, refused=(("a", LOAD, "l2_last"),))
    after, log = run(bench)
    assert log["status"] == "error" and after == CONFIGS
    assert log["reason"] == (
        "the searched picks do not build: a refuses load_eviction_policies='l2_last'"
    )
    assert len(bench.calls) == 1
    # the port against itself cannot be read
    bench = FakeBench({A_FIRST: 8}, failing_measurement=0)
    after, log = run(bench)
    assert (log["status"], log["reason"]) == ("error", "the replay failed")
    assert after == CONFIGS and bench.read_moves() == []
    # nor can the incumbent a move made, when the next reading needs its
    # spread: the searched picks stay, and the log keeps what was decided
    bench = FakeBench({A_FIRST: 8}, failing_measurement=1)
    after, log = run(bench)
    assert (log["status"], log["reason"]) == ("error", "the replay failed")
    assert after == CONFIGS
    assert [accepted["move"] for accepted in log["accepted"]] == ["a: loads -> first"]


def test_a_new_incumbents_spread_is_measured_when_a_reading_first_needs_it() -> None:
    # A move of the last stage of the last pass: no reading follows, so the
    # port it made is not read against itself (which would fail here).
    bench = FakeBench({B_L2: 8}, failing_measurement=1)
    after, log = run(bench, passes=1)
    assert log["status"] == "polished" and after["b"][LOAD] == ["l2_last", "first"]
    assert [spread["after"] for spread in log["spreads"]] == ["the searched picks"]
    assert bench.calls[-1] == ("check", B_L2)
    # A move of the first stage, and a second kernel whose moves all
    # generate the incumbent's code: the spread waits for the first reading
    # of the second pass.
    same = {("b", LOAD, policy): "" for policy in ("first", "last", "l2_last")} | {
        ("b", STORE, "streaming"): "default"
    }
    bench = FakeBench({A_FIRST: 8}, aliases=same)
    _after, log = run(bench)
    assert set(decisions(log).values()) >= {polish.ACCEPTED, polish.SAME_CODE}
    assert [spread["after"] for spread in log["spreads"]] == [
        "the searched picks",
        "a: loads -> first",
    ]
    measured = bench.calls.index(("self_reading", STANDARD, 1))
    # behind the build of the second pass's first move, before its reading
    assert bench.calls[measured - 1][0] == "build"
    assert bench.calls[measured + 8][:3] == ("reading", STANDARD, A_NONE)
    assert log["stages"][2]["pass"] == 2


NAN, INF = float("nan"), float("inf")


# Each field of a reading with each value that is no time: zero, negative,
# NaN and infinite for either port; NaN, negative and infinite for the
# resolution (zero is one: a timer may show no step).
@pytest.mark.parametrize(
    "values",
    [
        (0.0, 120.0),
        (128.0, 0.0),
        (-128.0, 120.0),
        (128.0, -1.0),
        (NAN, 120.0),
        (128.0, NAN),
        (INF, 120.0),
        (128.0, INF),
        (128.0, 120.0, NAN),
        (128.0, 120.0, -0.001),
        (128.0, 120.0, INF),
    ],
    ids=str,
)
def test_times_that_are_not_positive_and_finite_are_no_reading(
    values: tuple[float, ...],
) -> None:
    with pytest.raises(polish.ReadingError, match="not a reading: "):
        polish.Reading(*values)


def test_a_reading_gains_what_the_candidate_takes_less() -> None:
    assert polish.Reading(128.0, 120.0).gain == 8 / 128
    assert polish.Reading(128.0, 136.0, 0.25).gain == -8 / 128
    assert polish.Reading(128.0, 128.0).resolution == 0.0


def test_a_reading_without_a_time_decides_nothing() -> None:
    # the second reading of the move comes back without a time: a NaN is
    # below no margin
    bench = FakeBench({A_FIRST: 8}, levels={4: NAN})
    after, log = run(bench)
    move = entry(log, "a: loads -> first")
    assert move["decision"] == polish.ERROR_TIMING
    assert move["error"].startswith("not a reading: nan us against nan us")
    assert len(move["readings"]) == 1 and after == CONFIGS
    # the port against itself: no spread, no polish
    bench = FakeBench({A_FIRST: 8}, aa_us={STANDARD: [(NAN,) * 4], SWEPT: [AA_US]})
    after, log = run(bench)
    assert log["status"] == "error" and log["reason"].startswith("not a reading: ")
    assert after == CONFIGS and bench.read_moves() == []
    bench = FakeBench({A_FIRST: 8}, resolution=NAN)
    after, log = run(bench)
    assert log["status"] == "error" and after == CONFIGS


# -- the combined candidate ----------------------------------------------------

COMBINED_AB = "combined: a: loads -> first + b: loads -> l2_last"
MOVED_AB = {
    "a": {**CONFIGS["a"], LOAD: ["first"]},
    "b": {**CONFIGS["b"], LOAD: ["l2_last", "first"]},
}


def members(log: dict[str, Any], number: int = 1) -> list[list[str]]:
    """The members of the combined candidates of a pass (one, or none)."""
    return [
        stage["moves"][0]["members"]
        for stage in log["stages"]
        if stage["pass"] == number and stage.get("combined")
    ]


def test_small_moves_of_two_kernels_are_judged_together_at_the_end_of_a_pass() -> None:
    # 1.5 us each: above the spread of 1 us, under the margin of 2
    bench = FakeBench({A_FIRST: 1.5, B_L2: 1.5})
    after, log = run(bench)
    for label in ("a: loads -> first", "b: loads -> l2_last"):
        move = entry(log, label)
        assert (move["decision"], move["class"]) == (
            polish.REJECTED_FIRST,
            "under the margin",
        )
        assert move["spreads"] == {STANDARD: 1 / 128, SWEPT: 1 / 128}
    # together they gain 3 us, in each of a move's three readings
    combined = entry(log, COMBINED_AB)
    assert combined["decision"] == polish.ACCEPTED
    assert combined["members"] == ["a: loads -> first", "b: loads -> l2_last"]
    assert [
        (r["regime"], r["lead"], r["fresh"], r["gain"]) for r in combined["readings"]
    ] == [
        (STANDARD, "incumbent", False, 3 / 128),
        (STANDARD, "candidate", True, 3 / 128),
        (SWEPT, "incumbent", False, 3 / 128),
    ]
    assert ("check", A_FIRST) in bench.calls
    # the pass's last stage, of both kernels
    stage = log["stages"][2]
    assert stage == {
        "pass": 1,
        "kernels": ["a", "b"],
        "combined": True,
        "moves": [combined],
    }
    # one move of two kernels
    assert after == {**CONFIGS, **MOVED_AB} and log["status"] == "polished"
    (accepted,) = log["accepted"]
    assert (accepted["pass"], accepted["move"]) == (1, COMBINED_AB)
    assert accepted["members"] == [
        {
            "kernel": "a",
            "move": "a: loads -> first",
            "key": LOAD,
            "from": ["l2_last"],
            "to": ["first"],
        },
        {
            "kernel": "b",
            "move": "b: loads -> l2_last",
            "key": LOAD,
            "from": ["", "first"],
            "to": ["l2_last", "first"],
        },
    ]
    assert accepted["readings"] == combined["readings"]
    assert accepted["output_check"]["written"] is True
    # The pass accepted a move: a second one reads every kernel against the
    # new incumbent, whose spread is measured when its first reading needs it.
    assert log["passes"] == 2 and members(log, 2) == []
    assert [spread["after"] for spread in log["spreads"]] == [
        "the searched picks",
        COMBINED_AB,
    ]
    assert entry(log, "a: loads -> none", 2)["readings"][0]["incumbent_us"] == 125.0


@pytest.mark.parametrize(
    "effects",
    [
        # one kernel
        {A_FIRST: 1.5},
        # the other kernel's best move at the spread's edge, or slower
        {A_FIRST: 1.5, B_L2: 1.0},
        {A_FIRST: 1.5, B_L2: -3.0},
        # three moves of one kernel
        {A_FIRST: 1.5, A_LAST: 1.5, A_DEFAULT: 1.5},
    ],
    ids=["one kernel", "at the spread", "slower", "one kernel's moves"],
)
def test_a_combined_candidate_needs_two_kernels_with_a_move_above_the_spread(
    effects: dict[tuple[str, str, str], float],
) -> None:
    bench = FakeBench(effects)
    after, log = run(bench)
    assert members(log) == [] and len(log["stages"]) == 2
    assert after == CONFIGS and log["status"] == "unchanged" and log["passes"] == 1
    # the searched picks and the two kernels' moves, nothing else
    assert sum(call[0] == "build" for call in bench.calls) == 1 + 4 + 4


def test_a_kernels_member_is_its_best_move_that_read_above_the_spread_throughout() -> (
    None
):
    b = "b: loads -> l2_last"
    # the larger first reading
    bench = FakeBench({A_FIRST: 1.5, A_LAST: 1.75, B_L2: 1.5})
    assert members(run(bench, passes=1)[1]) == [["a: loads -> last", b]]
    # of equals, the earlier move
    bench = FakeBench({A_FIRST: 1.5, A_LAST: 1.5, B_L2: 1.5})
    assert members(run(bench, passes=1)[1]) == [["a: loads -> first", b]]
    # A move that its second reading rejected, at 1.5 us there and at 1 us
    # (the spread's edge): a member ahead of "last", or none.
    for second, member in [(1.5, "first"), (1.0, "last")]:
        bench = FakeBench(
            {A_FIRST: 4, A_LAST: 1.75, B_L2: 1.5},
            noise_us={(*A_FIRST, STANDARD, 1): second - 4},
        )
        log = run(bench, passes=1)[1]
        assert decisions(log)["a: loads -> first"] == polish.REJECTED_SECOND
        assert members(log) == [[f"a: loads -> {member}", b]]
    # one that its swept reading rejected, likewise
    for swept, member in [(1.5, "first"), (1.0, "last")]:
        bench = FakeBench(
            {A_FIRST: {STANDARD: 4, SWEPT: swept}, A_LAST: 1.75, B_L2: 1.5}
        )
        log = run(bench, passes=1)[1]
        assert decisions(log)["a: loads -> first"] == polish.REJECTED_SWEPT
        assert members(log) == [[f"a: loads -> {member}", b]]
    # a move whose outputs differed is none, whatever it read
    bench = FakeBench({A_FIRST: 8, A_LAST: 1.75, B_L2: 1.5}, failing_checks=(A_FIRST,))
    log = run(bench, passes=1)[1]
    assert decisions(log)["a: loads -> first"] == polish.REJECTED_CHECK
    assert members(log) == [["a: loads -> last", b]]
    # nor is one that could not be read
    bench = FakeBench(
        {A_FIRST: 4, A_LAST: 1.75, B_L2: 1.5},
        unreadable=((*A_FIRST, STANDARD, 1),),
    )
    log = run(bench, passes=1)[1]
    assert decisions(log)["a: loads -> first"] == polish.ERROR_TIMING
    assert members(log) == [["a: loads -> last", b]]


def test_a_kernel_that_accepted_a_move_has_no_member_in_that_pass() -> None:
    # a accepts its load move; its store move and b's load move read 1.5 us
    bench = FakeBench({A_FIRST: 8, A_DEFAULT: 1.5, B_L2: 1.5})
    after, log = run(bench)
    assert decisions(log)["a: store -> default"] == polish.REJECTED_FIRST
    assert entry(log, "a: store -> default")["class"] == "under the margin"
    assert members(log, 1) == []
    # the second pass has both, and takes them together
    assert members(log, 2) == [["a: store -> default", "b: loads -> l2_last"]]
    assert [(accepted["pass"], accepted["move"]) for accepted in log["accepted"]] == [
        (1, "a: loads -> first"),
        (2, "combined: a: store -> default + b: loads -> l2_last"),
    ]
    assert after == {
        **CONFIGS,
        "a": {**CONFIGS["a"], LOAD: ["first"], STORE: "default"},
        "b": MOVED_AB["b"],
    }
    assert log["accepted"][1]["members"][0] == {
        "kernel": "a",
        "move": "a: store -> default",
        "key": STORE,
        "from": "streaming",
        "to": "default",
    }


# The combined candidate's readings: the first at 1 us, the second at 1 us,
# or 0.5 us behind the pin release. The fake bench reads a combined port
# under its first member's move (``FakeBench.moved``), a: loads -> first,
# whose own first reading was that move's reading 0: the combined
# candidate's readings are its readings 1 and 2.
@pytest.mark.parametrize(
    ("noise", "swept", "decision", "taken"),
    [
        ({(*A_FIRST, STANDARD, 1): -2.0}, 1.5, polish.REJECTED_FIRST, 1),
        ({(*A_FIRST, STANDARD, 2): -2.0}, 1.5, polish.REJECTED_SECOND, 2),
        ({}, 0.25, polish.REJECTED_SWEPT, 3),
    ],
    ids=["first", "second", "swept"],
)
def test_a_combined_candidate_that_fails_a_reading_changes_nothing(
    noise: dict[tuple[str, str, str, str, int], float],
    swept: float,
    decision: str,
    taken: int,
) -> None:
    effect = {STANDARD: 1.5, SWEPT: swept}
    bench = FakeBench({A_FIRST: effect, B_L2: effect}, noise_us=noise)
    after, log = run(bench)
    combined = entry(log, COMBINED_AB)
    assert combined["decision"] == decision and len(combined["readings"]) == taken
    assert ("check", A_FIRST) not in bench.calls
    # nothing is accepted, the members keep their own decisions, and no pass
    # follows
    assert after == CONFIGS and log["accepted"] == []
    assert (log["status"], log["passes"]) == ("unchanged", 1)
    for label in combined["members"]:
        assert decisions(log)[label] == polish.REJECTED_FIRST
        assert len(entry(log, label)["readings"]) == 1


def test_a_combined_candidate_is_built_and_checked_like_a_move() -> None:
    effects = {A_FIRST: 1.5, B_L2: 1.5}
    # the two configs do not build in one port
    bench = FakeBench(effects, refused_together=(A_FIRST, B_L2))
    after, log = run(bench)
    combined = entry(log, COMBINED_AB)
    assert (combined["decision"], combined["error"]) == (
        polish.ERROR_BUILD,
        "the kernels do not build together",
    )
    assert "readings" not in combined and after == CONFIGS
    # a reading of it fails
    bench = FakeBench(effects, unreadable=((*A_FIRST, STANDARD, 2),))
    after, log = run(bench)
    combined = entry(log, COMBINED_AB)
    assert (combined["decision"], combined["error"]) == (
        polish.ERROR_TIMING,
        "the replay failed",
    )
    assert len(combined["readings"]) == 1 and after == CONFIGS
    # its outputs differ: rejected, and named with its kernels' configs
    bench = FakeBench(effects, failing_checks=(A_FIRST,))
    after, log = run(bench)
    combined = entry(log, COMBINED_AB)
    assert combined["decision"] == polish.REJECTED_CHECK
    assert len(combined["readings"]) == 3 and after == CONFIGS
    assert log["output_check_failures"] == [
        {
            "kernels": ["a", "b"],
            "incumbent_configs": {"a": CONFIGS["a"], "b": CONFIGS["b"]},
            "moved_configs": MOVED_AB,
            "move": COMBINED_AB,
            "error": "output 1 differs from the incumbent's in 3 of 4096 elements",
            "output": 1,
            "elements": 3,
        }
    ]
    assert (log["status"], log["passes"]) == ("unchanged", 1)


# The 25 calls before it are the searched picks' build, eight readings of
# their spread and two kernels' four moves, each built and read once. Its
# own: the build (26), the three readings (27 to 29), the check (30).
@pytest.mark.parametrize(
    ("late_after", "built", "taken"),
    [(25, False, 0), (26, True, 0), (27, True, 1), (28, True, 2), (29, True, 3)],
    ids=["before it", "at its build", "first", "second", "swept"],
)
def test_a_spent_budget_cuts_the_combined_candidate(
    late_after: int, built: bool, taken: int
) -> None:
    clock = FakeClock()
    bench = FakeBench({A_FIRST: 1.5, B_L2: 1.5}, clock=clock, late_after=late_after)
    after, log = run(bench, clock=clock)
    combined = entry(log, COMBINED_AB)
    assert combined["decision"] == polish.NOT_TRIED_BUDGET
    assert log["cut_by_budget"] == [COMBINED_AB]
    # the budget's last call is the last one: no build or reading behind it
    assert len(bench.calls) == late_after
    assert (bench.calls[-1][0] == "build") == (built and not taken)
    assert len(combined.get("readings", [])) == taken
    assert after == CONFIGS and log["accepted"] == []
    # one call later it is accepted
    if taken == 3:
        clock = FakeClock()
        bench = FakeBench({A_FIRST: 1.5, B_L2: 1.5}, clock=clock, late_after=30)
        after, log = run(bench, clock=clock)
        assert after == {**CONFIGS, **MOVED_AB} and log["cut_by_budget"] == []
        assert log["passes"] == 1


def test_a_combined_candidate_is_read_against_the_incumbent_of_the_moment() -> None:
    # a third kernel, whose move the pass's last stage accepts
    configs = {**CONFIGS, "d": {LOAD: [""], STORE: "default"}}
    del configs["c"]
    d_first = ("d", LOAD, "first")
    bench = FakeBench({A_FIRST: 1.5, B_L2: 1.5, d_first: 8})
    after, log = run(bench, configs, passes=1)
    assert [accepted["move"] for accepted in log["accepted"]] == [
        "d: loads -> first",
        COMBINED_AB,
    ]
    assert after == {**configs, **MOVED_AB, "d": {LOAD: ["first"], STORE: "default"}}
    # Its first reading is the first one behind d's move: the spread of the
    # port d's move made is measured for it, behind its build.
    combined = entry(log, COMBINED_AB)
    assert [reading["incumbent_us"] for reading in combined["readings"]] == [120.0] * 3
    assert [spread["after"] for spread in log["spreads"]] == [
        "the searched picks",
        "d: loads -> first",
    ]
    measured = bench.calls.index(("self_reading", STANDARD, 1))
    assert bench.calls[measured - 1][0] == "build"
    assert bench.calls[measured - 1][1]["a"][LOAD] == ["first"]
    assert bench.calls[measured + 8][:3] == ("reading", STANDARD, A_FIRST)
    # a margin of two spreads of the new incumbent: 1 us of its 120
    assert combined["margins"][STANDARD] == 2 * (1 - 119 / 120)
