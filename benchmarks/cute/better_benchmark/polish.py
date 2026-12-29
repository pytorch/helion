"""Polish of a tuned port's cache hints.

``autotune.py`` tunes a port's kernels one at a time, each on its own time.
A cache hint is not local to the kernel that carries it: an L2 evict-last
load keeps lines that a later kernel's operands then find no room beside,
and a streaming store leaves the next kernel's input out of L2. No search of
one kernel reads that. The polish reads the whole port's cold time for a
small set of moves and keeps a move only when the timer can tell it from its
own spread, in the bench's cold windows and again behind the pin release.

``autotune.py`` runs it on a record whose searches are done (``polished``),
and the module as a script runs it on an existing record and writes the
polished one:

    python polish.py REPRO --shape SHAPE --configs-dir RUN/configs --output OUT.json

The rule needs no GPU, and is tested without one:

- which kernels a port offers and which moves each has, from the memory
  facts of the kernels' picks and what their search spaces offer
  (``bound_hints``, ``kernel_moves``). A move sets one whole-kernel cache
  policy: one load policy on every load of a large tensor (``LOAD_KEY``),
  or the store policy of a kernel that stores a large tensor
  (``STORE_KEY``). A move changes that one key of a pick
  (``Move.apply``). The code a policy generates can still differ in more
  than the hint (which load a lane loop pipelines ahead, how a reduction
  is summed): the rule times and checks the code as it is generated;
- the rule that accepts a move (``polish``), driven through a ``Bench``:
  something that builds the port at given configs, reads two ports against
  each other in mirrored windows and checks a moved port's outputs.

``PortBench`` is that for a port of the harness on a GPU: ports built from
their kernels' decorators, read with ``helion.autotuner.cold_windows`` on
the bench's ``cold_us`` sample, and checked by ``output_check``.

The rule, cell by cell (``s``: the spread in force of the reading's regime,
``m = MARGIN_FACTOR * s``; a gain is ``1 - candidate / incumbent``):

- A port is taken when at least ``MIN_KERNELS`` of its kernels have a move
  at their picks: a load or a store of a tensor of ``MIN_BYTES`` or more
  for which the kernel's search space offers a policy other than the
  pick's. A key that the search space lacks, or whose policy list is not
  the slots' length, is left out with its reason, and so are the load
  policies of a kernel whose pick lowers an ``if`` (``bound_hints``: the
  facts cannot tell which of its loads the code holds).
- The spread of a regime is the largest absolute gain of
  ``SPREAD_READINGS`` readings of the incumbent against a second capture of
  itself, and at least the timer's resolution; when both are zero the timer
  resolves no spread and the polish is an error. It is measured for the
  searched picks, and for the incumbent an accepted move made when a
  reading first needs it (so not behind the last move of a polish, nor
  once the budget is spent); the largest value measured so far is the one
  in force.
- A stage is one kernel in one pass. Each of its moves is built (a build
  that fails is an error of that move), skipped when its code is the
  incumbent's or an earlier candidate's, and read once in the standard
  regime with the incumbent leading. Below the margin it is rejected
  (slower than the spread, inside it, or above it and under the margin),
  whatever it would read behind the pin release: the bench's timer is the
  standard one.
- The moves that cleared it are taken in descending order of that gain
  (equal gains: loads before stores, then the order the search space offers
  the values). One is read again in the standard regime on fresh captures
  of both ports with the candidate leading, then in the swept regime, each
  against its regime's margin; no reading is pooled with another. A move
  that clears the standard readings and not the swept one wins by what the
  replay keeps pinned between calls and is rejected.
- A move that cleared all three must pass the output check before it is
  accepted; one that fails it is rejected and named in
  ``output_check_failures`` (a policy that changes a value changed more
  than a hint: the order of a reduction's adds, or a compiler defect), and
  the stage goes on.
- The first move accepted ends its stage: the others that cleared the
  first reading are not read further. Every move the kernel then has is a
  candidate again in the next pass, against the new incumbent. A pass
  follows only a pass that accepted a move, up to ``PASSES`` in all.
- A pass ends with one combined candidate. Two moves that each gain less
  than the margin can gain more than it together (on
  var_mean_841c9dfd6146 three such moves of two kernels read +1.2 to +1.6%
  at first and +0.75 to +0.96% in their second reading, under a margin of
  1.2%, and the candidate of the two kernels' best +2.3, +2.5 and +1.9%).
  Its members are, of each kernel whose stage accepted
  nothing, the move with the largest first reading among those that a
  reading rejected and that read above the spread in every reading taken
  of them; with fewer than ``MIN_MEMBERS`` such kernels there is none. It
  is built on the incumbent of the moment and judged as a whole like a
  move: the first reading, the second on fresh captures, the swept one and
  the output check, the budget before each. Accepted, it is one move of
  several kernels in the log (its ``members``) and its pass counts as one
  that accepted a move; rejected, nothing changes and its members keep
  their own decisions.
- Only the port's time is read: a move that speeds its own kernel up and
  slows the port is rejected, and the reverse is accepted.
- The incumbent's own level may move between two readings; each gain is
  taken against the incumbent's windows of the same reading, so the level
  is recorded and decides nothing.
- The budget is checked before a move is built, before every reading taken
  for it (those of a new incumbent's spread among them) and before its
  output check. Once it is spent, a move not read yet is not tried (one
  whose build, or the spread's readings before it, took the last of it
  included), and a move between two of its readings is not accepted;
  ``cut_by_budget`` names both. The moves accepted until then stand.
- A reading that cannot be taken is an error of its move, and so is one
  whose times are not positive and finite (``Reading``). A reading of the
  incumbent against itself that fails, or picks that do not build, end the
  polish as an error with the searched configs.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import gc
import json
import math
from pathlib import Path
import statistics
import sys
import time
import traceback
from typing import TYPE_CHECKING
from typing import Any
from typing import Protocol
import weakref

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from benchmarks.cute.better_benchmark import common
import torch

import helion
from helion._compiler.device_ir import IfGraphInfo
from helion.autotuner import cold_windows
from helion.autotuner.cold_windows import ColdWindows
from helion.autotuner.config_fragment import EnumFragment

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence
    import types

    from helion.autotuner.cold_windows import Window
    from helion.autotuner.config_spec import MemoryOpFact
    from helion.runtime.config import Config
    from helion.runtime.kernel import BoundKernel

# A load or a store counts when its tensor has at least this many bytes
# (a sixteenth of a B200's 126.5 MiB of L2).
MIN_BYTES = 8 << 20
# A port is polished when at least this many of its kernels have a move.
MIN_KERNELS = 2
# A move has to gain this many spreads, in every reading.
MARGIN_FACTOR = 2.0
# Readings of the incumbent against itself that give a regime's spread.
SPREAD_READINGS = 4
# Wall time of one polish, and passes over the port's kernels.
BUDGET_S = 600.0
PASSES = 2

LOAD_KEY = "load_eviction_policies"
STORE_KEY = "cute_store_policy"
# What a config without the key stores with.
STORE_DEFAULT = "default"

# The bench's cold windows, and the same behind the pin release: the regimes
# of ``cold_windows``.
STANDARD = cold_windows.STANDARD
SWEPT = cold_windows.SWEPT
REGIMES = cold_windows.REGIMES

ACCEPTED = "accepted"
SAME_CODE = "skipped: same code"
ERROR_BUILD = "error: build"
ERROR_TIMING = "error: timing"
REJECTED_FIRST = "rejected: first reading"
REJECTED_SECOND = "rejected: second reading"
REJECTED_SWEPT = "rejected: pin-swept reading"
REJECTED_CHECK = "rejected: output check"
NOT_TRIED_STAGE = "not tried: the stage has its move"
NOT_TRIED_BUDGET = "not tried: budget"
_REJECTED_BY_A_READING = (REJECTED_FIRST, REJECTED_SECOND, REJECTED_SWEPT)

# A pass's combined candidate has the moves of at least this many kernels,
# and its label starts with this.
MIN_MEMBERS = 2
COMBINED = "combined: "


class BuildError(Exception):
    """The port could not be built at the configs asked for."""


class ReadingError(Exception):
    """A reading could not be taken."""


class OutputCheckError(Exception):
    """A moved port's outputs are not the incumbent's; ``details`` says
    which output and how."""

    def __init__(self, message: str, details: Mapping[str, Any]) -> None:
        super().__init__(message)
        self.details = dict(details)


class _UnresolvedSpread(Exception):
    pass


# -- kernels and moves ---------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class LargeLoad:
    """A ``load_eviction_policies`` slot whose load reads a large tensor."""

    slot: int
    tensor: str
    nbytes: int


@dataclasses.dataclass(frozen=True)
class LargeStore:
    """A large tensor that a kernel stores."""

    tensor: str
    nbytes: int


def _fact_bytes(fact: MemoryOpFact) -> int:
    """The bytes of the tensor a fact's op touches; 0 when the fact does not
    give them (no dtype, no element count)."""
    if fact.dtype is None:
        return 0
    return int(fact.accessed_numel) * int(fact.dtype.itemsize)


def large_loads(
    facts: Iterable[MemoryOpFact], slots: int, min_bytes: int = MIN_BYTES
) -> tuple[LargeLoad, ...]:
    """The policy slots whose load reads a tensor of ``min_bytes`` or more,
    by slot. Several facts of one slot: the largest counts. A fact for a
    slot beyond the ``slots`` of the policy list names none."""
    found: dict[int, LargeLoad] = {}
    for fact in facts:
        slot = fact.eviction_index
        if fact.kind != "load" or slot is None or not 0 <= slot < slots:
            continue
        nbytes = _fact_bytes(fact)
        if nbytes >= min_bytes and (slot not in found or nbytes > found[slot].nbytes):
            found[slot] = LargeLoad(slot, str(fact.tensor_name), nbytes)
    return tuple(found[slot] for slot in sorted(found))


def large_stores(
    facts: Iterable[MemoryOpFact], min_bytes: int = MIN_BYTES
) -> tuple[LargeStore, ...]:
    """The tensors of ``min_bytes`` or more that the facts' stores write,
    in the facts' order (a tensor stored through several ops: once, at its
    largest fact)."""
    found: dict[str, LargeStore] = {}
    for fact in facts:
        if fact.kind != "store":
            continue
        nbytes = _fact_bytes(fact)
        tensor = str(fact.tensor_name)
        if nbytes >= min_bytes and (
            tensor not in found or nbytes > found[tensor].nbytes
        ):
            found[tensor] = LargeStore(tensor, nbytes)
    return tuple(found.values())


@dataclasses.dataclass(frozen=True)
class KernelHints:
    """What one kernel offers the polish: its loads and stores of large
    tensors, the policies its search space offers for them, and the keys
    that were left out (``skipped``: key -> reason)."""

    kernel: str
    load_slots: int = 0
    loads: tuple[LargeLoad, ...] = ()
    load_choices: tuple[str, ...] = ()
    stores: tuple[LargeStore, ...] = ()
    store_choices: tuple[str, ...] = ()
    skipped: Mapping[str, str] = dataclasses.field(default_factory=dict)

    @property
    def keys(self) -> tuple[str, ...]:
        """The keys this kernel has moves for."""
        keys = []
        if self.loads and self.load_choices:
            keys.append(LOAD_KEY)
        if self.stores and self.store_choices:
            keys.append(STORE_KEY)
        return tuple(keys)

    def record(self) -> dict[str, Any]:
        return {
            "loads": [dataclasses.asdict(load) for load in self.loads],
            "load_choices": list(self.load_choices),
            "stores": [dataclasses.asdict(store) for store in self.stores],
            "store_choices": list(self.store_choices),
            "skipped": dict(self.skipped),
        }


def load_policies(config: Mapping[str, Any], slots: int) -> list[str]:
    """``config``'s load policies, one per slot (a config without the key
    hints no load)."""
    return list(config.get(LOAD_KEY) or [""] * slots)


def kernel_hints(
    kernel: str,
    facts: Iterable[MemoryOpFact],
    config: Mapping[str, Any],
    *,
    load_slots: int | None,
    load_choices: Sequence[str] | None,
    store_choices: Sequence[str] | None,
    min_bytes: int = MIN_BYTES,
) -> KernelHints:
    """``kernel``'s hints from the memory facts of its pick, the picked
    ``config`` and what its search space offers: ``load_slots`` policy slots
    with ``load_choices`` (None: the search space has no load policies), and
    ``store_choices`` for the store policy (None: it has none). A key with a
    large tensor that cannot be moved is named in ``skipped``.

    ``facts`` are those of the code the pick generates
    (``DeviceIR.config_memory_op_facts`` of the normalized pick): their
    ``eviction_index`` is the pick's own policy slot. The facts of the
    kernel's config spec (``ConfigSpec.memory_op_facts``) number the slots
    of the configs that roll no reduction; a pick that rolls one lowers its
    loads in another order, and those facts name other loads for it."""
    facts = list(facts)
    skipped: dict[str, str] = {}
    loads: tuple[LargeLoad, ...] = ()
    if load_slots is None or load_choices is None:
        if any(f.kind == "load" and _fact_bytes(f) >= min_bytes for f in facts):
            skipped[LOAD_KEY] = "not in the kernel's search space"
        load_slots, load_choices = 0, ()
    else:
        loads = large_loads(facts, load_slots, min_bytes)
        policies = config.get(LOAD_KEY)
        if (
            loads
            and policies is not None
            and (not isinstance(policies, (list, tuple)) or len(policies) != load_slots)
        ):
            skipped[LOAD_KEY] = (
                f"the pick's policies {policies!r} are not one per slot ({load_slots})"
            )
            loads = ()
    stores = large_stores(facts, min_bytes)
    if store_choices is None:
        if stores:
            skipped[STORE_KEY] = "not in the kernel's search space"
        stores, store_choices = (), ()
    return KernelHints(
        kernel,
        load_slots,
        loads,
        tuple(load_choices),
        stores,
        tuple(store_choices),
        skipped,
    )


def searched_choices(fragment: object) -> tuple[str, ...] | None:
    """The policies a field of a search space offers its search (None: the
    search space has no such field): an enum's ``search_choices`` where it
    narrows them. A backend leaves a value out of the search that its code
    cannot tell from another (``nc_l2_first`` on a target that has no
    read-only packet load)."""
    if not isinstance(fragment, EnumFragment):
        return None
    active = fragment.search_values()
    return None if active is None else tuple(str(choice) for choice in active)


def bound_hints(name: str, bound: BoundKernel[Any], pick: Config) -> KernelHints:
    """The hints of kernel ``name`` from its bound kernel and its normalized
    ``pick``: the memory facts of the code the pick generates and what the
    kernel's search space offers its search (``kernel_hints``,
    ``searched_choices``).

    Those facts count the loads of both branches of an ``if``. Where the
    pick's block sizes decide the condition, the CuTe lowering emits one
    branch alone, and every load behind it has an earlier slot in the code
    than its fact gives it: a policy set by the facts would land on another
    load (KNOWN_GAPS.md, cute-if-branch-load-slots). The load policies of a
    kernel whose pick lowers an ``if`` are therefore left out, with that
    reason; its store policy is one value for the kernel and stays.

    A store policy that the pick's normalization does not keep is no move
    either (the CuTe backend resets the policy of a config whose stores
    flush no packet it applies to): the kernel's store policies are then
    left out, with that reason."""
    spec = bound.config_spec
    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    with bound.env:
        facts = device_ir.config_memory_op_facts(pick)
        branches = any(
            isinstance(graph, IfGraphInfo)
            for graph in device_ir.config_codegen_graphs(pick)
        )
    load_slots = load_choices = None
    if spec.supports_config_key(LOAD_KEY):
        load_slots = spec.load_eviction_policies.length
        load_choices = searched_choices(spec.load_eviction_policies.inner)
    store_choices = searched_choices(spec._flat_fields().get(STORE_KEY))
    stored = pick.config.get(STORE_KEY, STORE_DEFAULT)
    kept = None
    if store_choices is not None:
        kept = tuple(
            value
            for value in store_choices
            if value == stored
            or spec.normalized_config({**pick.config, STORE_KEY: value}).config.get(
                STORE_KEY, STORE_DEFAULT
            )
            == value
        )
    hints = kernel_hints(
        name,
        facts,
        pick.config,
        load_slots=load_slots,
        load_choices=load_choices,
        store_choices=kept,
    )
    skipped = dict(hints.skipped)
    if branches and hints.loads:
        skipped[LOAD_KEY] = (
            "the pick lowers an `if`: its facts do not give the slots of the "
            "loads behind it"
        )
        hints = dataclasses.replace(hints, loads=())
    if hints.stores and kept is not None and set(kept) <= {stored}:
        skipped[STORE_KEY] = (
            "the pick's normalization keeps no other store policy: its stores take none"
        )
        hints = dataclasses.replace(hints, stores=())
    return dataclasses.replace(hints, skipped=skipped)


@dataclasses.dataclass(frozen=True)
class Move:
    """Set one whole-kernel cache policy of ``kernel``: ``value`` on the
    ``slots`` of its ``load_slots`` load policies (every load of a large
    tensor), or as its store policy."""

    kernel: str
    key: str
    value: str
    slots: tuple[int, ...] = ()
    load_slots: int = 0

    def apply(self, config: Mapping[str, Any]) -> dict[str, Any]:
        """``config`` with the move made."""
        moved = dict(config)
        if self.key == LOAD_KEY:
            policies = load_policies(config, self.load_slots)
            for slot in self.slots:
                policies[slot] = self.value
            moved[LOAD_KEY] = policies
        else:
            moved[self.key] = self.value
        return moved

    def replaced(self, config: Mapping[str, Any]) -> list[str] | str:
        """What ``config`` has where the move goes: its load policies, or
        its store policy."""
        if self.key == LOAD_KEY:
            return load_policies(config, self.load_slots)
        return config.get(self.key, STORE_DEFAULT)

    @property
    def label(self) -> str:
        what = "loads" if self.key == LOAD_KEY else "store"
        return f"{self.kernel}: {what} -> {self.value or 'none'}"


def kernel_moves(hints: KernelHints, config: Mapping[str, Any]) -> list[Move]:
    """The moves of a kernel at ``config``: every load policy its search
    space offers, on all its loads of large tensors, then every store policy
    it offers; each where it differs from what the kernel has."""
    moves: list[Move] = []
    if LOAD_KEY in hints.keys:
        current = load_policies(config, hints.load_slots)
        slots = tuple(load.slot for load in hints.loads)
        moves += [
            Move(hints.kernel, LOAD_KEY, policy, slots, hints.load_slots)
            for policy in hints.load_choices
            if any(current[slot] != policy for slot in slots)
        ]
    if STORE_KEY in hints.keys:
        stored = config.get(STORE_KEY, STORE_DEFAULT)
        moves += [
            Move(hints.kernel, STORE_KEY, value)
            for value in hints.store_choices
            if value != stored
        ]
    return moves


# -- readings ------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Reading:
    """Two ports' times over the mirrored windows of one reading, and the
    timer's resolution there (its smallest step over the port's time)."""

    incumbent_us: float
    candidate_us: float
    resolution: float = 0.0

    def __post_init__(self) -> None:
        # A time that is not positive and finite compares with no margin
        # (NaN is below none): it is a reading that could not be taken.
        times = (self.incumbent_us, self.candidate_us)
        if not all(math.isfinite(us) and us > 0.0 for us in times) or not (
            0.0 <= self.resolution < math.inf
        ):
            raise ReadingError(
                f"not a reading: {self.incumbent_us} us against "
                f"{self.candidate_us} us at a resolution of {self.resolution}"
            )

    @property
    def gain(self) -> float:
        return 1.0 - self.candidate_us / self.incumbent_us


class Bench(Protocol):
    """What the rule is driven through. A port is whatever ``build``
    returns."""

    def build(self, configs: Mapping[str, Mapping[str, Any]]) -> object:
        """The port with every kernel at its config; ``BuildError`` when a
        config is refused, does not compile or fails its first call."""
        ...

    def code(self, port: object, kernel: str) -> str:
        """What tells one generated code of ``kernel`` from another."""
        ...

    def self_reading(self, regime: str, port: object) -> Reading:
        """``port`` against a second capture of itself; ``ReadingError``
        when it cannot be taken."""
        ...

    def reading(
        self,
        regime: str,
        incumbent: object,
        candidate: object,
        *,
        lead: str,
        fresh: bool,
    ) -> Reading:
        """``candidate`` against ``incumbent`` with ``lead`` ("incumbent" or
        "candidate") taking the first window; ``fresh``: on new captures of
        both. ``ReadingError`` when it cannot be taken."""
        ...

    def check(self, incumbent: object, candidate: object) -> Mapping[str, Any]:
        """What was checked of ``candidate``'s outputs; ``OutputCheckError``
        when they are not the incumbent's."""
        ...


class _Spreads:
    """The spread in force of each regime, and every measurement of it."""

    def __init__(self, bench: Bench, history: list[dict[str, Any]]) -> None:
        self.bench = bench
        self.history = history
        self.in_force = dict.fromkeys(REGIMES, 0.0)

    def measure(self, port: object, after: str, over: Callable[[], bool]) -> bool:
        """Measure ``port``'s spread in both regimes. False when the budget
        ran out before one of the readings (``over``): the entry says
        ``cut_by_budget``, and no reading follows that the spreads in force
        would be read for."""
        entry: dict[str, Any] = {"after": after}
        self.history.append(entry)
        for regime in REGIMES:
            readings = []
            for _ in range(SPREAD_READINGS):
                if over():
                    entry["cut_by_budget"] = True
                    return False
                readings.append(self.bench.self_reading(regime, port))
            gains = [reading.gain for reading in readings]
            resolution = max(reading.resolution for reading in readings)
            measured = max(*(abs(gain) for gain in gains), resolution)
            entry[regime] = {
                "gains": gains,
                "resolution": resolution,
                "measured": measured,
            }
            if measured <= 0.0:
                raise _UnresolvedSpread(
                    f"the {regime} timer resolves no spread: every reading of the "
                    "port against itself gains 0 and no two samples differ"
                )
            self.in_force[regime] = max(self.in_force[regime], measured)
            entry[regime]["in_force"] = self.in_force[regime]
        return True

    def margins(self) -> dict[str, float]:
        return {regime: MARGIN_FACTOR * self.in_force[regime] for regime in REGIMES}


def _first_reading_class(gain: float, spread: float) -> str:
    if gain < -spread:
        return "slower"
    if gain <= spread:
        return "inside the spread"
    return "under the margin"


def _member(read_moves: Sequence[tuple[Move, Mapping[str, Any]]]) -> Move | None:
    """A kernel's member for its pass's combined candidate, from the moves
    of its stage that got a reading, with their records: of those that a
    reading rejected and that read above the spread in every reading taken
    of them, the one with the largest first reading (the earliest of
    equals). None when there is none."""
    best: tuple[float, Move] | None = None
    for move, record in read_moves:
        if record["decision"] not in _REJECTED_BY_A_READING:
            continue
        readings = record["readings"]
        if any(
            reading["gain"] <= record["spreads"][reading["regime"]]
            for reading in readings
        ):
            continue
        if best is None or readings[0]["gain"] > best[0]:
            best = (readings[0]["gain"], move)
    return None if best is None else best[1]


# -- the rule ------------------------------------------------------------------


def polish(
    hints: Sequence[KernelHints],
    configs: Mapping[str, Mapping[str, Any]],
    bench: Bench,
    *,
    budget_s: float = BUDGET_S,
    passes: int = PASSES,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Polish the cache hints of a port whose kernels, in launch order, are
    ``hints`` and whose picks are ``configs`` (kernel -> config).

    Returns the configs after the polish and its log. ``log["status"]`` is
    ``"polished"`` (the returned configs hold the accepted moves),
    ``"unchanged"`` (no move was accepted), ``"not eligible"`` or
    ``"error"``; in the last three the returned configs are the searched
    ones. The log holds every move with its decision and every reading
    taken of it, the spreads and margins in force, the accepted moves, what
    the budget cut and the output checks that failed; after an error it
    keeps what was decided until then.
    """
    started = clock()
    searched = {name: dict(config) for name, config in configs.items()}
    log: dict[str, Any] = {
        "status": "error",
        "margin_factor": MARGIN_FACTOR,
        "spread_readings": SPREAD_READINGS,
        "budget_s": budget_s,
        "kernels": {hint.kernel: hint.record() for hint in hints},
        "spreads": [],
        "stages": [],
        "accepted": [],
        "output_check_failures": [],
        "cut_by_budget": [],
        "passes": 0,
    }

    def done(
        status: str, configs: dict[str, dict[str, Any]], reason: str | None = None
    ) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
        log["status"] = status
        if reason is not None:
            log["reason"] = reason
        log["wall_s"] = round(clock() - started, 1)
        return configs, log

    # (a kernel's moves follow its own config alone: one without a move at
    # its pick has none later)
    movable = [hint for hint in hints if kernel_moves(hint, searched[hint.kernel])]
    if len(movable) < MIN_KERNELS:
        return done(
            "not eligible",
            searched,
            f"{len(movable)} kernel(s) with a move (a load or a store of a large "
            "tensor whose cache policy the search space offers another value "
            f"for); the polish takes ports with at least {MIN_KERNELS}",
        )

    def over() -> bool:
        return clock() - started >= budget_s

    current = {name: dict(config) for name, config in searched.items()}
    spreads = _Spreads(bench, log["spreads"])
    # the accepted move whose incumbent's spreads are not measured yet
    unmeasured: list[str] = []

    def read(
        record: dict[str, Any],
        regime: str,
        incumbent: object,
        port: object,
        *,
        lead: str,
        fresh: bool,
    ) -> float | None:
        """One reading of a move into its record: its gain, or None when
        the reading could not be taken (the record says why)."""
        try:
            reading = bench.reading(regime, incumbent, port, lead=lead, fresh=fresh)
        except ReadingError as error:
            record["error"] = str(error)
            return None
        record["readings"].append(
            {
                "regime": regime,
                "lead": lead,
                "fresh": fresh,
                "incumbent_us": reading.incumbent_us,
                "candidate_us": reading.candidate_us,
                "gain": reading.gain,
            }
        )
        return reading.gain

    def confirm(
        label: str,
        incumbent: object,
        port: object,
        record: dict[str, Any],
        failure: Mapping[str, Any],
    ) -> str:
        """The decision of a candidate that cleared its first reading; one
        that the budget cuts between two of its readings is listed among
        what the budget cut. ``failure`` says which kernels and configs an
        output check that fails is about."""
        margins = record["margins"]

        def cut() -> str:
            log["cut_by_budget"].append(label)
            return NOT_TRIED_BUDGET

        if over():
            return cut()
        gain = read(record, STANDARD, incumbent, port, lead="candidate", fresh=True)
        if gain is None:
            return ERROR_TIMING
        if gain < margins[STANDARD]:
            return REJECTED_SECOND
        if over():
            return cut()
        gain = read(record, SWEPT, incumbent, port, lead="incumbent", fresh=False)
        if gain is None:
            return ERROR_TIMING
        if gain < margins[SWEPT]:
            return REJECTED_SWEPT
        if over():
            return cut()
        try:
            record["output_check"] = dict(bench.check(incumbent, port))
        except OutputCheckError as error:
            record["error"] = str(error)
            log["output_check_failures"].append(
                {**failure, "move": label, "error": str(error), **error.details}
            )
            return REJECTED_CHECK
        return ACCEPTED

    def first(
        label: str, incumbent: object, port: object, record: dict[str, Any]
    ) -> bool:
        """The first reading of a built candidate into its record: whether
        it cleared the margin. Its decision is made when it did not."""
        # The spread of the incumbent the last accepted move made, now that
        # a reading needs it.
        if (
            unmeasured
            and not over()
            and spreads.measure(incumbent, unmeasured[0], over)
        ):
            unmeasured.clear()
        if over():
            # (the build, or the readings of that spread, took what was left
            # of the budget)
            record["decision"] = NOT_TRIED_BUDGET
            log["cut_by_budget"].append(label)
            return False
        record["spreads"] = dict(spreads.in_force)
        record["margins"] = spreads.margins()
        record["readings"] = []
        gain = read(record, STANDARD, incumbent, port, lead="incumbent", fresh=False)
        if gain is None:
            record["decision"] = ERROR_TIMING
            return False
        if gain < record["margins"][STANDARD]:
            record["decision"] = REJECTED_FIRST
            record["class"] = _first_reading_class(gain, spreads.in_force[STANDARD])
            return False
        return True

    def stage(
        number: int, hint: KernelHints, incumbent: object
    ) -> tuple[object | None, Move | None]:
        """One kernel's moves against ``incumbent``: the port of the move
        that was accepted, or None and the kernel's member for the pass's
        combined candidate (``_member``), if it has one."""
        name = hint.kernel
        entry: dict[str, Any] = {"pass": number, "kernel": name, "moves": []}
        log["stages"].append(entry)
        codes = {bench.code(incumbent, name): "the incumbent"}
        cleared: list[tuple[float, Move, object, dict[str, Any]]] = []
        read_moves: list[tuple[Move, dict[str, Any]]] = []
        for move in kernel_moves(hint, current[name]):
            record: dict[str, Any] = {
                "move": move.label,
                "key": move.key,
                "value": move.value,
            }
            entry["moves"].append(record)
            if over():
                record["decision"] = NOT_TRIED_BUDGET
                log["cut_by_budget"].append(move.label)
                continue
            try:
                port = bench.build({**current, name: move.apply(current[name])})
            except BuildError as error:
                record.update(decision=ERROR_BUILD, error=str(error))
                continue
            code = bench.code(port, name)
            if code in codes:
                record.update(decision=SAME_CODE, same_as=codes[code])
                continue
            codes[code] = move.label
            read_moves.append((move, record))
            if first(move.label, incumbent, port, record):
                gain = record["readings"][0]["gain"]
                cleared.append((gain, move, port, record))
        winner = None
        # (a stable sort: equal gains stay in the moves' order)
        for _gain, move, port, record in sorted(cleared, key=lambda item: -item[0]):
            if winner is not None:
                record["decision"] = NOT_TRIED_STAGE
                continue
            failure = {
                "kernel": name,
                "incumbent_config": dict(current[name]),
                "moved_config": move.apply(current[name]),
            }
            record["decision"] = confirm(move.label, incumbent, port, record, failure)
            if record["decision"] == ACCEPTED:
                winner = (move, port, record)
        if winner is None:
            return None, _member(read_moves)
        move, port, record = winner
        before = current[name]
        current[name] = move.apply(before)
        log["accepted"].append(
            {
                "pass": number,
                "kernel": name,
                "move": move.label,
                "key": move.key,
                "from": move.replaced(before),
                "to": move.replaced(current[name]),
                "margins": record["margins"],
                "readings": record["readings"],
                "output_check": record["output_check"],
            }
        )
        return port, None

    def combine(number: int, members: list[Move], incumbent: object) -> object | None:
        """The pass's combined candidate against ``incumbent``: its port
        when it was accepted, else None. The members' own decisions stand."""
        label = COMBINED + " + ".join(move.label for move in members)
        record: dict[str, Any] = {
            "move": label,
            "members": [move.label for move in members],
        }
        log["stages"].append(
            {
                "pass": number,
                "kernels": [move.kernel for move in members],
                "combined": True,
                "moves": [record],
            }
        )
        if over():
            record["decision"] = NOT_TRIED_BUDGET
            log["cut_by_budget"].append(label)
            return None
        moved = {move.kernel: move.apply(current[move.kernel]) for move in members}
        try:
            port = bench.build({**current, **moved})
        except BuildError as error:
            record.update(decision=ERROR_BUILD, error=str(error))
            return None
        # (no code to compare: each member's code was read as another than
        # the incumbent's)
        if not first(label, incumbent, port, record):
            return None
        failure = {
            "kernels": [move.kernel for move in members],
            "incumbent_configs": {
                move.kernel: dict(current[move.kernel]) for move in members
            },
            "moved_configs": moved,
        }
        record["decision"] = confirm(label, incumbent, port, record, failure)
        if record["decision"] != ACCEPTED:
            return None
        log["accepted"].append(
            {
                "pass": number,
                "move": label,
                "members": [
                    {
                        "kernel": move.kernel,
                        "move": move.label,
                        "key": move.key,
                        "from": move.replaced(current[move.kernel]),
                        "to": move.replaced(moved[move.kernel]),
                    }
                    for move in members
                ],
                "margins": record["margins"],
                "readings": record["readings"],
                "output_check": record["output_check"],
            }
        )
        current.update(moved)
        return port

    def take(port: object | None) -> None:
        """Make the port of an accepted candidate (a stage's move, the
        pass's combined candidate; None when nothing was accepted) the
        incumbent: its pass accepted a move, and its spread is measured when
        a reading needs it."""
        nonlocal accepted, incumbent
        if port is not None:
            accepted = True
            incumbent = port
            unmeasured[:] = [log["accepted"][-1]["move"]]

    try:
        incumbent = bench.build(current)
    except BuildError as error:
        return done("error", searched, f"the searched picks do not build: {error}")
    try:
        spreads.measure(incumbent, "the searched picks", over)
        for number in range(1, passes + 1):
            log["passes"] = number
            accepted = False
            members: list[Move] = []
            for hint in movable:
                port, member = stage(number, hint, incumbent)
                if member is not None:
                    members.append(member)
                take(port)
            if len(members) >= MIN_MEMBERS:
                take(combine(number, members, incumbent))
            if not accepted or over():
                break
    except (ReadingError, _UnresolvedSpread) as error:
        return done("error", searched, str(error))
    return done("polished" if log["accepted"] else "unchanged", current)


# -- a port of the harness on a GPU ----------------------------------------------


def launch_order(port: types.ModuleType, inputs: list[Any]) -> list[str]:
    """The port's kernels in the order ``forward`` first calls them."""
    kernels = common.port_kernels(port)
    order: list[str] = []

    def recording(name: str, kernel: Any) -> Callable[..., Any]:  # noqa: ANN401
        def call(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
            if name not in order:
                order.append(name)
            return kernel(*args, **kwargs)

        return call

    for name, kernel in kernels.items():
        setattr(port, name, recording(name, kernel))
    try:
        port.forward(inputs)
    finally:
        for name, kernel in kernels.items():
            setattr(port, name, kernel)
    return order


def _first_line(error: BaseException) -> str:
    text = str(error).strip()
    return f"{type(error).__name__}: {text.splitlines()[0][:300] if text else ''}"


@dataclasses.dataclass(eq=False)
class _Port:
    """The port at one set of configs: its module, the decorators it is
    pinned by and its standing capture in each regime."""

    module: types.ModuleType
    decorators: dict[str, str]
    captures: dict[str, Callable[[], None]] = dataclasses.field(default_factory=dict)


def _reading(incumbent: list[Window], candidate: list[Window]) -> Reading:
    """The reading of two captures' windows: the medians of each side, and
    what the event clock behind the windows resolves
    (``cold_windows.resolution_us``) over the incumbent's time."""
    incumbent_us = statistics.median(window.us for window in incumbent)
    candidate_us = statistics.median(window.us for window in candidate)
    step = cold_windows.resolution_us((*incumbent, *candidate))
    return Reading(
        incumbent_us, candidate_us, step / incumbent_us if incumbent_us > 0.0 else 0.0
    )


class PortBench:
    """``Bench`` for a port of the harness on the current GPU.

    A port is built from the decorators of its kernels: the record's own for
    a kernel at its searched config, and for a moved config the decorator
    the searched kernel formats for it, with the load forms set as the
    search sets them for the moved policies
    (``search_surface.reopen_load_hint_forms``: a config carries the hinted
    packet and element forms exactly when a policy needs them). Kernel
    objects are kept by decorator, so a candidate compiles the one kernel it
    moves, and a port that is still held (the searched port, the rule's
    incumbent) is not built a second time for the same decorators.
    Readings are ``cold_windows`` readings of the port's ``forward``
    on one set of inputs: a port keeps one standing capture per regime, and
    the fresh readings and the readings of a port against itself capture
    anew."""

    def __init__(
        self,
        repro_id: str,
        shape: str,
        backend: str,
        kernels: Mapping[str, Mapping[str, Any]],
    ) -> None:
        self.repro_id = repro_id
        self.shape = shape
        self.backend = backend
        self.decorators = {
            name: kernel["decorator"] for name, kernel in kernels.items()
        }
        self.searched = {
            name: json.loads(kernel["config"]) for name, kernel in kernels.items()
        }
        # What makes the output check of a moved port's module from the
        # searched port's (``output_check``): the check is made, with the
        # searched port's outputs, when a move first needs it.
        self.make_output_check: (
            Callable[
                [types.ModuleType], Callable[[types.ModuleType], Mapping[str, Any]]
            ]
            | None
        ) = None
        self._output_check: Callable[[types.ModuleType], Mapping[str, Any]] | None = (
            None
        )
        self._kernels: dict[tuple[str, str], Any] = {}
        # The ports that are still held, by their decorators: a candidate
        # the rule dropped is gone with the collection that ``build`` starts
        # with, and with it its captures.
        self._ports: weakref.WeakValueDictionary[tuple[tuple[str, str], ...], _Port] = (
            weakref.WeakValueDictionary()
        )
        # the searched port and its bound kernels: the first port built
        self.searched_port: _Port | None = None
        self.bounds: dict[str, Any] = {}
        self._inputs = common.make_inputs(repro_id, shape, seed=0)
        # the timers of both regimes, made when a reading first needs them
        # (``start``), and the calls of their samples
        self.timers: dict[str, ColdWindows] = {}
        self.calls = 0

    def decorator(self, name: str, config: Mapping[str, Any]) -> str:
        """The decorator that pins kernel ``name`` to ``config``."""
        if config == self.searched[name]:
            return self.decorators[name]
        moved = dict(config)
        cute = common.helion_backend(self.backend) == "cute"
        if cute and moved.get(LOAD_KEY) != self.searched[name].get(LOAD_KEY):
            # (imported here: the CuTe backend's module, for its ports only)
            from helion._compiler.cute.autotune.search_surface import (
                reopen_load_hint_forms,
            )

            reopen_load_hint_forms(moved, {LOAD_KEY: moved[LOAD_KEY]})
        bound = self.bounds[name]
        return bound.format_kernel_decorator(
            helion.Config.from_dict(moved), bound.settings
        )

    def build(self, configs: Mapping[str, Mapping[str, Any]]) -> _Port:
        # (what dropped candidates held, between two captures and not
        # during one: ``common.capture_graph``)
        gc.collect()
        # (outside the ``try``: a decorator that cannot be written is the
        # harness's error, not a config's)
        decorators = {
            name: self.decorator(name, config) for name, config in configs.items()
        }
        key = tuple(sorted(decorators.items()))
        held = self._ports.get(key)
        if held is not None:
            # A port that someone still holds (the searched port, the rule's
            # incumbent) is that port, with its captures: the rule's first
            # incumbent is the port the samples are sized on.
            return held
        try:
            module = common.load_port(self.repro_id, self.backend, pinned=decorators)
            for name, decorator in decorators.items():
                kernel = self._kernels.setdefault(
                    (name, decorator), getattr(module, name)
                )
                setattr(module, name, kernel)
            with torch.no_grad():
                # the first call compiles; the second is the port's steady one
                for _ in range(2):
                    module.forward(
                        common.make_inputs(self.repro_id, self.shape, seed=0)
                    )
            torch.cuda.synchronize()
        except Exception as error:
            # Whatever a config's build or first calls raise (a config the
            # kernel refuses, a compile error, a launch that fails) is that
            # config's: the rule records it against the move.
            raise BuildError(_first_line(error)) from error
        port = _Port(module, decorators)
        self._ports[key] = port
        if self.searched_port is None:
            # the first port built is the searched one
            self.searched_port = port
            self.bounds = {
                name: common._bound_kernel(name, kernel)
                for name, kernel in common.port_kernels(module).items()
            }
        return port

    def start(self, port: _Port) -> None:
        """Size the samples on ``port`` and make the timers of both regimes."""
        with torch.no_grad(), common.gc_paused():
            probe = ColdWindows(1)
            function_us = probe.window(probe.capture(self._forward(port))).us
            self.calls = cold_windows.sample_calls(function_us, probe.flush_us())
            del probe
            self.timers = {
                regime: ColdWindows(self.calls, regime)
                for regime in cold_windows.REGIMES
            }

    def _forward(self, port: _Port) -> Callable[[], object]:
        return lambda: port.module.forward(self._inputs)

    def code(self, port: object, kernel: str) -> str:
        assert isinstance(port, _Port)
        bound = common._bound_kernel(kernel, getattr(port.module, kernel))
        return common.without_source_comments(common.generated_code(bound))

    def _capture(self, regime: str, port: _Port, fresh: bool) -> Callable[[], None]:
        if not self.timers:
            # the first reading: the samples are sized on the searched port
            assert self.searched_port is not None
            self.start(self.searched_port)
        timer = self.timers[regime]
        if fresh:
            return timer.capture(self._forward(port))
        if regime not in port.captures:
            port.captures[regime] = timer.capture(self._forward(port))
        return port.captures[regime]

    def _read(
        self,
        regime: str,
        incumbent: tuple[_Port, bool],
        candidate: tuple[_Port, bool],
        lead: str,
    ) -> Reading:
        try:
            with torch.no_grad(), common.gc_paused():
                first = self._capture(regime, *incumbent)
                second = self._capture(regime, *candidate)
                if lead == "candidate":
                    b, a = self.timers[regime].reading(second, first)
                else:
                    a, b = self.timers[regime].reading(first, second)
        except RuntimeError as error:
            # a capture that was invalidated, a CUDA error in a replay
            raise ReadingError(_first_line(error)) from error
        return _reading(a, b)

    def self_reading(self, regime: str, port: object) -> Reading:
        assert isinstance(port, _Port)
        return self._read(regime, (port, False), (port, True), "incumbent")

    def reading(
        self,
        regime: str,
        incumbent: object,
        candidate: object,
        *,
        lead: str,
        fresh: bool,
    ) -> Reading:
        assert isinstance(incumbent, _Port) and isinstance(candidate, _Port)
        return self._read(regime, (incumbent, fresh), (candidate, fresh), lead)

    def check(self, incumbent: object, candidate: object) -> Mapping[str, Any]:
        assert isinstance(candidate, _Port)
        if self._output_check is None:
            # the first check: the searched port's outputs are taken
            assert self.make_output_check is not None
            assert self.searched_port is not None
            self._output_check = self.make_output_check(self.searched_port.module)
        return self._output_check(candidate.module)


# The integer dtype whose elements have a float's size, for its bits.
_BITS = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}


def _differing(a: Any, b: Any) -> int:  # noqa: ANN401
    """How many elements of two outputs differ in a bit (all of them when
    their shapes or dtypes do): -0.0 is not 0.0, and a NaN is only a NaN of
    the same bits."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return max(a.numel(), b.numel(), 1)
    if a.is_complex():
        # (an element differs when its real or its imaginary part does)
        a = torch.view_as_real(a.resolve_conj())
        b = torch.view_as_real(b.resolve_conj())
        return int((_bits(a) != _bits(b)).any(dim=-1).sum())
    if a.is_floating_point():
        a, b = _bits(a), _bits(b)
    return int((a != b).sum())


def _bits(values: Any) -> Any:  # noqa: ANN401
    """A floating-point tensor's elements as integers of their size."""
    return values.contiguous().view(_BITS[values.element_size()])


def output_check(
    forward: Callable[[types.ModuleType, int | None], Any],
    searched: types.ModuleType,
    pick_check: Callable[[Any], Mapping[str, Any]],
) -> Callable[[types.ModuleType], dict[str, Any]]:
    """The output check of a moved port against the ``searched`` one.

    ``forward(port, byte)`` returns a port's outputs on fresh inputs from a
    call on poisoned memory (``common.forward_on_poisoned_memory``; None:
    the default fill). The searched port runs twice: an output it repeats
    bit for bit must come out of a moved port bit for bit too (a cache
    policy changes no value); the others (a nondeterministic order of adds)
    are judged as a pick's are, by ``pick_check``, which raises one of
    ``common``'s mismatches or returns what it noted. Every element must
    have been written (``common.check_written``). A failure raises
    ``OutputCheckError`` with the output it is about."""
    reference = common.flatten_outputs(forward(searched, None))
    again = common.flatten_outputs(forward(searched, None))
    repeated = [
        index
        for index, (a, b) in enumerate(zip(reference, again, strict=True))
        if not _differing(a, b)
    ]
    del again

    def check(port: types.ModuleType) -> dict[str, Any]:
        outputs = forward(port, None)
        try:
            common.check_written(outputs, lambda byte: forward(port, byte))
        except (common.UnwrittenOutput, common.StructureMismatch) as error:
            raise OutputCheckError(str(error), {"check": "written"}) from error
        flat = common.flatten_outputs(outputs)
        if len(flat) != len(reference):
            raise OutputCheckError(
                f"{len(flat)} outputs, the searched picks have {len(reference)}",
                {"check": "structure"},
            )
        for index in repeated:
            if differing := _differing(flat[index], reference[index]):
                raise OutputCheckError(
                    f"output {index} differs from the searched picks' in "
                    f"{differing} of {reference[index].numel()} elements",
                    {
                        "check": "bit equality",
                        "output": index,
                        "elements": differing,
                        "of": reference[index].numel(),
                    },
                )
        result: dict[str, Any] = {
            "bit_equal": repeated,
            "checked": [index for index in range(len(flat)) if index not in repeated],
            "written": True,
        }
        if result["checked"]:
            try:
                result.update(pick_check(outputs))
            except (common.StructureMismatch, common.ExactMismatch) as error:
                raise OutputCheckError(
                    str(error)[:1000], {"check": "the pick's"}
                ) from error
        return result

    return check


def searched_record(record: dict[str, Any]) -> dict[str, Any]:
    """An autotune record as its searches left it: without a ``polish``
    entry, the kernels that an earlier polish moved as searched again
    (``polish.searched_kernels``). A record that no polish moved is
    returned as it is, but for its ``polish`` entry."""
    earlier = record.get("polish") or {}
    searched = {key: value for key, value in record.items() if key != "polish"}
    searched["kernels"] = {**record["kernels"], **earlier.get("searched_kernels", {})}
    return searched


# What the rule can end with on a port it read: its ``status`` in the entry.
JUDGED = ("polished", "unchanged")


@contextlib.contextmanager
def sampled_for_foreign_work(out: dict[str, Any]) -> Iterator[None]:
    """Sample the GPU's other processes into the ``polish`` entry of ``out``
    (an autotune record at its searches' picks) while the block polishes it
    (``foreign_gpu_activity``, ``common.watch_foreign_gpu_activity``: the
    polish's own stretch, also at the end of an autotune, whose record holds
    the whole job's), and discard the polish when those samples cannot
    vouch for it (``common.activity_issue`` of the entry, as of a record):
    processes outside the job computed on the GPU during it (by the
    polish's seconds, 10 s of them at least), or the samples do not cover
    it.

    A polish's few readings decide at a margin of a percent or two, so
    foreign work during them can move a kernel that should stay, or leave
    one that should move. The polish is then ``discarded``: the record
    holds the picks of its searches, as before the polish, and the entry
    says why (``reason``), what the rule had ended with (``discarded``),
    and keeps the samples and the rule's log. The record itself stands or
    falls by its job's samples, as a record without a polish does: a
    discarded polish is no reason to leave a record out, or to search a
    port again. A polish made without the sampling
    (``BB_FOREIGN_ACTIVITY=0``) has nothing to be judged by and stands."""
    log = out["polish"]
    before = {key: out[key] for key in ("kernels", "pin_roundtrip") if key in out}
    with common.watch_foreign_gpu_activity(log):
        yield
    if log["status"] not in JUDGED:
        return
    # (the entry's samples as a record's are judged; made without the
    # sampling, they say nothing)
    issue = common.activity_issue(log, include_unsampled=True)
    if issue is None:
        return
    why = f"the polish's own activity samples: {issue}"
    log.update(status="discarded", discarded=log["status"], reason=why)
    log.pop("searched_kernels", None)
    for key in ("kernels", "pin_roundtrip"):
        if key in before:
            out[key] = before[key]
        else:
            out.pop(key, None)


def polished(
    record: dict[str, Any],
    *,
    expected: Any,  # noqa: ANN401
    rtol: float,
    atol: float,
    stochastic: set[int] | frozenset[int],
    inductor: Callable[[], Any] | None,
    budget_s: float = BUDGET_S,
) -> dict[str, Any]:
    """An ok autotune ``record`` with its port's cache hints polished.

    The polish starts from the searches' picks: a record that an earlier
    polish moved is taken back to them first (``searched_record``), and its
    entry names what that polish had accepted (``replaces``).
    Behind ``autotune.py``'s cache forms, launch forms and grid forms
    (``cache_policy.py``, ``launch_policy.py``, ``grid_policy.py``) the
    picks are the record's ``kernels`` as those passes left them: the
    kernels in the chosen forms where a variant replaced the searches'
    picks, which stay under ``tuned_kernels``.

    The returned record is that one with a ``polish`` entry (the log of
    ``polish``, with the GPU, the calls of a sample, what other processes
    computed on the GPU while the polish ran (``foreign_gpu_activity``,
    ``sampled_for_foreign_work``) and, of a polished port,
    ``searched_kernels``: the entries of the kernels that moved, as the
    searches left them). When the polish accepted a move (``status``
    ``"polished"``) the moved kernels' entries in ``kernels`` are the
    polished ones (decorator, config and code digests) and
    ``pin_roundtrip`` is the polished port's; otherwise ``kernels`` are the
    searches' picks. A polish that foreign GPU work reached is
    ``"discarded"``, whatever it had decided, and the record is the
    searches' (``sampled_for_foreign_work``).

    The polished port is checked as ``autotune.py`` checks a pick before it
    replaces one (``common.pinned_round_trip``): rebuilt from the recorded
    decorators, run on poisoned memory, every element written, its outputs
    against eager's (``expected``, with the tolerances and references
    ``autotune.py`` judged the picks by) and its code against the recorded
    digests. A polish that fails there, or anywhere else, is an error and
    leaves the searches' picks: a failure of this step must not cost the
    searches' work.

    A port with fewer than ``MIN_KERNELS`` kernels is not eligible, and
    nothing is built for it. For the others the searched picks are built
    and bound for their moves; the samples are sized, and the searched
    port's outputs taken for the output check, only when a move first needs
    them, so a port without two kernels that have a move costs no more.

    ``budget_s`` bounds the rule: the builds, readings and checks of moves
    (the last of them started before it ends, and may end behind it). What
    the step does before the rule and behind it (the polished port rebuilt
    and checked) comes on top; the entry's ``wall_s`` is all of it."""
    earlier = record.get("polish") or {}
    record = searched_record(record)
    repro_id, shape, backend = record["repro"], record["shape"], record["backend"]
    searched = record["kernels"]
    started = time.monotonic()
    log: dict[str, Any] = {"status": "error"}
    if earlier.get("status") == "polished":
        log["replaces"] = [move["move"] for move in earlier.get("accepted", [])]
    out = {**record, "polish": log}

    def forward(port: types.ModuleType, byte: int | None) -> Any:  # noqa: ANN401
        if byte is None:
            return common.forward_on_poisoned_memory(port, repro_id, shape)
        return common.forward_on_poisoned_memory(port, repro_id, shape, byte)

    def pick_check(actual: Any) -> dict[str, Any]:  # noqa: ANN401
        """``autotune.py``'s check of a pick's outputs against eager's."""
        return common.pick_check_notes(
            actual,
            expected,
            rtol=rtol,
            atol=atol,
            stochastic=stochastic,
            inductor=inductor,
        )

    try:
        if len(searched) < MIN_KERNELS:
            log.update(
                status="not eligible",
                reason=f"{len(searched)} kernel(s); the polish takes ports with "
                f"at least {MIN_KERNELS} kernels that have a move",
            )
            return out
        log["gpu"] = common.gpu_info()
        # (the entry's own ``foreign_gpu_activity``: what other processes
        # computed on the GPU during the polish; a polish that they reached
        # is discarded as the block ends)
        with sampled_for_foreign_work(out):
            bench = PortBench(repro_id, shape, backend, searched)
            port = bench.build(bench.searched)
            roundtrip = common.pin_roundtrip(port.module, searched)
            if not all(roundtrip.values()):
                raise RuntimeError(
                    "the record's picks do not rebuild to the recorded code: "
                    f"{roundtrip}"
                )
            with torch.no_grad():
                order = launch_order(
                    port.module, common.make_inputs(repro_id, shape, seed=0)
                )
            hints = [
                bound_hints(name, bench.bounds[name], bench.bounds[name]._config)
                for name in order
            ]
            bench.make_output_check = lambda module: output_check(
                forward, module, pick_check
            )
            configs, rule_log = polish(hints, bench.searched, bench, budget_s=budget_s)
            log.update(rule_log)
            log.update(order=order, calls=bench.calls)
            if rule_log["status"] != "polished":
                return out
            log["status"] = "error"
            moved = sorted(
                name for name in configs if configs[name] != bench.searched[name]
            )
            # (the rule has dropped its ports: the accepted one is put
            # together again from the kernels the bench keeps, for the
            # digests of the code that was read)
            rebuilt = common.bound_kernel_records(bench.build(configs).module)
            # What the record will hold: the polished entries of the moved
            # kernels beside the searches' own entries of the others. That is
            # the port the round trip rebuilds and checks.
            kernels = {
                name: rebuilt[name] if name in moved else searched[name]
                for name in searched
            }
            roundtrip = common.pinned_round_trip(
                repro_id,
                shape,
                backend,
                kernels,
                lambda again: log.update(final_check=pick_check(again)),
            )
            if not all(roundtrip.values()):
                raise RuntimeError(
                    f"the polished decorators generate different code: {roundtrip}"
                )
            log["searched_kernels"] = {name: searched[name] for name in moved}
            log["status"] = "polished"
            out["kernels"] = kernels
            out["pin_roundtrip"] = roundtrip
    except Exception:
        # The searches' picks stand; the record says what the polish died of.
        log["status"] = "error"
        log["error"] = traceback.format_exc()
        out["kernels"] = searched
    finally:
        log["wall_s"] = round(time.monotonic() - started, 1)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Polish the cache hints of a port from its autotune record."
    )
    parser.add_argument("repro_id")
    parser.add_argument("--shape", default=None)
    parser.add_argument(
        "--backend",
        default="cute",
        choices=[b for b in common.PORT_BACKENDS if common.helion_backend(b) == "cute"],
        help="the CuTe backend, or with the suffix _fast_math a port's fast-math "
        "mode on it (the record of that mode)",
    )
    parser.add_argument(
        "--configs-dir",
        type=Path,
        required=True,
        help="the directory of the port's autotune record (a run's configs/)",
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rtol", type=float, default=2e-2)
    parser.add_argument("--atol", type=float, default=2e-2)
    parser.add_argument("--budget-s", type=float, default=BUDGET_S)
    args = parser.parse_args()
    shape = args.shape or common.default_shape(args.repro_id)
    record = common.autotune_record(
        args.configs_dir, args.repro_id, shape, args.backend
    )
    torch.cuda.set_device(0)
    instance = common.load_repro_module(args.repro_id).Repro()
    with torch.no_grad():
        expected = instance(*common.make_inputs(args.repro_id, shape))
    record = polished(
        record,
        expected=expected,
        rtol=args.rtol,
        atol=args.atol,
        stochastic=common.stochastic_outputs(args.repro_id, shape, instance),
        inductor=common.inductor_outputs(args.repro_id, shape, instance),
        budget_s=args.budget_s,
    )
    log = record["polish"]
    log["from"] = str(
        common.config_record_path(args.configs_dir, args.repro_id, shape, args.backend)
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    common.write_json(args.output, record)
    moves = f"{[move['move'] for move in log.get('accepted', [])]}"
    if log["status"] == "discarded":
        # (what the rule had accepted: the record holds none of it)
        moves = f"none (discarded: {moves})"
    print(
        f"{log['status']} {args.repro_id} {shape}: {moves} in "
        f"{log.get('wall_s')} s -> {args.output}"
    )
    if log["status"] in ("error", "discarded"):
        # (either way the record written holds the searches' picks)
        print(log.get("error") or log.get("reason", ""), file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
