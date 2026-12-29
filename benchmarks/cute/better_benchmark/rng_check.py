# ruff: noqa: ANN401
"""Outputs that depend on random draws, and how the numerics gate judges them
(``common.AnchoredGate``; ``bench.py``'s checks).

Eager PyTorch draws a graph's random numbers from the global generator
(``prims.inductor_random``'s eager implementation is ``torch.rand``), while
Inductor's kernels draw them from a counter-based Philox stream keyed by
seeds that the graph takes from the generator (``prims.inductor_seeds``,
one ``aten.randint`` call) or as an input. No float64 eager reference can
reproduce such draws, so the gate judges every output that depends on them
(a *drawn* output) in one of two tiers:

- Tier A, stock Inductor's stream: the implementation's call and the
  default Inductor compile's start from the same generator state, once
  from seed 1 and once from seed 2, and each drawn output must equal the
  compile's in both: masks and seeds exactly, floats within the gate's
  tolerance around the compile's values (``common._stochastic_leaf``).
  Matching at two states is the independence check: a kernel that ignores
  the generator (a reused seed) cannot match both. Where the draws read
  back from the implementation's outputs are the compile's and only floats
  miss its values (another valid form of the deterministic part, rounding
  differently), those floats are judged against the float64 reference
  with those draws, the compile's own error against it the baseline.
- Tier B, the implementation's own draws, where tier A fails and the
  default compile's draws move with the generator (draws from a seed input
  take tier A alone: tier B would pass an implementation that hard-codes
  the seed). The draws are read back from the outputs (a keep mask the
  graph returns, a dropout output where its other factor is not zero, or
  the draws themselves) and checked for their distribution: a keep mask
  keeps a share within five standard deviations of the probability the
  graph's threshold gives (a returned float mask holds only 0 and 1);
  uniform and normal draws pass a Kolmogorov-Smirnov test, random
  integers stay in range and pass a chi-square test (both at a false
  failure rate of 1e-6), and a permutation is one. Masks, and raw draws
  split at their median, agree with their neighbours along every dim, with
  the other call's and with each other random op's as independent draws
  do (a seed reused for two dropouts agrees everywhere; raw draws must not
  correlate with another random op's draws either), and no lag of the first
  4M flattened draws correlates them past a Bonferroni bound (a row stride
  short of the row repeats draws at one lag; a mask counts coincidences of
  its rarer value against both quasi-Poisson tails, too many or too few).
  The draws then replace the random ops'
  results in the float64 reference, which gives every other drawn output
  its right value for them; each must be within the gate's threshold of
  it, with the default compile's error under its own read-back draws as
  the baseline error.

A graph whose draws tier B cannot read back (an opaque site: the draws
reach the outputs only through other computations, such as a sort, or a
16-bit generator made them) passes tier A or nothing. Where neither tier
decides, the verdict is ``"unmeasurable"`` and fails, as every
implementation failed before.

Which outputs are drawn comes from a walk of the graph as it runs
(``DrawTrace``, a dispatch mode over one eager run): an op that draws
random numbers (``nondeterministic_seeded``, or one of Inductor's random
prims, which lack the tag) taints what it returns, and every op that reads
a tainted tensor taints its results and the tensors it writes into. Taint
follows storages, so views and in-place writes carry it. The sites follow
value ids instead, which miss a write into a storage through another
tensor: a tainted tensor read or returned after such a write (a view taken
before draws were written into its base) stops the walk, and the graph
keeps today's checks.
"""

from __future__ import annotations

import dataclasses
import math
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
import weakref

from benchmarks.cute.better_benchmark import common
import torch
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils import _pytree as pytree
from torch.utils._python_dispatch import TorchDispatchMode

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

# Inductor's random prims: inductor_random and inductor_randint take their
# seed as an argument and lack the nondeterministic_seeded tag, but their
# eager implementations draw from the global generator.
RANDOM_PRIMS = frozenset({"inductor_seeds", "inductor_random", "inductor_randint"})
# The generator seeds of the two calls each implementation makes.
SEEDS = (1, 2)
# The five-standard-deviation bound of the statistics below: a false failure
# about once in 3.5 million tests.
SIGMAS = 5.0
# The false failure rate of the Kolmogorov-Smirnov and chi-square tests, and
# the upper quantile of the standard normal distribution at that rate (for
# the Wilson-Hilferty approximation of the chi-square quantile).
ALPHA = 1e-6
Z_ALPHA = 4.753424308817
# Fewer read-back elements than this decide nothing.
MIN_ELEMENTS = 1000
# At most this share of a dropout output may leave its mask undetermined
# (the other factor is zero there).
MAX_UNDETERMINED = 0.01
# Points of the quantile grid that gives a threshold's keep probability.
GRID = 1 << 22
# At most this many draws enter a Kolmogorov-Smirnov test.
KS_SAMPLES = 1 << 22
# The prefix of a flattened output the lag test reads (lag_statistics()).
LAG_SAMPLES = 1 << 22


def is_random_op(func: Any) -> bool:
    """Whether the op draws from a random number generator."""
    if not isinstance(func, torch._ops.OpOverload):
        return False
    if func.namespace == "prims" and func._schema.name.split("::")[-1] in RANDOM_PRIMS:
        return True
    return torch.Tag.nondeterministic_seeded in func.tags


def is_random_call(func: Any, args: Sequence[Any], kwargs: Mapping[str, Any]) -> bool:
    """Whether a call draws random numbers: a random op, but not an attention
    or RNN kernel (they carry the tag) called with a dropout probability of 0."""
    if not is_random_op(func):
        return False
    for index, argument in enumerate(func._schema.arguments):
        if argument.name in ("dropout_p", "dropout"):
            value = args[index] if index < len(args) else kwargs.get(argument.name)
            if type(value) in (int, float) and value == 0:
                return False
    return True


def rng_state() -> tuple[torch.Tensor, list[torch.Tensor]]:
    """The CPU generator's state and every CUDA generator's (none where CUDA
    is not initialized)."""
    cuda = (
        torch.cuda.get_rng_state_all()
        if torch.cuda.is_available() and torch.cuda.is_initialized()
        else []
    )
    return torch.get_rng_state(), cuda


def set_rng_state(state: tuple[torch.Tensor, list[torch.Tensor]]) -> None:
    cpu, cuda = state
    torch.set_rng_state(cpu)
    if cuda:
        torch.cuda.set_rng_state_all(cuda)


def _storage_key(tensor: torch.Tensor) -> int:
    try:
        return tensor.untyped_storage()._cdata
    except (RuntimeError, NotImplementedError):
        return id(tensor)


# ---------------------------------------------------------------------------
# The walk
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Ref:
    """A tensor argument of a recorded call: the value it held."""

    value: int


@dataclasses.dataclass
class Call:
    func: Any
    args: tuple[Any, ...]
    kwargs: dict[str, Any]
    outs: tuple[int, ...]


def _written(func: Any, args: Sequence[Any], kwargs: Mapping[str, Any]) -> list[Any]:
    """The tensors a call writes into (its schema's mutable arguments)."""
    written = []
    for index, argument in enumerate(func._schema.arguments):
        if argument.alias_info is None or not argument.alias_info.is_write:
            continue
        value = args[index] if index < len(args) else kwargs.get(argument.name)
        written += [t for t in pytree.tree_leaves(value) if isinstance(t, torch.Tensor)]
    return written


class DrawTrace(TorchDispatchMode):
    """Records an eager run's calls and which tensors depend on random draws
    (module docstring). ``substitutes`` maps a random op's position in draw
    order to the draws it returns instead of its own (tier B's float64
    rerun), which tracks nothing else (``track`` False). ``nonzero`` keeps
    where the factor of a product with a drawn mask is not zero, for a
    dropout output's read-back."""

    def __init__(self, substitutes: Mapping[int, torch.Tensor] | None = None) -> None:
        super().__init__()
        self.track = substitutes is None
        self.calls: list[Call] = []
        self.random_calls: list[int] = []
        self.metas: list[tuple[tuple[int, ...], torch.dtype]] = []
        self.nonzero: dict[int, torch.Tensor] = {}
        self._substitutes = dict(substitutes or {})
        self._ids: dict[int, tuple[int, weakref.ref[torch.Tensor]]] = {}
        # A tainted storage's key, and a weak reference to it, which frees
        # the storage's data when its tensors go but keeps the storage object
        # itself, so no new storage takes its key while the walk runs (an
        # expired reference counts as untainted all the same). A tensor
        # without a storage to refer to (its key is its id) is held instead.
        self._tainted: dict[int, StorageWeakRef | None] = {}
        self._hold: list[torch.Tensor] = []
        # Per storage key, how many calls wrote into it; per value id, its
        # storage's key and that count when the value was made. A tensor
        # whose storage was written since (through another tensor: a write
        # into the tensor itself gives it a new value) holds what its value
        # id does not say.
        self._writes: dict[int, int] = {}
        self._stamps: list[tuple[int, int]] = []

    def value(self, tensor: torch.Tensor) -> int:
        """The value id of a tensor: the latest one a call gave it, or a new
        one for a tensor no call returned (an input)."""
        found = self._ids.get(id(tensor))
        if found is not None and found[1]() is tensor:
            return found[0]
        return self._new_value(tensor)

    def _new_value(self, tensor: torch.Tensor) -> int:
        vid = len(self.metas)
        self.metas.append((tuple(tensor.shape), tensor.dtype))
        key = _storage_key(tensor)
        self._stamps.append((key, self._writes.get(key, 0)))
        self._ids[id(tensor)] = (vid, weakref.ref(tensor))
        return vid

    def check_current(self, tensor: torch.Tensor) -> None:
        """Stop the walk (NotImplementedError: today's checks) at a tainted
        tensor read or returned after a write into its storage through
        another tensor, a view taken before draws were written into its
        base: the sites follow value ids, which miss that write, and would
        call those draws unused. A tensor no call gave a value (an input
        first read here, such as a view of another input) was written only
        through another tensor if its storage was written at all."""
        key = _storage_key(tensor)
        found = self._ids.get(id(tensor))
        if found is not None and found[1]() is tensor:
            stamp, writes = self._stamps[found[0]]
            stale = stamp == key and writes < self._writes.get(key, 0)
        else:
            stale = self._writes.get(key, 0) > 0
        if stale and self.tainted(tensor):
            raise NotImplementedError(
                "a tensor that depends on draws is read after a write into"
                " its storage through another tensor, which the walk's"
                " values do not follow"
            )

    def tainted(self, tensor: torch.Tensor) -> bool:
        key = _storage_key(tensor)
        if key not in self._tainted:
            return False
        ref = self._tainted[key]
        return ref is None or not ref.expired()

    def _taint(self, tensor: torch.Tensor) -> None:
        try:
            ref: StorageWeakRef | None = StorageWeakRef(tensor.untyped_storage())
        except (RuntimeError, NotImplementedError):
            ref = None
            self._hold.append(tensor)
        self._tainted[_storage_key(tensor)] = ref

    def release(self) -> None:
        """Drop what the walk keeps once the outputs are read."""
        self._hold.clear()
        self._tainted.clear()

    def __torch_dispatch__(
        self,
        func: Any,
        types: Any,
        args: tuple[Any, ...] = (),
        kwargs: dict[str, Any] | None = None,
    ) -> Any:
        kwargs = kwargs or {}
        random = is_random_call(func, args, kwargs)
        draw = len(self.random_calls)
        if random and draw in self._substitutes:
            out = _substituted(func, args, kwargs, self._substitutes[draw])
        else:
            out = func(*args, **kwargs)
        if not self.track:
            if random:
                self.random_calls.append(len(self.random_calls))
            return out
        inputs = [
            t for t in pytree.tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)
        ]
        for t in inputs:
            self.check_current(t)
        tainted = random or any(self.tainted(t) for t in inputs)
        refs = pytree.tree_map(
            lambda x: Ref(self.value(x)) if isinstance(x, torch.Tensor) else x,
            (args, kwargs),
        )
        if func is torch.ops.aten.mul.Tensor and len(args) == 2:
            for mask, factor in (args, args[::-1]):
                if (
                    isinstance(mask, torch.Tensor)
                    and isinstance(factor, torch.Tensor)
                    and mask.dtype == torch.bool
                    and self.tainted(mask)
                    and not self.tainted(factor)
                ):
                    self.nonzero[self.value(factor)] = factor != 0
        outs = [t for t in pytree.tree_leaves(out) if isinstance(t, torch.Tensor)]
        written = _written(func, args, kwargs)
        if tainted:
            for t in (*outs, *written):
                self._taint(t)
        for key in {_storage_key(t) for t in written}:
            self._writes[key] = self._writes.get(key, 0) + 1
        for t in written:
            if not any(t is o for o in outs):
                self._new_value(t)
        self.calls.append(
            Call(func, refs[0], refs[1], tuple(self._new_value(t) for t in outs))
        )
        if random:
            self.random_calls.append(len(self.calls) - 1)
        return out


def _substituted(
    func: Any, args: Sequence[Any], kwargs: Mapping[str, Any], draws: torch.Tensor
) -> Any:
    """A random op's result with the given draws in place of its own: they
    are copied into what the op returns, so shape, dtype and device stay the
    op's. ``native_dropout`` takes its keep mask and scales its input by
    it."""
    if func is torch.ops.aten.native_dropout.default:
        x, p = args[0], args[1]
        mask = draws.to(device=x.device, dtype=torch.bool)
        return x * mask * (1.0 / (1.0 - p) if p < 1 else 0.0), mask
    out = func(*args, **kwargs)
    target = out[0] if isinstance(out, tuple) else out
    target.copy_(draws)
    return out


# ---------------------------------------------------------------------------
# Sites: where tier B reads each random op's draws back
# ---------------------------------------------------------------------------

_CONVERSIONS = frozenset(
    {
        torch.ops.prims.convert_element_type.default,
        torch.ops.aten._to_copy.default,
        torch.ops.aten.clone.default,
    }
)
_THRESHOLDS = {
    torch.ops.aten.gt.Scalar: torch.gt,
    torch.ops.aten.lt.Scalar: torch.lt,
    torch.ops.aten.ge.Scalar: torch.ge,
    torch.ops.aten.le.Scalar: torch.le,
}
_SCALINGS = frozenset({torch.ops.aten.mul.Tensor, torch.ops.aten.div.Tensor})
# Inductor's prims register when torch._inductor.inductor_prims loads, which
# may follow this module's import (bench.py): compared by name.
_LOOKUP_SEED = "prims::inductor_lookup_seed"


@dataclasses.dataclass
class Site:
    """One random op of the graph, as tier B reads it back. ``kind`` is
    ``"mask"`` (every use of the draws goes through value conversions to one
    threshold, or the op returns a keep mask), ``"raw"`` (an output holds
    the draws), ``"seeds"`` (Inductor's seed table, which eager ignores),
    ``"unused"`` (the draws reach nothing) or ``"opaque"`` (``why`` says
    what stops the read-back)."""

    draw: int
    call: Call
    kind: str
    distribution: tuple[Any, ...] | None
    why: str = ""
    chain: tuple[Call, ...] = ()
    threshold: Call | None = None
    q: tuple[float, float] = (math.nan, math.nan)
    keep_draw: float = math.nan
    drop_draw: float = math.nan
    output: int | None = None
    product_output: int | None = None
    product_factor: int | None = None

    def record(self) -> dict[str, Any]:
        fields: dict[str, Any] = {"draw": self.draw, "op": str(self.call.func)}
        fields["kind"] = self.kind
        if self.why:
            fields["why"] = self.why
        if self.kind == "mask":
            fields["q"] = list(self.q)
        if self.output is not None:
            fields["output"] = self.output
        if self.product_output is not None:
            fields["dropout_output"] = self.product_output
        return fields


def _named(call: Call) -> dict[str, Any]:
    """A call's arguments by their schema names, defaults included."""
    named = {
        argument.name: argument.default_value
        for argument in call.func._schema.arguments
        if argument.has_default_value()
    }
    names = [argument.name for argument in call.func._schema.arguments]
    named.update(zip(names, call.args, strict=False))
    named.update(call.kwargs)
    return named


def _distribution(call: Call) -> tuple[Any, ...] | None:
    """What one random op draws, where tier B knows it."""
    name = call.func._schema.name.split("::")[-1]
    named = _named(call)
    if name == "inductor_random":
        return {"rand": ("uniform", 0.0, 1.0), "randn": ("normal", 0.0, 1.0)}.get(
            named["mode"]
        )
    if name in ("inductor_randint", "randint", "randint_like"):
        low, high = named.get("low", 0), named.get("high")
        if type(low) is int and type(high) is int:
            return ("int", low, high)
        return None
    if name == "inductor_seeds":
        return ("seeds",)
    if name in ("rand", "rand_like"):
        return ("uniform", 0.0, 1.0)
    if name in ("randn", "randn_like"):
        return ("normal", 0.0, 1.0)
    if name == "uniform_":
        return ("uniform", float(named["from"]), float(named["to"]))
    if name == "native_dropout":
        return ("keep", 1.0 - float(named["p"]))
    if name == "bernoulli" and call.func._overloadname == "p":
        return ("keep", float(named["p"]))
    if name == "randperm":
        return ("perm", int(named["n"]))
    return None


@dataclasses.dataclass
class Draws:
    """What one traced eager run tells about the graph's draws: the value
    each output held, the drawn outputs and the random ops' sites."""

    trace: DrawTrace
    outputs: list[int]
    drawn: set[int]
    sites: list[Site]

    def pure(self) -> set[int]:
        """Outputs that hold draws (a mask, raw draws, seeds): tier B judges
        them by their statistics, not against the reference."""
        found = {site.output for site in self.sites if site.output is not None}
        for site in self.sites:
            if site.kind == "seeds":
                found |= {
                    i for i, vid in enumerate(self.outputs) if vid in site.call.outs
                }
        return found


def trace_draws(run: Callable[[], Any]) -> tuple[Draws, list[Any]]:
    """Run ``run`` (a call of the eager module) under :class:`DrawTrace`;
    the graph's draws and the run's outputs."""
    trace = DrawTrace()
    with trace:
        result = run()
    outputs = common.flatten_outputs(result)
    for t in outputs:
        trace.check_current(t)
    vids = [trace.value(t) for t in outputs]
    drawn = {index for index, t in enumerate(outputs) if trace.tainted(t)}
    trace.release()
    users: dict[int, list[Call]] = {}
    for call in trace.calls:
        leaves = pytree.tree_leaves((call.args, call.kwargs))
        for vid in dict.fromkeys(r.value for r in leaves if isinstance(r, Ref)):
            users.setdefault(vid, []).append(call)
    sites = [
        _site(draw, trace.calls[position], vids, users, trace)
        for draw, position in enumerate(trace.random_calls)
    ]
    return Draws(trace, vids, drawn, sites), outputs


def _opaque(site: Site, why: str) -> Site:
    site.kind, site.why = "opaque", why
    return site


def _seed_table(site: Site, outputs: list[int], users: dict[int, list[Call]]) -> Site:
    """A seed table (prims.inductor_seeds). Eager ignores its values (its
    inductor_random draws from the generator), so tier B needs them only
    where they reach an output other than through inductor_lookup_seed into
    a random op: a returned seeds.clone() of the second call holds that
    call's seeds. Then the table must be an output, which the float64 rerun
    takes (``output``)."""
    site.kind = "seeds"
    table = site.call.outs[0]
    if table in outputs:
        site.output = outputs.index(table)
    lookups = [u for u in users.get(table, []) if u.func._schema.name == _LOOKUP_SEED]
    others = (
        len(users.get(table, [])) > len(lookups)
        or any(lookup.outs[0] in outputs for lookup in lookups)
        or any(
            not is_random_op(use.func)
            for lookup in lookups
            for use in users.get(lookup.outs[0], [])
        )
    )
    if others and site.output is None:
        return _opaque(site, "the seed table reaches the outputs but is no output")
    return site


def _site(
    draw: int,
    call: Call,
    outputs: list[int],
    users: dict[int, list[Call]],
    trace: DrawTrace,
) -> Site:
    distribution = _distribution(call)
    site = Site(draw, call, "mask", distribution)
    if distribution is None:
        return _opaque(site, "a random op whose draws tier B does not know")
    if distribution[0] == "seeds":
        return _seed_table(site, outputs, users)
    value = call.outs[0]
    if not any(vid in outputs or users.get(vid) for vid in call.outs):
        # Draws that reach nothing need no read-back.
        site.kind = "unused"
        return site
    if distribution[0] in ("uniform", "normal") and trace.metas[value][1].itemsize < 4:
        # A 16-bit generator's draws take a grid of its own (torch.rand in
        # bf16 keeps 8 bits), which neither the keep probability's quantile
        # grid nor the Kolmogorov-Smirnov test models.
        return _opaque(site, "draws generated in a 16-bit dtype")
    if distribution[0] == "keep":
        site.q = (distribution[1], distribution[1])
        return _read_back_mask(site, call.outs[-1], outputs, users, trace)
    if value in outputs:
        site.kind, site.output = "raw", outputs.index(value)
        if (share := half_share(distribution)) is not None:
            site.q = (share, share)
        return site
    if distribution[0] not in ("uniform", "normal"):
        return _opaque(site, "the draws are no output")
    # Follow the draws through value conversions to the threshold.
    current = value
    chain: list[Call] = []
    while True:
        uses = users.get(current, [])
        thresholds = [u for u in uses if u.func in _THRESHOLDS]
        conversions = [u for u in uses if u.func in _CONVERSIONS and len(u.outs) == 1]
        if len(thresholds) + len(conversions) != len(uses):
            other = next(
                u for u in uses if u not in thresholds and u not in conversions
            )
            return _opaque(site, f"the draws reach {other.func}, not a threshold")
        if thresholds and not conversions:
            first = thresholds[0]
            if any(
                t.func is not first.func or t.args[1:] != first.args[1:]
                for t in thresholds[1:]
            ):
                return _opaque(site, "the draws meet two different thresholds")
            break
        if len(conversions) != 1 or thresholds:
            return _opaque(site, "the draws branch before the threshold")
        chain.append(conversions[0])
        current = conversions[0].outs[0]
    site.chain, site.threshold = tuple(chain), thresholds[0]
    _keep_probability(site, trace.metas[value][1])
    return _read_back_mask(site, thresholds[0].outs[0], outputs, users, trace)


# How a threshold behind narrowing conversions reads the draws: eager rounds
# them and compares in the narrow dtype; Inductor with
# emulate_precision_casts rounds them and compares in the draws' dtype;
# Inductor without it (the default) compares the draws themselves.
READINGS = ("eager", "rounded", "elided")


def _apply_chain(
    site: Site, draws: torch.Tensor, reading: str = "eager"
) -> torch.Tensor:
    """The mask the graph computes from the given draws (a mask site), read
    one of the ``READINGS`` ways."""
    x = draws
    if reading != "elided":
        for call in site.chain:
            x = call.func(x, *call.args[1:], **call.kwargs)
        if reading == "rounded":
            x = x.to(draws.dtype)
    assert site.threshold is not None
    return _THRESHOLDS[site.threshold.func](x, site.threshold.args[1])


def _keep_probability(site: Site, dtype: torch.dtype) -> None:
    """The probability that the threshold keeps a draw, from the draws'
    quantile grid run through the graph's own conversions and threshold:
    the interval the ``READINGS`` span, since a conversion that rounds the
    draws near the threshold moves it (bf16 rounds every draw from
    0.0998535 up to at least 0.10009765625, and eager compares that with
    bf16(0.1), which is the same, keeping a draw from 0.1003418 up), and a
    kept and a dropped draw that every reading agrees on, for the rerun."""
    assert site.distribution is not None
    grid = (torch.arange(GRID, dtype=torch.float64) + 0.5) / GRID
    if site.distribution[0] == "uniform":
        _, low, high = site.distribution
        grid = low + (high - low) * grid
    else:
        _, mean, std = site.distribution
        grid = mean + std * torch.special.ndtri(grid)
    draws = grid.to(dtype)
    # On the CPU, where the grid is: a conversion of the chain may name a
    # device (``.to(other)``, ``type_as``).
    masks = [_apply_chain(site, draws, reading).cpu() for reading in READINGS]
    shares = [float(mask.double().mean()) for mask in masks]
    site.q = (min(shares), max(shares))
    kept = draws[masks[0] & masks[1] & masks[2]]
    dropped = draws[~(masks[0] | masks[1] | masks[2])]
    if kept.numel():
        site.keep_draw = float(kept[kept.numel() // 2])
    if dropped.numel():
        site.drop_draw = float(dropped[dropped.numel() // 2])


def _read_back_mask(
    site: Site,
    mask: int,
    outputs: list[int],
    users: dict[int, list[Call]],
    trace: DrawTrace,
) -> Site:
    """Where tier B reads a mask site's mask back: the mask itself, or a
    dropout output (the product of the mask and a tensor that depends on no
    draw, maybe scaled by a nonzero number), when the mask has no other use."""
    if mask in outputs:
        site.output = outputs.index(mask)
        return site
    uses = users.get(mask, [])
    if len(uses) != 1 or uses[0].func is not torch.ops.aten.mul.Tensor:
        return _opaque(site, "the mask is no output and not one dropout's factor")
    factor = next(
        (a.value for a in uses[0].args if isinstance(a, Ref) and a.value != mask), None
    )
    if factor is None or factor not in trace.nonzero:
        return _opaque(site, "the dropout's other factor depends on draws")
    current = uses[0].outs[0]
    while current not in outputs:
        scaled = users.get(current, [])
        if (
            len(scaled) != 1
            or scaled[0].func not in _SCALINGS
            or type(scaled[0].args[1]) not in (int, float)
            or scaled[0].args[1] == 0
        ):
            return _opaque(site, "no dropout output of the mask is an output")
        current = scaled[0].outs[0]
    site.product_output, site.product_factor = outputs.index(current), factor
    return site


# ---------------------------------------------------------------------------
# Tier B statistics
# ---------------------------------------------------------------------------


def _bound(
    observed: float, expected: tuple[float, float], variance: float
) -> dict[str, Any]:
    """Whether ``observed`` lies within five standard deviations of the
    interval ``expected``."""
    limit = SIGMAS * math.sqrt(max(variance, 0.0))
    low, high = expected
    passed = max(low - observed, observed - high, 0.0) <= limit
    return {
        "observed": observed,
        "expected": list(expected),
        "bound": limit,
        "pass": passed,
    }


def _agreement(q: tuple[float, float]) -> tuple[float, float]:
    """The interval of q**2 + (1 - q)**2, the chance that two independent
    draws agree, over the interval of q."""
    low, high = q

    def agree(p: float) -> float:
        return p * p + (1 - p) * (1 - p)

    return agree(min(max(0.5, low), high)), max(agree(low), agree(high))


def _lag_sums(
    x: torch.Tensor, known: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Over the lags 1 .. n - 1 of the flattened ``x`` (zero where not
    ``known``): the sum of x[i] * x[i + lag] and the count of pairs whose two
    elements are known, from zero-padded FFTs, and the lags."""
    size = 2 * x.numel()
    spectrum = torch.fft.rfft(x, n=size)
    weights = torch.fft.rfft(known, n=size)
    sums = torch.fft.irfft(spectrum * spectrum.conj(), n=size)[1 : x.numel()]
    pairs = torch.fft.irfft(weights * weights.conj(), n=size)[1 : x.numel()].round()
    return sums, pairs, torch.arange(1, x.numel(), device=x.device)


def lag_statistics(
    values: torch.Tensor,
    determined: torch.Tensor | None = None,
    q: tuple[float, float] | None = None,
) -> dict[str, Any]:
    """Whether the flattened draws, over the first LAG_SAMPLES elements (and
    the pairs whose two elements are determined), correlate with themselves
    at any lag beyond what independent draws give, at ALPHA split over the
    lags (Bonferroni). Draws repeated at one flattened distance correlate at
    that lag: offsets with a row stride K short of the row's N repeat a draw
    N - K elements on, and draws sharing a part along one dim correlate at
    its stride. Rows longer than LAG_SAMPLES / 2 show a repeat past their
    first row boundary only if it falls in the prefix.

    A mask (``q``, its keep probability) counts each lag's pairs whose two
    elements are both of its rarer value: independent draws make it about
    Poisson with mean pairs * min(q, 1 - q) ** 2 (spread a little wider,
    which the quasi-Poisson tails take), and the test is both tails, which
    keeps right masks whose drops are rare (q = 0.9995) from failing on a
    few coincidences, as a normal bound on the correlation did. Other draws
    are uniform values (raw draws through their CDF), whose correlation
    times the square root of the pairs is about standard normal."""
    x = values.detach().flatten()[:LAG_SAMPLES].double()
    known = (
        torch.ones_like(x)
        if determined is None
        else determined.detach().flatten()[:LAG_SAMPLES].double()
    )
    count = int(known.sum())
    if count < MIN_ELEMENTS:
        return {"n": count, "pass": False, "unmeasurable": f"{count} draws"}
    if q is not None:
        # The counted value's share at either end of the keep probability's
        # interval (ones keep with q, zeros with 1 - q): the upper tail takes
        # the larger, the lower the smaller.
        ones = (q[0] + q[1]) / 2 <= 0.5
        minority = (x != 0) if ones else (x == 0)
        shares = sorted(q) if ones else sorted(1 - p for p in q)
        sums, pairs, lags = _lag_sums(minority.double() * known, known)
        tested = pairs >= MIN_ELEMENTS
        if shares[1] == 0 or not bool(tested.any()):
            return {"n": count, "lags": int(tested.sum()), "pass": True}
        observed = sums[tested].round()
        # Neighbouring pairs of one lag share an element, which spreads the
        # count by 1 + 2r - 3r**2 over a Poisson count's variance: the
        # quasi-Poisson tails divide count and mean by it. P(Poisson(m) >=
        # c) is the regularized lower incomplete gamma P(c, m), P(Poisson(m)
        # <= c) the upper one Q(c + 1, m). Too many coincidences are draws
        # repeated at that lag; too few, draws reused as their complements
        # (1 - u) there.
        tails = []
        for share, upper in ((shares[1], True), (shares[0], False)):
            spread = 1 + 2 * share - 3 * share * share
            mean = pairs[tested] * share * share / spread
            scaled = observed / spread
            if upper:
                tail = torch.where(
                    observed > 0,
                    torch.special.gammainc(scaled.clamp_min(1e-9), mean),
                    torch.ones_like(mean),
                )
            else:
                tail = torch.special.gammaincc(scaled + 1, mean)
            tails.append(tail)
        tail = torch.minimum(tails[0], tails[1])
        worst = int(tail.argmin())
        limit = ALPHA / (2 * int(tested.sum()))
        return {
            "n": count,
            "lags": int(tested.sum()),
            "lag": int(lags[tested][worst]),
            "coincidences": int(observed[worst]),
            "expected": [float(pairs[tested][worst]) * r * r for r in shares],
            "tail": float(tail[worst]),
            "limit": limit,
            "pass": float(tail[worst]) >= limit,
        }
    mean = float((x * known).sum()) / count
    centered = (x - mean) * known
    scale = math.sqrt(float((centered * centered).sum()) / count)
    if scale == 0:
        return {"n": count, "pass": False, "error": "every draw is the same"}
    sums, pairs, lags = _lag_sums(centered / scale, known)
    tested = pairs >= MIN_ELEMENTS
    if not bool(tested.any()):
        return {"n": count, "lags": 0, "pass": True}
    z = (sums[tested] / pairs[tested].sqrt()).abs()
    worst = int(z.argmax())
    bound = float(
        torch.special.ndtri(
            torch.tensor(1 - ALPHA / (2 * int(tested.sum())), dtype=torch.float64)
        )
    )
    return {
        "n": count,
        "lags": int(tested.sum()),
        "z": float(z[worst]),
        "lag": int(lags[tested][worst]),
        "bound": bound,
        "pass": float(z[worst]) <= bound,
    }


def mask_statistics(
    mask: torch.Tensor, determined: torch.Tensor, q: tuple[float, float]
) -> dict[str, Any]:
    """The kept share of a read-back mask against the keep probability (the
    interval ``q``), and the agreement of neighbours along every dim against
    independent draws': a mask drawn once per slice along a dim (one draw
    for a whole rdim) agrees along it far above independence."""
    n = int(determined.sum())
    stats: dict[str, Any] = {"n": n, "q": list(q)}
    if n < MIN_ELEMENTS:
        return {**stats, "pass": False, "unmeasurable": f"{n} read-back elements"}
    p = (q[0] + q[1]) / 2
    stats["kept"] = _bound(int((mask & determined).sum()) / n, q, p * (1 - p) / n)
    agreement = _agreement(q)
    agree = p * p + (1 - p) * (1 - p)
    # Neighbouring pairs along a line share an element (one-dependent).
    cov = p**3 + (1 - p) ** 3 - agree * agree
    stats["neighbours"] = []
    for dim, size in enumerate(mask.shape):
        if size < 2:
            continue
        both = determined.narrow(dim, 0, size - 1) & determined.narrow(dim, 1, size - 1)
        pairs = int(both.sum())
        if pairs < MIN_ELEMENTS:
            continue
        same = mask.narrow(dim, 0, size - 1) == mask.narrow(dim, 1, size - 1)
        observed = int((same & both).sum()) / pairs
        variance = (agree * (1 - agree) + 2 * cov) / pairs
        bound = _bound(observed, agreement, variance)
        stats["neighbours"].append({"dim": dim, **bound})
    stats["lags"] = lag_statistics(mask, determined, q)
    checks = [stats["kept"], *stats["neighbours"], stats["lags"]]
    stats["pass"] = all(check["pass"] for check in checks)
    return stats


def _ks(
    values: torch.Tensor, cdf: Callable[[torch.Tensor], torch.Tensor]
) -> dict[str, Any]:
    flat = values.detach().flatten()
    if flat.numel() > KS_SAMPLES:
        # A random subset (without replacement: the test's bound holds for
        # independent draws), where a stride would read every k-th element
        # alone and miss what the others hold. Distinct indices drawn with
        # replacement are such a subset too, for outputs too large to permute.
        generator = torch.Generator().manual_seed(0)
        if flat.numel() <= 1 << 26:
            index = torch.randperm(flat.numel(), generator=generator)[:KS_SAMPLES]
        else:
            index = torch.randint(flat.numel(), (KS_SAMPLES,), generator=generator)
            index = torch.unique(index)
        flat = flat[index.to(flat.device)]
    flat = flat.double().cpu()
    n = flat.numel()
    if n < MIN_ELEMENTS:
        return {"n": n, "pass": False, "unmeasurable": f"{n} draws"}
    theoretical = cdf(flat.sort().values)
    ranks = torch.arange(1, n + 1, dtype=torch.float64)
    gaps = torch.maximum(ranks / n - theoretical, theoretical - (ranks - 1) / n)
    statistic = float(gaps.max())
    critical = math.sqrt(math.log(2 / ALPHA) / (2 * n))
    return {
        "n": n,
        "ks": statistic,
        "critical": critical,
        "pass": statistic <= critical,
    }


def _chi_square_critical(df: int) -> float:
    """The upper ``ALPHA`` quantile of the chi-square distribution with
    ``df`` degrees of freedom (Wilson-Hilferty)."""
    h = 2.0 / (9.0 * df)
    return df * (1.0 - h + Z_ALPHA * math.sqrt(h)) ** 3


def raw_statistics(
    values: torch.Tensor, distribution: tuple[Any, ...]
) -> dict[str, Any]:
    """Raw draws against their distribution."""
    kind = distribution[0]
    if kind == "uniform":
        _, low, high = distribution
        inside = bool(((values >= low) & (values < high)).all())
        stats = _ks(values, lambda x: ((x - low) / (high - low)).clamp(0, 1))
        return {**stats, "in_range": inside, "pass": stats["pass"] and inside}
    if kind == "normal":
        _, mean, std = distribution
        return _ks(values, lambda x: torch.special.ndtr((x - mean) / std))
    if kind == "perm":
        flat = values.detach().flatten().to(torch.int64).cpu()
        ok = flat.numel() == distribution[1] and bool(
            torch.equal(flat.sort().values, torch.arange(flat.numel()))
        )
        return {"n": flat.numel(), "permutation": ok, "pass": ok}
    assert kind == "int"
    _, low, high = distribution
    flat = values.detach().flatten().to(torch.int64).cpu()
    n, span = flat.numel(), high - low
    bins = min(64, span)
    stats: dict[str, Any] = {"n": n}
    # ``high - 1``: an exclusive bound may lie past int64 (randint's high).
    stats["in_range"] = bool(((flat >= low) & (flat <= high - 1)).all())
    if not stats["in_range"]:
        return {**stats, "pass": False}
    if bins < 2:
        return {**stats, "pass": True}
    if n < 5 * bins:
        return {**stats, "pass": False, "unmeasurable": f"{n} draws for {bins} bins"}
    # Bin k holds low + ceil(k * span / bins) <= x < low + ceil((k + 1) * span
    # / bins), the bins of ``(x - low) * bins // span``. The edges are exact
    # Python integers, and each draw is placed by comparison against the
    # interior ones, which lie in int64: no product or offset that a wide
    # range ([0, 2**62), or one from near -2**63) would wrap.
    edges = [low - (-k * span // bins) for k in range(bins + 1)]
    index = torch.searchsorted(
        torch.tensor(edges[1:-1], dtype=torch.int64), flat, right=True
    )
    counts = torch.bincount(index, minlength=bins).double()
    expected = torch.tensor(
        [n * (edges[k + 1] - edges[k]) / span for k in range(bins)],
        dtype=torch.float64,
    )
    stats["chi2"] = float(((counts - expected) ** 2 / expected).sum())
    stats["critical"] = _chi_square_critical(bins - 1)
    return {**stats, "pass": stats["chi2"] <= stats["critical"]}


def _middle(distribution: tuple[Any, ...]) -> float | None:
    """The median raw draws split at (halves()): None for a permutation, whose
    elements are not independent, and for a single integer."""
    kind = distribution[0]
    if kind == "uniform":
        return (distribution[1] + distribution[2]) / 2
    if kind == "normal":
        return distribution[1]
    if kind == "int" and distribution[2] - distribution[1] >= 2:
        return (distribution[1] + distribution[2] - 1) // 2
    return None


def _uniformized(values: torch.Tensor, distribution: tuple[Any, ...]) -> torch.Tensor:
    """Uniform, normal or integer draws through their distribution's CDF
    (integers at the middles of their steps)."""
    if distribution[0] == "int":
        # Offsets from the middle of the range in the draws' own dtype first:
        # exact for int64 draws far from 0, which a double holds only to
        # 2**53, and within int64 for every range of int64 draws, where an
        # offset from low wraps past 2**63 (a range from near -2**63).
        low, high = distribution[1], distribution[2]
        middle = low + (high - low) // 2
        offsets = (values.detach().to(torch.int64) - middle).double() + float(
            middle - low
        )
        return (offsets + 0.5) / (high - low)
    x = values.detach().double()
    if distribution[0] == "uniform":
        return (x - distribution[1]) / (distribution[2] - distribution[1])
    return torch.special.ndtr((x - distribution[1]) / distribution[2])


def half_share(distribution: tuple[Any, ...]) -> float | None:
    """The share of draws above the median halves() splits at."""
    middle = _middle(distribution)
    if middle is None:
        return None
    if distribution[0] == "int":
        low, high = distribution[1], distribution[2]
        return (high - 1 - middle) / (high - low)
    return 0.5


def halves(values: torch.Tensor, distribution: tuple[Any, ...]) -> torch.Tensor | None:
    """Raw draws split at their distribution's median: a mask whose
    neighbours and whose second call agree as independent draws do
    (mask_statistics(), calls_independent()). A row of draws repeated along
    a dim has marginals that pass the Kolmogorov-Smirnov test, and its
    halves agree along that dim."""
    middle = _middle(distribution)
    return None if middle is None else values > middle


def calls_independent(
    first: tuple[torch.Tensor, torch.Tensor | None],
    second: tuple[torch.Tensor, torch.Tensor | None],
    q: tuple[float, float] | None,
) -> dict[str, Any]:
    """Two calls from different generator states draw anew: a mask's
    elements, where both calls determine them, agree as independent draws
    do; other draws must differ."""
    (a, a_known), (b, b_known) = first, second
    if q is None or a.dtype != torch.bool:
        return {"pass": not torch.equal(a, b)}
    if a_known is not None and b_known is not None:
        both = a_known & b_known
        a, b = a[both], b[both]
    n = a.numel()
    if n < MIN_ELEMENTS:
        return {
            "n": n,
            "pass": False,
            "unmeasurable": f"{n} elements both calls read back",
        }
    p = (q[0] + q[1]) / 2
    agree = p * p + (1 - p) * (1 - p)
    observed = float((a == b).double().mean())
    return {"n": n, **_bound(observed, _agreement(q), agree * (1 - agree) / n)}


def sites_independent(
    sites: Sequence[Site],
    values: Mapping[int, Sequence[tuple[torch.Tensor, torch.Tensor | None]]],
    uniform: Mapping[int, Sequence[torch.Tensor]] | None = None,
) -> list[dict[str, Any]]:
    """Two random ops of one graph draw independently: in each call, every
    two read-back sites' masks (raw draws split at their median), over their
    flattened common prefix where both determine the elements, agree as
    independent draws with their keep probabilities do, q_a * q_b + (1 -
    q_a) * (1 - q_b), within five standard deviations of its binomial
    spread. Two dropouts drawn from one seed, or one draw returned for two
    (``(u, u, 0)`` for ``(u, v, u - v)``), agree everywhere. The median
    split drops what lies below it, so a raw site's draws through their CDF
    (``uniform``) also must not correlate with another raw site's, nor with
    a mask where it is determined, past a Bonferroni bound at ALPHA over all
    such tests (_correlation()): draws that share part of their value,
    (r + b1) / 2 beside (r + b2) / 2 or beside (r + b2) / 2 > 0.1, split at
    their medians as independent bits do. A pair with fewer than
    MIN_ELEMENTS common elements decides nothing."""
    masks = [
        site
        for site in sites
        if site.draw in values
        and not math.isnan(site.q[0])
        and all(value.dtype == torch.bool for value, _ in values[site.draw])
    ]
    checks: list[dict[str, Any]] = []
    for i, a in enumerate(masks):
        for b in masks[i + 1 :]:
            calls = zip(values[a.draw], values[b.draw], strict=True)
            for call, ((x, x_known), (y, y_known)) in enumerate(calls):
                n = min(x.numel(), y.numel())
                x, y = x.flatten()[:n], y.flatten()[:n].to(x.device)
                both = torch.ones_like(x)
                for known in (x_known, y_known):
                    if known is not None:
                        both = both & known.flatten()[:n].to(x.device)
                count = int(both.sum())
                check: dict[str, Any] = {"draws": [a.draw, b.draw], "call": call}
                if count < MIN_ELEMENTS:
                    checks.append({**check, "n": count, "pass": True})
                    continue
                corners = [qa * qb + (1 - qa) * (1 - qb) for qa in a.q for qb in b.q]
                pa, pb = sum(a.q) / 2, sum(b.q) / 2
                agree = pa * pb + (1 - pa) * (1 - pb)
                observed = float((x == y)[both].double().mean())
                bound = _bound(
                    observed,
                    (min(corners), max(corners)),
                    agree * (1 - agree) / count,
                )
                checks.append({**check, "n": count, **bound})
    uniform = uniform or {}
    raw = [site for site in sites if site.draw in uniform]
    linked = raw + [site for site in masks if site.draw not in uniform]
    pairs = [(a, b) for i, a in enumerate(raw) for b in linked[i + 1 :]]
    tests = sum(len(uniform[a.draw]) for a, _ in pairs)
    for a, b in pairs:
        if b.draw in uniform:
            others = [(y, None) for y in uniform[b.draw]]
        else:
            others = list(values[b.draw])
        calls = zip(uniform[a.draw], others, strict=True)
        for call, (x, (y, known)) in enumerate(calls):
            correlation = _correlation(x, y, known, tests)
            checks.append({"draws": [a.draw, b.draw], "call": call, **correlation})
    return checks


def _correlation(
    x: torch.Tensor, y: torch.Tensor, known: torch.Tensor | None, tests: int
) -> dict[str, Any]:
    """Whether a raw site's draws through their CDF, ``x``, correlate with
    another site's ``y`` (raw draws through their CDF, or a mask where
    ``known`` determines it), over their flattened common prefix of at most
    LAG_SAMPLES elements: the standardized product sum over the square root
    of the count is about standard normal for independent draws, bounded at
    ALPHA split over ``tests``. A mask whose rarer value holds fewer than
    MIN_ELEMENTS of the elements decides nothing (the few elements that
    hold it would carry the sum, and its tails would outgrow the normal
    bound), and so does a constant series (the other tests judge it)."""
    n = min(x.numel(), y.numel(), LAG_SAMPLES)
    a = x.detach().flatten()[:n].double()
    b = y.detach().flatten()[:n].to(a.device)
    if known is not None:
        both = known.detach().flatten()[:n].to(a.device)
        a, b = a[both], b[both]
    n = a.numel()
    rarer = n
    if b.dtype == torch.bool:
        kept = int(b.sum())
        rarer = min(kept, n - kept)
    if rarer < MIN_ELEMENTS:
        return {"n": n, "pass": True}
    b = b.double()
    a, b = a - a.mean(), b - b.mean()
    scale = math.sqrt(float((a * a).mean()) * float((b * b).mean()))
    if scale == 0:
        return {"n": n, "pass": True}
    z = float((a * b).sum()) / scale / math.sqrt(n)
    bound = float(
        torch.special.ndtri(
            torch.tensor(1 - ALPHA / (2 * max(tests, 1)), dtype=torch.float64)
        )
    )
    return {"n": n, "z": z, "bound": bound, "pass": abs(z) <= bound}


@dataclasses.dataclass
class ReadBack:
    """Tier B's read-back of one implementation's two calls: per site its
    record (statistics per call), the draws to substitute per call, and
    why the draws could not be read back, if they could not."""

    sites: list[dict[str, Any]]
    values: dict[int, list[tuple[torch.Tensor, torch.Tensor | None]]]
    substitutes: list[dict[int, torch.Tensor]]
    unmeasurable: list[str]
    passed: bool
    # A raw site's first LAG_SAMPLES draws through their distribution's
    # CDF, per call.
    uniform: dict[int, list[torch.Tensor]] = dataclasses.field(default_factory=dict)


def read_back(draws: Draws, runs: Sequence[Sequence[torch.Tensor]]) -> ReadBack:
    records: list[dict[str, Any]] = []
    values: dict[int, list[tuple[torch.Tensor, torch.Tensor | None]]] = {}
    uniform: dict[int, list[torch.Tensor]] = {}
    substitutes: list[dict[int, torch.Tensor]] = [{} for _ in runs]
    unmeasurable: list[str] = []
    passed = True
    for site in draws.sites:
        record = site.record()
        records.append(record)
        if site.kind == "opaque":
            unmeasurable.append(f"draw {site.draw} ({site.call.func}): {site.why}")
            continue
        if site.kind == "seeds":
            if site.output is not None:
                for r, outputs in enumerate(runs):
                    substitutes[r][site.draw] = outputs[site.output]
            continue
        if site.kind == "unused":
            continue
        assert site.distribution is not None
        record["calls"] = []
        for r, outputs in enumerate(runs):
            determined: torch.Tensor | None = None
            if site.kind == "raw":
                assert site.output is not None
                value = outputs[site.output]
                stats = raw_statistics(value, site.distribution)
                if site.distribution[0] in ("uniform", "normal", "int"):
                    # Through their CDF: uniform, so each lag's normal bound
                    # holds (and the pairs' correlation test's,
                    # sites_independent()). Both read at most the first
                    # LAG_SAMPLES flattened draws, all that is kept.
                    through = _uniformized(
                        value.flatten()[:LAG_SAMPLES], site.distribution
                    )
                    uniform.setdefault(site.draw, []).append(through)
                    stats["lags"] = lag_statistics(through)
                    stats["pass"] = stats["pass"] and stats["lags"]["pass"]
                substitutes[r][site.draw] = value
                if (split := halves(value, site.distribution)) is not None:
                    value = split
                    stats["halves"] = mask_statistics(
                        value, torch.ones_like(value), site.q
                    )
                    stats["pass"] = stats["pass"] and stats["halves"]["pass"]
            else:
                mask, determined = _mask_of(site, outputs, draws)
                stats = mask_statistics(mask, determined, site.q)
                if site.output is not None and not _zeros_and_ones(
                    outputs[site.output]
                ):
                    stats["pass"] = False
                    stats["error"] = "a returned mask holds values other than 0 and 1"
                undetermined = 1.0 - float(determined.double().mean())
                if undetermined > MAX_UNDETERMINED:
                    stats["unmeasurable"] = (
                        f"{undetermined:.1%} of the mask undetermined"
                    )
                    stats["pass"] = False
                substitutes[r][site.draw] = _mask_draws(site, mask)
                value = mask
            values.setdefault(site.draw, []).append((value, determined))
            if stats.get("unmeasurable"):
                unmeasurable.append(
                    f"draw {site.draw}, call {r}: {stats['unmeasurable']}"
                )
            passed = passed and bool(stats["pass"])
            record["calls"].append(stats)
    return ReadBack(
        records,
        values,
        substitutes,
        unmeasurable,
        passed and not unmeasurable,
        uniform,
    )


def _mask_of(
    site: Site, outputs: Sequence[torch.Tensor], draws: Draws
) -> tuple[torch.Tensor, torch.Tensor]:
    """A mask site's mask from one call's outputs, and which of its elements
    the outputs determine (a dropout output says nothing where its other
    factor is zero)."""
    if site.output is not None:
        mask = outputs[site.output] != 0
        return mask, torch.ones_like(mask)
    assert site.product_output is not None and site.product_factor is not None
    determined = draws.trace.nonzero[site.product_factor]
    product = outputs[site.product_output]
    determined = determined.to(product.device).expand(product.shape)
    return (product != 0) & determined, determined


def _zeros_and_ones(mask: torch.Tensor) -> bool:
    """Whether a returned mask holds only 0 and 1 (a bool mask always does;
    bernoulli's float mask must)."""
    if mask.dtype == torch.bool:
        return True
    return bool(((mask == 0) | (mask == 1)).all())


def _mask_draws(site: Site, mask: torch.Tensor) -> torch.Tensor:
    """Draws that give the read-back mask under the site's threshold: a draw
    the threshold keeps where the mask keeps, one it drops elsewhere (a
    random op that returns its mask takes the mask itself)."""
    if site.distribution is not None and site.distribution[0] == "keep":
        return mask
    keep = torch.tensor(site.keep_draw, dtype=torch.float64, device=mask.device)
    drop = torch.tensor(site.drop_draw, dtype=torch.float64, device=mask.device)
    return torch.where(mask, keep, drop)


# ---------------------------------------------------------------------------
# The verdict
# ---------------------------------------------------------------------------


def _tier_b_leaf(
    candidate: Any, reference: Any, baseline: Any, base_reference: Any
) -> tuple[dict[str, Any], bool]:
    """One drawn output under tier B: like ``common._anchored_leaf``, but
    the candidate's reference (its own draws) and the baseline's (the
    default compile's draws) are two float64 reruns, and the threshold
    comes from the baseline's error against its own."""
    if not (reference.is_floating_point() or reference.is_complex()):
        mismatches = common._count_mismatches(candidate, reference)
        return {"mismatches": mismatches, "pass": mismatches == 0}, mismatches == 0
    pairs = reference.is_complex()
    parts = common._pair_slices(reference.shape, pairs)
    baseline_nonfinite = 0
    nan_differs = False
    err_base = absmax = 0.0
    for part in parts:
        base_nonfinite, _, part_err, part_absmax = common._leaf_first_pass(
            *(
                common._piece(t, part, pairs)
                for t in (baseline, baseline, base_reference)
            )
        )
        _, part_nan, _, _ = common._leaf_first_pass(
            *(common._piece(t, part, pairs) for t in (candidate, candidate, reference))
        )
        baseline_nonfinite += base_nonfinite
        nan_differs = nan_differs or part_nan
        err_base = max(err_base, part_err)
        absmax = max(absmax, part_absmax)
    if baseline_nonfinite:
        fields = {
            "error": "Inductor's output or its error is not finite where its "
            "reference is"
        }
        return {
            **fields,
            "baseline_nonfinite": baseline_nonfinite,
            "pass": False,
        }, False
    if nan_differs:
        return {"error": "NaN pattern differs from the reference", "pass": False}, False
    threshold = common._gate_threshold(err_base, absmax)
    err_candidate = 0.0
    one_ulp_flips = 0
    passed = True
    for part in parts:
        part_err, part_flips, part_passed = common._leaf_second_pass(
            common._piece(candidate, part, pairs),
            common._piece(reference, part, pairs),
            threshold,
        )
        err_candidate = max(err_candidate, part_err)
        one_ulp_flips += part_flips
        passed = passed and part_passed
    fields = {
        "err_candidate": err_candidate,
        "err_baseline": err_base,
        "threshold": threshold,
        "ref_absmax": absmax,
        "one_ulp_flips": one_ulp_flips,
        "pass": passed,
    }
    return fields, passed


def same_draws(candidate: ReadBack, own: ReadBack) -> bool:
    """Whether an implementation drew the default compile's numbers in both
    calls: every draw read back from its outputs equals the default
    compile's (a dropout output's mask where its other factor determines
    it; both read the rest as dropped)."""
    return all(
        mine.keys() == theirs.keys()
        and all(
            torch.equal(value, theirs[draw].to(value.device))
            for draw, value in mine.items()
        )
        for mine, theirs in zip(candidate.substitutes, own.substitutes, strict=True)
    )


@dataclasses.dataclass
class Baseline:
    """The default Inductor compile's two calls, and, once a candidate needs
    more than tier A's comparison with them, its own read-back and float64
    references."""

    runs: list[list[Any]]
    read_back: ReadBack | None = None
    references: list[list[Any]] | None = None


def judge(
    draws: Draws,
    runs: Sequence[Sequence[Any]],
    baseline: Baseline,
    reference: Callable[[Mapping[int, torch.Tensor]], list[Any]],
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """Judge one implementation's drawn outputs from its two calls (seeds 1
    and 2) against the default compile's: per drawn output its record, and
    the verdict (``tier`` A, B or ``"unmeasurable"``, ``pass``).
    ``reference`` reruns the float64 reference with draws substituted.

    Tier A compares each drawn output with the default compile's. Where an
    implementation draws the default compile's numbers in both calls
    (same_draws()) and only floats miss its values, another valid form of
    the deterministic part rounds differently (stock's looped online
    softmax beside its persistent one, a few bf16 ulps apart): those floats
    are judged as a deterministic output is, against the float64 reference
    with those draws, the default compile's own error against it the
    baseline (``draws_match``). Outputs that hold draws still have to
    match, and an integer output must equal the reference's."""
    records: dict[int, dict[str, Any]] = {}
    pure = draws.pure()
    tier_a = True
    for index in sorted(draws.drawn):
        record = records[index] = {"idx": index, "class": "drawn", "tier_a": []}
        for run, base in zip(runs, baseline.runs, strict=True):
            fields, passed = common._stochastic_leaf(run[index], base[index])
            record["tier_a"].append(fields)
            tier_a = tier_a and passed
    verdict: dict[str, Any] = {
        "drawn": sorted(draws.drawn),
        "sites": [site.record() for site in draws.sites],
        # Whether the outputs that hold draws are the default compile's
        # (None: no output holds draws).
        "same_stream": all(
            torch.equal(run[index], base[index])
            for index in pure
            for run, base in zip(runs, baseline.runs, strict=True)
        )
        if pure
        else None,
    }
    if tier_a:
        return records, {**verdict, "tier": "A", "pass": True}
    if baseline.read_back is None:
        baseline.read_back = read_back(draws, baseline.runs)
    own = baseline.read_back
    if not own.passed:
        why = own.unmeasurable or ["the default compile's own draws fail tier B"]
        return records, {**verdict, "tier": "unmeasurable", "why": why, "pass": False}
    candidate = read_back(draws, runs)
    if not candidate.unmeasurable and same_draws(candidate, own):
        passed = _floats_against_reference(draws, runs, baseline, reference, records)
        return records, {**verdict, "tier": "A", "draws_match": True, "pass": passed}
    keyed = [d for d, pair in own.values.items() if torch.equal(pair[0][0], pair[1][0])]
    if keyed:
        # The default compile draws the same numbers from both generator
        # states: they come from a seed input, and only matching its draws
        # (tier A) shows that an implementation reads that input; tier B
        # would pass one that hard-codes a seed.
        why = [
            f"draw {d}: drawn from a seed input, which only tier A can judge"
            for d in keyed
        ]
        return records, {**verdict, "tier": "A", "why": why, "pass": False}
    if baseline.references is None:
        # Two float64 reruns, once the seed-input check above cannot end it.
        baseline.references = [reference(s) for s in own.substitutes]
    verdict["read_back"] = candidate.sites
    if candidate.unmeasurable:
        why = candidate.unmeasurable
        return records, {**verdict, "tier": "unmeasurable", "why": why, "pass": False}
    passed = candidate.passed
    independence = []
    for site in draws.sites:
        if site.draw not in candidate.values:
            continue
        q = None if math.isnan(site.q[0]) else site.q
        first, second = candidate.values[site.draw]
        check = calls_independent(first, second, q)
        independence.append({"draw": site.draw, **check})
        passed = passed and check["pass"]
        if check.get("unmeasurable"):
            candidate.unmeasurable.append(f"draw {site.draw}: {check['unmeasurable']}")
    for site in draws.sites:
        if site.kind == "seeds" and site.output is not None:
            check = calls_independent(
                (runs[0][site.output], None), (runs[1][site.output], None), None
            )
            independence.append({"draw": site.draw, "output": site.output, **check})
            passed = passed and check["pass"]
    verdict["independence"] = independence
    pairs = sites_independent(draws.sites, candidate.values, candidate.uniform)
    verdict["pairs"] = pairs
    passed = passed and all(check["pass"] for check in pairs)
    if candidate.unmeasurable:
        why = candidate.unmeasurable
        return records, {**verdict, "tier": "unmeasurable", "why": why, "pass": False}
    references = [reference(s) for s in candidate.substitutes]
    for index in sorted(draws.drawn - pure):
        record = records[index]
        record["tier_b"] = []
        for run, ref, base, base_ref in zip(
            runs, references, baseline.runs, baseline.references, strict=True
        ):
            fields, ok = _tier_b_leaf(
                run[index], ref[index], base[index], base_ref[index]
            )
            record["tier_b"].append(fields)
            passed = passed and ok
    return records, {**verdict, "tier": "B", "pass": passed}


def _floats_against_reference(
    draws: Draws,
    runs: Sequence[Sequence[Any]],
    baseline: Baseline,
    reference: Callable[[Mapping[int, torch.Tensor]], list[Any]],
    records: dict[int, dict[str, Any]],
) -> bool:
    """Tier A where the draws are the default compile's: each drawn float
    output that missed the default compile's values is judged against the
    float64 reference with those draws (_tier_b_leaf(), the default
    compile's error against it the baseline; an integer output must equal
    the reference's, as under tier B), its comparison with the default
    compile kept in its record (``inductor``). An output that holds draws
    and missed fails."""
    assert baseline.read_back is not None
    if baseline.references is None:
        baseline.references = [reference(s) for s in baseline.read_back.substitutes]
    pure = draws.pure()
    passed = True
    for index in sorted(draws.drawn):
        calls = records[index]["tier_a"]
        for call, (run, base, base_ref) in enumerate(
            zip(runs, baseline.runs, baseline.references, strict=True)
        ):
            if calls[call]["pass"]:
                continue
            if index in pure:
                passed = False
                continue
            fields, ok = _tier_b_leaf(
                run[index], base_ref[index], base[index], base_ref[index]
            )
            calls[call] = {
                "reference": "float64 with the default compile's draws",
                **fields,
                "inductor": calls[call],
            }
            passed = passed and ok
    return passed
