"""Which cache hints the kernels of a tuned port keep, chosen by the port's
own time.

A search times a candidate by its own run time (README, "How a port is
tuned"), and a cache hint moves time between the kernels of a port:

- a load that marks its lines to leave L2 first (``l1_l2_first``,
  ``nc_l2_first``) keeps its kernel from writing back the lines an L2 flush
  left dirty, so the kernel reads faster by itself, and a later kernel of
  the port that reads the same tensor again then reads it from DRAM. The
  first kernel of sum_sum_sum_65c3d9f36fd9 (a LayerNorm backward's row sums
  over 84 MB that the next large kernel reads again) took 13.7 us with such
  hints on four of its five loads and 16.0 us with its loads unhinted (its
  step in a profile), and the port 47.1 us and 44.6 us (``cold_us``, GB300).
  Under ``cute_pdl`` a load with ``nc_l2_first`` is emitted without the
  hint, so a form of the port that changes ``cute_pdl`` can change the
  load as well, where it is a read-only packet load that could carry the
  hint;
- a load or a store that pins its lines in L2 (``l2_last``, ``l1_l2_last``,
  ``l2_evict_last``) takes that room from the kernels behind it, and a
  streaming store leaves its lines cold for the kernel that reads them next.

The kernel's own search sees none of that, and a kernel behind it is tuned
in the L2 state those hints leave (the port regime) but cannot change them.

So once every kernel of a port is tuned, ``choose`` times the port itself in
a few forms of its kernels' hints, with ``launch_policy``'s comparisons
(``launch_policy.choose_forms``: the picks, every hinted kernel in one form,
then one kernel at a time; a variant replaces the picks when a final
comparison reads it more than ``MIN_GAIN`` faster, 5% where the launch forms
ask for 1%). The forms only take hints away:

- ``unhinted``: no load names an eviction policy and the stores take the
  default policy;
- ``retained_loads``: the loads keep their L1 priority and name no L2
  policy (``L1_PRIORITY``: a ``streaming`` load, which is evict-first at
  both levels, becomes ``first``);
- ``default_stores``: the stores take the default policy, the loads keep
  their hints.

Nothing else of a pick changes, and a kernel whose pick names no hint keeps
it in every variant. Where one form for every kernel wins, each kernel is
then also tried as its search left it, beside the other forms. A kernel's
step takes the fastest of that kernel's trials when the port reads more
than ``MIN_GAIN`` faster with it than with the best variant so far, and
otherwise the kernel stays as that variant has it. So a kernel's hints come
back only where the trial that restores them is the fastest of its step and
clears ``MIN_GAIN``. The rule is about what the pass reads, not about what a
hint costs: a form that reads less than ``MIN_GAIN`` ahead is not taken,
whatever it is worth.

The forms cover ``load_eviction_policies`` and ``cute_store_policy``,
whatever lowering reads them: an MMA DAG kernel takes the L2 hints of its
staged-load packets from ``load_eviction_policies`` too
(``cute_mma_dag.mma_dag_load_hints``), so the forms change those as well.
``cute_async_store_policy`` is a key of its own and stays as searched. The
forms were measured on ports of pointwise and reduction kernels.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

from benchmarks.cute.better_benchmark import common
from benchmarks.cute.better_benchmark import launch_policy

import helion

if TYPE_CHECKING:
    import types

# What the comparison has to read a variant faster than the picks for it to
# replace them, and a step on the way to be taken. The comparisons run in the
# autotune's process, on one placement of each variant's buffers, and the
# forms act through the L2 state that placement decides, so a reading of a
# few percent does not repeat. 5% is above what the readings of these passes
# were seen to differ by: the same port in four slots of one process read up
# to 4% apart (README, Timers); a launch form read 3.7% ahead of a port's
# picks after its search and 0.5% in a later run of that pass on the same
# picks; three runs of this pass on one set of picks read one form 0.5%,
# 2.6% and 1.5% ahead. With the launch forms' 1% this pass chose, on a
# reading of 1.8%, a form for sum_sum_sum_4cd246989343 that by itself read 1
# to 2% slower than the picks in two side-by-side measurements. 5% is not
# above every spread on record: one 11 us kernel read 9% apart on six
# placements of its inputs in one process (README, Baseline, "Placement"),
# and the four-slot study is of ports of 7 to 12 us as well. The variants of
# a pass share their inputs, and each places its own outputs and
# intermediates. On the two ports measured with every variant in every slot
# (52 and 99 us), a variant read up to 2.1% apart over its five slots, a
# process each: five placements a port, which does not exclude a larger
# spread. A form that reads less than 5% ahead is not taken.
MIN_GAIN = 0.05

# The cache-hint keys of a CuTe config: one eviction policy per load ("" for
# none) and the policy of the kernel's stores.
LOADS_KEY = "load_eviction_policies"
STORES_KEY = "cute_store_policy"
UNHINTED_LOAD = ""
DEFAULT_STORES = "default"
# A load policy without its L2 part: the L1 eviction priority it names stays.
# The policies with an L2 part are the four families of
# ``helion._compiler.cute.cache_hint_forms.L2_POLICY_FORMS`` and
# ``streaming`` (``ld.global.cs``: evict-first at L1 and at L2); ``first``
# and ``last`` are L1 priorities alone.
L1_PRIORITY = {
    "l2_last": "",
    "l1_l2_first": "first",
    "l1_l2_last": "last",
    "nc_l2_first": "",
    "streaming": "first",
}
# What each form does to a hinted kernel's config, for the record.
FORMS: dict[str, dict[str, object]] = {
    "unhinted": {LOADS_KEY: UNHINTED_LOAD, STORES_KEY: DEFAULT_STORES},
    "retained_loads": {LOADS_KEY: L1_PRIORITY},
    "default_stores": {STORES_KEY: DEFAULT_STORES},
}


def load_policies(config: dict[str, Any]) -> list[str]:
    """The eviction policies a config names for its loads: a list, or one
    policy for every load (``Config`` takes either)."""
    policies = config.get(LOADS_KEY) or []
    return [policies] if isinstance(policies, str) else list(policies)


def hinted(config: dict[str, Any]) -> bool:
    """Whether a pick names a cache hint: an eviction policy on a load, or
    another store policy than the default."""
    return (
        any(policy != UNHINTED_LOAD for policy in load_policies(config))
        or config.get(STORES_KEY, DEFAULT_STORES) != DEFAULT_STORES
    )


def shaped_kernels(port: types.ModuleType) -> list[str]:
    """The kernels of a tuned port whose pick names a cache hint."""
    return [
        name
        for name, kernel in common.port_kernels(port).items()
        if hinted(common._bound_kernel(name, kernel)._config.config)
    ]


def form_config(config: dict[str, Any], form: str) -> dict[str, Any]:
    """``config`` in ``form``: the hint keys the config names are set as the
    form says, and no key is added."""
    config = dict(config)
    changes = FORMS[form]
    loads = changes.get(LOADS_KEY)
    if loads is not None and config.get(LOADS_KEY):
        changed = [
            loads.get(policy, policy) if isinstance(loads, dict) else loads
            for policy in load_policies(config)
        ]
        # (one policy for every load stays one policy)
        config[LOADS_KEY] = (
            changed[0] if isinstance(config[LOADS_KEY], str) else changed
        )
    if STORES_KEY in changes and STORES_KEY in config:
        config[STORES_KEY] = changes[STORES_KEY]
    return config


def decorators_of(port: types.ModuleType, forms: dict[str, str]) -> dict[str, str]:
    """The decorators of a tuned port's kernels with the kernels of ``forms``
    (kernel name -> form name) in those forms."""
    decorators = {}
    for name, kernel in common.port_kernels(port).items():
        bound = common._bound_kernel(name, kernel)
        config = dict(bound._config.config)
        if name in forms:
            config = form_config(config, forms[name])
        decorators[name] = bound.format_kernel_decorator(
            helion.Config.from_dict(config), bound.settings
        )
    return decorators


def choose(
    port: types.ModuleType,
    repro_id: str,
    shape: str,
    backend: str,
    launches: int,
    *,
    rounds: int = launch_policy.ROUNDS,
    repeat: int = launch_policy.REPEAT,
    min_gain: float = MIN_GAIN,
) -> dict[str, Any]:
    """Time the tuned ``port`` (``forward`` has run: every kernel is bound to
    its pick) in the forms of its kernels' cache hints and say which to
    keep (``launch_policy.choose_forms`` has the record)."""
    family = launch_policy.Family(
        FORMS,
        shaped_kernels,
        decorators_of,
        foreign="the cache-hint forms are the CuTe backend's",
        unshaped="no kernel's pick names a cache hint",
        no_replay=(
            "HELION_BENCHMARK_CUDAGRAPH turns the timer's graph replay off: "
            "the forms are compared by the port's graph replay, as the bench "
            "times it"
        ),
    )
    return launch_policy.choose_forms(
        family,
        port,
        repro_id,
        shape,
        backend,
        launches,
        rounds=rounds,
        repeat=repeat,
        min_gain=min_gain,
    )
