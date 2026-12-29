"""Whether the kernels of a tuned port walk their tiles from persistent CTAs
and pin what they load, chosen by the port's own time.

Two kernels of a port that are independent of each other (neither writes
what the other reads or writes) run side by side once the launch forms let
the later one leave the earlier (``launch_policy``: ``cute_pdl_detach``).
Where both read the same tensors, as the column sums and the pointwise
kernel of a LayerNorm backward do, they could share those reads through L2,
and as their searches left them they do not:

- The device dispatches one grid's CTAs at a time, so the later kernel
  starts once the earlier kernel's whole grid is resident. A grid that fits
  the device at once runs all of its tiles at once, in no order, while the
  later kernel sweeps its tiles in order: the two meet on few lines. On a
  persistent grid (``pid_type: persistent_interleaved``:
  ``num_sm_multiplier`` CTAs a SM, each walking the tiles ``b, b + grid,
  ...``) the earlier kernel is resident at once and sweeps in order too.
- A line that one of them loaded has to stay in L2 until the other loads
  it: ``l2_last`` on the loads (the policy Inductor gives the operands it
  expects to be read again).

No search can see either: a search times one kernel, where a persistent
grid of a few CTAs a SM is slower than one CTA a tile and a pinned load is
a tie. So after the launch forms, ``choose`` times the port itself with its
kernels in these forms, by ``launch_policy.choose_forms`` (the picks; every
kernel in one form; then one kernel at a time):

- ``pinned``: every load of the kernel names ``l2_last``;
- ``persistent_N``: that, on a persistent grid of ``N`` CTAs a SM, with
  every other kernel of the port that a form can set ``pinned`` unless the
  variant names a form for it. A walking kernel shares what it loads with
  the kernels beside it only where those keep their lines as well: alone it
  read 102.3 us where the picks read 90.5 us and the pair 78.6 us (in
  ``cold_us``).

Either form also takes the pad off a dependent's shared memory
(``cute_pdl_spread``), which keeps a dependent's CTAs from packing onto the
SMs its primary left idle and so keeps kernels from sharing a SM: with it
the same pair read 116.6 us for the picks' 95.5 us, and 88.9 us without
(in ``cold_us``).

The forms are timed only where some kernel of the port, as the launch forms
left it, is launched to detach: its config names ``cute_pdl_detach`` and the
deferred wait that the knob rides on (``cute_pdl_defer_wait``; whether its
captured launch then has a launch to leave is the capture's to say). Without
one, every kernel runs behind the kernel before it and a persistent grid
only takes CTAs away. A
step is taken at ``MIN_GAIN`` and a variant replaces the picks at
``FINAL_GAIN`` in the final comparison: the forms act through what L2 holds,
which a comparison in one process reads on one placement of the buffers
(``cache_policy`` has the readings behind its 5%).

Pinned lines outlive the L2 flush between two timed calls, so a pinned
variant would read part of its operands warm from its own earlier call,
which is no sharing between its kernels and which no model gives it. The
pass's comparisons therefore sweep those lines out after every flush
(``launch_policy.Family.sweep``): each call is timed as a single flushed
replay, launch latency included, and the readings compare with one another,
not with ``bench.py``'s ``cold_us``.

The forms set ``pid_type``, ``num_sm_multiplier``,
``load_eviction_policies`` and ``cute_pdl_spread`` and nothing else of a
pick. A kernel that owns its dependent launch
(``launch_policy.shaped_kernels``) or names another program-id strategy
than the flat one keeps its pick in every variant, and a form that the
backend declines for a kernel is left out with its error.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any

from benchmarks.cute.better_benchmark import common
from benchmarks.cute.better_benchmark import launch_policy

import helion

if TYPE_CHECKING:
    import types

PID_KEY = "pid_type"
MULTIPLIER_KEY = "num_sm_multiplier"
LOADS_KEY = "load_eviction_policies"
PAD_KEY = "cute_pdl_spread"
DETACH_KEY = "cute_pdl_detach"
DEFER_KEY = "cute_pdl_defer_wait"
FLAT = "flat"
PERSISTENT = "persistent_interleaved"
PINNED_LOAD = "l2_last"
PINNED = "pinned"
# CTAs a SM of the persistent forms. The port's time is not monotonic in
# the count: at sum_sum_sum_4cd246989343 on a GB300, 72.5 us at five against
# 85.0 us at four and 76.8 us at six (the picks: 82.1 us; README, "Grid
# forms").
MULTIPLIERS = (1, 2, 3, 4, 5, 6, 8)
# What each form sets in a kernel's config, for the record.
FORMS: dict[str, dict[str, object]] = {PINNED: {LOADS_KEY: PINNED_LOAD, PAD_KEY: False}}
for _count in MULTIPLIERS:
    FORMS[f"persistent_{_count}"] = {
        PID_KEY: PERSISTENT,
        MULTIPLIER_KEY: _count,
        LOADS_KEY: PINNED_LOAD,
        PAD_KEY: False,
    }
# What a step has to gain on the fastest variant so far, and what the chosen
# variant has to gain on the picks in the final comparison to replace them.
MIN_GAIN = launch_policy.MIN_GAIN
FINAL_GAIN = 0.05


def shaped_kernels(port: types.ModuleType) -> list[str]:
    """The kernels of a tuned port that a form can set, none unless a kernel
    of the port is launched to detach (``cute_pdl_detach`` with the deferred
    wait, without which the knob does nothing): those whose dependent launch
    the launch forms set and whose pick is on the flat program-id strategy."""
    configs = {
        name: common._bound_kernel(name, kernel)._config.config
        for name, kernel in common.port_kernels(port).items()
    }
    if not any(
        config.get(DETACH_KEY) is True and config.get(DEFER_KEY) is True
        for config in configs.values()
    ):
        return []
    return [
        name
        for name in launch_policy.shaped_kernels(port)
        if configs[name].get(PID_KEY, FLAT) == FLAT
    ]


def form_config(config: dict[str, Any], form: str) -> dict[str, Any]:
    """``config`` in ``form``: the program-id keys as the form says, every
    load the config names pinned (a config that names none keeps none) and
    the pad of a config that names one taken off."""
    config = dict(config)
    for key, value in FORMS[form].items():
        if key == PAD_KEY:
            if config.get(PAD_KEY) is True:
                config[PAD_KEY] = value
        elif key != LOADS_KEY:
            config[key] = value
        elif isinstance(config.get(LOADS_KEY), str):
            # (one policy for every load stays one policy)
            config[LOADS_KEY] = value
        elif config.get(LOADS_KEY):
            config[LOADS_KEY] = [value] * len(config[LOADS_KEY])
    return config


def decorators_of(port: types.ModuleType, forms: dict[str, str]) -> dict[str, str]:
    """The decorators of a tuned port's kernels with the kernels of ``forms``
    (kernel name -> form name) in those forms and, where one of them is on
    a persistent grid, every other kernel a form can set ``pinned``."""
    walking = any(form != PINNED for form in forms.values())
    beside = shaped_kernels(port) if walking else []
    decorators = {}
    for name, kernel in common.port_kernels(port).items():
        bound = common._bound_kernel(name, kernel)
        config = dict(bound._config.config)
        if name in forms:
            config = form_config(config, forms[name])
        elif name in beside:
            config = form_config(config, PINNED)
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
    final_gain: float = FINAL_GAIN,
) -> dict[str, Any]:
    """Time the tuned ``port`` (``forward`` has run: every kernel is bound to
    its pick, in the launch forms chosen for it) with its kernels on
    persistent grids and with pinned loads, and say which to keep
    (``launch_policy.choose_forms`` has the record)."""
    family = launch_policy.Family(
        FORMS,
        shaped_kernels,
        decorators_of,
        foreign="the grid forms are the CuTe backend's",
        unshaped=(
            "no kernel of the port detaches (cute_pdl_detach): each runs "
            "behind the kernel before it"
        ),
        no_replay=(
            "HELION_BENCHMARK_CUDAGRAPH turns the timer's graph replay off: "
            "the forms act between the kernels of one captured graph"
        ),
        # Every form pins its loads: lines that outlive the flush must not
        # read as a gain.
        sweep=True,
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
        final_gain=final_gain,
    )
