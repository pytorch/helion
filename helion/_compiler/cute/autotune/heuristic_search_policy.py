"""What ``HeuristicSearch`` tries first on a CuTe kernel.

The policy is measured, not designed: it comes from one-knob sweeps around
the best compiler seed and around the tuned config of CuTe kernels
(``benchmarks/cute/autotune_study``). This module is generated: the study's
sweeps give a policy file, and

    python benchmarks/cute/autotune_study/policy_module.py POLICY.json

prints this module from it (``./lint.sh`` then formats it). This one:
policies/b200-bb33-budget100-round5.json, the sweeps of 56 kernels of
33 better-benchmark ports on a B200 and moves measured in ten-config
searches.

- ``moves``: single changes of the best seed that gained on at least two
  kernels, most gain per attempt first. A move for a knob a kernel lacks, or
  whose value changes none of its code, costs that kernel nothing. A move
  with ``together`` turns on more switches in the same config, where the
  kernel has them: each computes what the kernel computes, up to rounding
  (the deferred reduce adds a sum in another order, and under the tail peel
  a multiply and an add can fuse into one FMA where per-lane selects kept
  them apart), so they share the move's trial. With ``keep`` the config
  stays unless it reads slower: the steps of the loop geometry after it are
  then judged with the switches on (a row tile that goes from two warps to
  one gains only with its tail peeled). Where the switches change none of
  the incumbent's code and the search drops source aliases
  (``_collapses_source_aliases``; the flash search, a multi-shape search and
  one under torch.distributed keep such a config as a candidate of its own),
  the config is the incumbent's kernel again: nothing is timed, and it stays
  as it does at a tie. The incumbent keeps its reading and the config it was
  timed with, and the steps after it start from the move's config as it was
  timed: with the switches on, unless the backend's repair or the user's
  filter took one back. (A config the search never asked for itself, and
  knows only as what the user's filter made of another one, does not stay:
  what the filter makes of it is not known, and the move leaves the config
  the later steps start from as it was.) ``keep`` is the move's and not the
  other switches': on a kernel that offers the move's own switch alone, that
  switch stays at a tie as well. A config that is slower is not tried again
  switch by switch (the walk visits each of them where the budget reaches
  it), and a kernel that lacks the move's own switch gets no trial for the
  others: as a trial of their own they showed no gain at ten configs (the
  searches with it and without it read within their run-to-run spread of
  each other).
- ``walk_first``: knobs where some other value gained on 4% or more of the
  kernels that have them.
- ``leave``: knobs whose other values alone never gained (a structure switch
  alone costs several times the kernel's time) or never changed the code.
- ``branch_keys``: the knobs left alone, each changed in a branch of its own
  with the geometry around it searched; the ones that never changed the code
  cost nothing there either.
- ``bundles``: values the tuned configs of several kernels needed together
  and their best seed lacked.

``CUTE_BURST_MOVES`` come before the others in a search that times its
candidates as bursts of back-to-back calls behind one L2 flush
(``benchmarking.times_replay_bursts``): what a kernel does about its launch
shows there, and behind a flush before every call it does not. (Calls back
to back without any flush, the ``off`` regime, were not measured: such a
search gets the other moves alone.) A kernel of a few microseconds is bound
by its launch: as a programmatic dependent its launch overlaps the call
before it, which is worth 15-30% of a kernel under 3 us and nothing
measurable from about 5 us on (``below_us``).

``sequence_moves`` come before the others in a search that reads its
candidates from the CUDA activity trace behind the kernels that run before
them in a sequence (``benchmark_prelude.timed_behind``). The search says
when: it settles on its timer after its first configs
(``HeuristicSearch._reads_launch_gaps``), and one that keeps CUDA events
behind the same kernels reads a dependent launch as it reads a plain one.
A trace reading there runs from where the kernel before the candidate ends
when it runs alone, its start plus its duration in the runs of the work
alone that close each window (``benchmarking.KernelSequenceWork``), so it
holds the gap between the two launches and any delay of that kernel the
candidate causes. On a B200 the gap is 1.4 to 3.1 us where the device is
still running that kernel when the host has queued the candidate, and 0.0
to 0.4 us for a programmatic dependent, at the same kernel duration. The
move saves 1.0 to 3.1 us whatever the kernel's length, so its bound
(``below_us``) is on what that is of the incumbent's reading: at 100 us
the least saving is the 1% by which a config has to read faster to take
the incumbent's place (the search's ``tolerance``), and the largest is
3.1%, inside what two re-readings of one config differ by behind a
sequence (3.5% at the median). Where the device has finished the kernel
before the candidate when the host queues the candidate, the reading holds
the host's launch instead and no config moves it: the move costs such a
kernel one trial. The gain is that of a sequence launched call by call,
which is what the timer reads: in a CUDA-graph replay of the same sequence
plain launches leave no gap, and the dependent launch gains nothing there.
A search that is timed behind those kernels in such replays
(``autotune_prelude_regime="cycle"``) does not try them either.

Neither this move nor the burst move is a trial for an incumbent that is a
threaded resident or reload reduction sequence: a search keeps ``cute_pdl``
off for one (``_repair_reduction_sequence``), so the candidate comes back as
the incumbent and the search goes on to its next move.
"""

from __future__ import annotations

import dataclasses

from ....autotuner.heuristic_policy import HeuristicMove
from ....autotuner.heuristic_policy import HeuristicPolicy

CUTE_HEURISTIC_POLICY = HeuristicPolicy(
    moves=(
        HeuristicMove(
            "cute_warp_fp32_redux",
            to=True,
            together=("cute_tail_peel", "cute_defer_tile_reduce"),
            keep=True,
        ),
        HeuristicMove("load_eviction_policies", fill="l1_l2_last"),
        HeuristicMove("cute_min_blocks_per_mp", to=2),
        HeuristicMove("num_threads", step=-1),
        HeuristicMove("cute_uniform_lane_compares", to=True),
        HeuristicMove("block_sizes", step=1),
        HeuristicMove("load_eviction_policies", fill="nc_l2_first"),
        HeuristicMove("cute_vector_widths", step=1),
        HeuristicMove("block_sizes", step=-1),
        HeuristicMove("num_threads", step=1),
        HeuristicMove("cute_compiler_pipeline", to="opt2"),
        HeuristicMove("num_threads", to=256),
        HeuristicMove("reduction_loops", step=-1),
        HeuristicMove("cute_min_blocks_per_mp", to=8),
        HeuristicMove("load_eviction_policies", fill="streaming"),
        HeuristicMove("cute_min_blocks_per_mp", to=4),
    ),
    sequence_moves=(HeuristicMove("cute_pdl", to=True, below_us=100.0),),
    walk_first=(
        "cute_defer_tile_reduce",
        "load_eviction_policies",
        "cute_pair_lane_math",
        "cute_warp_fp32_redux",
        "num_threads",
        "block_sizes",
        "cute_min_blocks_per_mp",
        "reduction_loops",
        "loop_orders",
        "cute_vector_widths",
        "cute_tail_peel",
        "cute_lane_unroll",
        "cute_replicated_reduction",
    ),
    leave=frozenset(
        {
            "cute_packet_prefetch",
            "cute_pdl_spread",
            "cute_reduction_sequence",
            "cute_register_row",
            "cute_register_tile_store_first",
            "cute_scalar_epilogue_keep_inputs",
            "cute_store_packet_tiers",
            "cute_unpadded_rows",
            "cute_vloop_sink",
            "flatten_loops",
        }
    ),
    branch_keys=(
        "flatten_loops",
        "cute_vloop_sink",
        "cute_lane_layouts",
        "cute_tail_peel",
        "cute_unpadded_rows",
        "cute_reduction_reloads",
        "cute_packet_prefetch",
        "cute_pdl_spread",
        "cute_reduction_sequence",
        "cute_register_row",
        "cute_register_tile_store_first",
        "cute_scalar_epilogue_keep_inputs",
        "cute_store_packet_tiers",
    ),
    bundles=({"cute_proven_bounds": True, "flatten_loops": [True]},),
    geometry=(
        "block_sizes",
        "num_threads",
        "reduction_loops",
        "cute_vector_widths",
    ),
    loop_structure=(
        "loop_orders",
        "flatten_loops",
    ),
)

CUTE_BURST_MOVES: tuple[HeuristicMove, ...] = (
    HeuristicMove("cute_pdl", to=True, below_us=5.0),
)


def cute_heuristic_policy(bursts: bool) -> HeuristicPolicy:
    """The policy of a search that times its candidates as bursts of
    back-to-back calls behind one L2 flush (``bursts``), or of any other
    search."""
    if not bursts:
        return CUTE_HEURISTIC_POLICY
    return dataclasses.replace(
        CUTE_HEURISTIC_POLICY,
        moves=(*CUTE_BURST_MOVES, *CUTE_HEURISTIC_POLICY.moves),
    )
