"""What ``HeuristicSearch`` tries first on a CuTe kernel.

The policy is measured, not designed: it comes from one-knob sweeps around
the best compiler seed and around the tuned config of CuTe kernels, and from
the configs that budgeted searches timed (``benchmarks/cute/autotune_study``).
This module is generated: the study's measurements give a policy file, and

    python benchmarks/cute/autotune_study/policy_module.py POLICY.json

prints this module from it (``./lint.sh`` then formats it). This one:
policies/b200-fullset-round7.json, the sweeps of 56 kernels of 33
better-benchmark ports on a B200, moves measured in ten-config searches and
lead moves measured in 100-config searches of 842 kernels of the whole
benchmark set.

- ``lead_moves``: single changes tried ahead of ``moves`` in every search
  and, in a search that starts from no seed (the kernel has none, the
  compiler's or the user's, or none of them compiled and ran), ahead of the
  loop geometry that such a search starts with (which left it no trial for
  any move inside ten configs). As with ``moves``, a move for a knob a kernel
  lacks costs that kernel nothing, and a branch tries each from its own
  start: a lead move that lost on the incumbent costs every branch a trial
  again. This policy's are the switches that gained most per attempt in
  100-config searches of 842 kernels of the whole benchmark set on a B200,
  over every timed config that changes one knob of the best config timed
  before it (the gain per attempt is the mean log speedup over all attempts,
  a loss counting as 0); its other moves gain 0.2% to 2.5% per attempt there.
  flatten_loops false at every site gained 4.3% per attempt there (14
  attempts, 4 faster) and is not one of them: no search has tried it ahead of
  the other moves, where it costs a trial on every kernel whose incumbent
  flattens a loop. ``cute_fp32_dot`` to ``"tf32_mma"``: 21 attempts on 21
  kernels, 21 faster by 1% or more, gain per attempt 0.66 (1.93x at the
  geometric mean). A kernel has the knob only where its dot_precision permits
  tf32, so the move sets nothing that the kernel's search does not offer.
  Without the move, 28 kernels (24 of them without compiler seeds:
  chunk_cumsum_gc_helion and chunk_cumsum_gc_varlen_helion of the
  linear-attention examples) end a ten-config search 2.27x behind a full
  search at the geometric mean because nothing proposes it inside the budget:
  a fifth of the whole set's shortfall at ten configs.
  ``cute_fragment_padded_rows`` to ``True``: 10 attempts, 7 faster, 8.7% per
  attempt. ``cute_fragment_vector_io`` to ``True``: 21 attempts, 16 faster,
  5.1% per attempt. ``cute_mma_dag_warps`` to ``4``: 83 attempts on 67
  kernels of 13 example modules (the linear-attention examples and others
  that run their matmuls on the warp DAG), 43 faster, 4.3% per attempt, and
  2.0% or more per attempt in each of the eight modules with five attempts or
  more. The compiler's seeds have 8 or 2 warps there: the ten-config searches
  ended on 8 or 2 on 45 kernels where the 100-config search and the full
  search both chose 4, 1.18 of the full search's choice at the geometric
  mean. ``cute_fragment_unrolled_loops`` to ``True``: 28 attempts, 14 faster,
  4.1% per attempt. ``cute_fragment_packet_loads`` to ``True``: 13 attempts,
  3 faster, 2.9% per attempt; in the ten-config searches 13 attempts, 8
  faster, 9.8% per attempt.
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

``CUTE_BURST_MOVES`` are the first of the lead moves in a search that times
its candidates as bursts of back-to-back calls behind one L2 flush
(``benchmarking.times_replay_bursts``): what a kernel does about its launch
shows there, and behind a flush before every call it does not. (Calls back to
back without any flush, the ``off`` regime, were not measured: such a search
gets the other moves alone.) A short kernel is bound by its launch, and as a
programmatic dependent its launch overlaps the call before it. ``cute_pdl``
to ``True``, while the incumbent reads under 20 us (``below_us``): pairs of
timed configs of one search that differ in cute_pdl alone, in searches that
time bursts (B200), by the reading without the dependent launch: under 3 us
it is 1.29x faster (329 of 348 pairs faster by 2%), from 3 to 5 us 1.11x (92
of 121), from 5 to 8 us 1.12x (68 of 94), from 8 to 12 us 1.04 at the median
(55 of 87 faster, 9 slower by 2%) and from 12 to 20 us 1.02 at the median (17
of 35 faster, 4 slower); from 20 to 35 us 13 of 76 are faster, and nothing
above. An earlier bound of 5 us came from 12 kernels at 7 to 14 us. As a
single change of the best config timed before it in the 100-config searches
of 842 kernels of the whole benchmark set: 260 attempts, 107 faster, 5.0% per
attempt (the mean log speedup over all attempts, a loss counting as 0).

``sequence_moves`` come before every other move in a search that reads its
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
    lead_moves=(
        HeuristicMove("cute_fp32_dot", to="tf32_mma"),
        HeuristicMove("cute_fragment_padded_rows", to=True),
        HeuristicMove("cute_fragment_vector_io", to=True),
        HeuristicMove("cute_mma_dag_warps", to=4),
        HeuristicMove("cute_fragment_unrolled_loops", to=True),
        HeuristicMove("cute_fragment_packet_loads", to=True),
    ),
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
    HeuristicMove("cute_pdl", to=True, below_us=20.0),
)


def cute_heuristic_policy(bursts: bool) -> HeuristicPolicy:
    """The policy of a search that times its candidates as bursts of
    back-to-back calls behind one L2 flush (``bursts``), or of any other
    search."""
    if not bursts:
        return CUTE_HEURISTIC_POLICY
    return dataclasses.replace(
        CUTE_HEURISTIC_POLICY,
        lead_moves=(*CUTE_BURST_MOVES, *CUTE_HEURISTIC_POLICY.lead_moves),
    )
