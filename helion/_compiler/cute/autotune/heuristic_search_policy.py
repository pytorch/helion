"""What ``HeuristicSearch`` tries first on a CuTe kernel.

The policy is measured, not designed: it comes from one-knob sweeps around
the best compiler seed and around the tuned config of CuTe kernels
(``benchmarks/cute/autotune_study``). This module is generated: the study's
sweeps give a policy file, and

    python benchmarks/cute/autotune_study/policy_module.py POLICY.json

prints this module from it (``./lint.sh`` then formats it). This one:
policies/b200-bb33-budget100.json, 56 kernels of 33
better-benchmark ports on a B200.

- ``moves``: single changes of the best seed that gained on at least two
  kernels, most gain per attempt first. A move for a knob a kernel lacks, or
  whose value changes none of its code, costs that kernel nothing.
- ``walk_first``: knobs where some other value gained on 4% or more of the
  kernels that have them.
- ``leave``: knobs whose other values alone never gained (a structure switch
  alone costs several times the kernel's time) or never changed the code.
- ``branch_keys``: the knobs left alone, each changed in a branch of its own
  with the geometry around it searched; the ones that never changed the code
  cost nothing there either.
- ``bundles``: values the tuned configs of several kernels needed together
  and their best seed lacked.
"""

from __future__ import annotations

from ....autotuner.heuristic_policy import HeuristicMove
from ....autotuner.heuristic_policy import HeuristicPolicy

CUTE_HEURISTIC_POLICY = HeuristicPolicy(
    moves=(
        HeuristicMove("cute_pair_lane_math", to=True),
        HeuristicMove("cute_warp_fp32_redux", to=True),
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
