"""The matmul seeds a search that times few seeds takes first.

``HeuristicSearch`` times the promoted default, then the seeds named in
``ConfigSpec.autotuner_lead_seeds``, then the other seeds, each the one that
differs most from those taken.  Five matmul seed lists keep the seed the
kernel's structure points to out of reach of that order, because it is one
decision away from a seed that is taken, sits behind a long list or is one
of a list without a ranking:

* **Materialized operand** (``cute_materialized_operand`` on a fission
  plan's producer).  The kernel runs untuned with a native GEMM schedule and
  the producer launch on its default layout.  The heuristic pairs every
  native seed with the producer's vector layout, on a flat and on the
  inherited producer grid, and asks for the dependent launch where the
  seed's schedule waits on the producer
  (``materialized_operand_pdl_supported``; the other twins launch
  serially).  The promoted default's own two twins differ from it in the
  producer launch alone.  On B200, every seed of
  six kernels read in one process each (bf16 x int4 and bf16 x int16 GEMMs
  of 512x1024x512 and 1024x2048x1024): the promoted default 1.43 to 2.63
  times the fastest seed, its flat twin 1.00 to 1.05, its inherited twin
  1.00 to 1.18, the faster of the two within 3% on all six (which grid wins
  changes with the shape).
* **Gathered matmul** (``cute_collective_matmul`` on a gathered operand).
  The gathered pipeline's seeds are derived from one tile and appended
  behind ten tile geometries, and none is promoted: their admission is a
  proof on the generated code, so the kernel must run untuned without them.
  On a 1024x512x512 routed matmul with 8 groups they are the seven fastest
  seeds of 243; the eighth reads 3.3 times the first of them, and the first
  seed of the list 35 times.  A deeper ring is faster at each tile width,
  there and on 4096x1024x1024 with 16 groups; the widest tile, which only
  takes the shallowest ring, reads 1.40 times the fastest seed on the first
  shape and is the fastest on the second.  A lead is the search's first
  trial, so it is named only where the pipeline is expected to compile and
  was measured.  The seed list keeps these seeds only on operands that
  pass the proof's operand facts as they are read ahead of code generation
  (``withhold_unproved_gathered_seeds``, the filter ahead of the marking;
  its ``gathered_operands_seedable`` admits a superset of what the proof
  does: an output sized by an input that only the host code reads passes
  it and has every gathered seed refused).  The rest of the proof reads
  the generated code of each config, and the leads are named where the
  kernel's graphs show the result that proof needs
  (``_stores_its_gathered_rows``): a routed matmul with a bias or an
  activation on its accumulator has every gathered seed refused and gets
  no lead.  Both measured shapes are at least as wide as the widest tile,
  so the leads are taken from the tiles no wider than the output: a tile
  wider than N is unmeasured.
* **Split-K workspace** (``cute_split_k_workspace`` on a kernel that adds
  each K split's partial tile into its output).  The heuristic's seeds head
  the list, the one it ranks first at the front, and they are the fast ones:
  on a 128x32768x256 fp16 split-K matmul (with and without a bias epilogue,
  every workspace seed read in one process) the 36 of them read 1.00 to 7.4
  times the config a full search chose, and the two collective seeds a
  search takes next 48 and 169 times.  But each geometry's reducer-free twin
  (the producer adds its partials into the zero-filled output itself: a
  zero fill and the producer, with no partials and no reducer launch) is
  one switch from its workspace seed, so a search that starts at the first
  seed and spreads out never times one: the first seed reads 1.21 on both
  kernels and its twin 1.02 and 1.00, as do the twins of two of the other
  five geometries (the other three 1.10 to 1.28).  The twin leads, then the
  first seed, whose reducer the twin trades for atomic adds.  A plain store
  has no such twin (the atomic epilogue needs a kernel that adds into a
  zero-filled output) and gets no lead.
* **Split-K SIMT GEMM behind a barrier** (``cute_simt_mma``): the lead
  ``CuteSimtMmaHeuristic`` names among its seeds (appended, where no seed of
  the list has it), which see.
* **Warp MMA beside scalar copies** (``collective_warp_search``).  Where no
  TensorMap and no ``cp.async`` producer can load an operand, four tiles of a
  warp MMA come in 18 combinations of copy, recipe and stages each, and a
  quick search times 18 of the 72.  On GB300 every bf16 product measured that
  a warp MMA won ran a 32x32 tile, which stages both operands once with
  unrolled register vectors: 9x302x290 (6.5 us against 16.7 for the native
  pipeline), 33x330x258 (6.5 against 18.9), 100x100x100 (3.4 against 9.2) and
  five of the last (3.4 against 12.4).  For five of 33x330x258 the search
  never timed that seed and kept one of 26 us.

Marking a seed changes neither the seed list nor the promoted default.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.fx import Node

from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ...collective_matmul import _is_direct_zero_seed
from ...collective_matmul import _loop_entry
from ...cute_fx_walk import build_inner_outputs_index_from_graphs
from ...cute_fx_walk import reach_matmul_anchors
from ...cute_fx_walk import walk_carrier_to_tcgen05_matmul
from ...matmul_utils import strip_new_vars
from ...split_k_workspace_config import ATOMIC_EPILOGUE_KEY
from ...split_k_workspace_config import WORKSPACE_KEY
from ...state import cute_env_state
from .cute import CuteCollectiveMatmulHeuristic
from .cute_materialized_operand import CuteMaterializedOperandHeuristic
from .cute_simt_mma import CuteSimtMmaHeuristic

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR
    from ....device_ir import GraphInfo


def _materialized_operand_leads(
    env: CompileEnvironment, device_ir: DeviceIR, seeds: Sequence[Config]
) -> list[Config]:
    """The promoted default on the producer's vector layout, where the
    heuristic emitted it: its twin on the flat producer grid, then the one on
    the inherited grid."""
    spec = env.config_spec
    promoted = spec.compiler_default_config
    if (
        promoted is None
        or CuteMaterializedOperandHeuristic.name not in spec.autotuner_heuristics
        # The measured structure: an operand a fission plan materializes
        # (a barrier chain's pointwise phase has no such readings).
        or cute_env_state(env).fission_plan is None
        # (the layout is written into the native seed's own tile list)
        or len(promoted.block_sizes) != len(spec.block_sizes)
    ):
        return []
    twins = CuteMaterializedOperandHeuristic._with_producer_layout(
        env, device_ir, [promoted]
    )
    return [twin for twin in twins if twin in seeds]


def _where_defined(graphs: Sequence[GraphInfo], node: Node) -> Node | None:
    """``node`` in the graph that computes it: behind the tracer's copies and
    the values the loops around it capture."""
    node = strip_new_vars(node)
    while node.op == "placeholder":
        entry = _loop_entry(graphs, node)
        if entry is None:
            return None
        node = strip_new_vars(entry[1])
    return node


def _stores_its_gathered_rows(device_ir: DeviceIR, k_block_id: int) -> bool:
    """What the gathered proof asks of the kernel's result, as far as its
    graphs show it: the contraction starts from a zero of its own, and its
    accumulator is what the kernel's one store writes, a cast aside, to the
    rows A was gathered from, under a mask that the store's graph does not
    compute from it.

    The seed list answers for the operands as far as they are read ahead
    of code generation (``withhold_unproved_gathered_seeds``); the proof
    reads the rest off the generated code of each config.  This is a cheap
    reading of four of its conditions, not the proof.  A kernel with an
    epilogue on the accumulator, an accumulator that starts from another
    value, a store to other rows or a store mask that its graph computes
    from the accumulator fails both, with every gathered seed refused.  One
    that passes here can still fail the rest of the proof (a second loop
    beside the contraction's, such as one that builds the mask; what else
    the mask reads; the columns the store writes, which are not read here;
    the kernel's other effects; an output sized by an input that only the
    host code reads), which only the generated code shows;
    one that stores a copy of the accumulator (``acc.clone()``) fails here
    and passes the proof, and goes without a lead."""
    graphs = device_ir.graphs
    calls = [
        node
        for info in graphs
        for node in info.graph.nodes
        if node.op == "call_function"
    ]
    # (the seeds are emitted for one contraction of two loads, A's by rows)
    [contraction] = [
        node for node in calls if node.target is torch.ops.aten.addmm.default
    ]
    stores = [node for node in calls if node.target is language_store]
    if len(stores) != 1:
        return False
    accumulator, lhs = contraction.args[:2]
    assert isinstance(accumulator, Node) and isinstance(lhs, Node)
    gathered = lhs.args[1]
    assert isinstance(gathered, (list, tuple)) and isinstance(gathered[0], Node)
    stored, value = stores[0].args[1:3]
    mask = stores[0].args[3] if len(stores[0].args) > 3 else None
    if (
        isinstance(value, Node)
        and value.target is torch.ops.prims.convert_element_type.default
    ):
        value = value.args[0]
    outputs = build_inner_outputs_index_from_graphs(graphs)
    if (
        not isinstance(value, Node)
        or walk_carrier_to_tcgen05_matmul(value, {contraction}, outputs)
        is not contraction
        or not _is_direct_zero_seed(graphs, contraction, accumulator, k_block_id)
        or isinstance(mask, Node)
        and reach_matmul_anchors(
            mask, target_fx_nodes={contraction}, inner_outputs_by_graph_id=outputs
        )
        or not isinstance(stored, (list, tuple))
        or not stored
        or not isinstance(stored[0], Node)
    ):
        return False
    rows = _where_defined(graphs, gathered[0])
    return rows is not None and rows is _where_defined(graphs, stored[0])


def _gathered_matmul_leads(
    env: CompileEnvironment, device_ir: DeviceIR, seeds: Sequence[Config]
) -> list[Config]:
    """The gathered pipeline at its deepest ring on the widest tile that
    takes it, then on its widest tile, of the tiles no wider than the
    output; none where the kernel's graphs do not show the result the
    pipeline's proof needs."""
    gathered = [
        seed
        for seed in seeds
        if seed.config.get("cute_collective_compute") == "tma_gather"
    ]
    if not gathered:
        return []
    # (the heuristic seeds the pipeline for a kernel of one placed contraction)
    _axes, [(fact, _root, k_block_id, _factor)] = (
        CuteCollectiveMatmulHeuristic._placements(env, device_ir)
    )
    width = fact.static_n
    if width is None or not _stores_its_gathered_rows(device_ir, k_block_id):
        return []

    def depth_then_width(seed: Config) -> tuple[int, int]:
        return (
            cast("int", seed.config["cute_gathered_mma_stages"]),
            cast("int", seed.config["cute_gathered_mma_n"]),
        )

    fitting = [seed for seed in gathered if depth_then_width(seed)[1] <= width]
    if not fitting:
        return []
    deepest = max(fitting, key=depth_then_width)
    widest = max(fitting, key=lambda seed: depth_then_width(seed)[::-1])
    return [deepest] if widest is deepest else [deepest, widest]


def _split_k_workspace_leads(seeds: Sequence[Config]) -> list[Config]:
    """The workspace schedule the heuristic ranks first with the producer
    reducing into the output itself, then with its reducer."""
    first = next((seed for seed in seeds if seed.config.get(WORKSPACE_KEY)), None)
    if first is None:
        return []
    twin = Config.from_dict({**first.config, ATOMIC_EPILOGUE_KEY: True})
    return [twin, first] if twin != first and twin in seeds else []


def _simt_gemm_leads(
    env: CompileEnvironment, device_ir: DeviceIR, seeds: Sequence[Config]
) -> list[Config]:
    """The lead of a split-K SIMT GEMM behind a barrier."""
    if CuteSimtMmaHeuristic.name not in env.config_spec.autotuner_heuristics:
        return []
    lead = CuteSimtMmaHeuristic.lead_seed_config(env, device_ir)
    return [lead] if lead is not None and lead in seeds else []


def _warp_mma_leads(env: CompileEnvironment, seeds: Sequence[Config]) -> list[Config]:
    """The 32x32 warp MMA over register vectors, beside scalar copies."""
    if not env.config_spec.tcgen05.collective_warp_search:
        return []
    return [
        seed
        for seed in seeds
        if seed.config.get("cute_collective_mma")
        and seed.config.get("cute_collective_copy") == "async_cached"
        and seed.config.get("cute_collective_recipe") == "vector_unrolled"
        and seed.config.get("cute_collective_stages", 1) == 1
    ][:1]


def mark_matmul_lead_seeds(
    env: CompileEnvironment, device_ir: DeviceIR, seeds: Sequence[Config]
) -> None:
    """Name the lead seeds of a matmul's final seed list ``seeds`` (the
    backend's hook calls this after its last filter, with the promoted
    default as it stands): at most two, the first two where a list is of
    more than one of these families.  (The two-group GELU seed is not one
    of them: the heuristics' postprocessing names it where it appends it,
    ahead of the backend's filters, and it is not counted here.)

    Two, because each lead takes one of the few trials a short search has
    for seeds (six of ten configs), which otherwise go to the seeds that
    differ most from each other.  The cap and the order of the families
    are a guard, not a ranking between them: no kernel bound so far has a
    list of two families, so which leads such a list should keep is
    unmeasured.  (A split-K workspace list behind one gathered lead would
    name its twin without the first seed beside it.)"""
    leads = env.config_spec.autotuner_lead_seeds
    for seed in (
        *_materialized_operand_leads(env, device_ir, seeds),
        *_gathered_matmul_leads(env, device_ir, seeds),
        *_split_k_workspace_leads(seeds),
        *_simt_gemm_leads(env, device_ir, seeds),
        *_warp_mma_leads(env, seeds),
    )[:2]:
        if seed not in leads:
            leads.append(seed)
