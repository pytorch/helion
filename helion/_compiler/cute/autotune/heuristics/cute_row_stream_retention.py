"""Row-reduction seeds that keep one input stream in L2.

A row reduction over two or more per-row inputs (a residual add feeding a
LayerNorm) reads each of them once per launch.  With an L2 evict-last policy
on ONE of those streams, the launches that follow find it in L2; with the
policy on both they displace each other.  On B200, an 8192 x 1024 bf16
residual-add LayerNorm against Inductor's Triton kernel in the same
processes, under a timer that replays its inputs after an L2 flush: the
two-warp 32-byte-packet row seed read 0.92x as it is and 1.09x with the
policy on its second stream, the four-warp 16-byte one 0.93x and 1.05x; a
search over the same kernel read 8.99 us with one stream retained, 10.11
with both and 10.82 with neither.  The gain belongs to that timer's replay
(hinted lines survive its flush): with private inputs per call the same
twins read level with their carriers.  No row seed carried a policy, so a
search met the retained family only when its random draw held one on a
usable geometry.

``row_stream_retention_seed_configs`` plants the twins of the first row
seeds that load packets with their own threads: each stream in turn takes
``l1_l2_last`` while the others take the read-only evict-first packet load
where the target has it.  Only a kernel none of whose seeds names a load
policy gets them: where another family already chose policies for the
kernel's loads, its seeds are the measured ones.  Seeds only, appended
after every other seed (``postprocess_seed_configs``), so the existing seed
prefixes stay as they were; the policies are cache hints and change no
value.
"""

from __future__ import annotations

from copy import deepcopy
import itertools
from typing import TYPE_CHECKING

import sympy
import torch

from .....exc import InvalidConfig
from .....language import _tracing_ops
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...cutedsl_compat import readonly_packet_load_supported
from .cute import CuteReductionTileHeuristic
from .cute import _device_l2_bytes

if TYPE_CHECKING:
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from .....autotuner.config_spec import MemoryOpFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# The policy of the retained stream: Triton's ``evict_last`` (L1 and L2).
RETAINED_POLICY = "l1_l2_last"
# The policy of the other streams where the target loads read-only packets.
STREAMED_POLICY = "nc_l2_first"
# Carrier seeds twinned, and streams retained in turn on each.
MAX_CARRIERS = 2
MAX_RETAINED_STREAMS = 2
# A stream below this many bytes costs a launch no bandwidth worth a seed.
MIN_STREAM_BYTES = 1 << 20


class CuteRowStreamRetentionHeuristic(AutotunerHeuristic):
    """``row_stream_retention_seed_configs``, appended after every other
    seed (``postprocess_seed_configs``); a seed family of that
    postprocessor, not an entry of the ranked registry."""

    name = "cute_row_stream_retention"
    backend = "cute"


def row_streams(
    spec: ConfigSpec, facts: Sequence[MemoryOpFact]
) -> dict[str, list[int]]:
    """The input streams among ``facts`` (the loads of one config, in its
    slot order): tensor name -> its ``load_eviction_policies`` slots, in
    lowering order.

    A stream's every load feeds a reduction and addresses every grid axis
    with no axis broadcast (a zero stride), so each CTA reads its own rows
    of the tensor and a launch reads each element once, and it walks its
    row element after element (``_walks_row``), so a row seed loads it in
    packets: the retained family was measured on
    packet streams, and a component of a wider tensor (a stride-2 lane)
    loads element by element on every row seed.  (A rolled reduction loads
    its inputs again in each pass; all of a tensor's slots belong to its
    stream.)  A tensor some load reads any other way (a broadcast weight, a
    gathered table, a strided component) is no stream.
    """
    grid = {item.block_id for item in spec.block_sizes}
    streams: dict[str, list[int]] = {}
    others: set[str] = set()
    for fact in facts:
        if fact.kind != "load" or fact.tensor_name is None:
            continue
        if (
            fact.eviction_index is not None
            and fact.reductions_fed
            and grid <= set(fact.subscript_block_ids)
            and 0 not in fact.subscript_strides
            and _walks_row(grid, fact)
        ):
            streams.setdefault(fact.tensor_name, []).append(fact.eviction_index)
        else:
            others.add(fact.tensor_name)
    return {name: slots for name, slots in streams.items() if name not in others}


def _walks_row(grid: set[int], fact: MemoryOpFact) -> bool:
    """Whether the load ``fact`` reads consecutive elements along its row:
    at the last subscript position that is no grid axis (the lane a row
    seed vectorizes) the tensor's layout stride is 1 and so is the scale of
    the index (``x[tile, :]``, not ``x[tile, :, 0]`` of a ``[rows, n, 2]``
    tensor or ``x[tile, 2 * i]``)."""
    lanes = [
        position
        for position, block_id in enumerate(fact.subscript_block_ids)
        if block_id not in grid
    ]
    if not lanes:
        return False
    lane = lanes[-1]
    return (
        lane < len(fact.subscript_strides)
        and fact.subscript_strides[lane] == 1
        and lane < len(fact.subscript_index_scales)
        and fact.subscript_index_scales[lane] == 1
    )


def _stream_bytes(facts: Sequence[MemoryOpFact]) -> dict[str, int]:
    return {
        fact.tensor_name: fact.accessed_numel * fact.dtype.itemsize
        for fact in facts
        if fact.kind == "load" and fact.tensor_name is not None and fact.dtype
    }


def _names_a_policy(seed: Config) -> bool:
    policies = seed.config.get("load_eviction_policies")
    if isinstance(policies, str):
        return bool(policies)
    return isinstance(policies, list) and any(policies)


def _is_carrier(seed: Config) -> bool:
    """A row seed that loads packets with threads of its own: vector lanes
    and a thread count."""
    widths = seed.config.get("cute_vector_widths")
    threads = seed.config.get("num_threads")
    return (
        isinstance(widths, list)
        and any(isinstance(width, int) and width >= 2 for width in widths)
        and isinstance(threads, list)
        and any(isinstance(count, int) and count > 0 for count in threads)
    )


def _keeps_row_in_registers(carrier: Config) -> bool:
    """Whether the normalized row seed ``carrier`` holds its row in registers
    (a persistent reduction: no rolled trip over the row)."""
    loops = carrier.config.get("reduction_loops")
    return isinstance(loops, list) and None in loops


def _code_load_facts(
    env: CompileEnvironment, device_ir: DeviceIR, config: Config
) -> list[MemoryOpFact] | None:
    """The facts of the loads and stores the code for ``config`` lowers, in
    its order, each with the ``load_eviction_policies`` slot that code gives
    it (``eviction_index``; the other fields are the fact's own); ``None``
    where the lowering could not compile ``config`` (a branch test on its
    path does not evaluate at its block sizes).

    ``DeviceIR.config_memory_op_facts`` counts the loads of both branches of
    every ``if``.  That is the code's own numbering where the condition is a
    run-time value: the lowering emits both branches, the ``if`` side first.
    Where the condition reads block sizes alone it is a constant of the
    config (``DeviceFunction.evaluate_constexpr_condition``): the lowering
    emits the live branch only and numbers the loads as it emits them, so
    every load behind the ``if`` takes an earlier slot than that fact names,
    by the slots of the dead branch, and a policy set at the fact's slot
    would land on another tensor.  Here the dead branches' loads are left
    out and the rest keep the code's slots: the body of
    ``device_ir.codegen_memory_op_fact_pairs`` over the graphs the code
    runs, which it must follow.  So what a tensor's loads are, and with it
    which tensors are streams (``row_streams``), is read from the carrier's
    code as well: a load in a branch the carrier does not take says nothing
    about its tensor.
    """
    # The lowering imports the runtime that registers these heuristics.
    from ....device_ir import MEMORY_OP_FACT_META
    from ....device_ir import control_flow_child_graph_ids
    from ....device_ir import memory_op_slots
    from ....variable_origin import BlockSizeOrigin

    host_function = device_ir.host_function
    assert host_function is not None
    origins = host_function.expr_to_origin
    graphs = device_ir.config_codegen_graphs(config)
    by_id = {info.graph_id: info.graph for info in graphs}

    def taken(test: object) -> bool | None:
        # ``DeviceFunction.evaluate_constexpr_condition`` as the CuTe ``_if``
        # lowering asks it (without tunables), for ``config``: the side a
        # test over constants and block sizes takes, None for a test decided
        # when the kernel runs.  Keep the two alike.
        value = test.meta.get("val") if isinstance(test, torch.fx.Node) else test
        if isinstance(value, (bool, int)):
            return bool(value)
        if not isinstance(value, torch.SymBool):
            return None
        expr = value._sympy_()
        if not isinstance(expr, sympy.Basic):
            return None
        sizes: dict[sympy.Basic, sympy.Basic] = {}
        for symbol in expr.free_symbols:
            origin = origins.get(symbol)
            if origin is None or not isinstance(origin.origin, BlockSizeOrigin):
                return None
            size = env.block_sizes[origin.origin.block_id].from_config(config)
            if not isinstance(size, int):
                return None
            sizes[symbol] = sympy.Integer(size)
        resolved = expr.xreplace(sizes)
        return None if resolved.free_symbols else bool(resolved)

    # The graphs the code runs: from the roots through every control-flow
    # call, but only into the branch a decided ``if`` takes, so a test inside
    # a dead branch is never evaluated.  A branch graph is called by its
    # ``if`` alone (and by the copies of that ``if`` rolling makes, which
    # share its test), so a graph is live or dead as a whole.
    live: set[int] = set()
    pending = list(device_ir.root_ids)
    while pending:
        graph_id = pending.pop()
        if graph_id in live or graph_id not in by_id:
            continue
        live.add(graph_id)
        for node in by_id[graph_id].nodes:
            children = control_flow_child_graph_ids(node)
            if node.target is _tracing_ops._if and len(children) == 2:
                try:
                    side = taken(node.args[0])
                except (ArithmeticError, ValueError):
                    # A test undefined at these block sizes, as torch's sympy
                    # functions report it when rebuilt: ``37 % (block_size -
                    # 8)`` or ``1 << (block_size - 9)`` at eight rows.  The
                    # lowering evaluates the same test and fails on it.
                    return None
                if side is not None:
                    children = children[:1] if side else children[1:]
            pending.extend(children)

    # ``codegen_memory_op_fact_pairs`` over the live graphs.
    facts: list[MemoryOpFact] = []
    times: dict[torch.fx.Node, int] = {}
    slots = itertools.count()
    for graph_id, node, _slot in memory_op_slots(
        graphs, device_ir.root_ids, unreached=False
    ):
        if graph_id not in live or node.target not in (language_load, language_store):
            continue
        node_facts = node.meta[MEMORY_OP_FACT_META]
        times[node] = times.get(node, 0) + 1
        fact = node_facts[min(times[node], len(node_facts)) - 1]
        facts.append(
            fact._replace(
                eviction_index=None if fact.eviction_index is None else next(slots)
            )
        )
    return facts


def row_stream_retention_seed_configs(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    configs: Sequence[Config],
    *,
    row_plan: bool = False,
) -> list[Config]:
    """Twins of the first ``MAX_CARRIERS`` row seeds of ``configs`` that load
    packets (``_is_carrier``), each with one input stream kept in L2
    (``RETAINED_POLICY`` on every load slot of it) and the others streamed
    (``STREAMED_POLICY``, or left alone where the target has no read-only
    packet load): one twin per stream for the first ``MAX_RETAINED_STREAMS``
    streams, so either argument order of a two-input kernel gets the twin
    that retains each input.

    No seeds unless the kernel is the row reduction
    ``CuteReductionTileHeuristic`` seeds or has the row plan of the
    row-packet families (``row_plan``: ``postprocess_seed_configs`` says
    whether ``cute_row_packets.row_packet_seed_configs`` made one, the same
    rows on a grid whose occupancy floor starts above one row per CTA, where
    that heuristic declines and the row seeds are those families'), its
    config has load policies, no seed of ``configs`` names one, and at least
    two streams (``row_streams``) remain; a stream is retained only when it
    is at least
    ``MIN_STREAM_BYTES`` and fits in L2 (no policy keeps a larger one
    resident).  The slots are those of the carrier's own code
    (``_code_load_facts``: where its block sizes decide an ``if``, the loads
    of the branch it does not take have none).  A seed that does not
    normalize (the search repairs or skips it) is no carrier; neither is one
    whose code the lowering could not make; and neither is a row held in
    registers in a kernel
    whose memory accesses may need an order across threads (a workspace row
    written before the reduction and read after it), which the code
    generator refuses in most forms (``ConfigSpec.cute_register_lane_rows``
    fails closed and names them all): the twins
    then go to the rolled rows behind it.  The twins name ``cute_wide_packet_hints``, so a
    retained 32-byte packet renders its hint wherever the twin is rendered;
    the search sets the knob on every config it decodes.  Whether a carrier
    renders is not known here beyond that: the twin of a seed the code
    generator refuses for another reason is refused with it.
    """
    spec = env.config_spec
    if (
        not spec.supports_config_key("load_eviction_policies")
        or spec.load_eviction_policies.length <= 0
        or RETAINED_POLICY not in spec.search_surface.eviction_policies()
        or not (row_plan or CuteReductionTileHeuristic.is_eligible(env, device_ir))
        or any(_names_a_policy(seed) for seed in configs)
    ):
        return []
    length = spec.load_eviction_policies.length
    l2_bytes = _device_l2_bytes(env)
    streamed = (
        STREAMED_POLICY
        if readonly_packet_load_supported(
            spec.target_device_capability, torch.version.cuda
        )
        else ""
    )
    seeds: list[Config] = []
    carriers = 0
    for carrier in configs:
        if carriers == MAX_CARRIERS:
            break
        if not _is_carrier(carrier):
            continue
        try:
            normalized = spec.normalized_config(carrier)
        except InvalidConfig:
            continue
        facts = _code_load_facts(env, device_ir, normalized)
        if facts is None:
            continue
        streams = row_streams(spec, facts)
        if len(streams) < 2 or any(
            not 0 <= slot < length for slots in streams.values() for slot in slots
        ):
            continue
        sizes = _stream_bytes(facts)
        retained = [
            name
            for name in list(streams)[:MAX_RETAINED_STREAMS]
            if MIN_STREAM_BYTES <= sizes.get(name, 0) <= l2_bytes
        ]
        if not retained:
            continue
        if _keeps_row_in_registers(normalized) and not spec.cute_register_lane_rows:
            continue
        carriers += 1
        for name in retained:
            policies = [""] * length
            for stream, slots in streams.items():
                for slot in slots:
                    policies[slot] = RETAINED_POLICY if stream == name else streamed
            seeds.append(
                Config.from_dict(
                    deepcopy(carrier.config)
                    | {
                        "load_eviction_policies": policies,
                        "cute_wide_packet_hints": True,
                    }
                )
            )
    return seeds
