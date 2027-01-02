"""Additive coverage of the CuTe launch-bounds option (``cute_min_blocks_per_mp``):
a coverage group for matmul kernels, compiler seeds for flat pointwise ones,
and the tile of an unsearched pointwise loop that loads an address."""

from __future__ import annotations

import contextlib
from copy import deepcopy
import math
from typing import TYPE_CHECKING

import torch

from ....._utils import next_power_of_2
from .....autotuner.compiler_coverage import CompilerCoverageGroup
from .....autotuner.compiler_coverage import CoverageWitness
from .....autotuner.compiler_coverage import same_value
from .....autotuner.config_fragment import EnumFragment
from .....exc import InvalidConfig
from .....language import _rounded_ops
from .....language import _tracing_ops
from .....language.creation_ops import full as language_full
from .....language.memory_ops import is_tile_index_load
from .....language.memory_ops import load as language_load
from .....language.memory_ops import store as language_store
from .....language.tile_ops import tile_index
from .....language.view_ops import subscript
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....unflattened_loops import block_size_value_block_ids
from ...companion_config import PACKET_BYTES
from ...cute_reshape import kernel_may_rebind_block_ids
from ...memory_ops import _CUTE_RESHAPES
from ...memory_ops import _cute_pointwise
from ...pdl_release import DEFAULT_RESIDENT_THREADS_PER_SM
from ...reduction_lanes import WARP_THREADS
from ...state import cute_env_state
from .cute_nest_storage import host_tensor_accesses
from .cute_nest_storage import lanes_may_reorder

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Sequence

    from .....autotuner.config_spec import ConfigSpec
    from ....autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR
    from ....device_ir import GraphInfo
    from ....host_function import HostFunction


MIN_BLOCKS_KEY = "cute_min_blocks_per_mp"
MATMUL_MIN_BLOCKS_CHOICES = (0, 1)
# A pointwise kernel's tile at one element per thread in 128-thread CTAs, and
# the resident CTAs per SM its witness asks for: 10 caps the registers at 48
# (40 warps/SM), where better-benchmark's gsw_dHdT (pointwise_238e96847398),
# which ptxas leaves at 60 registers (8 CTAs), measured faster.
POINTWISE_THREADS = 128
POINTWISE_MIN_BLOCKS = 10
# The resident CTAs per SM ptxas reaches on its own at such a chain's
# registers: 8 at gsw_dHdT's 60, one kernel's measurement rather than a rule
# (a chain at 80 registers fits 6, one at 48 or fewer already fits 10).  A
# grid of no more CTAs than that per SM runs in one wave already, so the cap
# adds no warps; past it (1185 CTAs on a 148-SM B200), the cap's 10 per SM
# can fold a second wave into the first.
POINTWISE_RESIDENT_CTAS = 8
# What a kernel may do besides pointwise ops for ``same_in_any_tile``: name
# tensors, sizes and positions, load, store, and repeat one value.
_SAME_IN_ANY_TILE = frozenset(
    {
        _tracing_ops._get_symnode,
        _tracing_ops._host_tensor,
        language_full,
        language_load,
        language_store,
        tile_index,
        torch.ops.aten.expand.default,
        torch.ops.aten.full.default,
        torch.ops.aten.scalar_tensor.default,
        _rounded_ops._div_rn,
        _rounded_ops._mul_rn,
    }
)
# They name the dims of a value in another order, and keep every element at its place too.
# No seed is the default of a kernel with one of them: where the rows of an operand lie
# along another axis of the tile, the first seed is often a bad one.
# ``unsearched_pointwise_default`` compares the seeds.
_TURNS = frozenset(
    {
        torch.ops.aten.permute.default,
        torch.ops.aten.t.default,
        torch.ops.aten.transpose.int,
    }
)
# What a pointwise loop over several axes starts from when nobody tunes it was measured on
# these devices: a seed (``CutePointwiseVecHeuristic``), or the one that a model of the
# launch takes for the fastest (``pointwise_cost.py``).  Fewer elements than these take as
# long as their launch does in any tile.
POINTWISE_DEFAULT_CAPABILITIES = ((10, 0), (10, 3))
POINTWISE_DEFAULT_ELEMENTS = 8192


def _overloads(*operations: torch._ops.OpOverloadPacket) -> frozenset[object]:
    return frozenset(getattr(op, name) for op in operations for name in op.overloads())


_REMAINDERS = _overloads(torch.ops.aten.remainder)
# Quotients that are rounded, and the remainders of those that are rounded to zero.
_QUOTIENTS = _overloads(
    torch.ops.aten.floor_divide,
    torch.ops.aten.fmod,
    torch.ops.prims.div,
    torch.ops.prims.fmod,
    torch.ops.prims.remainder,
) | {torch.ops.aten.div.Scalar_mode, torch.ops.aten.div.Tensor_mode}


def register_matmul_min_blocks_coverage(
    env: CompileEnvironment, device_ir: DeviceIR
) -> None:
    """Pair one existing complete default with a one-block minimum hint.

    The automatic domain is deliberately narrower than the direct-config API.
    Neither normalization nor the launcher changes: previously supported
    explicit positive values remain available outside this automatic pair.
    """
    spec = env.config_spec
    if (
        env.backend_name != "cute"
        or not spec.matmul_facts
        or spec.cute_flash_search_enabled
        or spec.cute_scaled_mma_available
        or not spec.supports_config_key(MIN_BLOCKS_KEY)
        or MIN_BLOCKS_KEY in spec._flat_fields()
    ):
        return
    overrides = env.settings.autotune_config_overrides
    if MIN_BLOCKS_KEY in overrides and not any(
        same_value(overrides[MIN_BLOCKS_KEY], value)
        for value in MATMUL_MIN_BLOCKS_CHOICES
    ):
        # Global overrides apply to every coverage group. Keep the old schema
        # when this explicit request is outside our automatic domain, so an
        # unrelated group's strict transfer still accepts the existing option.
        # Seed-local requests do not constrain other groups or disable this pair.
        return
    try:
        previous = spec.create_config_generation()
        _, carrier = previous.canonicalize_flat(previous.default_flat())
        previous.strict_config_pair(carrier)
    except InvalidConfig:
        return
    if MIN_BLOCKS_KEY in carrier.config or any(
        not same_value(carrier.config.get(group.key, group.legacy), group.legacy)
        for group in spec.compiler_coverage_groups
    ):
        return

    # Expose the field and register its group together. A failed strict transfer
    # must leave the old field layout and any earlier coverage groups intact.
    spec.cute_matmul_min_blocks_search_enabled = True
    try:
        generation = spec.create_config_generation()
        for value in MATMUL_MIN_BLOCKS_CHOICES:
            requested = Config.from_dict(
                deepcopy(carrier.config) | {MIN_BLOCKS_KEY: value}
            )
            _, effective = generation.strict_config_pair(requested)
            if (
                not same_value(effective.config.get(MIN_BLOCKS_KEY), value)
                or _without_count(effective) != carrier.config
            ):
                spec.cute_matmul_min_blocks_search_enabled = False
                return
    except InvalidConfig:
        spec.cute_matmul_min_blocks_search_enabled = False
        return
    spec.register_compiler_coverage_group(
        CompilerCoverageGroup(
            mechanism="cute.matmul_min_blocks",
            version=1,
            key=MIN_BLOCKS_KEY,
            domain=MATMUL_MIN_BLOCKS_CHOICES,
            legacy=0,
            witnesses=tuple(
                CoverageWitness(carrier, value) for value in MATMUL_MIN_BLOCKS_CHOICES
            ),
        )
    )


def _pointwise_tile(env: CompileEnvironment) -> bool:
    """Whether the kernel's one loop is a one-dimensional root tile, with no
    reduction and no matmul, whose search offers ``POINTWISE_MIN_BLOCKS``:
    the kernels ``pointwise_min_blocks_seeds`` may seed, whatever the SM
    count and the tile's extent decide."""
    spec = env.config_spec
    fragment = spec._flat_fields().get(MIN_BLOCKS_KEY)
    paths = spec.cute_tile_loop_paths
    return (
        env.backend_name == "cute"
        and not spec.matmul_facts
        and not spec.reduction_block_ids
        and isinstance(fragment, EnumFragment)
        and POINTWISE_MIN_BLOCKS in fragment.choices
        and len(spec.block_sizes) == 1
        and len(spec.num_threads) == 1
        and len(paths) == 1
        and len(paths[0]) == 1
        and len(paths[0][0]) == 1
    )


class CutePointwiseMinBlocksHeuristic(AutotunerHeuristic):
    """``pointwise_min_blocks_seeds``, appended after every other seed
    (``postprocess_seed_configs``).  Whether they fire depends on the SM
    count (``ConfigSpec.num_sm``), so every kernel they may seed keys its
    binding on it, one below the cutoff included: the kernel binds again on
    a device with fewer SMs and gets a population of its own.  So does an untuned
    kernel of ``unsearched_gather_default``, for which it decides how many values a
    thread takes, and of ``unsearched_pointwise_default``, which counts the blocks that
    an SM gets.  Under dynamic
    shapes the first binding's extent decides, as for every seed that reads
    a size hint; both seeds stay valid at any extent, so the binding keeps
    its shape buckets (``input_tensor_metadata`` would also make its hints
    proofs for code generation)."""

    name = "cute_pointwise_min_blocks"
    backend = "cute"
    CACHE_SPECIALIZATION_FACTS = frozenset({"config_num_sm"})

    @classmethod
    def register_facts(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> frozenset[CompilerHeuristicSpecializationFact]:
        untuned = env.settings.autotune_effort == "none"
        gather = untuned and loads_addresses(env.config_spec)
        state = cute_env_state(env)
        if gather and state.gather_lanes_may_meet is None:
            # Ask while the kernel binds, with its arguments at hand.
            state.gather_lanes_may_meet = lanes_may_reorder(env, device_ir, views=False)
        if not (_pointwise_tile(env) or gather or (untuned and tile_is_modelled(env))):
            return frozenset()
        return cls.CACHE_SPECIALIZATION_FACTS

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(pointwise_min_blocks_seeds(env))


def pointwise_min_blocks_seeds(env: CompileEnvironment) -> list[Config]:
    """A pointwise kernel's default, retiled to one element per thread in
    ``POINTWISE_THREADS``-thread CTAs, at ``POINTWISE_MIN_BLOCKS`` resident
    CTAs per SM, and the same config at 0 (its control): compiler seeds, or
    none for another kernel.

    The search draws the count from its whole SIMT domain, but seldom beside
    the tile where the register cap pays off: a latency-bound chain at one
    element per thread.  The two seeds are measured like any other
    candidate, so a kernel that spills at the cap keeps its control, and
    the field stays in every random draw.  Only a kernel whose one loop is
    a one-dimensional root tile, with no reduction and no matmul, qualifies,
    and only while that tile spans more such CTAs than fit at
    ``POINTWISE_RESIDENT_CTAS`` per SM.
    """
    spec = env.config_spec
    if (
        not _pointwise_tile(env)
        or spec.block_sizes[0].size_hint
        <= POINTWISE_THREADS * POINTWISE_RESIDENT_CTAS * spec.num_sm
    ):
        return []
    generation = spec.create_config_generation()
    try:
        _, default = generation.canonicalize_flat(generation.default_flat())
        requested = deepcopy(default.config) | {
            "block_sizes": [POINTWISE_THREADS],
            "num_threads": [POINTWISE_THREADS],
        }
        _, carrier = generation.strict_config_pair(Config.from_dict(requested))
        _, witness = generation.strict_config_pair(
            Config.from_dict(
                deepcopy(carrier.config) | {MIN_BLOCKS_KEY: POINTWISE_MIN_BLOCKS}
            )
        )
    except InvalidConfig:
        return []
    if (
        carrier.config.get("block_sizes") != [POINTWISE_THREADS]
        or carrier.config.get("num_threads") != [POINTWISE_THREADS]
        or not same_value(carrier.config.get(MIN_BLOCKS_KEY, 0), 0)
        or not same_value(witness.config.get(MIN_BLOCKS_KEY), POINTWISE_MIN_BLOCKS)
        or _without_count(witness) != _without_count(carrier)
    ):
        return []
    return [witness, carrier]


def _hinted_loads(config: Config) -> dict[str, object]:
    """The knobs that keep an element load in one instruction, as the packet
    seeds have them.

    ``x = ptr.load() if mask else 0`` of a 64-bit integer becomes two 32-bit
    loads, so a binary search loads twice for every probe: 200,000 int64
    queries over 65,535 edges take 18.2 us on B200 instead of 11.6. For other
    types a predicated load saves the branch around it."""
    slots = config.config.get("load_eviction_policies")
    return {
        "load_eviction_policies": ["l2_last"]
        * (len(slots) if isinstance(slots, list) else 0),
        "cute_scalar_load_hints": True,
    }


def keeps_places(
    env: CompileEnvironment, node: torch.fx.Node, *, turned: bool = False
) -> bool:
    """Whether every element of an op stays at its place in the tile, or is repeated.
    ``turned``: or goes to the place that it has in the transposed tile."""
    target = node.target
    if (
        target is subscript
        or target in _CUTE_RESHAPES
        or (target is language_load and is_tile_index_load(node))
    ):
        # ``t.index[:, None]`` adds a dim of one element. Any other change of
        # the dims, as in ``v.view(2, t.block_size // 2)``, sorts the elements
        # by where they are in the tile.
        source = node.args[0]
        assert isinstance(source, torch.fx.Node)
        before, after = (
            [n for n in value.meta["val"].shape if not env.known_equal(n, 1)]
            for value in (source, node)
        )
        return len(before) == len(after) and all(map(env.known_equal, before, after))
    return (
        target in _SAME_IN_ANY_TILE
        or (turned and target in _TURNS)
        or _cute_pointwise(target)
    )


def elements_keep_places(
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
    *,
    turned: bool = False,
    judged: Collection[torch.fx.Node] = (),
) -> bool:
    """Whether each op of ``graphs`` is known to compute an element of its result from the
    elements at that place; with ``turned`` one that transposes them may. The caller has
    looked at the ops ``judged`` itself."""
    return all(
        node in judged or keeps_places(env, node, turned=turned)
        for info in graphs
        for node in info.graph.nodes
        if node.op == "call_function"
    )


def same_in_any_tile(
    env: CompileEnvironment,
    device_ir: DeviceIR,
    host: HostFunction,
    *,
    turned: bool = False,
    judged: Collection[torch.fx.Node] = (),
) -> bool:
    """Whether another tile changes where a kernel computes its elements, and
    nothing else. Any op that is not known to keep every element at its place is
    taken to depend on the tile. So is a transposed value, except with ``turned``.

    ``torch.gather(x[t], 0, i)`` counts ``i`` from the start of the tile. In tiles
    of 512 it reads other elements of ``x`` than in tiles of 32.
    ``table[ids[t]] + t.block_size`` adds 512 instead of 32. And
    ``x[m, n] + y[n, m]`` compiles only where both tiles have one size.

    The caller has looked at the ops ``judged`` itself."""
    spec = env.config_spec
    if any(
        fact.relied_block_ids for fact in (*spec.pointwise_facts, *spec.memory_op_facts)
    ):
        return False
    environment = contextlib.nullcontext() if env.has_current() else env
    with environment, host:
        return (
            elements_keep_places(env, device_ir.graphs, turned=turned, judged=judged)
            and not block_size_value_block_ids(device_ir.graphs)
            and not kernel_may_rebind_block_ids(device_ir.graphs)
        )


def divides_an_index(device_ir: DeviceIR) -> bool:
    """Whether the kernel takes a rounded quotient of integers that it computes from the
    index of a tile, or C's remainder: ``t.index // 8``, ``torch.fmod(-60 + t.index, 8)``.

    A loop over the elements of a thread gets some of those wrong where the dividend or the
    divisor is below zero (KNOWN_GAPS.md, ``cute-quotient-of-an-index-below-zero``), and a
    config with one element per thread has no such loop.  The remainder of a division by a
    positive constant that is rounded down, ``i % 8``, is right for any ``i``.

    An inner loop can divide an index of the tile around it. It has that as a placeholder,
    and its graph comes before the one that computes the index."""
    # The heuristics are imported while ``device_ir`` still is.
    from ....device_ir_analysis import _placeholder_resolver

    resolve = _placeholder_resolver(device_ir)
    indices: set[torch.fx.Node] = set()
    known = -1
    while known != len(indices):
        known = len(indices)
        for info in device_ir.graphs:
            for node in info.graph.nodes:
                value = node.meta.get("val")
                if node.target is tile_index:
                    indices.add(node)
                elif (
                    indices.isdisjoint(map(resolve, node.all_input_nodes))
                    # (``t.index[:, None]`` is traced as a load as well.)
                    or (node.target is language_load and not is_tile_index_load(node))
                    or not isinstance(value, torch.Tensor)
                    or value.is_floating_point()
                ):
                    continue
                elif node.target in _QUOTIENTS or (
                    node.target in _REMAINDERS
                    and not (isinstance(node.args[1], int) and node.args[1] > 0)
                ):
                    return True
                indices.add(node)
    return False


def loads_addresses(spec: ConfigSpec) -> bool:
    """Whether the kernel is one pointwise loop with a load that waits for another
    load along the innermost axis, for its address, and moves single elements.

    In ``out[t, :] = table[ids[t], :]`` the threads of a block share the elements of
    its rows. Rows for all of them would leave each row a few threads."""
    blocks = tuple(block.block_id for block in spec.block_sizes)
    return (
        bool(spec.pointwise_facts)
        and spec.cute_tile_loop_paths == ((blocks,),)
        and not spec.reduction_block_ids
        and any(
            op.kind == "load" and blocks[-1] in op.loaded_index_block_ids
            for op in spec.memory_op_facts
        )
    )


def keeps_default(env: CompileEnvironment) -> bool:
    """Whether a kernel without a search runs its default config whatever it computes: one
    of dynamic shapes, one whose config the settings or another heuristic decides, or one
    that the ranks of a process group have to agree on."""
    spec = env.config_spec
    return (
        not env.settings.static_shapes
        or env.settings.disable_autotuner_heuristics
        or bool(env.settings.autotune_config_overrides)
        or env.process_group_name is not None
        or spec.compiler_default_config is not None
        # A range that ``hl.register_block_size`` sets, for a tile that the host
        # code can read, too.
        or any(block.registered_bounds is not None for block in spec.block_sizes)
    )


def tile_is_modelled(env: CompileEnvironment) -> bool:
    """Whether a model of the launch may pick the tile that a kernel runs with untuned
    (``pointwise_cost.unsearched_pointwise_default``): that of one loop over two axes or
    more with pointwise operations alone, whose sizes are in the key of the binding and
    whose options nobody set."""
    spec, settings = env.config_spec, env.settings
    blocks = tuple(block.block_id for block in spec.block_sizes)
    return (
        len(blocks) > 1
        and bool(spec.pointwise_facts)
        and spec.cute_tile_loop_paths == ((blocks,),)
        and not spec.reduction_block_ids
        and spec.target_device_capability in POINTWISE_DEFAULT_CAPABILITIES
        and settings.static_shapes
        and not settings.disable_autotuner_heuristics
        and not settings.autotune_config_overrides
        and env.process_group_name is None
        and not spec.has_explicit_pdl
        and all(block.registered_bounds is None for block in spec.block_sizes)
    )


def unsearched_gather_default(
    env: CompileEnvironment, device_ir: DeviceIR
) -> Config | None:
    """What a pointwise loop runs without a search if the address of one of its
    loads waits for another load, as in ``out[t] = table[ids[t]]``::

        for tile_y, tile_x in hl.tile([3248, 1742]):
            out0[tile_y, tile_x] = binary_search(in0[tile_y, tile_x], in1, ...)

    The reference tile gives a CTA one warp here, or 1,024 threads in [32, 32].
    Take ``POINTWISE_THREADS``: a warp for the innermost axis, the others for the
    next ones, and what a short axis leaves for the rest.

    Each thread takes one element while the device has a thread for every element,
    ``DEFAULT_RESIDENT_THREADS_PER_SM`` for each SM. Where an SM holds fewer this is
    an upper bound: the key of the binding has the number of SMs alone. On a larger
    grid a thread takes two, then four: the loads of its lanes do not depend on one
    another, so it has others to issue while it waits for one. It takes no more than
    fill a packet of what it loads along the innermost axis, counted as fp32 where
    it is narrower, as a kernel computes with fp16 and bf16.

    A kernel that may load what it stores takes this tile only if a block holds
    whole blocks of the old one, and a thread one element. In a block of [32, 32]
    ``table[dst[m, n]] = table[src[m, n]]`` loads all rows before it stores one. In
    blocks of [4, 32] one may store what another has yet to load.
    """
    spec = env.config_spec
    host = device_ir.host_function
    blocks = tuple(block.block_id for block in spec.block_sizes)
    if (
        host is None
        or keeps_default(env)
        or spec.has_explicit_pdl
        or not loads_addresses(spec)
        or not same_in_any_tile(env, device_ir, host)
        or divides_an_index(device_ir)
        or not _accesses_arguments_alone(env, device_ir, host)
    ):
        return None
    extents = [block.size_hint for block in spec.block_sizes]
    threads = [1] * len(extents)
    left = POINTWISE_THREADS
    outer = range(-2, -len(extents) - 1, -1)
    for axis, most in ((-1, WARP_THREADS), *((o, left) for o in outer), (-1, left)):
        size = min(threads[axis] * left, most, next_power_of_2(extents[axis]))
        left //= size // threads[axis]
        threads[axis] = size
    if cute_env_state(env).gather_lanes_may_meet is not False:
        held = spec.default_config().block_sizes
        if any(size % block for size, block in zip(threads, held, strict=True)):
            return None
        return _tile_of_threads(env, threads, 1)
    loaded = [
        op.dtype.itemsize
        for op in spec.memory_op_facts
        if op.kind == "load"
        and op.dtype is not None
        and blocks[-1] in op.subscript_block_ids
    ]
    most = PACKET_BYTES // max([torch.float32.itemsize, *loaded])
    wave = DEFAULT_RESIDENT_THREADS_PER_SM * spec.num_sm
    width = 1
    # Every packet is whole, and every thread of a block has one.
    while (
        width < most
        and math.prod(extents) > width * wave
        and extents[-1] % (2 * width) == 0
        and extents[-1] >= threads[-1] * 2 * width
    ):
        width *= 2
    return _tile_of_threads(env, threads, width) or _tile_of_threads(env, threads, 1)


def _accesses_arguments_alone(
    env: CompileEnvironment, device_ir: DeviceIR, host: HostFunction
) -> bool:
    """Whether every tensor that the kernel accesses is an argument, passed on as it
    came: its type and its place are in the key of the binding.

    For an fp32 input x[3:] the static stand-in starts at 0. A wrapper's absolute
    view v = x.as_strided((n,), (1,), 5) can then get a 16-byte
    load_vec(v + 4 * tid): (3 + 5) * 4 looks aligned, but the actual offset is
    5 * 4. The same holds for a packet store. Even an argument can move before
    launch: x.as_strided_(x.shape, x.stride(), x.storage_offset() // 4) maps offset
    4 to 1 at run time but 0 to 0 on the stand-in, leaving that load_vec unguarded.
    And torch.zeros(n) has the default dtype of the call. In a tile with a mask,
    load() if mask else cutlass.Float32(0) would be of two types."""
    from ...promote_output_axis import read_only_host

    accesses = host_tensor_accesses(device_ir)
    environment = contextlib.nullcontext() if env.has_current() else env
    with environment, host:
        return (
            accesses is not None
            and read_only_host(host) is not None
            and all(
                env.tensor_input_source(tensor) is not None
                for tensor in accesses.tensors.values()
            )
        )


def _tile_of_threads(
    env: CompileEnvironment, threads: list[int], width: int
) -> Config | None:
    """The default config with ``threads`` along each axis and ``width`` elements for
    each along the innermost one, or None if the kernel cannot have it."""
    generation = env.config_spec.create_config_generation()
    sizes = [*threads[:-1], threads[-1] * width]
    try:
        _, default = generation.canonicalize_flat(generation.default_flat())
        tile = _hinted_loads(default) | {
            "block_sizes": sizes,
            "num_threads": threads,
            "cute_vector_widths": [*([1] * (len(sizes) - 1)), width],
        }
        _, config = generation.strict_config_pair(
            Config.from_dict(deepcopy(default.config) | tile)
        )
    except InvalidConfig:
        return None
    return config if config.config.get("block_sizes") == sizes else None


def _without_count(config: Config) -> dict[str, object]:
    return {key: value for key, value in config.config.items() if key != MIN_BLOCKS_KEY}
