"""Seed: the row-reduction axis of a dot's result stays in-thread.

An online softmax contracts ``q @ k^T`` over head_dim, then reduces the
result over the key tile (``amax`` / ``sum`` along N) and contracts ``p @ v``
over that same key tile.  The generic CuTe default spreads the key tile over
threads, so every row statistic becomes a block-wide grouped reduction
through shared memory with two barriers per element: 194 ms for
examples/fp8_attention.py at (1, 4, 256, 64) on B200 against 2.5 ms with the
key tile in-thread, and at (2, 8, 1024, 64) the default exceeds the
autotuner's benchmark timeout, ending the search in NoConfigFound.  Keeping
that axis as per-thread lanes (``num_threads = 1``) accumulates the row
statistics and the ``p @ v`` running sum in registers; the search found this
first and gained 77x from it.

Where the dot's M axis (the query tile) is one axis of a multi-axis loop, a
seed keeps it in-thread as well, with that axis first in its loop's order and
the ``opt2`` pipeline. On Blackwell (measured on a B200) it is the first
seed, and so the default, and the key tile in-thread alone is the second;
elsewhere the two are the other way round (``CuteDotRowReductionHeuristic``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

import torch

from .....runtime.config import Config
from ....autotuner_heuristics.common import REDUCTION_TARGET_NAMES
from ....autotuner_heuristics.common import matches_hardware
from ....autotuner_heuristics.common import op_name_parts
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ..config_keys import CUTE_COMPILER_PIPELINE_KEY
from .cute import _seq_config_list

if TYPE_CHECKING:
    from ....autotuner_heuristics.common import HardwareTarget
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _row_reduced_dot_n_blocks(env: CompileEnvironment, device_ir: DeviceIR) -> set[int]:
    """Blocks that are both a dot's N axis and a sequential device loop whose
    body reduces a value over that axis (its last dimension)."""
    from ....device_ir import ForLoopGraphInfo
    from ....device_ir import ReductionLoopGraphInfo

    spec = env.config_spec
    candidates = {
        env.canonical_block_id(fact.n_block_id)
        for fact in spec.matmul_facts
        if fact.n_block_id is not None
    }
    if not candidates:
        return set()
    result: set[int] = set()
    for graph in device_ir.graphs:
        if (
            not isinstance(graph, ForLoopGraphInfo)
            or isinstance(graph, ReductionLoopGraphInfo)
            or len(graph.block_ids) != 1
        ):
            continue
        block_id = env.canonical_block_id(graph.block_ids[0])
        if block_id not in candidates:
            continue
        for node in graph.graph.nodes:
            if node.op != "call_function" or not (
                op_name_parts(node.target) & REDUCTION_TARGET_NAMES
            ):
                continue
            source = node.args[0] if node.args else None
            value = (
                source.meta.get("val") if isinstance(source, torch.fx.Node) else None
            )
            if not isinstance(value, torch.Tensor) or value.ndim == 0:
                continue
            dims = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim")
            if isinstance(dims, int):
                dims = [dims]
            if not isinstance(dims, (list, tuple)) or not any(
                isinstance(dim, int) and dim % value.ndim == value.ndim - 1
                for dim in dims
            ):
                continue
            reduced = env.get_block_id(value.shape[-1])
            if reduced is not None and env.canonical_block_id(reduced) == block_id:
                result.add(block_id)
                break
    return result


def _row_reduced_dot_blocks(
    env: CompileEnvironment, device_ir: DeviceIR
) -> tuple[set[int], set[int]] | None:
    """The canonical blocks of the row-reduced dots' N axes and of their M
    axes, or None where the heuristic does not apply."""
    spec = env.config_spec
    # The seeds shape the generic SIMT lowering's thread layout; a kernel a
    # tensor-core family owns (the flash surface, the mma-dag owner, the
    # tcgen05 K-loop family) seeds and defaults through that family, and a
    # partial num_threads seed beside its seeds would only add a config the
    # family's knobs do not describe.
    if (
        spec.cute_flash_search_enabled
        or spec.cute_mma_dag is not None
        or spec.tcgen05.search_enabled
        or not spec.supports_config_key("num_threads")
    ):
        return None
    host = device_ir.host_function
    if host is None:
        return None
    with host:
        n_blocks = _row_reduced_dot_n_blocks(env, device_ir)
    m_blocks = {
        env.canonical_block_id(fact.m_block_id)
        for fact in spec.matmul_facts
        if fact.m_block_id is not None
        and fact.n_block_id is not None
        and env.canonical_block_id(fact.n_block_id) in n_blocks
    }
    return n_blocks, m_blocks - n_blocks


def _thread_slots(env: CompileEnvironment, blocks: set[int]) -> set[int]:
    return {
        item.block_id
        for item in env.config_spec.num_threads
        if env.canonical_block_id(item.block_id) in blocks
    }


def _query_first_loop_orders(
    env: CompileEnvironment, m_blocks: set[int]
) -> list[object] | None:
    """``loop_orders`` with the dot's M axis first in the order of each
    multi-axis loop that has it, the other loops as they are; None where no
    multi-axis loop has the M axis. For a loop over (batch-head, query tile)
    that is ``[1, 0]``."""
    spec = env.config_spec
    if not spec.supports_config_key("loop_orders"):
        return None
    overrides: dict[int, object] = {}
    for item in spec.loop_orders:
        axes = [
            axis
            for axis, block_id in enumerate(item.block_ids)
            if env.canonical_block_id(block_id) in m_blocks
        ]
        if len(item.block_ids) < 2 or len(axes) != 1:
            continue
        (query,) = axes
        overrides[item.block_id] = [
            query,
            *(axis for axis in range(len(item.block_ids)) if axis != query),
        ]
    if not overrides:
        return None
    return _seq_config_list(spec.loop_orders, overrides)


class CuteDotRowReductionHeuristic(AutotunerHeuristic):
    """``num_threads = 1`` on the dot N axis a row reduction consumes, with
    the dot's M axis in-thread too where that is a seed.

    The first seed is also the autotune-off default; a later promoted
    heuristic (the flash family, a collective GEMM) still overrides it, since
    the loader takes the last promotion.

    The seed with the M axis is the structure the tuner settles on for the
    masked attention kernels of attention-gym that the flash family does not
    own (sandwich, sigmoid-act, dilated-sw and global-sw at 8 x 16 heads,
    4096 x 4096, head_dim 128, bfloat16, on a B200; their loop nest is
    batch-head, query tile, key tile): the key tile and the query tile
    in-thread, the query's axis first in the order of the loop that has it,
    and the ``opt2`` compiler pipeline. Read beside the tuned config, the key
    tile in-thread alone is 2.0-4.0x slower and this seed 1.00-1.01x. Parts
    of it do not get there: the loop order alone reads 1.3-2.5x, the order
    with the query tile in-thread 1.1-1.8x, ``opt2`` alone 1.7-4.4x. It is
    planted where the M axis has a ``num_threads`` slot and is one axis of a
    multi-axis loop. On Blackwell (``QUERY_FIRST_TARGETS``; measured on a
    B200) it is the first seed and the key tile in-thread alone the second;
    on the other targets it is the second. Where it is not planted, the key
    tile in-thread alone is the only seed.
    """

    # Where the seed with the query tile in-thread leads, and so is the
    # default: the Blackwell parts, as the other promoting CuTe heuristics
    # fence them. Its readings are from a B200 (sm100).
    QUERY_FIRST_TARGETS: ClassVar[tuple[HardwareTarget, ...]] = (
        ("cuda", "sm100"),
        ("cuda", "sm103"),
    )

    name = "cute_dot_row_reduction"
    backend = "cute"
    priority = 0
    promote_seed_to_default = True

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.get_seed_config(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config] | None:
        blocks = _row_reduced_dot_blocks(env, device_ir)
        if blocks is None:
            return None
        n_blocks, m_blocks = blocks
        spec = env.config_spec
        key_slots = _thread_slots(env, n_blocks)
        if not key_slots:
            return None
        key_in_thread = Config.from_dict(
            {
                "num_threads": _seq_config_list(
                    spec.num_threads, dict.fromkeys(key_slots, 1)
                )
            }
        )
        query_slots = _thread_slots(env, m_blocks)
        orders = _query_first_loop_orders(env, m_blocks)
        if (
            not query_slots
            or orders is None
            or not spec.supports_config_key(CUTE_COMPILER_PIPELINE_KEY)
        ):
            return [key_in_thread]
        query_in_thread = Config.from_dict(
            {
                "num_threads": _seq_config_list(
                    spec.num_threads, dict.fromkeys(key_slots | query_slots, 1)
                ),
                "loop_orders": orders,
                CUTE_COMPILER_PIPELINE_KEY: "opt2",
            }
        )
        if matches_hardware(env, cls.QUERY_FIRST_TARGETS):
            return [query_in_thread, key_in_thread]
        return [key_in_thread, query_in_thread]
