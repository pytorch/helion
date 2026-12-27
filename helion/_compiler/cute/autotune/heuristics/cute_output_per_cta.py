"""One output of a product per CTA, whose threads split K."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from ....._utils import next_power_of_2
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ....inductor_lowering import ReductionLowering
from ...cute_mma_dag import MMA_DAG_KEY
from ...cute_mma_dag import MMA_DAG_OFF
from ...pdl_release import DEFAULT_RESIDENT_THREADS_PER_SM
from ...pdl_release import MAX_RESIDENT_CTAS_PER_SM
from .cute import _cute_static_block_extent
from .cute import _seq_config_list

if TYPE_CHECKING:
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


def _computes_with_tile_sizes(
    env: CompileEnvironment, device_ir: DeviceIR, blocks: set[int]
) -> bool:
    """Whether a value has the size of a tile in an expression. A rotary
    embedding splits the columns of its tile into pairs:

        even, odd = hl.split(tile_n.index.view(tile_n.block_size // 2, 2))

    A tile of one column has none, and the kernel would not compile."""
    symbols = {env.block_sizes[block].symbol() for block in blocks}
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            value = node.meta.get("val")
            for size in value.shape if isinstance(value, torch.Tensor) else (value,):
                if isinstance(size, torch.SymInt):
                    expr = size._sympy_()
                    if expr not in symbols and expr.free_symbols & symbols:
                        return True
    return False


def _sums_beside_products(device_ir: DeviceIR) -> bool:
    """Whether the K loop also reduces what no MMA does. This one computes the
    weight of its second product and stores it for another kernel:

        acc = torch.addmm(acc, tmp0, tmp1)
        out1[tile_y, tile_r, tile_x] = tmp4
        acc1 = acc1 + torch.sum(tmp0[:, :, None] * tmp4, -2)

    No lane loop can fold acc1 over the threads that split K, and the kernel
    would not compile (``fold_lane_reductions``)."""
    return any(
        isinstance(node.meta.get("lowering"), ReductionLowering)
        for info in device_ir.graphs
        if info.graph_id not in device_ir.root_ids
        for node in info.graph.nodes
    )


class CuteOutputPerCtaHeuristic(AutotunerHeuristic):
    """Few outputs of a product, each a dot product of its own CTA.

    For y = x @ w.T over K = 1008 in BF16, the CTA of y[2, 5] runs

        for r in range(8):
            acc = acc + x[2, 8 * thread + r] * w[5, 8 * thread + r]

    and adds up acc over its 128 threads. It reads one row of x and one of w,
    where a 16 x 16 tile of the warp MMA pulls 16 of each through one CTA. A
    long K is worth the many CTAs. Linear layers on a GB300, us:

        M x N x K         output   warp MMA   one thread per output
        16 x 64 x 256       1.68       1.73                   20.0
        32 x 64 x 256       2.02       1.86
        32 x 64 x 768       2.27       2.50
        16 x 64 x 1008      2.25       3.13                   47.3
        16 x 16 x 4096      2.42      10.45                  294.3
        60 x 100 x 1008     4.73       3.24                   52.5   two waves
        16 x 64 x 1008      2.13          -                   77.9   FP32
        40 x 64 x 300        2.3        4.9                   32.4

    Rows of 300 elements are 600 bytes apart, no multiple of 16. The warp MMA
    then loads two elements at a time and not packets of 16 bytes.

    The lines of a w stored [K, N] lie along N. There a CTA takes as many
    columns as leave one CTA for each SM, up to eight, on up to 1024 threads:

        M x N x K         columns     time   warp MMA   one output per CTA
        15 x 4 x 6192           1     3.53      10.87
        16 x 16 x 4096          2     3.86      10.30                 4.53
        16 x 100 x 2048         8     4.75      18.20                 9.80
        16 x 64 x 1008          8     2.64          -                 5.49   FP32
    """

    name = "cute_output_per_cta"
    backend = "cute"
    # Last: the default of the MMA DAG (5) would replace one ahead of it.
    priority = 118
    promote_seed_to_default = True
    PROMOTE_TARGETS = (("cuda", "sm100"), ("cuda", "sm103"))
    CACHE_SPECIALIZATION_FACTS = frozenset({"input_tensor_metadata", "config_num_sm"})
    DTYPES = (torch.bfloat16, torch.float16, torch.float32)

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return cls.get_seed_config(env, device_ir) is not None

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        spec = env.config_spec
        # (several products of one K loop share the CTA of their outputs)
        axes = {(f.m_block_id, f.n_block_id, f.k_block_id) for f in spec.matmul_facts}
        grid = spec.kernel_grid_fact
        if (
            len(axes) != 1
            or grid is None
            or len(grid.roots) != 1
            or spec.tcgen05.search_enabled
        ):
            return None
        ((m_id, n_id, k_id),) = axes
        root = set(grid.roots[0].block_ids)
        blocks = {item.block_id for item in spec.block_sizes}
        if (
            any(
                dtype not in cls.DTYPES
                for fact in spec.matmul_facts
                for dtype in (fact.lhs_dtype, fact.rhs_dtype)
            )
            or k_id is None
            or not {m_id, n_id} <= root
            # K is the one loop inside the tiles.
            or k_id in root
            or blocks != root | {k_id}
            or set(spec.num_threads.valid_block_ids()) != blocks
            or set(spec.cute_vector_widths.valid_block_ids()) != blocks
            or _computes_with_tile_sizes(env, device_ir, root)
            or _sums_beside_products(device_ir)
        ):
            return None
        extents = [_cute_static_block_extent(env, block) for block in root]
        k = _cute_static_block_extent(env, k_id)
        if k is None or None in extents:
            return None
        # A thread takes one packet of each row: 16 bytes, or what the
        # distance between rows is a multiple of.
        elements, aligned = 8, True
        across: set[int | None] = set()
        for load in spec.memory_op_facts:
            strides = dict(
                zip(load.subscript_block_ids, load.subscript_strides, strict=True)
            )
            if load.kind != "load" or k_id not in strides:
                continue
            if load.dtype is None:
                return None
            depth = strides.pop(k_id)
            if depth == 0:
                return None
            if depth != 1:
                # w[K, N] has its lines along N, not along K.
                across.add(next((b for b, s in strides.items() if s == 1), None))
                continue
            pitch = math.gcd(16, *(s * load.dtype.itemsize for s in strides.values()))
            elements = min(elements, max(1, pitch // load.dtype.itemsize))
            aligned = aligned and pitch == 16
        outputs = math.prod(size for size in extents if size is not None)
        block_k = next_power_of_2(k)
        warp_mma = spec.cute_mma_dag_facts is not None
        tiles = dict.fromkeys(root, 1)
        if across:
            (column,) = across if len(across) == 1 else (None,)
            if column is None or column not in root:
                return None
            width = _cute_static_block_extent(env, column)
            if width is None or outputs > MAX_RESIDENT_CTAS_PER_SM * spec.num_sm:
                return None
            columns = min(
                8, next_power_of_2(width), next_power_of_2(-(-outputs // spec.num_sm))
            )
            elements = min(elements, 8 if columns > 1 else 4)
            # Rows 4780 bytes apart are loaded one element at a time. A thread
            # takes four then: x[2, 1195] @ w[1195, 1498] in FP32 runs 39 us,
            # and 1332 us with a thread for each element.
            run = elements if elements > 1 else 4
            threads = min(1024 // columns, next_power_of_2(-(-k // run)))
            ctas = outputs // width * -(-width // columns)
            # The warp MMA is as fast up to K = 1024, and over a second wave.
            wave = DEFAULT_RESIDENT_THREADS_PER_SM // (columns * threads) * spec.num_sm
            if threads < 32 or (
                warp_mma and (ctas > wave or (columns > 1 and k <= 1024))
            ):
                return None
            tiles[column] = columns
            return cls._config(env, tiles, k_id, threads, run * threads, elements)
        # (two elements or more: a K loop over single ones is five times slower)
        threads = max(32, next_power_of_2(-(-k // elements)))
        threads = min(threads, 256, block_k // 2)
        if threads < 32:
            return None
        ctas = MAX_RESIDENT_CTAS_PER_SM
        if warp_mma:
            # The warp MMA takes over where the CTAs of a short K, or a second
            # wave of them, cost more than the rows they save.
            if k <= 256:
                ctas = 10
            elif aligned:
                ctas = min(16, DEFAULT_RESIDENT_THREADS_PER_SM // threads)
        if outputs > ctas * spec.num_sm:
            return None
        # Elsewhere one wave of fewer threads is still faster.
        room = DEFAULT_RESIDENT_THREADS_PER_SM * spec.num_sm // outputs
        threads = min(threads, 1 << (room.bit_length() - 1))
        block_k = min(block_k, 64 * threads)
        packet = min(elements, block_k // threads)
        return cls._config(env, tiles, k_id, threads, block_k, packet)

    @classmethod
    def _config(
        cls,
        env: CompileEnvironment,
        tiles: dict[int, int],
        k_id: int,
        threads: int,
        block_k: int,
        packet: int,
    ) -> Config:
        """A thread for each output of the tile and each of its parts of K."""
        spec = env.config_spec
        config: dict[str, object] = {
            "block_sizes": _seq_config_list(spec.block_sizes, tiles | {k_id: block_k}),
            "num_threads": _seq_config_list(spec.num_threads, tiles | {k_id: threads}),
            "cute_vector_widths": _seq_config_list(
                spec.cute_vector_widths, {k_id: packet}
            ),
        }
        if spec.supports_config_key(MMA_DAG_KEY):
            config[MMA_DAG_KEY] = MMA_DAG_OFF
        return Config.from_dict(config)


__all__ = ["CuteOutputPerCtaHeuristic"]
