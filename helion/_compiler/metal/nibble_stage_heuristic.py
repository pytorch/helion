"""The Metal autotuner's seeds for an int8 x 4-bit MPP matmul.

An MPP op whose rhs is the 4-bit view of signed codes beside an int8 lhs
(``MetalKernelFacts.nibble_matmuls``) reads the view in place by default.
``metal_mpp_stage_nibbles=3`` stages the codes as int8 in a threadgroup tile
instead, which each SIMD group's own 16-row op steps over, its activation
gathered in registers (``mpp_matmul.steps_nibbles``), and with
``metal_mpp_stage_buffers=2`` the threads stage each K tile's halves into two
tiles from registers read during the previous half.

Each seed takes that form over one of :data:`TILES`, the K block left as the
kernel's (the quantization group's, a fixed ``block_size``), and one more
over the first tile dispatches its threadgroups with the N tiles along the
grid's x, each as one row of threads (``pid_type="xyz"``, ``loop_orders``
putting N first, ``metal_flat_threadgroup``): a kernel whose
matmuls all have such an operand, over one set of blocks, gets the seeds
where the matmul's rows (its M extent at this binding) reach
:data:`MIN_ROWS`; the seeds depend on the binding's shapes
(``input_tensor_metadata``).  The default config keeps the view: on the M5
Max the form ran faster than the view's default tiles at 128 rows on three
of MG1.5's four W4A8 linears and as fast on the fourth, so no rule picks it
yet, and the search draws the key with its other values.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from ..autotuner_heuristics.registry import AutotunerHeuristic
from ..autotuner_heuristics.registry import CompilerHeuristicSpecializationFact
from ._constants import MAX_THREADGROUP_MEMORY_BYTES
from ._constants import NIBBLE_PAD
from .block_seeds import block_seeds
from .search_surface import METAL_FLAT_THREADGROUP
from .search_surface import METAL_MPP_STAGE_BUFFERS
from .search_surface import METAL_MPP_STAGE_NIBBLES
from .search_surface import STEP_HALF
from .search_surface import kernel_facts

if TYPE_CHECKING:
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

#: ``(rows, columns, num_warps)`` of each seed: 16 rows per SIMD group, each
#: SIMD group's op stepping over the one staged tile; the two tiles timed
#: fastest at 128 rows on the M5 Max.
TILES = ((64, 64, 4), (128, 64, 8))
#: Fewest rows (M) a matmul has for the heuristic to fire: the first seed's
#: rows, so that its tile spans four SIMD groups of 16 rows that share the
#: staged codes.
MIN_ROWS = 64
#: Most threadgroup memory a seed's staged tiles take, leaving the rest to
#: the kernel's other tiles (a fold's row scales, the epilogue's staged
#: operands).
MAX_STAGE_BYTES = MAX_THREADGROUP_MEMORY_BYTES * 3 // 4


class MetalNibbleStageHeuristic(AutotunerHeuristic):
    name = "metal_mpp_stage_nibbles"
    backend = "metal"
    promote_seed_to_default = False
    CACHE_SPECIALIZATION_FACTS: ClassVar[
        frozenset[CompilerHeuristicSpecializationFact]
    ] = frozenset({"input_tensor_metadata"})

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return bool(cls.get_seed_configs(env, device_ir))

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        spec = env.config_spec
        matmuls = kernel_facts(spec).nibble_matmuls
        # Every matmul stages its codes over the same blocks (one, or a fused
        # gate and up projection's two), so one tile shape serves them all
        # and a seed sets one set of block sizes.
        if len(set(matmuls)) != 1 or len(matmuls) != len(spec.matmul_facts):
            return []
        ((m, n, k),) = set(matmuls)
        tunable = set(spec.block_sizes.valid_block_ids())
        if not {m, n} <= tunable:
            return []
        rows = spec.block_sizes.block_id_lookup(m).size_hint
        columns = spec.block_sizes.block_id_lookup(n).size_hint
        if rows < MIN_ROWS or columns < min(c for _, c, _ in TILES):
            return []
        codes = env.block_sizes[k].from_config(spec.default_config())
        if not isinstance(codes, int) or codes % STEP_HALF:
            return []
        tiles: list[tuple[dict[int, int], dict[str, object]]] = [
            (
                {m: tile_m, n: tile_n},
                {
                    "num_warps": warps,
                    METAL_MPP_STAGE_NIBBLES: 3,
                    METAL_MPP_STAGE_BUFFERS: 2,
                },
            )
            for tile_m, tile_n, warps in TILES
            # Two tiles per matmul, each half a K tile's codes per column and
            # its pad (a fused gate and up projection stages four tiles).
            if len(matmuls) * 2 * tile_n * (STEP_HALF + NIBBLE_PAD) <= MAX_STAGE_BYTES
        ]
        # The first tile once more with its N tiles along the grid's x, each
        # threadgroup one row of threads: on the M5 Max 1.08x the first seed
        # at MG1.5's qkv projection at 128 rows, 0.98-1.0x on its others.
        orders = [[*range(len(item.block_ids))] for item in spec.loop_orders]
        loop = next(
            (i for i, item in enumerate(spec.loop_orders) if item.block_ids == [m, n]),
            None,
        )
        if tiles and loop is not None and "xyz" in spec.allowed_pid_types:
            orders[loop] = [1, 0]
            blocks, keys = tiles[0]
            tiles.append(
                (
                    blocks,
                    {
                        **keys,
                        "pid_type": "xyz",
                        "loop_orders": orders,
                        METAL_FLAT_THREADGROUP: True,
                    },
                )
            )
        return block_seeds(spec, tiles)
