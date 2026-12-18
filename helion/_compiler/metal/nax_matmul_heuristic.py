"""The Metal autotuner's seed for a large K-loop matmul on the M5's 16x16 atom.

On the M5 a fragment run takes ``matmul2d``'s 16x16x32 op on cooperative
tensors that each lane fills from its registers (``fragment_mma``), the form
MLX's M5 GEMM (``steel_gemm_fused_nax``) takes.  MLX gives each SIMD group a
32 x 32 tile of the output, four 16 x 16 accumulator blocks over 32-deep K
steps, and walks the output's column tiles fastest.  The fragment lowering
reaches that tile with a 128-row block split over four SIMD groups
(``metal_fragment_row_split``), a 32-column block and a 32-deep K block.
The search's own fragment seeds (``search_surface``) run 16-row groups or
staged tiles in the default loop order, and its neighbours step one block
at a time, so a quick search rarely reaches the tile.

The seed is that tile, for a kernel whose matmuls (one, or several over the
same blocks) all lower on fragments with the 16x16 atom
(``MetalKernelFacts.fragment_nax``), whose row block SIMD groups can split
(``fragment_row_block``) and whose rows and columns both reach
:data:`MIN_EXTENT`.  Its loop order moves the loop over the output's columns
(``fragment_column_loops``) one place earlier, ahead of the loop it is nested
in: program ids then run over the columns before the rows of the tile around
them, as in MLX, while a dim outside both (a grouped GEMM's group) keeps
running first, which on a grouped GEMM keeps one row tile of each group in
flight over the same columns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..autotuner_heuristics.registry import AutotunerHeuristic
from .block_seeds import block_seeds
from .search_surface import METAL_FRAGMENT_ROW_SPLIT
from .search_surface import METAL_MATMUL
from .search_surface import fits_row_split
from .search_surface import kernel_facts
from .search_surface import parts_unseeded

if TYPE_CHECKING:
    from ...autotuner.config_spec import ConfigSpec
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

#: ``(rows, columns, K)`` of the seed's blocks, and the SIMD groups its rows
#: split over: 32 x 32 of the output per SIMD group.
TILE = (128, 32, 32)
ROW_SPLIT = 4
#: Fewest rows and columns a seeded matmul has, as for MPP's seeds
#: (``mpp_matmul_heuristic.MIN_EXTENT``).
MIN_EXTENT = 256


def columns_ahead(
    config_spec: ConfigSpec, loops: frozenset[int]
) -> list[list[int]] | None:
    """The default ``loop_orders`` with the first of ``loops`` a searched
    loop order holds moved one place earlier, ahead of the dim it is nested
    in: program ids then run over the output's column tiles before the row
    tiles of the loop around them.  None when no searched loop order holds
    one, or when it already runs first."""
    orders = [[*range(len(item.block_ids))] for item in config_spec.loop_orders]
    for order, item in zip(orders, config_spec.loop_orders, strict=True):
        dims = [i for i, b in enumerate(item.block_ids) if b in loops]
        if dims:
            if dims[0] == 0:
                return None
            at = dims[0]
            order[at - 1], order[at] = order[at], order[at - 1]
            return orders
    return None


class MetalNaxMatmulHeuristic(AutotunerHeuristic):
    name = "metal_nax_matmul"
    backend = "metal"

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
        facts = kernel_facts(spec)
        blocks = set(facts.fragment_blocks)
        if not facts.fragment_nax or len(blocks) != 1:
            return []
        if len(facts.fragment_blocks) != len(spec.matmul_facts):
            return []
        # A K held as parts past 32 rows: MPP's tiles serve it
        # (search_surface.parts_unseeded).
        if parts_unseeded(spec):
            return []
        ((m, n, k),) = blocks
        tunable = set(spec.block_sizes.valid_block_ids())
        if not {m, n, k} <= tunable or facts.fragment_row_block != m:
            return []
        rows, columns, k_block = TILE
        if not fits_row_split(facts, rows, ROW_SPLIT):
            return []
        fact = spec.matmul_facts[0]
        lookup = spec.block_sizes.block_id_lookup
        rows_extent = fact.static_m or lookup(m).size_hint
        columns_extent = fact.static_n or lookup(n).size_hint
        if min(rows_extent, columns_extent) < MIN_EXTENT:
            return []
        keys: dict[str, object] = {
            METAL_MATMUL: "fragment",
            METAL_FRAGMENT_ROW_SPLIT: ROW_SPLIT,
            "num_warps": 1,
        }
        orders = columns_ahead(spec, facts.fragment_column_loops)
        if orders is not None:
            keys["loop_orders"] = orders
        return block_seeds(spec, [({m: rows, n: columns, k: k_block}, keys)])
