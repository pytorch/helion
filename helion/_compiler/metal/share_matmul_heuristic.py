"""The Metal autotuner's seeds for a matmul over a K held as parts whose rhs
the SIMD groups splitting its rows can share, past 32 rows.

A K held as per-thread parts (int4_gemm's two 4-bit codes to a byte,
``fragment_k_factor``) gets no fragment seed past 32 rows
(``search_surface.parts_unseeded``): there each SIMD group's fragment run
decodes the weight for itself, where MPP's threadgroup tiles decode it once.
A shared rhs (``metal_fragment_share``, ``fragment_mma.can_share``) decodes
it once per threadgroup too, in the form of MLX's quantized matmul on the M5
(``qmm_t_nax_staged_impl``): each threadgroup takes a 64 x 64 tile of the
output, 16 rows to each of four SIMD groups (``metal_fragment_row_split``),
and builds each K tile of the weight once into one of two threadgroup tiles
that every SIMD group reads B from, the next tile's bytes loading before
this tile's MMAs (``range_num_stages=2``, ``fragment_mma.SharePipe``).  No
other seed sets those keys together, and a quick search, stepping one key at
a time, seldom reaches them.

The seeds are that tile over 64 of the op's K positions (a packed K block of
``64 / fragment_k_factor``), for a kernel of one matmul that lowers on
fragments with the 16x16 atom, whose rows the SIMD groups can split and
whose rhs they can share (``fragment_share_rows``) over at least
:data:`MIN_ROWS` rows.  Several shared runs would each take their own pair
of tiles, which two 64-column tiles' pairs overflow, and a K loop builds
only a lone shared run a tile ahead (``fragment_mma.prefetch_loads``).  The
seeds move the loop over the output's columns one place earlier
(``nax_matmul_heuristic.columns_ahead``), as in MLX, whose grid runs the
column tiles first: over a grid of rows and columns, the threadgroups in
flight then read one row tile of the activation.  At 65536 x 8192 x 1280
int4_gemm's shared tile ran 27.3 ms so against 37.9 in the default order
(MLX 0.32.5: 22.4).

Each tile is seeded built a K tile ahead and built at its own K tile:
``fragment_mma`` loads only a half view's vectors a tile ahead, so a bfloat
activation loads its next tile one element at a time, both tiles' elements
live across the MMAs, which at 64 columns spilled (126 registers a thread
and 112 bytes of spill): there int4_gemm at 65536 x 8192 x 1280 ran 23.5 ms
built at its own K tile against 25.4 built ahead (MLX: 23.5).  Where the
rows fit one row block there is also a 32-column twin, which holds half the
accumulators.  It reads the activation once per 32 columns, twice as often,
which costs little over one row block's activation and much over a tall
one's: at 16384 x 1024 x 8192 int4_gemm ran 8.4 ms at 32 columns, 5.0 at 64.

On an M5 Max (GPU time, quick tunes, the faster timing regime) int4_gemm's
tunes from the seeds built ahead alone ran 17%, 12% and 8% faster at 64 x
8192 x 7168, 4096 x 1024 x 8192 and 16384 x 1024 x 8192 than without seeds,
and at 65536 x 8192 x 1280 found a pick where without seeds the tune ran out
of its 570 s; with each tile also seeded at its own K tile, the four cells
ran 1.01-1.04x of MLX 0.32.5, the largest two up from 0.97x and 0.82x.  A K
held as one block keeps the search's own seeds, whose unshared fragment runs
serve it: qmm_affine4's quick tunes at 64 and 512 rows with the seeds built
ahead added ran 2-14% slower than without them.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ..autotuner_heuristics.registry import AutotunerHeuristic
from .block_seeds import block_seeds
from .nax_matmul_heuristic import columns_ahead
from .search_surface import METAL_FRAGMENT_ROW_SPLIT
from .search_surface import METAL_FRAGMENT_SHARE
from .search_surface import METAL_MATMUL
from .search_surface import fits_row_split
from .search_surface import kernel_facts
from .search_surface import parts_unseeded

if TYPE_CHECKING:
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

#: The SIMD groups the rows split over, 16 rows each, and the row block.
ROW_SPLIT = 4
ROWS = 16 * ROW_SPLIT
#: The seeds' column blocks: MLX's 64, and 32 for a matmul whose rows fit
#: one row block (the module docstring); their K tile in the op's K
#: positions.
COLUMNS = 64
FEW_ROW_COLUMNS = 32
K_TILE = 64
#: Each seed's ``range_num_stages``: its tile built a K tile ahead, MLX's
#: pipeline, and at its own K tile.
STAGES = (2, 0)
#: Fewest rows a seeded matmul has: one whole row block, past the 32 rows
#: up to which fragment seeds serve a K held as parts.
MIN_ROWS = ROWS


class MetalShareMatmulHeuristic(AutotunerHeuristic):
    name = "metal_share_matmul"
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
        # A K held as parts past 32 rows, where no other fragment seed
        # serves (the module docstring).
        if not parts_unseeded(spec):
            return []
        if not facts.fragment_nax or facts.fragment_share_rows is None:
            return []
        # One matmul: one shared run (the module docstring).
        if len(blocks) != 1 or len(facts.fragment_blocks) != 1:
            return []
        if len(spec.matmul_facts) != 1:
            return []
        ((m, n, k),) = blocks
        tunable = set(spec.block_sizes.valid_block_ids())
        row_block, rows_extent = facts.fragment_share_rows
        if not {m, n, k} <= tunable or row_block != m:
            return []
        # The SIMD groups must be able to split the rows (``fragment_mma.
        # row_split_refusal``), which sharing needs.
        if facts.fragment_row_block != m:
            return []
        if rows_extent is None:
            rows_extent = spec.block_sizes.block_id_lookup(m).size_hint
        if rows_extent < MIN_ROWS or not fits_row_split(facts, ROWS, ROW_SPLIT, True):
            return []
        slots = len(spec.range_num_stages)
        factor = facts.fragment_k_factor
        if not slots or K_TILE % factor:
            return []
        keys: dict[str, object] = {
            METAL_MATMUL: "fragment",
            METAL_FRAGMENT_ROW_SPLIT: ROW_SPLIT,
            METAL_FRAGMENT_SHARE: True,
            "num_warps": 1,
        }
        # MLX's grid order: the loop over the output's columns one place
        # earlier, the N tile's own loop (a computed rhs has no view of N
        # for ``fragment_column_loops`` to read).
        orders = columns_ahead(spec, facts.fragment_column_loops | {n})
        if orders is not None:
            keys["loop_orders"] = orders
        columns = [COLUMNS]
        if rows_extent <= ROWS:
            columns.append(FEW_ROW_COLUMNS)
        # Each tile built a K tile ahead and at its own K tile (the module
        # docstring).
        tiles = [
            (
                {m: ROWS, n: n_tile, k: K_TILE // factor},
                {**keys, "range_num_stages": [stages] * slots},
            )
            for n_tile in columns
            for stages in STAGES
        ]
        return block_seeds(spec, tiles)
