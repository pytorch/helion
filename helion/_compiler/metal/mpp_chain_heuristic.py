"""The Metal autotuner's seeds for attention's chained matmuls on MPP.

An attention kernel's two matmuls chain through its key loop: the scores
``q @ k^T`` take the loop's block as their columns, ``p @ v`` takes it as
its K, and both share the query rows; ``p`` is computed from the scores in
the loop, so MPP stages it per key tile beside ``v``'s tile, which it
reads from memory.  MPP's default config is a 16-row,
16-key tile at 4 SIMD groups, and the search's neighbours step one block or
``num_warps`` at a time from it; the fragment seeds (``search_surface``)
run one SIMD group, which an MPP config reached from them by changing
``metal_matmul`` keeps.  On the M5 Max a quick search of the benchmark's
flash-decoding partial (``gqa_attention_partial``, 64 query rows per KV
head over 32768 keys) stayed on fragments at 0.57 ms; the 64-row, 64-key
MPP tile at 8 SIMD groups runs it in 0.35 ms.

Each seed is one of :data:`TILES`, ``(rows, keys, num_warps)``, with the
rows and the keys each capped at the next power of two of their loop's
extent where it is static (a key loop whose bounds are known only at
runtime, a chunk of keys, keeps the tile) and kept within their block's
search range, ``num_warps`` scaled with the capped rows (each SIMD group
keeping its share of them) and raised to the SIMD groups an op tile over
128 wide needs (``mpp_matmul.WIDE_MIN_SIMDGROUPS``: a head dim over 128),
and, where the rows take several tiles, the rows' loop dim first, so
neighbouring threadgroups read the same key and value tiles.  A head dim
over 256, which no MPP op covers whole, or one unknown at bind gets no
seeds, and neither does a tile a block's search floor pushes past one op
or past a threadgroup's SIMD groups.  Measured on
the M5 Max (GPU time of the kernel):

- flash attention, 4 x 48 heads of 128 at 512 and 2048 tokens (bf16):
  32 x 128 at 4 SIMD groups 0.53 and 8.5 ms, against 0.65 and 10.1 ms on
  the fragment tiles a search picked and 0.57 and 8.8 ms for MLX;
- the decode partial at 64 rows over 8192 and 32768 keys: 64 x 64 at 8
  SIMD groups 0.080 and 0.35 ms, 32 x 128 at 4 0.094 and 0.36 ms;
- at 16 rows over the same keys: 16 x 64 at 2 SIMD groups, the fastest
  MPP tile of 12 within 2%.

A chain of at most 8 rows takes 8-row tiles instead (:data:`FEW_ROW_TILES`).
The decode partial at 4 rows ran, on 8-row tiles, over 1024 keys in four
chunks (32 threadgroups) fastest as 8 x 256 at 16 SIMD groups, 12.5 us
against 13.3 us on the best 16-row tile, and over 8192 and 32768 keys
(256 and 512 threadgroups) as 8 x 64 at 2 and 8 x 128 at 4, which tie the
16-row tiles.  Scaling a 16-row tile's SIMD groups down with its rows
would give 8-row tiles one SIMD group, 3x slower over 1024 keys.

Over 1024 keys in four chunks of 256 (32 threadgroups) the fastest tiles,
16 x 128 and 16 x 256 at 8 SIMD groups, are ones the search reaches from
MPP's default without a seed.  Seeding 16 x 256 there also had the search
pick it at 16 rows over 32768 keys, 3% slower than the fragment tile it
picks without the seed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import NamedTuple

from torch._inductor.runtime.runtime_utils import next_power_of_2

from ..autotuner_heuristics.registry import AutotunerHeuristic
from ._constants import MAX_THREADS_PER_THREADGROUP
from ._constants import SIMD_WIDTH
from .block_seeds import block_seeds
from .mpp_support import mpp_available
from .search_surface import METAL_MATMUL
from .search_surface import kernel_facts
from .search_surface import rows_fastest

if TYPE_CHECKING:
    from ...autotuner.config_spec import ConfigSpec
    from ...autotuner.config_spec import MatmulFact
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

#: ``(rows, keys, num_warps)`` of each seed, the most robust first.
TILES = ((32, 128, 4), (64, 64, 8), (16, 64, 2))
#: The seeds of a chain of at most 8 rows (a decode step's few query rows),
#: whose 8-row tile ``MetalBackend.min_dot_search_size`` admits.
FEW_ROW_TILES = ((8, 256, 16), (8, 128, 4), (8, 64, 2))


class Chain(NamedTuple):
    """The blocks and matmuls of an attention kernel's chain."""

    rows: int
    keys: int
    scores: MatmulFact
    values: MatmulFact


def find_chain(config_spec: ConfigSpec) -> Chain | None:
    """The chain of a kernel whose two matmuls are attention's: the scores
    take the keys' block as their columns over a whole K, the values take
    it as their K over whole columns, both over the same rows, each block
    tunable, and MPP stages the values' row-side operand per key tile (a
    value the loop computes, attention's probabilities) beside a value tile
    it reads from memory (``MetalKernelFacts.staged_matmuls``); else None."""
    facts = config_spec.matmul_facts
    if len(facts) != 2:
        return None
    tunable = set(config_spec.block_sizes.valid_block_ids())
    staged = kernel_facts(config_spec).staged_matmuls
    for scores, values in (facts, facts[::-1]):
        rows, keys = scores.m_block_id, scores.n_block_id
        if (
            rows is not None
            and keys is not None
            and {rows, keys} <= tunable
            and values.m_block_id == rows
            and values.k_block_id == keys
            and scores.k_block_id is None
            and values.n_block_id is None
            and any(n == rows and k == keys for _, n, k in staged)
        ):
            return Chain(rows, keys, scores, values)
    return None


class MetalMppChainHeuristic(AutotunerHeuristic):
    name = "metal_mpp_chain"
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
        # Imported here: mpp_matmul imports the compiler, which imports the
        # backends' heuristics as helion loads.
        from .mpp_matmul import MAX_OP_TILE
        from .mpp_matmul import WIDE_MIN_SIMDGROUPS
        from .mpp_matmul import WIDE_TILE

        spec = env.config_spec
        chain = find_chain(spec)
        if chain is None or not mpp_available(env.device):
            return []
        # The head dim is the scores' K and the values' N, whole in each op:
        # past one op's reach (``mpp_matmul._acc_expr``) no tile lowers.
        head, depth = chain.values.static_n, chain.scores.static_k
        if head is None or depth is None or head > WIDE_TILE or depth > MAX_OP_TILE[2]:
            return []

        def cap(block: int, tile: int) -> int:
            """``tile`` within ``block``'s search range, and within the next
            power of two of its loop's extent where that is static."""
            extent = env.block_sizes[block].size
            if isinstance(extent, int):
                tile = min(tile, next_power_of_2(extent))
            found = spec.block_sizes.block_id_lookup(block)._fragment(spec)
            return max(found.low, min(tile, found.high))

        # At most 8 rows, in an 8-row tile the rows' block takes.
        rows_extent = env.block_sizes[chain.rows].size
        few_rows = (
            isinstance(rows_extent, int)
            and next_power_of_2(rows_extent) <= FEW_ROW_TILES[0][0]
            and cap(chain.rows, FEW_ROW_TILES[0][0]) == FEW_ROW_TILES[0][0]
        )
        tiles = []
        for tile_rows, tile_keys, num_warps in FEW_ROW_TILES if few_rows else TILES:
            rows, keys = cap(chain.rows, tile_rows), cap(chain.keys, tile_keys)
            num_warps = max(1, num_warps * rows // tile_rows)
            if keys > MAX_OP_TILE[1] or head > MAX_OP_TILE[1]:
                num_warps = max(num_warps, WIDE_MIN_SIMDGROUPS)
            # A block floor past one op's reach (the rows the ops' M, the
            # keys the scores' N and the values' K) or past a threadgroup's
            # SIMD groups leaves a tile no MPP config lowers.
            if (
                rows > WIDE_TILE
                or keys > min(WIDE_TILE, MAX_OP_TILE[2])
                or num_warps * SIMD_WIDTH > MAX_THREADS_PER_THREADGROUP
            ):
                continue
            settings: dict[str, object] = {
                METAL_MATMUL: "mpp",
                "num_warps": num_warps,
            }
            extent = env.block_sizes[chain.rows].size
            if not isinstance(extent, int) or rows < extent:
                orders = rows_fastest(spec, chain.rows)
                if orders is not None:
                    settings["loop_orders"] = orders
            tiles.append(({chain.rows: rows, chain.keys: keys}, settings))
        return block_seeds(spec, tiles)
