"""The Metal autotuner's seeds for a few-row K-loop matmul on fragments.

A fragment run (``fragment_mma``) unrolls a K tile's 8-deep MMA steps, and
each lane computes its elements of a computed operand (a dequantized weight)
from loads over one run of K positions per tile, ``K block / 8`` long.  How
cheap that decode is turns on the run: a run of 16 positions holds a whole
number of words for every code width up to 8 bits (16 codes of 5 bits are 80
bits, five 16-bit words), so a lane's word offsets and shifts fold to
constants per step (``affine_fold``) and its loads are a few contiguous
words; shorter runs of 5- or 6-bit codes start at a different bit in each
lane, so every element shifts by a computed amount and reads two words.
The cost is not monotone in the K block: on an M4 Max, the 5-bit
202048 x 6656 matmul of a 30B model's output head at 8 rows ran 3.2 ms at a
32-wide K block, 3.6 ms at 64 and 2.1 ms at 128 (85% of DRAM bandwidth).
The search's neighbours step one block at a time from the default
``[16, 16, 16]``, and a full search settled on the 32-wide block; seeded
with these tiles it picks the 128-wide one.

Each seed takes the largest fragment K tile (``MAX_STEPS`` steps) the K
extent allows (and, for a K held as parts, also half of it), a row block of
16 (a Metal matmul block's default floor), a column block of 16 or 32, and, where
SIMD groups can split the K loop (``operand_elements.split_refusal``), 8 or
16 of them, capped at the largest power of two the K loop has tiles for: the
few threadgroups a few-row matmul's output columns make need the split to
fill the GPU. Six of that model's eight few-row matmul shapes tuned to a
128-wide K block at 16 or 32 columns and 8 or 16 SIMD groups at 8 rows.  A K
held as parts gets no seed at one row (``search_surface.parts_unseeded``),
which the scalar lowering's seeds serve better.

Up to 8 rows, each seed also has an MPP twin where MPP's register runs take
the matmul: the same tile, threads and K split on MPP, which builds the
computed operand in the op's own cooperative tensors and splits the K loop
over the twin's SIMD groups (``mpp_registers``).  That needs an operand a
lane can recompute, a K loop SIMD groups can split under MPP's plan, the
seeds' one-SIMD-group thread counts, and MPP on the device; at a K tile
under 32 an op over two computed operands has no register run's K step and
its twin stages them.  On an M5 Max
the Q6_K output head at one row (1 x 128256 x 4096) ran 836 us there against
952 us at the fragment seed's tile, which a quick search stayed at; at 8
rows Q6_K's tunes kept their fragment picks with the twins seeded, and no
twin was measured past 8.  A K held as parts gets none (MPP's register runs
refuse it).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch._inductor.runtime.runtime_utils import next_power_of_2

from ..._utils import prev_power_of_2
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ._constants import SIMD_WIDTH
from .block_seeds import block_seeds
from .mpp_support import mpp_available
from .search_surface import METAL_FRAGMENT_NATIVE_DTYPE
from .search_surface import METAL_MATMUL
from .search_surface import kernel_facts
from .search_surface import parts_unseeded

if TYPE_CHECKING:
    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

#: Most rows of x a seed is for: past them the matmul is not few-row, and
#: MPP's and the scalar lowerings' own seeds and defaults apply.
MAX_ROWS = 32
#: The row block: a Metal matmul block's default floor (``min_dot_size``).
ROW_BLOCK = 16
#: The column blocks the seeds try.
COLUMN_BLOCKS = (16, 32)
#: The SIMD groups a seed splits a K loop over, where it can split.
SPLITS = (8, 16)
#: Most rows of x the seeds' MPP twins are for: the rows they were measured
#: at.
MPP_TWIN_ROWS = 8


class MetalFragmentMatmulHeuristic(AutotunerHeuristic):
    name = "metal_fragment_matmul"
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
        # Imported here: fragment_mma imports the compiler, which imports the
        # backends' heuristics as helion loads.
        from .fragment_mma import MAX_STEPS

        spec = env.config_spec
        facts = kernel_facts(spec)
        blocks = set(facts.fragment_blocks)
        # One K-loop matmul (or several over the same blocks, as a fused gate
        # and up projection), all of the kernel's matmuls.
        if len(blocks) != 1:
            return []
        if len(facts.fragment_blocks) != len(spec.matmul_facts):
            return []
        ((m, n, k),) = blocks
        tunable = set(spec.block_sizes.valid_block_ids())
        if not {m, n} <= tunable:
            return []
        k_tunable = k in tunable
        specs = {b: spec.block_sizes.block_id_lookup(b) for b in (m, n)}
        if k_tunable:
            specs[k] = spec.block_sizes.block_id_lookup(k)
        rows_extent = specs[m].size_hint
        if rows_extent > MAX_ROWS:
            return []
        # A K held as parts at one row or past 32 (search_surface.
        # parts_unseeded).  On an M5 Max int4_gemm's 1-row cells tuned
        # 20-40% slower from fragment seeds than from the scalar lowering's
        # (24 vs 20 us at 1 x 8192 x 1280, 44 vs 31 us at 1 x 3584 x 8192),
        # and its 65536 x 8192 x 1280 cell 55% slower (46.7 ms) than a search
        # whose fragment seeds the compiler refused (30.1 ms): there the
        # search surface's fragment seeds ran seconds each of its budget.
        # At 2 to 32 rows the fragment runs win.
        if parts_unseeded(spec):
            return []
        # Tunable K blocks take at most MAX_STEPS 8-deep steps; fixed K blocks
        # (e.g. grouped quantization) allow up to step_depth * MAX_STEPS
        # (32-deep steps on 16x16 NAX, 8-deep on 8x8).
        factor = facts.fragment_k_factor
        keys: dict[str, object] = {METAL_MATMUL: "fragment"}
        if k_tunable:
            widest = prev_power_of_2(8 * MAX_STEPS // factor)
            k_tile = min(widest, next_power_of_2(specs[k].size_hint))
            if k_tile * factor % 8 or k_tile * factor > 8 * MAX_STEPS:
                return []
            k_tiles = [k_tile]
            # A K held as parts also gets half that tile: its elements decode
            # two positions per index of the block, and on an M5 Max int4_gemm's
            # fragment runs at 4 to 16 rows ran 62-64 us at a 32-wide packed K
            # block against 73-120 us at the 64-wide one, where a search seeded
            # only there stayed (4 x 8192 x 7168).
            half = k_tile // 2
            if factor > 1 and half and half * factor % 8 == 0:
                k_tiles.append(half)
            # K's block on one SIMD group's threads, M's and N's on one: a lane's
            # elements then lie at K positions affine in its thread, whose packed
            # words and shifts fold (``affine_fold``); left to the default thread
            # counts, the 5-bit head above ran 2.5 ms at the seed's tile, 2.1 ms
            # this way.
            threaded = set(spec.num_threads.valid_block_ids()) == {m, n, k}
            if threaded:
                keys["num_threads"] = [
                    SIMD_WIDTH if item.block_id == k else 1 for item in spec.num_threads
                ]
            base_tiles = [
                ({m: ROW_BLOCK, n: columns, k: tile}, {"num_warps": s, **keys})
                for tile in k_tiles
                for columns in COLUMN_BLOCKS
                for s in _splits(facts.fragment_splits, specs[k].size_hint, tile)
            ]
        else:
            # Fixed K block (e.g. grouped quantization with block_size=128/256):
            # validate step bounds and seed M/N tiles with 4 and 8 K-split warps.
            threaded = False
            fixed_k = env.block_sizes[k]
            if not isinstance(fixed_k.size, (int, torch.SymInt)):
                return []
            k_extent = env.size_hint(fixed_k.size)
            k_step = fixed_k.from_config_assert(env.config_spec.default_config())
            step_depth = 32 if facts.fragment_nax else 8
            if (
                not isinstance(k_step, int)
                or k_step <= 0
                or k_step * factor % step_depth != 0
                or k_step * factor > step_depth * MAX_STEPS
            ):
                return []
            base_tiles = [
                ({m: ROW_BLOCK, n: columns}, {"num_warps": s, **keys})
                for columns in COLUMN_BLOCKS
                for s in _splits(facts.fragment_splits, k_extent, k_step, (4, 8))
            ]
        tiles = list(base_tiles)
        if facts.fragment_native_dtype and not facts.fragment_nax:
            tiles += [
                (sizes, {**seed_keys, METAL_FRAGMENT_NATIVE_DTYPE: True})
                for sizes, seed_keys in base_tiles
            ]
        if (
            rows_extent <= MPP_TWIN_ROWS
            and factor == 1
            and threaded
            and facts.register_runs
            and facts.register_splits
            and mpp_available(env.device)
        ):
            tiles += [
                (sizes, {**seed_keys, METAL_MATMUL: "mpp"})
                for sizes, seed_keys in base_tiles
            ]
        return block_seeds(spec, tiles)


def _splits(
    splits: bool,
    extent: int,
    tile: int,
    choices: tuple[int, ...] = SPLITS,
) -> tuple[int, ...]:
    """The SIMD groups a seed splits a K loop of ``extent`` over at ``tile``
    (one where the loop can't split): ``choices`` (default :data:`SPLITS`),
    each capped at the largest power of two the loop has tiles for, since a
    SIMD group past the loop's tile count would idle and still pay the combine
    after it."""
    if not splits:
        return (1,)
    k_tiles = -(-extent // tile)
    cap = 1 << (k_tiles.bit_length() - 1)
    return tuple(sorted({min(s, cap) for s in choices}))
