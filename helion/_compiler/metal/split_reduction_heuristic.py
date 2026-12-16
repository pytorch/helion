"""The Metal autotuner's seeds for a few-row grid over a K pass that its
threads split and reduce after the loop.

A matrix-vector product written as a reduction (``acc[m, n, k_chunk] +=
x * w`` over a K loop, then ``acc.sum(-1)`` after it) has two grid tiles,
a few rows ``M`` of x and ``N`` output columns, and a pass block that cuts
K into chunks.  Every row of x reads every weight, so each tile of fewer
than ``M`` rows reads the whole weight matrix again: at 4 rows a 1-row tile
streams the weights 4 times.  The search's neighbours step one block or one
thread count at a time from the default, through layouts that read the
weights several times or leave the pass block on too few threads, and a
full search on an M4 Max settled on 1-row tiles at 0.37 ms for a 4-row,
6656 x 19968 4-bit matmul that runs in 0.19 ms (85% of DRAM bandwidth)
when every weight is read once.

Each seed puts the row block over all ``M`` rows, the pass block on one
SIMD group of 32 threads (whose reduction after the loop is a barrier-free
``simd_*`` collective) and 4 or 2 output columns per thread.  A thread
walks its rows and columns one after another around the K loop, so each
(row, column) pair runs a K pass of its own and re-reads its column's
weights; with every row in the threadgroup those re-reads come from cache,
and each weight comes from memory once instead of once per row tile.  On
the M4 Max at 4 rows, over the 4-, 5- and 6-bit matmuls of a 30B model's
verify step (``N x K`` from 256 x 6656 to 202048 x 6656), the 4-column
seed ran within 3% of the best of earlier tuned configs and a hand-written
kernel on every shape above 16 MB, the 2-column one on the 6-bit ones.

At 1 and 2 rows K seeds join them: one output column per threadgroup and
the pass block on 256, 128 or 64 threads (8, 4 or 2 SIMD groups, at most
the pass block's size rounded up to a power of two), their partials
combined after the loop.  Their K loop's last step leaves the threads past
K idle, behind one branch (``masked_branch``).  At 1 row the 256-thread
seed ran 3-6% faster than the earlier tuned configs on the four large 4-,
5- and 6-bit shapes (6656 x 19968 4-bit: 177 µs against 187); at 2 rows it
was faster on the two 6656 x 19968 shapes and slower on the two with K =
6656; at 4 rows it was slower on all four.  So the K seeds lead at 1 row
and come last at 2.  The smaller threadgroups walk a pass in more steps,
and more of them fit a GPU core at once: q6k_matmul's one-row mat-vec at
1 x 4096 x 14336 on an M5 Max, a pass of 224 chunks, ran 65.3-67.3 µs on
64 threads, 67.2-67.8 on 128 and 70.7 on 256 (the best picks of quick
tunes), and quick searches seeded with 256 threads alone ended at
67.5-73.4.  The 128- and 64-thread seeds are unmeasured at 2 rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch._inductor.runtime.runtime_utils import next_power_of_2

from ...runtime.config import Config
from ..autotuner_heuristics.registry import AutotunerHeuristic
from ._constants import SIMD_WIDTH
from .backend import blocks_reduced_after_loop

if TYPE_CHECKING:
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

#: Most rows the row block covers whole, a K pass per row and column on
#: each thread: past them the grid has rows enough to fill the GPU without
#: reading each weight once, and the other seeds apply.  Measured at 4 rows;
#: up to here the seed is one candidate the search times.
MAX_ROWS = 32
#: Output columns per thread.
COLUMNS = (4, 2)
#: The K seeds' threads along the pass block: 8, 4 and 2 SIMD groups.
K_THREADS = (256, 128, 64)
#: Most rows the K seeds take.
K_ROWS = 2


class MetalSplitReductionHeuristic(AutotunerHeuristic):
    name = "metal_split_reduction"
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
        # ``device_ir`` imports ``helion.Config``, not yet defined when
        # ``runtime.kernel`` imports the heuristic registry.
        from ..device_ir import ForLoopGraphInfo

        spec = env.config_spec
        if spec.matmul_facts or spec.reduction_loops:
            return []
        loops = [i for i in device_ir.graphs if isinstance(i, ForLoopGraphInfo)]
        if len(loops) != 1 or len(loops[0].block_ids) != 1:
            return []
        (pass_block,) = loops[0].block_ids
        if len(device_ir.grid_block_ids) != 1 or len(device_ir.grid_block_ids[0]) != 2:
            return []
        grid = device_ir.grid_block_ids[0]
        blocks = {item.block_id: item for item in spec.block_sizes}
        if set(blocks) != {pass_block, *grid}:
            return []
        if set(spec.num_threads.valid_block_ids()) != set(blocks):
            return []
        if pass_block not in blocks_reduced_after_loop(device_ir):
            return []
        small = [b for b in grid if blocks[b].size_hint <= MAX_ROWS]
        if len(small) != 1:
            return []
        (rows_block,) = small
        (cols_block,) = (b for b in grid if b != rows_block)
        fragments = {b: blocks[b]._fragment(spec) for b in blocks}
        rows = next_power_of_2(blocks[rows_block].size_hint)
        # (pass block = its threads, output columns) of each seed.
        layouts = [(SIMD_WIDTH, columns) for columns in COLUMNS]
        if rows <= K_ROWS:
            pass_threads = next_power_of_2(blocks[pass_block].size_hint)
            ks: list[tuple[int, int]] = []
            for threads in K_THREADS:
                k = (min(threads, pass_threads), 1)
                if k not in ks:
                    ks.append(k)
            if rows == 1:
                layouts[:0] = ks
            else:
                layouts.extend(ks)
        seeds: list[Config] = []
        for threads, columns in layouts:
            chosen = {pass_block: threads, rows_block: rows, cols_block: columns}
            if not all(
                fragments[b].low <= size <= fragments[b].high
                for b, size in chosen.items()
            ):
                continue
            seeds.append(
                Config(
                    block_sizes=[chosen[i.block_id] for i in spec.block_sizes],
                    num_threads=[
                        threads if i.block_id == pass_block else 1
                        for i in spec.num_threads
                    ],
                    num_warps=max(1, threads // SIMD_WIDTH),
                )
            )
        return seeds
