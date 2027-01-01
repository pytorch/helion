"""Launch-bound twins of the row seeds that hold a 16-bit row in registers.

A row seed under ``cute_reduction_reloads`` ``register`` or
``register_prefetch`` keeps its row, and with the prefetch the consumer's
side packets, in register fragments.  ptxas allocates a register per value
when nothing bounds it: 64 registers at 32 elements a thread with one side
packet per row packet, so four 256-thread CTAs per SM, although two 16-bit
values pack into one register.  Under a launch bound
(``cute_min_blocks_per_mp``) that caps a thread at ``PACKED_REGISTERS``
registers it packs them, nothing spills, and one more CTA is resident.

On GB300 (sm_103, 1200 W), RMSNorm bf16 ``[32768, 8192]`` per flushed call:
the 256-thread full-chunk seed 162.5 us; the same at five blocks per SM (48
registers) 155.7 us, level with the handwritten Quack kernel at its best
config (156.0 us); at six and seven blocks, which spill, 180 and 280 us.
A cold search reached the packed kernel only where another option happened
to move ptxas to 48 registers (155.2 us in one search, 157.3 us with another
structure in the next).  The count is no rule: at ``[32768, 4096]`` the
128-thread seed at eight blocks read 81.3 us and at ten 82.5 us.

``packed_register_row_seed_configs`` plants the twin of the last such seed
of each CTA size, for the first ``MAX_TWINS`` sizes whose bound asks for
more blocks than a register per value leaves and is a searched count.  Seeds
only, taken from the row seeds and appended after every other seed, the
ones derived from the whole list included (``postprocess_seed_configs``):
the seeds ahead of them stay as they were, and no derived seed takes a twin
for its parent.  A launch bound changes no value.
"""

from __future__ import annotations

from copy import deepcopy
import math
from typing import TYPE_CHECKING

from .....autotuner.config_fragment import EnumFragment
from .....exc import InvalidConfig
from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from .cute import CuteReductionTileHeuristic
from .cute import _seed_memory_op_facts
from .cute_launch_bounds import MIN_BLOCKS_KEY

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR

# Registers a thread of a twin is capped at: what a row of 32 16-bit elements
# and as many side values pack into with their temporaries (48 measured), and
# the cap of the pointwise launch-bound seeds
# (``cute_launch_bounds.POINTWISE_MIN_BLOCKS``: 40 warps per SM).
PACKED_REGISTERS = 48
# Registers of a thread that holds those values one to a register, where
# ptxas leaves it without a bound.
UNPACKED_REGISTERS = 64
# 16-bit values a thread of a twin holds at the most (two to a register,
# beside 16 registers of temporaries), and at the least: with fewer, a
# register per value already fits under the cap and the bound changes nothing.
MAX_PACKED_VALUES = 2 * (PACKED_REGISTERS - 16)
MIN_PACKED_VALUES = PACKED_REGISTERS - 16 + 1
# Registers of one SM: the blocks per SM a register count allows are
# ``SM_REGISTERS // (registers * threads)``.
SM_REGISTERS = 65536
# CTA sizes twinned (the smallest first).
MAX_TWINS = 2
_REGISTER_RELOADS = frozenset({"register", "register_prefetch"})


class CutePackedRegisterRowHeuristic(AutotunerHeuristic):
    """``packed_register_row_seed_configs``, appended after every other
    seed at the end of ``postprocess_seed_configs``; a seed family of that
    postprocessor, not an entry of the ranked registry."""

    name = "cute_packed_register_row"
    backend = "cute"


def _cta_threads(seed: Config) -> int | None:
    """The threads of a CTA of ``seed`` where it names one count per axis
    (a zero leaves an axis to the default: no size to bound)."""
    threads = seed.config.get("num_threads")
    if (
        not isinstance(threads, list)
        or not threads
        or any(type(count) is not int or count < 1 for count in threads)
    ):
        return None
    return math.prod(threads)


def _holds_row_in_registers(seed: Config) -> bool:
    reloads = seed.config.get("cute_reduction_reloads")
    return isinstance(reloads, list) and any(
        reload in _REGISTER_RELOADS for reload in reloads
    )


def _row_elements(env: CompileEnvironment, seed: Config) -> int | None:
    """The elements of the row a thread of ``seed`` holds: its one rolled
    chunk over the threads of the reduction's own axis (the threads of a
    row axis take rows, not elements).  ``None`` for any other reduction.
    A slice swept in several chunks would hold as many times this in its
    registers and is counted low here.  At the RMSNorm rows checked (2048
    to 16384 columns) the register rows of several chunks a slice name no
    CTA size, or a launch bound, and so get no twin."""
    spec = env.config_spec
    loops = seed.config.get("reduction_loops")
    blocks = spec.reduction_loops.valid_block_ids()
    if (
        not isinstance(loops, list)
        or len(loops) != 1
        or type(loops[0]) is not int
        or len(blocks) != 1
    ):
        return None
    counts = seed.config["num_threads"]
    assert isinstance(counts, list)
    threads = spec.num_threads.config_get(counts, blocks[0], 0)
    if type(threads) is not int or threads < 1:
        return None
    return -(-loops[0] // threads)


def packed_blocks(threads: int) -> int | None:
    """The blocks per SM that cap a ``threads``-thread CTA at
    ``PACKED_REGISTERS`` registers, ``None`` where a register per value
    already leaves as many (CTAs of 512 threads or more)."""
    blocks = SM_REGISTERS // (PACKED_REGISTERS * threads)
    if blocks <= SM_REGISTERS // (UNPACKED_REGISTERS * threads):
        return None
    return blocks


def packed_register_row_seed_configs(
    env: CompileEnvironment, device_ir: DeviceIR, configs: Sequence[Config]
) -> list[Config]:
    """Twins of the row seeds of ``configs`` that hold their row in
    registers (``_holds_row_in_registers``) and name no launch bound: the
    last such seed of each CTA size, under ``packed_blocks`` of that size,
    for the ``MAX_TWINS`` smallest sizes.

    No seeds unless the kernel is the row reduction
    ``CuteReductionTileHeuristic`` seeds, its search has the launch bound,
    every load of the seed's code reads a 16-bit tensor (wider values take a
    register each: the bound would spill them), and a thread holds between
    ``MIN_PACKED_VALUES`` and ``MAX_PACKED_VALUES`` of them, counting the
    elements of its row once per tensor the kernel loads: more would spill
    under the cap, and fewer fit under it one to a register.  A size whose
    count the search does not have, and a seed that does not normalize (the
    search repairs or skips it), get no twin.
    """
    spec = env.config_spec
    bound = spec._flat_fields().get(MIN_BLOCKS_KEY)
    if not isinstance(
        bound, EnumFragment
    ) or not CuteReductionTileHeuristic.is_eligible(env, device_ir):
        return []
    searched = bound.search_values() or ()
    carriers: dict[int, tuple[Config, int]] = {}
    for seed in configs:
        if seed.config.get(MIN_BLOCKS_KEY) or not _holds_row_in_registers(seed):
            continue
        threads = _cta_threads(seed)
        blocks = None if threads is None else packed_blocks(threads)
        elements = None if threads is None else _row_elements(env, seed)
        if (
            threads is None
            or blocks is None
            or elements is None
            or blocks not in searched
        ):
            continue
        try:
            normalized = spec.normalized_config(seed)
        except InvalidConfig:
            continue
        facts = _seed_memory_op_facts(device_ir, normalized)
        if facts is None:
            continue
        loads = [fact for fact in facts if fact.kind == "load"]
        if not loads or any(
            fact.dtype is None or fact.dtype.itemsize != 2 for fact in loads
        ):
            continue
        values = elements * len({fact.tensor_name for fact in loads})
        if not MIN_PACKED_VALUES <= values <= MAX_PACKED_VALUES:
            continue
        carriers[threads] = (seed, blocks)
    return [
        Config.from_dict(deepcopy(seed.config) | {MIN_BLOCKS_KEY: blocks})
        for _threads, (seed, blocks) in sorted(carriers.items())[:MAX_TWINS]
    ]
