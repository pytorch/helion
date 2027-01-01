"""The ``warp_mma`` matmul family: register-MMA GEMM tiles for tiny problems.

``cute_matmul_family="warp_mma"`` replaces the tcgen05 pipeline of a plain
dense GEMM (``acc = zeros; for k: acc = dot(A[m, k], B[k, n]); out[m, n] =
epilogue(acc)``) by the structure the Helion-Triton winner of the 256^3 fp8
GEMM uses: a CTA of ``cute_warp_mma_warps`` warps owns one ``bm x bn`` output
tile (16x8 .. 64x64), stages the whole K extent of its A and B tiles into
XOR-swizzled shared memory with ``cp.async`` packets issued at kernel entry
(one commit group per ``bk`` K chunk, all issued before the first wait; a
K ring instead under ``cute_warp_mma_stages``, below), and
runs ``ldmatrix`` + ``mma.sync.m16n8k16`` (fp16/bf16) or ``m16n8k32`` (e4m3)
with fp32 accumulators in a fixed K order; an M-contiguous A (the
``mat1.T @ grad_out`` GEMM of a matmul backward) and an N-contiguous B are
staged transposed and read with ``ldmatrix.trans``.  The epilogue chain the store
analysis admits (casts, pointwise ops, bias rows, residual tiles) runs on the
fp32 fragments in registers and the outputs are stored as 4- or 8-byte pairs.
No TMEM, no TMA descriptors, no mbarrier pipeline: the per-CTA chain is one
DRAM latency plus a few hundred nanoseconds.

``cute_warp_mma_stages`` turns the whole-K staging into a ring of that many
K chunks: the first ring's worth is issued at entry and each later chunk
into the slot of the chunk consumed before it, so the shared memory no
longer grows with K.  The ring is what a short GEMM needs (``M`` of one
16- or 32-row tile against a long K and a wide N, a skinny MLP projection):
the tcgen05 tile is at least 64 rows, so half or more of its A stage and
of its MMA is padding there, and its ring ends at the few stages that
padded tile leaves room for.  The Helion-Triton winners of those GEMMs are
this structure (16x32 two-warp tiles, a ``cp.async`` ring of 4 to 6 chunks
under ``evict_first``): linear 16x4096x4096 bf16 on GB300 reads 9.4 us on
a 12-chunk ring against Triton's 9.45 and the tcgen05 search's 10.7, the
plain GEMM at K=2048 6.48 against 6.50 and 8.60.  The operand packets take
the L2 cache policies of ``tcgen05_l2_policy_a`` / ``_b`` (hinted
``cp.async``, under the launcher's SASS check).

M need not be whole tiles, nor one whole 16-row atom, where A is
K-contiguous and read as loaded: the last M tile's rows past M issue no A
packets, read the last row of M in their per-row aux loads and store
nothing, so a decode GEMM of 8 rows runs one 16-row tile (the tcgen05 tile
is 64 rows) and 65 rows run their last row on a tile of its own.  An
M-contiguous A's packets hold eight rows of M each, so its M is whole
16-row atoms; its last tile may still be partial (80 rows on 64-row
tiles), with the packets past M left out whole.  A cast operand (register
loads) and the grouped row union keep whole tiles.

``cute_warp_mma_k_split`` puts that many warps on each warp's atoms: every
K chunk's ``mma.sync`` steps are dealt round-robin to them, and the partial
accumulators are summed through shared memory in front of the epilogue
(another order of the same fp32 adds).  A warp runs its steps one after
the other, so a long K on few atoms is bound by one warp's MMA rate where
the SMs have tensor cores to spare: e4m3 16x4096x4096 on GB300 (16x16
tiles on two warps, a 12-chunk ring) reads 8.0 us, of which its 128 e4m3
steps a warp take 4.0 alone (the same kernel without its packets: 6.07 us;
without its MMAs: 6.23; without either: 2.06; twice the CTAs without
packets, 1024 warps: 6.56), and 7.0 with the steps dealt to two warps an
atom (6.7 on a 16-chunk ring), against cuBLASLt's 7.3.  Four warps an atom
are 2048 warps on that grid and read no better than one (7.98 by a hand
edit), and independent accumulator chains in one warp do not help (8.19:
the rate is the warp's, not a dependency chain's).

``cute_warp_mma_aux_load="staged"`` moves the epilogue's aux operands (a
bias row, a residual tile) like the operands: ``cp.async`` packets into a
per-thread shared slot in the entry ring's last commit group, read back in
front of the epilogue, where ``entry`` (the default) loads them with global
loads at kernel entry.  A global load stalls its warp, and behind a stream
of operand packets the row can arrive long after the first K chunk: linear
16x4096x4096 bf16 on GB300 reads 9.46 us with the bias row loaded at entry
and 9.20 staged (hand edits of that kernel in one process: 9.52 at entry,
9.35 loaded in front of the epilogue, 9.23 staged, 9.22 with constants in
place of the row), while a latency-bound whole-K tile does not always win
the packets' few instructions back (256^3 + bias: 2.45 and 2.47 on 64x8
four-warp tiles, 2.45 and 2.41 on 16x16 one-warp tiles).

Measured in the campaign regime on B200 (device span, us; hand kernels of
this exact structure): fp8 256^3 e4m3 -> fp16 16x8 one-warp tiles 2.24 vs
cuBLAS 2.62 and the Helion-Triton winner 2.27 (tcgen05 64x16 one-CTA tile
2.51); fp16 256^3 + bias 64x8 four-warp tiles 2.64 vs cuBLAS 2.88 (tcgen05
2.85); bmm (4, 64, 128, 128) fp16 64x8 four-warp tiles 2.19 vs cuBLAS 2.66
(tcgen05 2.58).  The family loses once the problem stops being
latency-bound (fp16 512^3: 3.81 vs cuBLAS 3.49; 1024^3: 3-5x slower), so it
is admitted to the search only below ``WARP_MMA_MAX_MACS`` multiply-adds and
one 128x128 tile per SM, or for a short M or N (``WARP_MMA_SHORT_SIDE``), and
below ``WARP_MMA_MAX_K_STEPS`` mma steps along K; explicit configs outside that
region fail closed with the reason.

Fissioned kernels (``cute_materialize_transformed_operands``, e.g. the
bf16 x int16 example at (128, 256, 128)) are admitted: the family replaces the
device body of the region that holds the GEMM's root tile loop and K loop,
while the other regions (the operand materialization) stay separate launches
with their own lowering.  The admission therefore gates on the single matmul,
not on the kernel's graph count; ``_require_complete_root`` proves the GEMM's
own root complete at codegen.
"""

from __future__ import annotations

import ast
import dataclasses
import textwrap
from typing import TYPE_CHECKING

import torch

from ... import exc
from ..compile_environment import CompileEnvironment
from ..emitter_protocols import statements_adapter
from .cutedsl_compat import hinted_cp_async_available
from .state import cute_codegen_state
from .tcgen05.knobs import non_bool_int_knob
from .tcgen05_constants import TCGEN05_L2_POLICY_A_CONFIG_KEY
from .tcgen05_constants import TCGEN05_L2_POLICY_B_CONFIG_KEY
from .tcgen05_constants import TCGEN05_L2_POLICY_NONE

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from torch.fx.node import Node

    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST
    from .cute_epilogue import Tcgen05UnaryEpilogueChain
    from .cute_epilogue import _AuxiliaryTensorLoadExpr
    from .cute_epilogue import _LeafBindings
    from .cute_mma import _CuteMmaNode
    from .cute_mma import _MmaOperandAnalysis
    from .grouped_row_union import ArangeRows

WARP_MMA_FAMILY_KEY = "cute_matmul_family"
MATMUL_FAMILY_TCGEN05 = "tcgen05"
MATMUL_FAMILY_WARP_MMA = "warp_mma"
MATMUL_FAMILY_SIMT_GEMV = "simt_gemv"
MATMUL_FAMILIES: tuple[str, ...] = (
    MATMUL_FAMILY_TCGEN05,
    MATMUL_FAMILY_WARP_MMA,
    MATMUL_FAMILY_SIMT_GEMV,
)
WARP_MMA_WARPS_KEY = "cute_warp_mma_warps"
WARP_MMA_WARP_CHOICES: tuple[int, ...] = (1, 2, 4, 8)
WARP_MMA_DEFAULT_WARPS = 1
# Ring depth in K chunks of ``block_k``; 0 stages the whole K at kernel entry.
WARP_MMA_STAGES_KEY = "cute_warp_mma_stages"
WARP_MMA_STAGE_CHOICES: tuple[int, ...] = (0, 2, 3, 4, 6, 8, 12, 16)
WARP_MMA_DEFAULT_STAGES = 0
# How a tile's epilogue aux operands (a bias row, a residual tile) reach the
# fragments.  ``entry``: global loads at kernel entry.  ``staged``: each
# thread copies the words it reads into a shared slot of its own with
# ``cp.async`` packets in the entry ring's last commit group and reads them
# back in front of the epilogue.  A global load stalls its warp until the
# row arrives; under a stream of operand packets that can be long after the
# first K chunk has landed, and the launch ends with its slowest CTA.  The
# packets cost a few instructions more, which a latency-bound whole-K tile
# does not always win back: bf16 on GB300 behind a flushed L2, us per call,
# entry against staged: linear 16x4096x4096 (16x16 one-warp tiles, a
# 12-chunk ring) 9.46 and 9.20; 256^3 + bias on 64x8 four-warp tiles 2.45
# and 2.47, on 32x16 two-warp tiles 2.53 and 2.53, on 16x16 one-warp tiles
# 2.45 and 2.41.  So it is a choice of the search.
WARP_MMA_AUX_LOAD_KEY = "cute_warp_mma_aux_load"
WARP_MMA_AUX_LOAD_ENTRY = "entry"
WARP_MMA_AUX_LOAD_STAGED = "staged"
WARP_MMA_AUX_LOADS: tuple[str, ...] = (
    WARP_MMA_AUX_LOAD_ENTRY,
    WARP_MMA_AUX_LOAD_STAGED,
)
WARP_MMA_DEFAULT_AUX_LOAD = WARP_MMA_AUX_LOAD_ENTRY
# The warps that share the K steps of each warp's atoms (the module
# docstring has the measurements): 1 runs every step on the atoms' one
# warp; ``s`` deals the steps of every K chunk round-robin to ``s`` warps,
# whose partial accumulators meet in shared memory in front of the
# epilogue.  A CTA then runs ``cute_warp_mma_warps * s`` warps.
WARP_MMA_K_SPLIT_KEY = "cute_warp_mma_k_split"
WARP_MMA_K_SPLIT_CHOICES: tuple[int, ...] = (1, 2, 4)
WARP_MMA_DEFAULT_K_SPLIT = 1
# The warps of one CTA, K-split warps included.
WARP_MMA_MAX_CTA_WARPS = 16
# A seed gets a twin on two K-split warps where its K loop is at least this
# many mma steps (K of 1024 16-bit elements, 2048 of e4m3): below it the
# steps a warp runs are short of the launch latency they would save.
WARP_MMA_K_SPLIT_SEED_MIN_STEPS = 64
WARP_MMA_PLAN_KIND = "helion_warp_mma_gemm"
WARP_MMA_MIN_BM = 16
WARP_MMA_MAX_BM = 64
WARP_MMA_MIN_BN = 8
WARP_MMA_MAX_BN = 64
# Static shared memory one CTA may stage (the DSL opt-in maximum is 227 KiB;
# the margin covers the allocator's alignment padding).
WARP_MMA_SMEM_BUDGET = 200 * 1024
# The shared memory of one SM, which the CTAs resident on it divide.
WARP_MMA_SM_SMEM = 227 * 1024
# Shared bytes of one staged aux load (two 4-byte words of one thread).
_AUX_SLOT_BYTES = 8
# Registers a thread may hold in not-yet-converted integer cast packets (four
# 32-bit words per packet) before the pending ones are converted to shared
# memory; one more chunk of each operand is issued past it at most.
_CAST_PACKET_WORDS_IN_FLIGHT = 64

# The register-MMA tiles re-read their operands once per tile and run the
# K loop on one warp's mma.sync chain; both scale with the problem's
# multiply-adds while the tcgen05 pipeline amortizes them.  256^3 (16.8M
# MACs) wins by 0.25-0.4 us, 512^3 (134M) loses by 0.3-0.6 us, 1024^3 loses
# 3-5x; the cut sits between the two measured regimes.
WARP_MMA_MAX_MACS = 1 << 25
# Neither cost holds for a GEMM of one short M tile: B is read once (each
# CTA owns its N columns over all of M), and the tcgen05 tile cannot be
# shorter than 64 rows, so at 32 rows or fewer at least half of its A stage
# and of every MMA is padding.  Nor for one of few columns: each row of A is
# read N / 8 times at most, and B is small.  Such a GEMM is admitted whatever
# its multiply-adds and however many tiles its other side takes, and the K ring
# (``WARP_MMA_STAGES_KEY``) carries its K.  x[65536, 16] @ w[16, 16] takes
# 3.5 us on GB300 in the tcgen05 tile that a search finds, and 2.3 in warp
# tiles of 64x16; x[16, 16] @ w[16, 65536] 3.6 and 2.4.  With more columns (40
# to 96, 13 sizes) a search of both families finds nothing faster.
WARP_MMA_SHORT_SIDE = 32
# The family's body is straight-line code: every K chunk's wait, refill and
# ``mma.sync`` steps are emitted, so the kernel's size and its compile time
# grow with K.  The whole-K staging bounded K by the shared memory (about
# 300 steps of a 16-bit GEMM); the ring carries any K, so the admission
# bounds the steps itself (K = 16384 at 16 bits, 32768 for e4m3).
WARP_MMA_MAX_K_STEPS = 1024
# Grouped row union: the body reads every offset and clamps every interval
# per thread and tests each of the lane's output rows against every group, so
# the prologue grows with the group count; one warp's worth of groups (the
# paired row-union profile's own cap) bounds it.
WARP_MMA_GROUPED_MAX_GROUPS = 32
# Seeds for admitted problems (measured winners, campaign regime): fp8 256^3
# 16x8 one-warp; fp16 256^3 + bias and bmm (4, 64, 128, 128) 64x8 four-warp,
# then 32x32 four-warp, 32x16 two-warp and 16x16 one-warp within 0.1 us.
WARP_MMA_SEED_TILES: tuple[tuple[int, int, int], ...] = (
    (16, 8, 1),
    (64, 8, 4),
    (32, 32, 4),
    (32, 16, 2),
    (16, 16, 1),
    # The fp16 256^3 matmul backward pair (16x32 two-warp, the campaign's
    # cold-autotune winner) and the 640x128x128 grouped row union (64x16
    # four-warp 1.38 us vs 32x32 1.36 vs cuBLAS 1.48 in the 16-call graph).
    (16, 32, 2),
    (64, 16, 4),
)
_RUNTIME = "_helion_warp_mma"
_PREAMBLE = f"import helion._compiler.cute._warp_mma_runtime as {_RUNTIME}\n"

_DTYPE_KIND: dict[torch.dtype, str] = {
    torch.float16: "f16",
    torch.bfloat16: "bf16",
    torch.float8_e4m3fn: "e4m3",
}
_OUT_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)
_AUX_DTYPES: tuple[torch.dtype, ...] = (torch.float16, torch.bfloat16, torch.float32)


def warp_mma_dtype_kind(dtype: torch.dtype) -> str | None:
    """``f16`` / ``bf16`` / ``e4m3`` for the operand dtypes the family runs."""
    return _DTYPE_KIND.get(dtype)


def warp_mma_k_step(dtype: torch.dtype) -> int:
    """K extent of one ``mma.sync`` (32 for e4m3, 16 for 16-bit operands)."""
    return 32 if dtype == torch.float8_e4m3fn else 16


def warp_mma_warp_layout(bm: int, bn: int, warps: int) -> tuple[int, int] | None:
    """``(wm, wn)``: warps along M and N (M split first, each warp at least a
    16x8 atom), or None when ``warps`` cannot tile ``bm x bn``."""
    if warps < 1 or bm % 16 or bn % 8:
        return None
    wm = min(warps, bm // 16)
    if warps % wm:
        return None
    wn = warps // wm
    if (bn // 8) % wn:
        return None
    return wm, wn


def warp_mma_max_legal_warps(bm: int, bn: int) -> int:
    """The largest searchable warp count that tiles ``bm x bn``."""
    legal = [w for w in WARP_MMA_WARP_CHOICES if warp_mma_warp_layout(bm, bn, w)]
    return max(legal) if legal else 1


def warp_mma_m_tiles(m: int, bm: int) -> int:
    """The M tiles of ``bm`` rows over ``m`` rows: the last may be partial
    (its rows past ``m`` load and store nothing), so an M of one row is one
    tile."""
    return -(-m // bm)


def warp_mma_smem_bytes(*, bm: int, bn: int, k: int, elem_bytes: int) -> int:
    """Shared memory of the A and B stages of one ``bm x bn`` tile over ``k``
    (the whole K, or the K a ring holds: ``warp_mma_staged_chunks``)."""
    return (bm + bn) * k * elem_bytes


def warp_mma_staged_chunks(k: int, bk: int, stages: int) -> int:
    """K chunks of ``bk`` a tile holds in shared memory at once: every chunk
    when ``stages`` is 0 or no shorter than the K loop, else the ring."""
    chunks = k // bk
    return chunks if stages == 0 or stages >= chunks else stages


def warp_mma_k_split_slot_bytes(*, bm: int, bn: int, warps: int, k_split: int) -> int:
    """Shared memory of the K-split warps' exchange: one 16-byte slot per
    thread and atom of its warp (the four fp32 accumulators of a lane),
    none without a split."""
    if k_split == 1:
        return 0
    return 32 * warps * k_split * ((bm // 16) * (bn // 8) // warps) * 16


def warp_mma_k_split_reason(
    *,
    k: int,
    bm: int,
    bn: int,
    bk: int,
    warps: int,
    k_split: int,
    dtype: torch.dtype,
    stages: int = WARP_MMA_DEFAULT_STAGES,
    whole_m: bool = False,
) -> str | None:
    """Why ``k_split`` warps cannot share the K steps of each atom of a
    tile ``warp_mma_tile_reason`` accepts.

    The steps of every K chunk are dealt round-robin, so the split divides
    them; the exchange slots sit behind the ring in the CTA's shared-memory
    budget.  ``whole_m`` (a cast operand, the grouped row union, a kernel
    whose host code may change a tensor in place, a binding whose code an
    unversioned AOT bundle may hold): those run one warp an atom."""
    if k_split == WARP_MMA_DEFAULT_K_SPLIT:
        return None
    if k_split not in WARP_MMA_K_SPLIT_CHOICES:
        return f"{WARP_MMA_K_SPLIT_KEY} {k_split} must be one of {WARP_MMA_K_SPLIT_CHOICES}"
    if whole_m:
        return (
            f"{WARP_MMA_K_SPLIT_KEY} {k_split}: a cast operand, the grouped "
            "row union, a kernel whose host code may change a tensor in "
            "place and a binding whose code an unversioned AOT bundle may "
            "hold run one warp an atom"
        )
    steps = bk // warp_mma_k_step(dtype)
    if steps % k_split:
        return (
            f"{WARP_MMA_K_SPLIT_KEY} {k_split} must divide the {steps} mma "
            f"steps of a K chunk of {bk}"
        )
    if warps * k_split > WARP_MMA_MAX_CTA_WARPS:
        return (
            f"{warps} warps with {WARP_MMA_K_SPLIT_KEY} {k_split} exceed "
            f"{WARP_MMA_MAX_CTA_WARPS} warps a CTA"
        )
    staged = warp_mma_staged_chunks(k, bk, stages)
    smem = warp_mma_smem_bytes(
        bm=bm, bn=bn, k=staged * bk, elem_bytes=dtype.itemsize
    ) + warp_mma_k_split_slot_bytes(bm=bm, bn=bn, warps=warps, k_split=k_split)
    if smem > WARP_MMA_SMEM_BUDGET:
        return (
            f"{bm}x{bn} tiles stage {smem} B of shared memory with the exchange "
            f"slots of {WARP_MMA_K_SPLIT_KEY} {k_split}"
        )
    return None


def warp_mma_tiles_resident(*, tiles: int, smem_bytes: int, num_sms: int) -> bool:
    """Whether the machine holds every tile's CTA at once by shared memory
    (an SM divides ``WARP_MMA_SM_SMEM`` among its CTAs; threads and
    registers are not what bounds these small CTAs).  A ring one stage too
    deep halves the CTAs per SM and the grid runs in waves."""
    return tiles <= num_sms * (WARP_MMA_SM_SMEM // max(smem_bytes, 1))


def _config_block_m(
    env: CompileEnvironment, m_block_id: int, config: Mapping[str, object], m: int
) -> object:
    """The M tile height under ``config``.

    A one-row M axis tiles by 1 (``LoopSpecBlockSizeSource.from_config``: a
    tile of this backend does not exceed a size-1 dimension) unless a
    lowering pads it (``BlockSizeSpec.pads_unit_extent``, which the search
    plan sets with the block's overshoot for a planned short M:
    ``enable_cute_tcgen05_search``). The family runs the row as one partial
    tile of the configured height whichever holds; its grid is one M tile
    either way."""
    specs = env.config_spec.block_sizes
    if m == 1 and m_block_id in specs.valid_block_ids():
        block_sizes = config["block_sizes"]
        assert isinstance(block_sizes, list)
        return block_sizes[specs.block_id_to_index(m_block_id)]
    return env.block_sizes[m_block_id].from_config(config)  # pyrefly: ignore[bad-argument-type]


def warp_mma_tile_reason(
    *,
    m: int,
    n: int,
    k: int,
    bm: int,
    bn: int,
    bk: int,
    warps: int,
    dtype: torch.dtype,
    stages: int = WARP_MMA_DEFAULT_STAGES,
    whole_k: bool = False,
    whole_m: bool = False,
) -> str | None:
    """Why ``(bm, bn, bk, warps, stages)`` cannot run the family on ``m x n x k``.

    ``whole_k``: the GEMM has a cast operand, whose packets wait in registers
    for their conversion and are staged over the whole K at entry
    (``_ring_and_policies``): no ring shorter than the K loop.
    ``whole_m``: the M tiles must divide M. Otherwise the last M tile may be
    partial (its rows past M issue no A packets and store nothing,
    ``emit_warp_mma_gemm_device_body``); a cast operand's register loads
    and the grouped row union keep whole tiles, and so do a kernel whose
    host code may change a tensor in place (``warp_mma_admission_reason``)
    and a binding whose code an unversioned AOT bundle may hold
    (``facts._warp_mma_whole_m``)."""
    kind = warp_mma_dtype_kind(dtype)
    for name, value in (("block_m", bm), ("block_n", bn), ("block_k", bk)):
        # The swizzle is a bijection and the warp layout splits evenly only
        # for power-of-two tiles (``BlockSizeSpec`` rejects the rest first;
        # the invariant is kept local to the family).
        if value <= 0 or value & (value - 1):
            return f"{name} {value} must be a power of two"
    if kind is None:
        return f"operand dtype {dtype} is not fp16, bf16 or e4m3"
    k_step = warp_mma_k_step(dtype)
    if not WARP_MMA_MIN_BM <= bm <= WARP_MMA_MAX_BM or bm % 16:
        return f"block_m {bm} must be a multiple of 16 in [{WARP_MMA_MIN_BM}, {WARP_MMA_MAX_BM}]"
    if not WARP_MMA_MIN_BN <= bn <= WARP_MMA_MAX_BN or bn % 8:
        return f"block_n {bn} must be a multiple of 8 in [{WARP_MMA_MIN_BN}, {WARP_MMA_MAX_BN}]"
    if bk % k_step or bk > k:
        return f"block_k {bk} must be a multiple of {k_step} no larger than K={k}"
    if n % bn or k % bk or (m % bm and (whole_m or whole_k)):
        return f"tile {bm}x{bn}x{bk} must divide the {m}x{n}x{k} problem"
    if warp_mma_warp_layout(bm, bn, warps) is None:
        return f"{warps} warps cannot tile a {bm}x{bn} block into 16x8 atoms"
    if stages not in WARP_MMA_STAGE_CHOICES:
        return f"{WARP_MMA_STAGES_KEY} {stages} must be one of {WARP_MMA_STAGE_CHOICES}"
    staged = warp_mma_staged_chunks(k, bk, stages)
    if whole_k and staged * bk != k:
        return (
            f"a cast operand is staged over the whole K: {WARP_MMA_STAGES_KEY} "
            f"{stages} is a ring of {staged} K chunks of {bk}"
        )
    smem = warp_mma_smem_bytes(bm=bm, bn=bn, k=staged * bk, elem_bytes=dtype.itemsize)
    if smem > WARP_MMA_SMEM_BUDGET:
        if staged * bk == k:
            return f"{bm}x{bn} tiles stage {smem} B of shared memory over K={k}"
        return (
            f"{bm}x{bn} tiles stage {smem} B of shared memory in a ring of "
            f"{staged} K chunks of {bk}"
        )
    return None


def tiling_fills_machine(m: int, n: int, *, leading: int = 1, num_sms: int) -> bool:
    """Whether the output has a tile of 128 x 128 for each SM."""
    return leading * -(-m // 128) * -(-n // 128) >= num_sms


def warp_mma_admission_reason(
    *,
    static_m: int | None,
    static_n: int | None,
    static_k: int | None,
    leading: int,
    dtype: torch.dtype,
    lhs_major: str | None,
    rhs_major: str | None,
    num_sms: int,
    lhs_strides: tuple[int, ...] | None = None,
    rhs_strides: tuple[int, ...] | None = None,
    operands_permuted: bool = False,
    admit_short: bool = True,
    whole_k: bool = False,
    whole_m: bool = False,
) -> str | None:
    """Why the family is not admitted to a GEMM's search surface (None: it is).

    ``whole_m`` says the GEMM runs whole M tiles alone: its M is whole
    16-row atoms, as a cast operand's is. That is the grouped row union,
    and a kernel whose host code is not proven to change no tensor in
    place (``promote_output_axis.host_changes_no_tensor_in_place``). The
    body addresses A and B by the strides of their binding, and its launch
    refuses a tensor of other sizes or strides
    (``launcher._validate_held_layouts``): host code that gives an operand
    another layout through a second name of the tensor ends there (the
    layouts of KNOWN_GAPS.md,
    static-layout-outlives-an-in-place-change-under-another-name). Such a
    kernel keeps the tiles the family ran before it took partial M tiles,
    K splits, few columns past the latency-bound regime and few rows past one
    tile an SM, so that none of them brings a kernel to that refusal which
    some other lowering ran.

    ``admit_short=False`` asks about the latency-bound regime alone, where
    the family's whole-K tiles are seeds a search starts from
    (``tcgen05_transposes_skinny_product`` rests on those measurements, and
    beyond that regime a few-row GEMM that stays plain for the family takes
    the swapped tile as its default:
    ``CuteTcgen05SearchPlan.warp_mma_latency_bound``).
    ``whole_k`` says the GEMM has a cast operand, which the family stages
    over the whole K alone (``warp_mma_tile_reason``): the short-M rule
    rests on the ring, and few columns were measured without a cast, so such
    a GEMM is admitted in that regime only, and one whose K does not fit
    keeps the lowering it had (the operand materialized into a launch of its
    own, the tcgen05 pipeline behind it).

    ``lhs_strides`` / ``rhs_strides`` are the static element strides of the
    operands' source tensors (None when unknown: not admitted) and
    ``operands_permuted`` says whether either operand reaches the matmul
    through a permute; both mirror the detector's gates so no admitted
    kernel receives seeds that fail at codegen.

    The structural facts here are the ones the search plan knows before the
    kernel body is analyzed; the body match (``detect_warp_mma_gemm``) is the
    second, complete gate.  The caller passes ``warp_mma_plain_kernel``:
    exactly one matmul candidate, and a device body the detector's
    structural gates accept (``warp_mma_body_reason``).  Fissioned kernels
    are admitted when the region of the GEMM is one plain matmul, whatever
    the other regions hold: the family lowers that region's root tile loop
    and leaves the other regions to their own launches.
    """
    kind = warp_mma_dtype_kind(dtype)
    if kind is None:
        return f"operand dtype {dtype} is not fp16, bf16 or e4m3"
    if static_m is None or static_n is None or static_k is None:
        return "the problem extents must be static"
    if lhs_major not in ("row", "col"):
        return "A must be K- or M-contiguous"
    if rhs_major not in ("row", "col"):
        return "B must be N- or K-contiguous"
    if kind == "e4m3" and lhs_major != "row":
        return "an e4m3 A must be K-contiguous (ldmatrix.trans moves 16-bit elements)"
    if kind == "e4m3" and rhs_major != "col":
        return "an e4m3 B must be K-contiguous (ldmatrix.trans moves 16-bit elements)"
    if operands_permuted:
        return "permuted operands are not supported"
    if lhs_strides is None or rhs_strides is None:
        return "the operand strides must be static"
    elem = dtype.itemsize
    if lhs_major == "col":
        if lhs_strides[-2] != 1 or (lhs_strides[-1] * elem) % 16:
            return "an M-contiguous A needs 16-byte aligned columns"
    elif lhs_strides[-1] != 1 or (lhs_strides[-2] * elem) % 16:
        return "A rows must be K-contiguous and 16-byte aligned"
    if rhs_major == "col":
        if rhs_strides[-2] != 1 or (rhs_strides[-1] * elem) % 16:
            return "a K-contiguous B needs 16-byte aligned columns"
    elif rhs_strides[-1] != 1 or (rhs_strides[-2] * elem) % 16:
        return "an N-contiguous B needs 16-byte aligned rows"
    for strides in (lhs_strides, rhs_strides):
        if len(strides) == 3 and (strides[0] * elem) % 16:
            return "batch strides must be 16-byte aligned"
    if static_n % WARP_MMA_MIN_BN:
        return f"N must be a multiple of {WARP_MMA_MIN_BN}"
    if static_m % WARP_MMA_MIN_BM and (lhs_major != "row" or whole_k or whole_m):
        # A K-contiguous A's packets are rows of M, which a partial last M
        # tile issues or leaves out whole; an M-contiguous A's packets hold
        # eight rows of M each, so its M is whole 16-row atoms (its last
        # tile may then be partial too), and a cast operand's register
        # loads, the grouped row union and a kernel whose host code may
        # change a tensor in place keep whole tiles
        # (``warp_mma_tile_reason``).
        return (
            f"M must be a multiple of {WARP_MMA_MIN_BM} (only a K-contiguous "
            "A read as loaded, in a kernel whose host code is proven to "
            "change no tensor in place, runs a partial 16-row atom)"
        )
    if static_k % warp_mma_k_step(dtype):
        return f"K must be a multiple of {warp_mma_k_step(dtype)}"
    if static_k // warp_mma_k_step(dtype) > WARP_MMA_MAX_K_STEPS:
        return (
            f"K={static_k} is more than {WARP_MMA_MAX_K_STEPS} mma steps of "
            "straight-line code"
        )
    if num_sms <= 0:
        return "the device SM count is unknown"
    short = admit_short and not whole_k and leading == 1
    if (
        short
        and not whole_m
        and min(static_m, static_n) <= WARP_MMA_SHORT_SIDE
        # (the body counts the rows and the columns in 32 bits)
        and max(static_m, static_n) + WARP_MMA_MAX_BM < 1 << 31
    ):
        # Few rows or columns: more tiles than SMs are fine, too.
        return None
    if tiling_fills_machine(static_m, static_n, leading=leading, num_sms=num_sms):
        return "the 128x128 tiling fills the machine"
    if short and static_m <= WARP_MMA_SHORT_SIDE:
        # One short M tile of a kernel that runs whole ones alone (``whole_m``):
        # neither bound below applies, and a K the whole-K staging cannot hold
        # runs on the ring.
        return None
    if leading * static_m * static_n * static_k > WARP_MMA_MAX_MACS:
        return "the problem is beyond the latency-bound regime"
    smem = warp_mma_smem_bytes(
        bm=WARP_MMA_MIN_BM, bn=WARP_MMA_MIN_BN, k=static_k, elem_bytes=dtype.itemsize
    )
    if smem > WARP_MMA_SMEM_BUDGET:
        return "the K extent does not fit the shared-memory budget"
    return None


@dataclasses.dataclass(frozen=True)
class WarpMmaAuxMatch:
    """One auxiliary load leaf of a store's epilogue chain."""

    leaf: _AuxiliaryTensorLoadExpr
    fake: torch.Tensor
    # rowvec: rank-1 ``bias[tile_n]``; row0: ``bias[tile_m, tile_n]`` on a
    # (1, N) tensor; colvec: a (M, N) view with stride 0 along N; exact: the
    # output's own (batch,) m, n tile.
    kind: str
    strides: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class WarpMmaStoreMatch:
    store_node: Node
    chain: Tcgen05UnaryEpilogueChain
    fake: torch.Tensor
    strides: tuple[int, ...]
    aux: tuple[WarpMmaAuxMatch, ...]


@dataclasses.dataclass(frozen=True)
class WarpMmaGroupedMatch:
    """The grouped row union the family lowers as one dense GEMM.

    ``out[rows of group g] = A_packed[rows] @ B`` for every group, with the
    group rows ``[offsets[g], offsets[g + 1])`` clamped to ``[0, m)`` exactly
    as the row-union carrier normalizes them: the body tiles the union
    ``[0, m) x [0, n)``, loads every A row of its tile, and stores only the
    rows some group owns (rows outside every group keep the output's prior
    contents, rows two groups share hold the one value both compute).
    """

    groups: int
    offsets_fake: torch.Tensor
    # Element stride of the offsets vector.
    offsets_stride: int
    # The output is not proved fresh, and the launch asks whether it overlaps
    # a tensor that the kernel reads
    # (``_Rank3RhsGroupedProof.sink_guarded_at_launch``).
    sink_guarded_at_launch: bool = False
    # The strided source compares hl.arange rows with an end of this type.
    arange_rows: ArangeRows | None = None


@dataclasses.dataclass(frozen=True)
class CuteWarpMmaGemmMatch:
    """The matched plain GEMM and the tile the config selected."""

    mma_node: Node
    lhs_fake: torch.Tensor
    rhs_fake: torch.Tensor
    lhs_strides: tuple[int, ...]
    rhs_strides: tuple[int, ...]
    rhs_k_major: bool
    batch: int
    m: int
    n: int
    k: int
    bm: int
    bn: int
    bk: int
    warps: int
    stores: tuple[WarpMmaStoreMatch, ...]
    # A is M-contiguous (``x.T`` of a row-major x, the ``mat1.T @ grad_out``
    # GEMM of a matmul backward): its tiles are staged as [k][m] rows and the
    # fragments come from ``ldmatrix.trans``, like an N-contiguous B.
    lhs_m_major: bool = False
    # The grouped row union (``detect_warp_mma_grouped_gemm``), else None.
    grouped: WarpMmaGroupedMatch | None = None
    # The half dtype an operand is cast to on the way to shared memory (a
    # bare ``load.to(bf16 | fp16)`` of an int16 tile), or None when the
    # operand is read as loaded (``_MmaOperandInfo.cast_dtype``).
    lhs_cast: torch.dtype | None = None
    rhs_cast: torch.dtype | None = None
    # ``WARP_MMA_STAGES_KEY``: the ring depth in K chunks (0: the whole K).
    stages: int = WARP_MMA_DEFAULT_STAGES
    # The L2 cache policy of each operand's packets
    # (``TCGEN05_L2_POLICY_A_CONFIG_KEY`` / ``_B``; a cast operand's
    # register loads take none).
    l2_policy_a: str = TCGEN05_L2_POLICY_NONE
    l2_policy_b: str = TCGEN05_L2_POLICY_NONE
    # ``WARP_MMA_AUX_LOAD_KEY``: global aux loads at entry, or staged packets.
    aux_load: str = WARP_MMA_DEFAULT_AUX_LOAD
    # ``WARP_MMA_K_SPLIT_KEY``: the warps that share each atom's K steps.
    k_split: int = WARP_MMA_DEFAULT_K_SPLIT

    @property
    def staged_chunks(self) -> int:
        """K chunks in shared memory at once (``warp_mma_staged_chunks``)."""
        return warp_mma_staged_chunks(self.k, self.bk, self.stages)

    @property
    def dtype(self) -> torch.dtype:
        """The dtype the tensor core multiplies (the cast target, else A's)."""
        return self.lhs_cast if self.lhs_cast is not None else self.lhs_fake.dtype

    @property
    def threads(self) -> int:
        return 32 * self.warps * self.k_split

    @property
    def total_tiles(self) -> int:
        return self.batch * warp_mma_m_tiles(self.m, self.bm) * (self.n // self.bn)

    @property
    def warp_layout(self) -> tuple[int, int]:
        layout = warp_mma_warp_layout(self.bm, self.bn, self.warps)
        assert layout is not None
        return layout


def _ring_and_policies(
    config: Mapping[str, object],
    *,
    k: int,
    bk: int,
    lhs_cast: torch.dtype | None,
    rhs_cast: torch.dtype | None,
) -> tuple[int, str, str]:
    """``(stages, l2_policy_a, l2_policy_b)`` of ``config`` for the match.

    A cast operand's packets wait in registers for their conversion
    (``emit_warp_mma_gemm_device_body``), which the ring does not carry, and
    take no cache policy.
    """
    stages = non_bool_int_knob(config, WARP_MMA_STAGES_KEY, WARP_MMA_DEFAULT_STAGES)
    if warp_mma_staged_chunks(k, bk, stages) < k // bk and (
        lhs_cast is not None or rhs_cast is not None
    ):
        raise _decline("a cast operand is staged over the whole K (no K ring)")
    policies = []
    for key, cast in (
        (TCGEN05_L2_POLICY_A_CONFIG_KEY, lhs_cast),
        (TCGEN05_L2_POLICY_B_CONFIG_KEY, rhs_cast),
    ):
        policy = config.get(key, TCGEN05_L2_POLICY_NONE)
        policies.append(
            policy
            if isinstance(policy, str) and cast is None
            else TCGEN05_L2_POLICY_NONE
        )
    return stages, policies[0], policies[1]


def _decline(reason: str) -> exc.BackendUnsupported:
    return exc.BackendUnsupported("cute", f"warp_mma GEMM family: {reason}")


def _static_int(env: CompileEnvironment, value: object) -> int | None:
    from ...language.matmul_ops import _static_dim_value

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, torch.SymInt):
        return _static_dim_value(env, value)
    return None


def _static_strides(env: CompileEnvironment, fake: torch.Tensor) -> tuple[int, ...]:
    strides = []
    for stride in fake.stride():
        value = _static_int(env, stride)
        if value is None:
            raise _decline("tensor strides must be static")
        strides.append(value)
    return tuple(strides)


def _canonical_block_ids(
    env: CompileEnvironment, block_ids: tuple[int, ...] | None
) -> tuple[int, ...] | None:
    if block_ids is None:
        return None
    return tuple(env.canonical_block_id(block_id) for block_id in block_ids)


def _aux_kind(
    leaf: _AuxiliaryTensorLoadExpr, fake: torch.Tensor, strides: tuple[int, ...]
) -> str:
    axis = leaf.broadcast_axis
    if axis == 1:
        if fake.ndim != 1:
            raise _decline("a trailing-axis broadcast aux row must be rank 1")
        return "rowvec"
    if axis == 0:
        if fake.ndim != 2 or fake.size(0) != 1:
            raise _decline("a leading-axis broadcast aux must be a (1, N) tensor")
        return "row0"
    if axis == 2:
        if fake.ndim != 2 or strides[1] != 0:
            raise _decline("a per-row aux must be a stride-0-N view")
        return "colvec"
    if axis is None:
        if strides[-1] != 1:
            raise _decline("an exact-shape aux tile must be N-contiguous")
        return "exact"
    raise _decline(f"unsupported aux broadcast axis {axis}")


def _require_dense_gemm_on_root(
    env: CompileEnvironment, root: tuple[int, ...], candidate: _CuteMmaNode
) -> None:
    """Decline unless ``candidate`` is a dense GEMM from a zero accumulator
    whose (batch,) M, N tiles are the root grid ``root``, in that order."""
    if candidate.requires_accumulator_seed:
        raise _decline("the accumulator must start at zero")
    operands = candidate.operands
    lhs, rhs = operands.lhs, operands.rhs
    if (
        lhs.source_to_logical_order is not None
        or rhs.source_to_logical_order is not None
    ):
        raise _decline("permuted operands are not supported")
    if rhs.rhs_is_grouped or rhs.grouped_k_mask is not None:
        raise _decline("grouped operands are not supported")
    m_block_id = env.canonical_block_id(operands.m_block_id)
    n_block_id = env.canonical_block_id(operands.n_block_id)
    leading_block_id = operands.leading_passthrough_block_id
    expected_root = (
        (m_block_id, n_block_id)
        if leading_block_id is None
        else (env.canonical_block_id(leading_block_id), m_block_id, n_block_id)
    )
    if root != expected_root:
        raise _decline("the root grid must tile (batch,) M, N in that order")


def _require_tiles_left_to_the_config(
    env: CompileEnvironment, operands: _MmaOperandAnalysis
) -> None:
    """Decline unless the M, N and K tiles are the config's to size, within
    the bounds the planner gives them.

    The family reads its tile from the config's block sizes, and the plan
    bounds each of them for the family (``enable_cute_tcgen05_search``;
    bf16 1 x 4096 x 4096: 8 to 64 rows, 8 to 256 columns, 16 to 128
    elements of K, the 8 rows being the floor of the swapped tcgen05 tile
    that shares the block), where a planned GEMM has a seed and a default.
    A tile
    the program fixes (``hl.tile(..., block_size=[None, 32])``) has no
    entry in the config's block sizes, whatever its size. A range the
    program registers
    (``hl.register_block_size``) is kept by the search and by
    normalization, and can leave the family without a tile that runs:
    ``(128, 128)`` for N holds none of its widths, ``(32, 64)`` for M none
    of its seeds for one row, and ``(8192, 8192)`` for K a chunk no tile
    can stage. Which ranges still hold a seed depends on the planner's own
    bounds and the tile's shared-memory budget, so no range is admitted.
    """
    spec = env.config_spec
    sized = spec.block_sizes.valid_block_ids()
    for block_id, axis in (
        (operands.m_block_id, "M"),
        (operands.n_block_id, "N"),
        (operands.k_block_id, "K"),
    ):
        if block_id not in sized:
            raise _decline(f"the {axis} tile must be sized by the config")
        if spec.block_sizes.block_id_lookup(block_id).registered_bounds is not None:
            raise _decline(f"the {axis} tile's range must be the planner's")


def warp_mma_sole_family_reason(
    device_ir: DeviceIR, mma_node: Node, candidate: _CuteMmaNode
) -> str | None:
    """Why the family is not sure of a config that runs this kernel's GEMM,
    or None when it is.

    The search planning asks before it offers the family for a GEMM of one
    row (``CuteTcgen05SearchPlan.single_row``), which runs as one partial
    tile; a one-row kernel that fails a condition keeps the plan it has
    without this family (the tcgen05 family's zero-filled tile). The
    conditions were written for a plan that held this family alone, where a
    kernel the family declines would have had no config that compiles, and
    they still bound what the family is offered for one row. They are the
    body gates of the bind (``warp_mma_body_reason``: one root grid around
    the one K loop of one dense matmul, the family's store contract, a root
    that holds nothing but the GEMM) and the conditions of
    ``detect_warp_mma_gemm`` and ``codegen_warp_mma_gemm`` beyond them that
    no config changes and ``warp_mma_admission_reason`` does not read: a
    root grid that tiles (batch,) M, N, a zero accumulator, M, N and K
    tiles the config sizes within the planner's bounds
    (``_require_tiles_left_to_the_config``), operand bases the packets
    can assume 16-byte aligned, and host code that is proven to change no
    tensor in place (the row runs as a partial tile, ``whole_m`` of
    ``warp_mma_admission_reason``).
    """
    from ..device_ir import ForLoopGraphInfo
    from .cute_mma import _host_function_tma_proof_scope
    from .memory_ops import cute_tensor_base_is_aligned
    from .promote_output_axis import host_changes_no_tensor_in_place

    reason = warp_mma_body_reason(device_ir, mma_node, separate_launches=False)
    if reason is not None:
        return reason
    env = CompileEnvironment.current()
    try:
        root = _canonical_block_ids(env, tuple(device_ir.grid_block_ids[0]))
        assert root is not None
        # (the device loop that holds ``mma_node``, of one block id:
        # ``warp_mma_body_reason``)
        k_loop = next(info for info in device_ir.graphs if info.graph is mma_node.graph)
        assert isinstance(k_loop, ForLoopGraphInfo)
        if env.canonical_block_id(k_loop.block_ids[0]) in root:
            raise _decline("the K reduction must be one device loop")
        _require_dense_gemm_on_root(env, root, candidate)
        operands = candidate.operands
        _require_tiles_left_to_the_config(env, operands)
        # (the bound base residues, classified from the binding's argument
        # values as the bind-time TMA proofs read them)
        host_function = device_ir.host_function
        if host_function is None:
            raise _decline("the operand bases must be provably 16-byte aligned")
        if not host_changes_no_tensor_in_place(host_function):
            raise _decline("the host code may change a tensor in place")
        with _host_function_tma_proof_scope(env, host_function):
            for operand, what in ((operands.lhs, "A"), (operands.rhs, "B")):
                if not cute_tensor_base_is_aligned(env, operand.source_fake, 16):
                    raise _decline(f"the {what} base must be provably 16-byte aligned")
    except exc.BackendUnsupported as error:
        return str(error)
    return None


def detect_warp_mma_gemm(
    fn: DeviceFunction, block_ids: list[int], *, config: Mapping[str, object]
) -> bool:
    """Match the K device loop ``block_ids`` of a plain dense GEMM and record
    the family's plan on ``fn.cute_state``.

    Called for the K loop when the config selects the family; every mismatch
    raises ``BackendUnsupported`` with the reason (the knob is never silently
    traded for another lowering).
    """
    from ..host_function import HostFunction
    from .cute_mma import _BATCH_OFF_ITS_BEGIN_REFUSAL
    from .cute_mma import _tcgen05_tma_matrix_major
    from .promote_output_axis import host_changes_no_tensor_in_place

    env = CompileEnvironment.current()
    host_function = HostFunction.current()
    device_ir = host_function.device_ir
    if len(device_ir.grid_block_ids) != 1:
        raise _decline("the kernel must have one root tile grid")
    root = _canonical_block_ids(env, tuple(device_ir.grid_block_ids[0]))
    assert root is not None
    if len(block_ids) != 1 or env.canonical_block_id(block_ids[0]) in root:
        raise _decline("the K reduction must be one device loop")
    k_block_id = env.canonical_block_id(block_ids[0])

    graphs = fn.codegen.codegen_graphs
    candidates = _k_loop_candidates(env, graphs, block_ids)
    if not candidates and len(root) == 3:
        # ``for g in hl.grid(G): for tile_m, tile_n in hl.tile([M_g, N]):``
        # flattens to one (group, m, n) root grid whose matmul reads the
        # group's rows through the offsets: the grouped row union.
        return detect_warp_mma_grouped_gemm(fn, block_ids, root=root, config=config)
    if len(candidates) != 1:
        raise _decline("the K loop must hold exactly one dense matmul")
    mma_node, candidate = candidates[0]
    _require_dense_gemm_on_root(env, root, candidate)
    operands = candidate.operands
    lhs, rhs = operands.lhs, operands.rhs
    m_block_id = env.canonical_block_id(operands.m_block_id)
    n_block_id = env.canonical_block_id(operands.n_block_id)
    leading_block_id = operands.leading_passthrough_block_id
    lhs_fake, rhs_fake = lhs.source_fake, rhs.source_fake
    # A cast operand (``cast_dtype``) is multiplied as its cast target; the
    # family converts the loaded int16 words in registers on the way to
    # shared memory, so the source's layout and strides are what the packet
    # path reads (same element width).
    mma_dtype = lhs.mma_dtype
    if mma_dtype != rhs.mma_dtype or warp_mma_dtype_kind(mma_dtype) is None:
        raise _decline("operands must share an fp16, bf16 or e4m3 dtype")
    for operand in (lhs, rhs):
        if (
            operand.cast_dtype is not None
            and operand.source_fake.dtype.itemsize != operand.cast_dtype.itemsize
        ):
            raise _decline("a cast operand must keep its element width")
    lhs_major = _tcgen05_tma_matrix_major(lhs_fake)
    rhs_major = _tcgen05_tma_matrix_major(rhs_fake)
    m = _static_int(env, lhs.matrix_rows)
    k = _static_int(env, lhs.matrix_cols)
    n = _static_int(env, rhs.matrix_cols)
    if m is None or n is None or k is None:
        raise _decline("the problem extents must be static")
    batch = 1
    if leading_block_id is not None:
        leading_operand = lhs if lhs.is_leading_passthrough else rhs
        batch_extent = _static_int(env, leading_operand.logical_fake.shape[0])
        if batch_extent is None:
            raise _decline("the batch extent must be static")
        batch = batch_extent
        batch_block = env.block_sizes[leading_block_id].from_config(config)  # pyrefly: ignore[bad-argument-type]
        if batch_block != 1:
            raise _decline("the batch tile must have block size 1")
    lhs_strides = _static_strides(env, lhs_fake)
    rhs_strides = _static_strides(env, rhs_fake)
    whole_k = lhs.cast_dtype is not None or rhs.cast_dtype is not None
    # (``warp_mma_admission_reason``: whole tiles and one warp an atom where
    # host code may give an operand another layout than the bound one)
    whole_m = whole_k or not host_changes_no_tensor_in_place(host_function)
    reason = warp_mma_admission_reason(
        static_m=m,
        static_n=n,
        static_k=k,
        leading=batch,
        dtype=mma_dtype,
        lhs_major=lhs_major,
        rhs_major=rhs_major,
        num_sms=_device_sm_count(lhs_fake.device),
        lhs_strides=lhs_strides,
        rhs_strides=rhs_strides,
        whole_k=whole_k,
        whole_m=whole_m,
    )
    if reason is not None:
        raise _decline(reason)
    bm = _config_block_m(env, m_block_id, config, m)
    bn = env.block_sizes[n_block_id].from_config(config)  # pyrefly: ignore[bad-argument-type]
    bk = env.block_sizes[k_block_id].from_config(config)  # pyrefly: ignore[bad-argument-type]
    if not isinstance(bm, int) or not isinstance(bn, int) or not isinstance(bk, int):
        raise _decline("the tile sizes must be static")
    warps = non_bool_int_knob(config, WARP_MMA_WARPS_KEY, WARP_MMA_DEFAULT_WARPS)
    stages = non_bool_int_knob(config, WARP_MMA_STAGES_KEY, WARP_MMA_DEFAULT_STAGES)
    tile_reason = warp_mma_tile_reason(
        m=m,
        n=n,
        k=k,
        bm=bm,
        bn=bn,
        bk=bk,
        warps=warps,
        dtype=mma_dtype,
        stages=stages,
        whole_k=whole_k,
        whole_m=whole_m,
    )
    if tile_reason is not None:
        raise _decline(tile_reason)
    k_split = non_bool_int_knob(config, WARP_MMA_K_SPLIT_KEY, WARP_MMA_DEFAULT_K_SPLIT)
    split_reason = warp_mma_k_split_reason(
        k=k,
        bm=bm,
        bn=bn,
        bk=bk,
        warps=warps,
        k_split=k_split,
        dtype=mma_dtype,
        stages=stages,
        whole_m=whole_m,
    )
    if split_reason is not None:
        raise _decline(split_reason)
    stages, l2_policy_a, l2_policy_b = _ring_and_policies(
        config, k=k, bk=bk, lhs_cast=lhs.cast_dtype, rhs_cast=rhs.cast_dtype
    )
    aux_load = config.get(WARP_MMA_AUX_LOAD_KEY, WARP_MMA_DEFAULT_AUX_LOAD)
    if aux_load not in WARP_MMA_AUX_LOADS:
        raise _decline(
            f"{WARP_MMA_AUX_LOAD_KEY} {aux_load!r} must be one of {WARP_MMA_AUX_LOADS}"
        )
    # (The operand stride and batch-stride alignment gates are part of the
    # admission above.)
    rhs_k_major = rhs_major == "col"
    lhs_m_major = lhs_major == "col"
    stores = warp_mma_store_matches(graphs, mma_node, operands, env=env)
    _require_complete_root(
        graphs,
        k_block_ids=block_ids,
        store_nodes={store.store_node for store in stores},
    )
    if (
        candidate.output_store_analysis is not None
        and candidate.output_store_analysis.batch_off_its_begin
    ):
        # The family walks the batch of the operands and of the output by
        # its own tile: ``a[batch.end]`` would be the tile's own batch.
        raise exc.BackendUnsupported("cute", _BATCH_OFF_ITS_BEGIN_REFUSAL)
    fn.cute_state.root_plans.warp_mma_gemm_plan = CuteWarpMmaGemmMatch(
        mma_node=mma_node,
        lhs_fake=lhs_fake,
        rhs_fake=rhs_fake,
        lhs_strides=lhs_strides,
        rhs_strides=rhs_strides,
        rhs_k_major=rhs_k_major,
        batch=batch,
        m=m,
        n=n,
        k=k,
        bm=bm,
        bn=bn,
        bk=bk,
        warps=warps,
        stores=stores,
        lhs_m_major=lhs_m_major,
        lhs_cast=lhs.cast_dtype,
        rhs_cast=rhs.cast_dtype,
        stages=stages,
        l2_policy_a=l2_policy_a,
        l2_policy_b=l2_policy_b,
        aux_load=aux_load,
        k_split=k_split,
    )
    return True


def detect_warp_mma_grouped_gemm(
    fn: DeviceFunction,
    block_ids: list[int],
    *,
    root: tuple[int, ...],
    config: Mapping[str, object],
) -> bool:
    """Match the shared-RHS grouped GEMM (``examples/grouped_gemm.py``'s
    jagged kernel) as the dense row union the family lowers.

    The kernel's ``hl.grid(G)`` and the group's ``hl.tile([M_g, N])`` form one
    three-axis root grid; the K loop holds the one ``addmm`` whose A rows are
    the group's rows of the packed matrix.  The proof is the row-union
    carrier's own (``_analyze_rank3_rhs_grouped_mma``,
    ``_grouped_full_coverage_semantics``: group-invariant operands, an
    identity store of a zero-seeded contraction into a fresh exclusive output,
    Int32 offsets) and its metadata (contiguous rank-2 operands, extents
    specialized under shape guards), with the family's tiles in place of the
    carrier's 128x64x128.
    """
    from itertools import permutations

    from ..device_ir import ForLoopGraphInfo
    from .cute_mma import _analyze_rank3_rhs_grouped_mma
    from .cute_mma import _grouped_full_coverage_semantics
    from .cute_mma import _grouped_row_union_metadata
    from .cute_mma import _GroupedMmaAxes
    from .cute_mma import _tcgen05_tma_matrix_major
    from .cute_mma import analyze_tcgen05_matmul_store_chains
    from .cute_mma import grouped_read_sink_refusal

    env = CompileEnvironment.current()
    cg = fn.codegen
    graphs = cg.codegen_graphs
    k_graphs = [
        graph
        for graph in graphs
        if isinstance(graph, ForLoopGraphInfo) and graph.block_ids == block_ids
    ]
    if len(k_graphs) != 1:
        raise _decline("the K reduction must be one device loop")
    k_graph = k_graphs[0]
    addmm_nodes = [
        node
        for node in k_graph.graph.nodes
        if node.op == "call_function" and node.target is torch.ops.aten.addmm.default
    ]
    if len(addmm_nodes) != 1:
        raise _decline("the K loop must hold exactly one dense matmul")
    mma_node = addmm_nodes[0]
    proof = None
    m_block_id = n_block_id = root[0]
    for segment_block_id, m_block_id, n_block_id in permutations(root):
        proof = _analyze_rank3_rhs_grouped_mma(
            cg,
            mma_node,
            axes=_GroupedMmaAxes(
                m_block_id=m_block_id,
                n_block_id=n_block_id,
                k_block_id=block_ids[0],
                segment_block_id=segment_block_id,
            ),
        )
        if proof is not None:
            break
    if proof is None or not _grouped_full_coverage_semantics(cg, mma_node, proof):
        raise _decline(
            "the grouped GEMM must be a pure shared-RHS BF16 row union with "
            "Int32 offsets and an identity store into a fresh output"
        )
    assert proof.worklist_store is not None
    assert proof.packed_split is not None
    bm = env.block_sizes[m_block_id].from_config(config)  # pyrefly: ignore[bad-argument-type]
    bn = env.block_sizes[n_block_id].from_config(config)  # pyrefly: ignore[bad-argument-type]
    bk = env.block_sizes[block_ids[0]].from_config(config)  # pyrefly: ignore[bad-argument-type]
    if not isinstance(bm, int) or not isinstance(bn, int) or not isinstance(bk, int):
        raise _decline("the tile sizes must be static")
    warps = non_bool_int_knob(config, WARP_MMA_WARPS_KEY, WARP_MMA_DEFAULT_WARPS)
    stages = non_bool_int_knob(config, WARP_MMA_STAGES_KEY, WARP_MMA_DEFAULT_STAGES)
    k_split = non_bool_int_knob(config, WARP_MMA_K_SPLIT_KEY, WARP_MMA_DEFAULT_K_SPLIT)
    if k_split != WARP_MMA_DEFAULT_K_SPLIT:
        raise _decline(
            f"{WARP_MMA_K_SPLIT_KEY} {k_split}: the grouped row union runs one "
            "warp an atom"
        )
    lhs_fake, rhs_fake = proof.lhs.source_fake, proof.rhs.source_fake
    dtype = lhs_fake.dtype
    limit = (1 << 31) - 1

    def domain(groups: int, m: int, n: int, k: int) -> bool:
        return (
            0 < groups <= WARP_MMA_GROUPED_MAX_GROUPS
            and max(m * k, m * n, k * n) <= limit
            and warp_mma_tile_reason(
                m=m,
                n=n,
                k=k,
                bm=bm,
                bn=bn,
                bk=bk,
                warps=warps,
                dtype=dtype,
                stages=stages,
                whole_m=True,
            )
            is None
        )

    metadata = _grouped_row_union_metadata(
        cg, mma_node, proof, specialize=True, index_domain=domain
    )
    if metadata is None:
        raise _decline(
            f"tile {bm}x{bn}x{bk} on {warps} warps does not run this grouped "
            "problem (contiguous rank-2 operands, whole tiles, the family's "
            f"tile limits, at most {WARP_MMA_GROUPED_MAX_GROUPS} groups)"
        )
    groups, m, n, k = metadata
    rhs_major = _tcgen05_tma_matrix_major(rhs_fake)
    assert rhs_major in ("row", "col")
    rhs_strides = (n, 1) if rhs_major == "row" else (1, k)
    reason = warp_mma_admission_reason(
        static_m=m,
        static_n=n,
        static_k=k,
        leading=1,
        dtype=dtype,
        lhs_major="row",
        rhs_major=rhs_major,
        num_sms=_device_sm_count(lhs_fake.device),
        lhs_strides=(k, 1),
        rhs_strides=rhs_strides,
        whole_m=True,
    )
    if reason is not None:
        raise _decline(reason)
    # The family lowers the accumulator's stores alone (a store of epilogue
    # inputs is refused with the rest of the root body).
    analyzed = analyze_tcgen05_matmul_store_chains(
        graphs, mma_node, adopt_aux_only=False
    )
    assert analyzed is not None and len(analyzed) == 1
    store_node, chain = analyzed[0]
    assert store_node is proof.worklist_store.store_node and not chain.steps
    out_fake = store_node.args[0].meta["val"]  # pyrefly: ignore[missing-attribute]
    assert isinstance(out_fake, torch.Tensor)
    if out_fake.dtype not in _OUT_DTYPES:
        raise _decline(f"output dtype {out_fake.dtype} is not fp16, bf16 or fp32")
    _require_complete_grouped_body(graphs, k_graph=k_graph, store_node=store_node)
    offsets = proof.layout_tensor
    offsets_stride = _static_int(env, offsets.stride(0))
    if offsets_stride is None:
        raise _decline("the group offsets must have a static stride")
    stages, l2_policy_a, l2_policy_b = _ring_and_policies(
        config, k=k, bk=bk, lhs_cast=None, rhs_cast=None
    )
    # The row union reschedules the contraction, which is sound only while
    # the output is none of the kernel's reads. A kernel whose reach is not
    # proven is matched without the proof of that, and its proof holds what
    # is known against its output (``_analyze_rank3_rhs_grouped_mma``): the
    # config is refused here, behind every decline above.
    if proof.sink_can_be_read:
        raise grouped_read_sink_refusal(env)
    fn.cute_state.root_plans.warp_mma_gemm_plan = CuteWarpMmaGemmMatch(
        mma_node=mma_node,
        lhs_fake=lhs_fake,
        rhs_fake=rhs_fake,
        lhs_strides=(k, 1),
        rhs_strides=rhs_strides,
        rhs_k_major=rhs_major == "col",
        batch=1,
        m=m,
        n=n,
        k=k,
        bm=bm,
        bn=bn,
        bk=bk,
        warps=warps,
        stores=(
            WarpMmaStoreMatch(
                store_node=store_node,
                chain=chain,
                fake=out_fake,
                strides=(n, 1),
                aux=(),
            ),
        ),
        grouped=WarpMmaGroupedMatch(
            groups=groups,
            offsets_fake=offsets,
            offsets_stride=offsets_stride,
            sink_guarded_at_launch=proof.sink_guarded_at_launch,
            arange_rows=proof.packed_split.arange_rows,
        ),
        stages=stages,
        l2_policy_a=l2_policy_a,
        l2_policy_b=l2_policy_b,
    )
    return True


def _require_complete_grouped_body(
    graphs: Sequence[object], *, k_graph: ForLoopGraphInfo, store_node: Node
) -> None:
    """The family replaces the whole device body of the grouped kernel: decline
    unless every other graph holds only the matched store, the accumulator
    init, the K loop and read-only nodes (the offsets, the group's row
    bookkeeping and the masks the flattened ``if M_g != 0`` became).
    """
    from ...language import _tracing_ops
    from ...language import creation_ops
    from .cute_mma import _is_tracing_for_loop_node
    from .fold_noop_stores import _is_read_only

    for graph_info in graphs:
        if graph_info is k_graph:
            continue
        for node in graph_info.graph.nodes:  # pyrefly: ignore[missing-attribute]
            if node.op in ("placeholder", "output", "get_attr"):
                continue
            if node is store_node:
                continue
            if _is_tracing_for_loop_node(node):
                if node.args[0] != k_graph.graph_id:
                    raise _decline("the root tile loop must hold exactly the K loop")
                continue
            if node.op == "call_function" and node.target in (
                creation_ops.full,
                _tracing_ops._new_var,
                _tracing_ops._phi,
            ):
                continue
            if not _is_read_only(node):
                raise _decline(
                    "the grouped kernel may only hold the GEMM, its store and "
                    f"the group bookkeeping ({node.target} is not part of it)"
                )


def warp_mma_store_matches(
    graphs: Sequence[GraphInfo],
    mma_node: Node,
    operands: object,
    *,
    env: CompileEnvironment | None = None,
    allow_unbound: bool = False,
) -> tuple[WarpMmaStoreMatch, ...]:
    """Every store of the matmul's accumulator as the family renders it, or
    ``BackendUnsupported`` with the reason.

    The whole-problem outputs, their epilogue chains and the aux operands
    (rowvec / row0 / colvec / exact, at most four per store) are the
    family's store contract; the search planning calls this on the
    ``DeviceIR`` graphs for a cast-operand candidate (which only this family
    can lower) so the search never offers a family that fails at codegen.

    What the body cannot render is refused here. It predicates a store on
    its rows inside M alone, so a store with ``extra_mask`` would write the
    elements the mask leaves out. It reads every aux operand ahead of every
    store: with global loads at entry, or under
    ``cute_warp_mma_aux_load="staged"`` in packets issued at entry, which
    every thread waits for in the K loop ahead of a barrier of the tile's
    warps (one warp needs none), and with global loads at entry for the
    elements at an operand's edge (``_emit_staged_aux_load``). So a store
    that the program orders ahead of an
    aux load must not write what that load reads: after
    ``dst[tile] = acc``, ``out[tile] = acc + view[tile]`` with ``view`` a
    view of ``dst`` adds the product, where a load at entry adds what
    ``dst`` held before. (A store behind the load, the one that consumes it
    included, is read ahead of in both orders: an in-place residual
    ``out[tile] = acc + out[tile]`` stays the family's.) And it renders a
    rank-0 device load (``scale[()]``) where its store consumes it, behind
    the stores it emits ahead of that one, so such a load must read nothing
    a store of the kernel may write: ``saved = scale[()]`` ahead of
    ``dst[tile] = acc``, with ``scale`` an element of ``dst``, would add the
    stored product. And its warps emit a tile's stores one after the other
    with no barrier between two stores, each warp for its own columns: two
    stores into tensors that may share storage meet in one element from
    different warps (``first[tile] = acc`` then ``second[tile] = acc + 1``
    with ``first`` and ``second`` views of one buffer two columns apart),
    in no order. So two stores go into the same tensor, where each thread
    rewrites its own elements in the program's order, or into tensors that
    share nothing.

    Two tensors may share what they read and write unless one is a fresh
    allocation of the kernel or the binding proves the two disjoint
    (``register_loads.host_storages_may_alias``). Its facts are about the
    storages of the kernel's arguments: views of one storage count as
    sharing, whatever elements they hold, and so does a tensor that is no
    argument (a module global) beside an argument. ``allow_unbound`` is for
    the search planning, which runs while the kernel is bound, ahead of the
    bound facts (``runtime_tensor_sources_are_proven_disjoint``).
    """
    from ..indexing_strategy import exact_tile_block_ids
    from .aux_tensor import analyze_tcgen05_matmul_store_chains
    from .cute_epilogue import _AuxiliaryTensorLoadExpr
    from .cute_mma import _MmaOperandAnalysis
    from .register_loads import host_load_is_readonly
    from .register_loads import host_storages_may_alias

    assert isinstance(operands, _MmaOperandAnalysis)
    if env is None:
        env = CompileEnvironment.current()
    lhs, rhs = operands.lhs, operands.rhs
    m = _static_int(env, lhs.matrix_rows)
    n = _static_int(env, rhs.matrix_cols)
    if m is None or n is None:
        raise _decline("the problem extents must be static")
    m_block_id = env.canonical_block_id(operands.m_block_id)
    n_block_id = env.canonical_block_id(operands.n_block_id)
    leading_block_id = operands.leading_passthrough_block_id
    if leading_block_id is None:
        expected_root: tuple[int, ...] = (m_block_id, n_block_id)
        expected_shape: tuple[int | None, ...] = (m, n)
    else:
        leading_operand = lhs if lhs.is_leading_passthrough else rhs
        batch = _static_int(env, leading_operand.logical_fake.shape[0])
        if batch is None:
            raise _decline("the batch extent must be static")
        expected_root = (
            env.canonical_block_id(leading_block_id),
            m_block_id,
            n_block_id,
        )
        expected_shape = (batch, m, n)

    # A store of epilogue inputs alone is not the family's: it is refused
    # with the rest of the root body (``_require_complete_root``).
    analyzed = analyze_tcgen05_matmul_store_chains(
        graphs, mma_node, adopt_aux_only=False
    )
    if analyzed is None:
        raise _decline("every store of the accumulator must be a supported epilogue")
    stores: list[WarpMmaStoreMatch] = []
    for store_node, chain in analyzed:
        if chain.uses_tensor_only_ops:
            raise _decline("epilogue uses TensorSSA-only operations")
        if len(store_node.args) > 3 and store_node.args[3] is not None:
            raise _decline("a store with extra_mask is not one the family renders")
        out_node = store_node.args[0]
        out_fake = (
            out_node.meta.get("val") if isinstance(out_node, torch.fx.Node) else None
        )
        if not isinstance(out_fake, torch.Tensor):
            raise _decline("the output must be a tensor")
        if out_fake.dtype not in _OUT_DTYPES:
            raise _decline(f"output dtype {out_fake.dtype} is not fp16, bf16 or fp32")
        if out_fake.ndim != len(expected_root):
            raise _decline("the output rank must match the (batch,) M, N grid")
        out_shape = tuple(_static_int(env, size) for size in out_fake.shape)
        if out_shape != expected_shape:
            raise _decline("the output must cover the whole (batch,) M x N problem")
        store_index = store_node.args[1] if len(store_node.args) > 1 else None
        if not isinstance(store_index, (list, tuple)):
            raise _decline("the output store must index whole tiles")
        store_ids = _canonical_block_ids(env, exact_tile_block_ids(env, store_index))
        if store_ids != expected_root:
            raise _decline(
                "the output store must index (batch,) tile_m, tile_n in order"
            )
        out_strides = _static_strides(env, out_fake)
        oes = out_fake.dtype.itemsize
        pair_bytes = 2 * oes
        if out_strides[-1] != 1 or (out_strides[-2] * oes) % pair_bytes:
            raise _decline("output rows must be N-contiguous with even-aligned rows")
        if out_fake.ndim == 3 and (out_strides[0] * oes) % pair_bytes:
            raise _decline("the output batch stride must keep the store pairs aligned")
        aux: list[WarpMmaAuxMatch] = []
        for leaf in chain.auxiliary_tensor_loads:
            if not isinstance(leaf, _AuxiliaryTensorLoadExpr):
                raise _decline("unexpected epilogue leaf")
            aux_node = leaf.load_node.args[0] if leaf.load_node.args else None
            aux_fake = (
                aux_node.meta.get("val")
                if isinstance(aux_node, torch.fx.Node)
                else None
            )
            if not isinstance(aux_fake, torch.Tensor):
                raise _decline("an epilogue aux operand must be a tensor")
            if aux_fake.dtype not in _AUX_DTYPES:
                raise _decline(f"aux dtype {aux_fake.dtype} is not fp16, bf16 or fp32")
            aux_strides = _static_strides(env, aux_fake)
            kind = _aux_kind(leaf, aux_fake, aux_strides)
            if kind == "exact":
                if (
                    aux_fake.ndim != len(expected_root)
                    or tuple(_static_int(env, size) for size in aux_fake.shape)
                    != expected_shape
                ):
                    raise _decline("an exact-shape aux must cover the whole problem")
                aux_index = (
                    leaf.load_node.args[1] if len(leaf.load_node.args) > 1 else None
                )
                if not isinstance(aux_index, (list, tuple)):
                    raise _decline("an exact-shape aux must index whole tiles")
                aux_ids = _canonical_block_ids(
                    env, exact_tile_block_ids(env, aux_index)
                )
                if aux_ids != expected_root:
                    raise _decline(
                        "an exact-shape aux must index (batch,) tile_m, tile_n"
                    )
                aes = aux_fake.dtype.itemsize
                if (aux_strides[-2] * aes) % (2 * aes) or (
                    aux_fake.ndim == 3 and (aux_strides[0] * aes) % (2 * aes)
                ):
                    raise _decline(
                        "exact-shape aux rows must keep the load pairs aligned"
                    )
            elif kind in ("rowvec", "row0"):
                if aux_strides[-1] != 1:
                    raise _decline("an aux row must be contiguous")
                if kind == "row0" and aux_fake.size(1) != n:
                    raise _decline("an aux row must span N")
                if kind == "rowvec" and _static_int(env, aux_fake.shape[0]) != n:
                    raise _decline("an aux row must span N")
            elif _static_int(env, aux_fake.shape[0]) != m:
                raise _decline("a per-row aux must span M")
            aux.append(
                WarpMmaAuxMatch(
                    leaf=leaf, fake=aux_fake, kind=kind, strides=aux_strides
                )
            )
        if len(aux) > 4:
            raise _decline("at most four aux operands per store")
        stores.append(
            WarpMmaStoreMatch(
                store_node=store_node,
                chain=chain,
                fake=out_fake,
                strides=out_strides,
                aux=tuple(aux),
            )
        )
    for index, store in enumerate(stores):
        for earlier in stores[:index]:
            if (
                store.store_node.args[0] is not earlier.store_node.args[0]
                and store.fake is not earlier.fake
                and host_storages_may_alias(
                    env, store.fake, earlier.fake, allow_unbound=allow_unbound
                )
            ):
                raise _decline(
                    "the destinations of two stores may share storage, and "
                    "the family's warps store them in no order"
                )
    positions = {
        node: position
        for graph in {store.store_node.graph for store in stores}
        for position, node in enumerate(graph.nodes)
    }
    for store in stores:
        for aux_match in store.aux:
            load = aux_match.leaf.load_node
            for earlier in stores:
                node = earlier.store_node
                # (a store in another graph is taken to run ahead of the load)
                if (
                    node.graph is load.graph and positions[node] > positions[load]
                ) or not host_storages_may_alias(
                    env, aux_match.fake, earlier.fake, allow_unbound=allow_unbound
                ):
                    continue
                raise _decline(
                    "an aux operand may share storage with the destination of "
                    "a store ahead of its load, and the family reads aux "
                    "operands ahead of every store"
                )
        for scalar in store.chain.runtime_scalars:
            source = scalar.source
            if isinstance(source, torch.fx.Node) and not host_load_is_readonly(
                source, env, graphs, allow_unbound=allow_unbound
            ):
                raise _decline(
                    "a rank-0 load may share storage with the destination of "
                    "a store, and the family loads it where its store "
                    "consumes it"
                )
    return tuple(stores)


def _k_loop_candidates(
    env: CompileEnvironment,
    graphs: Sequence[GraphInfo],
    block_ids: list[int],
    *,
    allow_prologue: bool = False,
) -> list[tuple[Node, _CuteMmaNode]]:
    """The dense matmuls over the K block of the loops over ``block_ids``."""
    from .cute_mma import analyze_cute_mma_node

    k_block_id = env.canonical_block_id(block_ids[0])
    candidates = []
    for graph_info in graphs:
        if getattr(graph_info, "block_ids", None) != block_ids:
            continue
        for node in graph_info.graph.nodes:
            candidate = analyze_cute_mma_node(
                node, graphs=graphs, allow_integer_casts=True
            )
            if (
                candidate is not None
                and (
                    allow_prologue
                    or candidate.operands.prologue is None
                    or candidate.operands.prologue.raw_mode == "tma_shifted"
                )
                and candidate.side_k_reduction is None
                and not candidate.operands.requires_pure_tma_tcgen05
                and env.canonical_block_id(candidate.operands.k_block_id) == k_block_id
            ):
                candidates.append((node, candidate))
    return candidates


def warp_mma_body_reason(
    device_ir: DeviceIR, mma_node: Node, *, separate_launches: bool
) -> str | None:
    """Why the family declines the dense device body around ``mma_node``
    under every config (None: it may lower it), from the graphs of the bind:
    the gates of ``detect_warp_mma_gemm`` and ``_require_complete_root`` that
    read no config. The detector reads the codegen graphs, the sides of a
    branch a config folds away included, so a second product or loop over
    the K block, a K loop the root does not call, a branch in that root, or
    a second root tile grid declines every config of the family.
    ``separate_launches``: each root is its own launch (a fission plan,
    dependent phases, or ordered barrier phases under ``pid_type="flat"``),
    and the detector reads the region of the K loop alone. A root of three
    tile axes without a dense product is the grouped row union, which the
    detector sends to ``detect_warp_mma_grouped_gemm``: the dense body is
    declined here, and the grouped admission
    (``register_grouped_row_union_warp_mma``) decides the family."""
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import RootGraphInfo
    from ..device_ir import control_flow_child_graph_ids
    from .cute_mma import _is_tracing_for_loop_node

    env = CompileEnvironment.current()
    loop = next(
        (info for info in device_ir.graphs if info.graph is mma_node.graph), None
    )
    if not isinstance(loop, ForLoopGraphInfo) or len(loop.block_ids) != 1:
        return "the K reduction must be one device loop"
    block_ids = list(loop.block_ids)
    graphs: list[GraphInfo] = list(device_ir.graphs)
    if separate_launches:
        # The graphs a root that calls the K loop reaches.
        reached: set[int] = set()
        pending = [
            info.graph_id
            for info in graphs
            if isinstance(info, RootGraphInfo)
            and any(
                _is_tracing_for_loop_node(node) and node.args[0] == loop.graph_id
                for node in info.graph.nodes
            )
        ]
        while pending:
            graph_id = pending.pop()
            if graph_id not in reached:
                reached.add(graph_id)
                for node in device_ir.graphs[graph_id].graph.nodes:
                    pending.extend(control_flow_child_graph_ids(node))
        graphs = [info for info in graphs if info.graph_id in reached]
    elif len(device_ir.grid_block_ids) != 1:
        return "the kernel must have one root tile grid"
    try:
        candidates = _k_loop_candidates(env, graphs, block_ids)
        if len(candidates) != 1:
            raise _decline("the K loop must hold exactly one dense matmul")
        node, candidate = candidates[0]
        # (asked while the kernel is bound, ahead of the bound aliasing
        # facts: ``warp_mma_store_matches``'s ``allow_unbound``)
        stores = warp_mma_store_matches(
            graphs, node, candidate.operands, env=env, allow_unbound=True
        )
        _require_complete_root(
            graphs,
            k_block_ids=block_ids,
            store_nodes={store.store_node for store in stores},
        )
    except exc.BackendUnsupported as error:
        return str(error)
    return None


def _require_complete_root(
    graphs: Sequence[object], *, k_block_ids: list[int], store_nodes: set[Node]
) -> None:
    """The family replaces the whole device body: decline unless the kernel is
    exactly the root tile loop around the matched GEMM.

    The K loop body is already exclusive (``analyze_cute_mma_node``); here the
    root graph that calls the K loop may hold only the matched stores and
    their read-only chains, the accumulator init, the K-loop node and
    read-only (pure) nodes -- an unrelated store or atomic in that root fails
    closed, where the whole-body replacement would otherwise drop it silently.
    Other root graphs are separate fission regions (their own launches, e.g.
    the operand materialization of the bf16 x int16 example) and are left to
    their own lowering; any other device loop must belong to one of them.
    """
    from ...language import _tracing_ops
    from ...language import creation_ops
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import RootGraphInfo
    from .cute_mma import _is_tracing_for_loop_node
    from .fold_noop_stores import _is_read_only

    k_graphs = [
        graph for graph in graphs if getattr(graph, "block_ids", None) == k_block_ids
    ]
    if len(k_graphs) != 1 or not isinstance(k_graphs[0], ForLoopGraphInfo):
        raise _decline("the K reduction must be one device loop")
    k_graph_id = k_graphs[0].graph_id
    roots = [
        graph
        for graph in graphs
        if isinstance(graph, RootGraphInfo)
        and any(
            _is_tracing_for_loop_node(node) and node.args[0] == k_graph_id
            for node in graph.graph.nodes
        )
    ]
    if len(roots) != 1:
        raise _decline("exactly one root tile loop must call the K loop")
    root = roots[0]
    loops = [node for node in root.graph.nodes if _is_tracing_for_loop_node(node)]
    if len(loops) != 1:
        raise _decline("the root tile loop must hold exactly the K loop")
    for node in root.graph.nodes:
        if node.op in ("placeholder", "output", "get_attr"):
            continue
        if node in store_nodes or node is loops[0]:
            continue
        if node.op == "call_function" and node.target in (
            creation_ops.full,
            _tracing_ops._new_var,
            _tracing_ops._phi,
        ):
            continue
        if not _is_read_only(node):
            raise _decline(
                "the root tile loop may only hold the GEMM and its stores "
                f"({node.target} is not part of it)"
            )


def _device_sm_count(device: torch.device) -> int:
    from .tcgen05.search_plan import _cuda_num_sms_or_zero

    return _cuda_num_sms_or_zero(device)


def emit_warp_mma_gemm_module_statements(cg: GenerateAST) -> None:
    """Emit the once-per-module import of the register-MMA runtime helpers."""
    if getattr(cg, "_helion_warp_mma_module_emitted", False):
        return
    cg._helion_warp_mma_module_emitted = True  # type: ignore[attr-defined]
    for stmt in ast.parse(_PREAMBLE).body:
        cg.module_statements.append(stmt)


def codegen_warp_mma_gemm(cg: GenerateAST) -> bool:
    """Replace the device body by the register-MMA GEMM of the recorded match."""
    from .cute_mma import grouped_sink_alias_plan
    from .cute_mma import grouped_sink_compiled_strides
    from .memory_ops import traced_base_is_aligned

    df = cg.device_function
    match = df.cute_state.root_plans.warp_mma_gemm_plan
    if match is None:
        return False
    env = CompileEnvironment.current()
    a_arg = df.tensor_arg(match.lhs_fake)
    b_arg = df.tensor_arg(match.rhs_fake)
    # The wrapper checks the actual A/B pointers and every paired
    # transfer (emit_warp_mma_gemm). Keep these schedules even if an
    # opaque call could have moved a tensor since entry.
    for fake, what in ((match.lhs_fake, "A"), (match.rhs_fake, "B")):
        if not traced_base_is_aligned(env, fake, 16):
            raise _decline(f"the {what} base must be provably 16-byte aligned")
    out_args = []
    aux_args: list[list[str]] = []
    # Outputs and aux operands move as 4- / 8-byte pairs when their base is
    # provably pair-aligned (inputs, exact views of inputs, fresh wrapper
    # allocations); anything else (a closure-captured bias row, say) moves
    # element by element, which torch's element alignment always allows.
    out_pairs: list[bool] = []
    aux_pairs: list[list[bool]] = []
    # The arguments that the body moves as pairs, each with the bytes of its
    # pair: the bind proved their bases, and the wrapper holds a launch's
    # pointers to the same boundary (``emit_warp_mma_gemm``).
    pair_bytes: dict[str, int] = {}
    for store in match.stores:
        out_arg = df.tensor_arg(store.fake)
        out_args.append(out_arg.name)
        out_pairs.append(
            traced_base_is_aligned(env, store.fake, 2 * store.fake.dtype.itemsize)
        )
        if out_pairs[-1]:
            pair_bytes[out_arg.name] = 2 * store.fake.dtype.itemsize
        names: list[str] = []
        pairs: list[bool] = []
        for aux in store.aux:
            aux_arg = df.tensor_arg(aux.fake)
            names.append(aux_arg.name)
            pairs.append(
                traced_base_is_aligned(env, aux.fake, 2 * aux.fake.dtype.itemsize)
            )
            # (a column vector moves element by element whatever its base)
            if pairs[-1] and aux.kind != "colvec":
                pair_bytes[aux_arg.name] = 2 * aux.fake.dtype.itemsize
        aux_args.append(names)
        aux_pairs.append(pairs)
    df.placeholder_args.update((a_arg.name, b_arg.name, *out_args))
    for names in aux_args:
        df.placeholder_args.update(names)
    offsets_name: str | None = None
    if match.grouped is not None:
        offsets_arg = df.tensor_arg(match.grouped.offsets_fake)
        offsets_name = offsets_arg.name
        df.placeholder_args.add(offsets_name)
    emit_warp_mma_gemm_module_statements(cg)
    plan: dict[str, object] = {
        "kind": WARP_MMA_PLAN_KIND,
        "total_tiles": match.total_tiles,
        "threads": match.threads,
        "bm": match.bm,
        "bn": match.bn,
        "bk": match.bk,
        "warps": match.warps,
        # ``*_name`` keys resolve to launcher argument positions (the body
        # bakes every stride, so the launcher never stages these operands
        # through copies: under-aligned A / B bases are refused at compile
        # time, outputs and aux rows fall back to element accesses).
        "lhs_name": a_arg.name,
        "rhs_name": b_arg.name,
        "out_name": out_args[0],
    }
    # The body takes every tensor from its pointer by the strides of the
    # match and walks the tiles of the bind's extents, all literals of its
    # text, whatever tensor a launch brings: a transposed contiguous operand
    # of the same sizes would be read in the bind's order, and an operand
    # of fewer rows past its end. The plan names each tensor with those
    # strides and the sizes that the trace holds as constants
    # (``stride_names`` resolves to ``stride_idx``; None for a size that is
    # none), and the launcher holds a launch to them
    # (``launcher._validate_held_layouts``). It names the tensors that the
    # body stores into and does not load as well (``held_stored``): the
    # body stores the bind's extents alone, so such an output of a launch
    # may have more of a dimension than the bind's had (rows to spare),
    # and not less. A tensor that the body also loads is held to the
    # bind's sizes: of A stored in place the source computes every row of
    # the tensor it is handed (its loops take their extents from it), and
    # the body the bind's rows alone. The rule is by the name, so an input
    # of the epilogue that is stored in place is held to the bind's sizes
    # too, though the source stores the operands' rows alone into one with
    # rows to spare (a conservative refusal).
    held: dict[str, tuple[torch.Tensor, tuple[int, ...]]] = {
        a_arg.name: (match.lhs_fake, match.lhs_strides),
        b_arg.name: (match.rhs_fake, match.rhs_strides),
    }
    for store, out_name, names in zip(match.stores, out_args, aux_args, strict=True):
        held[out_name] = (store.fake, store.strides)
        held.update(
            (name, (aux.fake, aux.strides))
            for name, aux in zip(names, store.aux, strict=True)
        )
    plan["stride_names"] = list(held)
    plan["held_strides"] = [list(strides) for _, strides in held.values()]
    plan["held_sizes"] = [
        [_static_int(env, size) for size in fake.shape] for fake, _ in held.values()
    ]
    loaded = {a_arg.name, b_arg.name, *(name for names in aux_args for name in names)}
    plan["held_stored"] = [name in out_args and name not in loaded for name in held]
    if pair_bytes:
        # ``pair_names`` resolves to ``pair_idx`` the same way; the names
        # stay for the wrapper's refusal.
        plan["pair_names"] = list(pair_bytes)
        plan["pair_bytes"] = list(pair_bytes.values())
    if offsets_name is not None:
        plan["offsets_name"] = offsets_name
    if match.grouped is not None and not match.grouped.sink_guarded_at_launch:
        # The body loads one entry more than it has groups, each at a
        # multiple of the stride that the bind's offsets had: both numbers
        # are literals of its text, whatever tensor a launch brings. Into
        # an output that is proved fresh no guard holds a launch's offsets
        # to them, so the plan names the offsets (``layout_name`` resolves
        # to ``layout_idx``), their sizes and their stride, and the
        # launcher holds a launch to them
        # (``launcher._validate_held_layouts``).
        plan["layout_name"] = offsets_name
        plan["layout_sizes"] = [match.grouped.groups + 1]
        plan["layout_strides"] = [match.grouped.offsets_stride]
    first_aux = aux_args[0] if aux_args else []
    if first_aux:
        plan["epi_aux_count"] = len(first_aux)
        for index, name in enumerate(first_aux):
            plan[f"epi_aux{index}_name"] = name
    # ``cute_pdl``: launched as a programmatic dependent of the previous
    # kernel in the stream; the body waits before its first global access
    # and releases its dependents once the last MMA is issued (the plan's
    # ``use_pdl`` keeps the generic top-of-kernel wait out, see
    # ``passes.pdl.pdl_applies``).
    pdl = df.config.get("cute_pdl") is True and (
        (capability := env.config_spec.target_device_capability) is not None
        and capability >= (9, 0)
    )
    if pdl:
        plan["use_pdl"] = True
    cute_codegen_state(cg).wrapper_plans.append(plan)
    if match.grouped is not None and match.grouped.sink_guarded_at_launch:
        cute_codegen_state(cg).wrapper_plans.append(
            grouped_sink_alias_plan(cg, df, match.stores[0].fake)
        )
        # The body takes every tensor from its pointer by the strides of the
        # match: the guard measures the launch's tensors by them.
        compiled = [
            (match.lhs_fake, match.lhs_strides),
            (match.rhs_fake, match.rhs_strides),
            (match.grouped.offsets_fake, (match.grouped.offsets_stride,)),
        ]
        for store in match.stores:
            compiled.append((store.fake, store.strides))
            compiled.extend((aux.fake, aux.strides) for aux in store.aux)
        for fake, strides in compiled:
            grouped_sink_compiled_strides(cg, df, fake, strides)
    df.body = emit_warp_mma_gemm_body(
        df,
        match,
        a_name=a_arg.name,
        b_name=b_arg.name,
        out_names=out_args,
        aux_names=aux_args,
        out_pairs=out_pairs,
        aux_pairs=aux_pairs,
        pdl=pdl,
        offsets_name=offsets_name,
    ).statements
    df.preamble = []
    return True


def _swizzled_chunk(row: str, chunk: str, chunks_per_row: int) -> str:
    """Swizzled 16-byte chunk index: the eight consecutive rows one ldmatrix
    reads at one logical chunk land on eight distinct bank groups (rows
    narrower than 128 B already spread over the banks and share a group)."""
    if chunks_per_row >= 8:
        return f"(({chunk}) ^ (({row}) % 8))"
    if chunks_per_row == 1:
        return f"({chunk})"
    rows_per_group = 8 // chunks_per_row
    return f"(({chunk}) ^ ((({row}) // {rows_per_group}) % {chunks_per_row}))"


def emit_warp_mma_gemm_device_body(
    df: DeviceFunction,
    match: CuteWarpMmaGemmMatch,
    *,
    a_name: str,
    b_name: str,
    out_names: list[str],
    aux_names: list[list[str]],
    out_pairs: list[bool] | None = None,
    aux_pairs: list[list[bool]] | None = None,
    pdl: bool = False,
    offsets_name: str | None = None,
) -> list[ast.AST]:
    """Render the register-MMA GEMM body (see the module docstring).

    ``out_pairs`` / ``aux_pairs`` say which outputs and aux operands may move
    as element pairs (pair-aligned bases); the rest move element by element.
    ``pdl``: wait on the previous grid ahead of the first global access (the
    aux loads and operand packets) and release the dependents after the last
    MMA, ahead of the output stores.  ``offsets_name`` (a grouped row union):
    the group offsets whose clamped intervals gate the stores row by row.
    """
    if out_pairs is None:
        out_pairs = [True] * len(match.stores)
    if aux_pairs is None:
        aux_pairs = [[True] * len(store.aux) for store in match.stores]
    from .row_resident_codegen import _scalar_epilogue

    rt = _RUNTIME
    dtype = match.dtype
    kind = warp_mma_dtype_kind(dtype)
    assert kind is not None
    es = dtype.itemsize
    bm, bn, bk, warps = match.bm, match.bn, match.bk, match.warps
    m, n, k = match.m, match.n, match.k
    # ``WARP_MMA_K_SPLIT_KEY``: ``k_split`` warps on the atoms of each of the
    # tile's ``warps`` warps; warp ``w`` of the CTA is K-split warp
    # ``w // warps`` of tile warp ``w % warps``.
    k_split = match.k_split
    assert k_split == 1 or (match.grouped is None and match.lhs_cast is None)
    assert k_split == 1 or match.rhs_cast is None
    wm, wn = match.warp_layout
    wtm, wtn = bm // wm, bn // wn
    atoms_m, atoms_n = wtm // 16, wtn // 8
    k_step = warp_mma_k_step(dtype)
    steps = bk // k_step
    nk = k // bk
    threads = match.threads
    npn, npm = n // bn, warp_mma_m_tiles(m, bm)
    # A partial last M tile (M is not whole tiles, or shorter than one):
    # the rows past M issue no A packets (their shared rows stay as they
    # are: an MMA row reads its own A row alone, so they reach no stored
    # element), read the last row of M in their per-row aux loads, and
    # store nothing.
    partial_m = m % bm != 0
    assert not partial_m or match.grouped is None
    mma = {"e4m3": f"{rt}.mma_e4m3", "f16": f"{rt}.mma_f16", "bf16": f"{rt}.mma_bf16"}[
        kind
    ]
    # ---- global strides in bytes
    a_batch = match.lhs_strides[0] * es if match.lhs_fake.ndim == 3 else 0
    if match.lhs_m_major:
        a_row = match.lhs_strides[-1] * es  # one k column of A (M contiguous)
    else:
        a_row = match.lhs_strides[-2] * es  # one m row of A (K contiguous)
    b_batch = match.rhs_strides[0] * es if match.rhs_fake.ndim == 3 else 0
    if match.rhs_k_major:
        b_row = match.rhs_strides[-1] * es  # one n column of B (K contiguous)
    else:
        b_row = match.rhs_strides[-2] * es  # one k row of B (N contiguous)
    # ---- smem tiles per K chunk (an M-contiguous A is staged as bk rows of
    # bm elements, the layout its coalesced packets and ldmatrix.trans read)
    if match.lhs_m_major:
        ra, a_rows = bm * es, bk
    else:
        ra, a_rows = bk * es, bm
    cpr_a = ra // 16
    a_chunk = a_rows * ra
    if match.rhs_k_major:
        rb, b_rows = bk * es, bn
    else:
        rb, b_rows = bn * es, bk
    cpr_b = rb // 16
    b_chunk = b_rows * rb
    # The K chunks in shared memory at once: all of them, or the ring.
    ring = match.staged_chunks
    smem_bytes = ring * (a_chunk + b_chunk)
    a_packets = a_chunk // 16
    b_packets = b_chunk // 16
    lines: list[str] = []
    emit = lines.append
    emit("wm_tidx, _, _ = cute.arch.thread_idx()")
    emit("wm_warp = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
    emit("wm_lane = wm_tidx % 32")
    emit("wm_g = wm_lane // 4")
    emit("wm_c = wm_lane % 4")
    emit("wm_l8 = wm_lane % 8")
    emit("wm_lq = wm_lane // 8")
    emit("wm_pid = cutlass.Int32(cute.arch.block_idx()[0])")
    emit(f"wm_pn = wm_pid % {npn}")
    emit(f"wm_pm = (wm_pid // {npn}) % {npm}")
    emit(f"wm_pb = wm_pid // {npn * npm}")
    if k_split > 1:
        emit(f"wm_ks = wm_warp // {warps}")
        emit(f"wm_wmi = (wm_warp % {warps}) // {wn}")
        emit(f"wm_wni = (wm_warp % {warps}) % {wn}")
    else:
        emit(f"wm_wmi = wm_warp // {wn}")
        emit(f"wm_wni = wm_warp % {wn}")
    emit(f"wm_m0 = wm_pm * {bm}")
    emit(f"wm_n0 = wm_pn * {bn}")
    # ``cute_warp_mma_aux_load="staged"``: one 8-byte slot per thread and
    # aux load behind the ring (see the aux loads below), where the CTA's
    # budget and the SM's residency allow.
    # The K-split warps' exchange slots, behind the ring and the aux slots.
    split_slot_bytes = warp_mma_k_split_slot_bytes(
        bm=bm, bn=bn, warps=warps, k_split=k_split
    )
    aux_slot_bytes = 0
    if match.aux_load == WARP_MMA_AUX_LOAD_STAGED:
        aux_slot_bytes = warp_mma_aux_slot_bytes(
            loads=sum(
                _aux_load_count(aux.kind, atoms_m, atoms_n)
                for store in match.stores
                for aux in store.aux
            ),
            threads=threads,
            ring_smem_bytes=smem_bytes + split_slot_bytes,
            tiles=match.total_tiles,
            num_sms=_device_sm_count(match.lhs_fake.device),
        )
    emit(
        f"wm_smem = cute.arch.alloc_smem(cutlass.Uint8, {smem_bytes + threads * aux_slot_bytes + split_slot_bytes}, alignment=128)"
    )
    emit("wm_s_a = cutlass.Int32(wm_smem.toint())")
    emit(f"wm_s_b = wm_s_a + {ring * a_chunk}")
    if aux_slot_bytes:
        emit(f"wm_s_x = wm_s_a + {smem_bytes}")
    if split_slot_bytes:
        emit(f"wm_s_r = wm_s_a + {smem_bytes + threads * aux_slot_bytes}")
    emit(
        f"wm_a_g = {a_name}.iterator.toint() + cutlass.Int64(wm_pb) * {a_batch} "
        f"+ cutlass.Int64(wm_m0) * {es if match.lhs_m_major else a_row}"
    )
    if match.rhs_k_major:
        emit(
            f"wm_b_g = {b_name}.iterator.toint() + cutlass.Int64(wm_pb) * {b_batch} "
            f"+ cutlass.Int64(wm_n0) * {b_row}"
        )
    else:
        emit(
            f"wm_b_g = {b_name}.iterator.toint() + cutlass.Int64(wm_pb) * {b_batch} "
            f"+ cutlass.Int64(wm_n0) * {es}"
        )
    # The lane's output / aux coordinates: rows g and g+8 of every atom row,
    # columns 2c and 2c+1 of every atom column.
    emit(f"wm_row = wm_m0 + wm_wmi * {wtm} + wm_g")
    emit(f"wm_col = wm_n0 + wm_wni * {wtn} + 2 * wm_c")

    if pdl:
        # Programmatic dependent launch: everything above is address math
        # and the shared allocation; every global access follows this wait.
        emit("cute.arch.griddepcontrol_wait()")
    # ---- grouped row union: the clamped group intervals (the row-union
    # carrier's normalization: a negative or reversed interval is empty, an
    # overlong one is cut at m) and, per output row of the lane, whether some
    # group owns it.  The offsets are a few uniform words; every thread reads
    # them (L1 broadcast, plain loads the compiler may batch with the
    # operand packets; they follow the dependent-launch wait above) and the
    # chains are warp-uniform per row.
    row_selected: dict[tuple[int, int], str] = {}
    # (the lane's rows of a partial M tile, clamped to the last row of M:
    # where a per-row aux operand is read for a row past it)
    row_clamped: dict[tuple[int, int], str] = {}
    if partial_m:
        for am in range(atoms_m):
            for half in range(2):
                row_clamped[(am, half)] = f"wm_rc_{am}_{half}"
                emit(
                    f"wm_rc_{am}_{half} = min(wm_row + {am * 16 + 8 * half}, "
                    f"cutlass.Int32({m - 1}))"
                )
    if partial_m:
        for am in range(atoms_m):
            for half in range(2):
                name = f"wm_sel_{am}_{half}"
                row_selected[(am, half)] = name
                emit(f"{name} = wm_row + {am * 16 + 8 * half} < {m}")
    if match.grouped is not None:
        assert offsets_name is not None
        grouped = match.grouped
        for g in range(grouped.groups + 1):
            emit(
                f"wm_off_{g} = cutlass.Int32(({offsets_name}.iterator + "
                f"cutlass.Int64({g * grouped.offsets_stride})).load())"
            )
        for g in range(grouped.groups):
            emit(f"wm_ext_{g} = max(wm_off_{g + 1} - wm_off_{g}, cutlass.Int32(0))")
            start = f"wm_off_{g}"
            if grouped.arange_rows is not None:
                # Keep the count at the offsets' width. Only the exclusive
                # end is compared with the narrower arange index.
                start = f"wm_raw_start_{g}"
                for line in grouped.arange_rows.interval(
                    start, f"wm_off_{g + 1}", f"wm_ext_{g}"
                ):
                    emit(line)
            emit(
                f"wm_start_{g} = min(max({start}, cutlass.Int32(0)), cutlass.Int32({m}))"
            )
            emit(
                f"wm_end_{g} = wm_start_{g} + min(max(wm_ext_{g} + min({start}, "
                f"cutlass.Int32(0)), cutlass.Int32(0)), cutlass.Int32({m}) - wm_start_{g})"
            )
        for am in range(atoms_m):
            for half in range(2):
                name = f"wm_sel_{am}_{half}"
                row_selected[(am, half)] = name
                emit(f"wm_r_{am}_{half} = wm_row + {am * 16 + 8 * half}")
                # Right-nested: the DSL preprocessor copies the accumulated
                # left operand of a flat ``or`` chain four times per term.
                terms = [
                    f"(wm_start_{g} <= wm_r_{am}_{half} and wm_r_{am}_{half} < wm_end_{g})"
                    for g in range(grouped.groups)
                ]
                selected = terms[-1]
                for term in reversed(terms[:-1]):
                    selected = f"{term} or ({selected})"
                emit(f"{name} = {selected}")
    # ---- aux loads (``WARP_MMA_AUX_LOAD_KEY``).  ``entry``: global loads
    # here, so their latency overlaps the operands'.  ``staged``: each
    # thread copies the 4-byte words it reads into a slot of its own with
    # ``cp.async`` packets that join the entry ring's last commit group, and
    # reads them back from shared memory in front of the epilogue, behind
    # the K loop's last wait: no warp waits for an aux row, but for one
    # with a thread at an operand's edge whose words reach past it, which
    # loads its elements here (``_emit_staged_aux_load``).  The slots sit
    # behind the ring; where they would not fit the CTA's budget, or would
    # push a resident grid into waves, the loads stay global loads.
    aux_value: dict[tuple[int, int, int, int, int], str] = {}
    # (value names, global address, dtype, pair-aligned, the operand's first
    # byte and its bytes): one element, or two adjacent ones, at the address.
    aux_loads: list[
        tuple[tuple[str, ...], str, torch.dtype, bool, tuple[str, int]]
    ] = []
    for si, store in enumerate(match.stores):
        for li, aux in enumerate(store.aux):
            name = aux_names[si][li]
            adt = aux.fake.dtype
            aes = adt.itemsize
            # The operand's own bytes, first element to last (its strides
            # are not negative): what a staged copy may read.
            if aux.kind in ("rowvec", "row0"):
                last = (n - 1) * aux.strides[-1]
            elif aux.kind == "colvec":
                last = (m - 1) * aux.strides[0]
            else:
                last = (m - 1) * aux.strides[-2] + (n - 1) * aux.strides[-1]
                if aux.fake.ndim == 3:
                    last += (match.batch - 1) * aux.strides[0]
            span = (f"{name}.iterator.toint()", (last + 1) * aes)
            if aux.kind in ("rowvec", "row0"):
                col_stride = aux.strides[-1] * aes
                emit(
                    f"wm_x{si}_{li} = {name}.iterator.toint() + cutlass.Int64(wm_col) * {col_stride}"
                )
                for an in range(atoms_n):
                    off = an * 8 * col_stride
                    lo, hi = f"wm_v{si}_{li}_{an}_0", f"wm_v{si}_{li}_{an}_1"
                    aux_loads.append(
                        (
                            (lo, hi),
                            f"wm_x{si}_{li} + cutlass.Int64({off})",
                            adt,
                            aux_pairs[si][li],
                            span,
                        )
                    )
                    for am in range(atoms_m):
                        for j in range(4):
                            aux_value[(si, li, am, an, j)] = lo if j % 2 == 0 else hi
            elif aux.kind == "colvec":
                row_stride = aux.strides[0] * aes
                if partial_m:
                    emit(f"wm_x{si}_{li} = {name}.iterator.toint()")
                else:
                    emit(
                        f"wm_x{si}_{li} = {name}.iterator.toint() + cutlass.Int64(wm_row) * {row_stride}"
                    )
                for am in range(atoms_m):
                    for half in range(2):
                        off = (am * 16 + 8 * half) * row_stride
                        value = f"wm_v{si}_{li}_{am}_{half}"
                        aux_loads.append(
                            (
                                (value,),
                                f"wm_x{si}_{li} + cutlass.Int64({row_clamped[(am, half)]}) * {row_stride}"
                                if partial_m
                                else f"wm_x{si}_{li} + cutlass.Int64({off})",
                                adt,
                                False,
                                span,
                            )
                        )
                        for an in range(atoms_n):
                            for j in (0, 1) if half == 0 else (2, 3):
                                aux_value[(si, li, am, an, j)] = value
            else:
                x_batch = aux.strides[0] * aes if aux.fake.ndim == 3 else 0
                x_row = aux.strides[-2] * aes
                if partial_m:
                    emit(
                        f"wm_x{si}_{li} = {name}.iterator.toint() + cutlass.Int64(wm_pb) * {x_batch} "
                        f"+ cutlass.Int64(wm_col) * {aes}"
                    )
                else:
                    emit(
                        f"wm_x{si}_{li} = {name}.iterator.toint() + cutlass.Int64(wm_pb) * {x_batch} "
                        f"+ cutlass.Int64(wm_row) * {x_row} + cutlass.Int64(wm_col) * {aes}"
                    )
                for am in range(atoms_m):
                    for an in range(atoms_n):
                        for half in range(2):
                            off = (am * 16 + 8 * half) * x_row + an * 8 * aes
                            lo = f"wm_v{si}_{li}_{am}_{an}_{half}_0"
                            hi = f"wm_v{si}_{li}_{am}_{an}_{half}_1"
                            aux_loads.append(
                                (
                                    (lo, hi),
                                    f"wm_x{si}_{li} + cutlass.Int64({row_clamped[(am, half)]}) * {x_row} "
                                    f"+ cutlass.Int64({an * 8 * aes})"
                                    if partial_m
                                    else f"wm_x{si}_{li} + cutlass.Int64({off})",
                                    adt,
                                    aux_pairs[si][li],
                                    span,
                                )
                            )
                            aux_value[(si, li, am, an, 2 * half)] = lo
                            aux_value[(si, li, am, an, 2 * half + 1)] = hi
    aux_packets: list[str] = []
    aux_readback: list[str] = []
    if aux_slot_bytes:
        for index, (targets, address, adt, paired, span) in enumerate(aux_loads):
            slot = f"wm_s_x + wm_tidx * {aux_slot_bytes} + {_AUX_SLOT_BYTES * index}"
            _emit_staged_aux_load(
                emit,
                aux_packets.append,
                aux_readback.append,
                index,
                targets,
                address,
                slot,
                adt,
                rt,
                paired=paired,
                span=span,
            )
    else:
        for targets, address, adt, paired, _span in aux_loads:
            if len(targets) == 2:
                _emit_pair_load(
                    emit, targets[0], targets[1], address, adt, rt, paired=paired
                )
            else:
                _emit_scalar_load(emit, targets[0], address, adt, rt)

    # ---- operand packets: one commit group per K chunk; the whole K (or
    # the ring's first chunks) issued before the first wait.  An operand the
    # matmul reads as loaded moves by
    # ``cp.async``; a cast operand (an int16 tile the program casts to the
    # half dtype) is loaded into registers here -- every packet of the
    # thread in flight at once -- and converted into its shared-memory slot
    # by ``convert_pending`` once all packets are issued, so the conversion
    # pays one DRAM latency, not one per packet.
    pending: list[tuple[str, str, int]] = []  # (words prefix, smem slot, packets)
    # The L2 cache policy word of each operand's packets (one
    # ``createpolicy`` per operand; a hinted ``cp.async`` runs under the
    # launcher's SASS check, ``cute_mma_dag.MMA_DAG_HINTED_CP_ASYNC_CHECK``,
    # and renders plain where no disassembler can verify it).
    policy_words: dict[str, str] = {}
    if hinted_cp_async_available():
        for tag, policy, cast in (
            ("a", match.l2_policy_a, match.lhs_cast),
            ("b", match.l2_policy_b, match.rhs_cast),
        ):
            if policy != TCGEN05_L2_POLICY_NONE and cast is None:
                emit(f"wm_pol_{tag} = {rt}.l2_policy_{policy}()")
                policy_words[tag] = f"wm_pol_{tag}"
    if policy_words:
        from .cute_mma_dag import MMA_DAG_HINTED_CP_ASYNC_CHECK

        lanes = df.cute_state.lanes
        if MMA_DAG_HINTED_CP_ASYNC_CHECK not in lanes.sass_checks:
            lanes.sass_checks = (*lanes.sass_checks, MMA_DAG_HINTED_CP_ASYNC_CHECK)

    def cast_helper(cast: torch.dtype, source: torch.dtype) -> str:
        from .cute_mma import _MMA_INTEGER_CAST_SOURCES

        source_kind = _MMA_INTEGER_CAST_SOURCES[source]
        target_kind = "bf16" if cast == torch.bfloat16 else "f16"
        return f"{rt}.cvt_{source_kind}x8_{target_kind}_sts"

    def issue(
        *,
        tag: str,
        chunk: int,
        tile: str,
        packets: int,
        cpr: int,
        row_bytes: int,
        gsrc: str,
        cast: torch.dtype | None,
    ) -> None:
        reps = max(1, packets // threads)
        for rep in range(reps):
            name = f"wm_{tag}{chunk}_{rep}"
            if tag == "a" and partial_m:
                # A partial last M tile issues the A packets of its rows
                # inside M alone: a K-contiguous A's packet row is a row of
                # M; an M-contiguous A's 16-byte chunk holds ``16 // es``
                # rows of M, whole chunks inside M as M is whole 16-row
                # atoms there (``warp_mma_admission_reason``). The shared
                # rows past M stay unwritten. Copying the last row of M
                # into them instead costs time: nine packet rows of one
                # row's lines in flight at once ran bf16 8x4096x4096
                # 9.58 us against 8.75 (GB300, CUDA graphs over cold
                # inputs, [16, 32, 128] on two warps, a 12-chunk ring).
                # One flag carries the lane guard too.
                assert cast is None
                idx = f"({rep * threads} + wm_tidx)" if rep else "wm_tidx"
                emit(f"wm_prow = {idx} // {cpr}")
                emit(f"wm_pch = {idx} % {cpr}")
                inside = (
                    f"wm_m0 + wm_pch * {16 // es} < {m}"
                    if match.lhs_m_major
                    else f"wm_m0 + wm_prow < {m}"
                )
                if packets < threads:
                    inside = f"wm_tidx < {packets} and {inside}"
                emit(f"wm_pin = {inside}")
                emit("if wm_pin:")
                swz = _swizzled_chunk("wm_prow", "wm_pch", cpr)
                slot = f"{tile} + wm_prow * {row_bytes} + {swz} * 16"
                if tag in policy_words:
                    emit(
                        f"    {rt}.cp_async_16_l2({slot}, {gsrc}, {policy_words[tag]})"
                    )
                else:
                    emit(f"    {rt}.cp_async_16({slot}, {gsrc})")
                continue
            if packets < threads:
                if cast is not None:
                    # Values assigned under the lane guard must exist before
                    # it (the DSL merges the branches).
                    emit(f"{name}_s = cutlass.Int32(0)")
                    emit(
                        "; ".join(f"{name}_w{j} = cutlass.Uint32(0)" for j in range(4))
                    )
                emit(f"if wm_tidx < {packets}:")
                indent, idx = "    ", "wm_tidx"
            else:
                indent, idx = "", (f"({rep * threads} + wm_tidx)" if rep else "wm_tidx")
            emit(f"{indent}wm_prow = {idx} // {cpr}")
            emit(f"{indent}wm_pch = {idx} % {cpr}")
            swz = _swizzled_chunk("wm_prow", "wm_pch", cpr)
            slot = f"{tile} + wm_prow * {row_bytes} + {swz} * 16"
            if cast is None and tag in policy_words:
                emit(
                    f"{indent}{rt}.cp_async_16_l2({slot}, {gsrc}, {policy_words[tag]})"
                )
            elif cast is None:
                emit(f"{indent}{rt}.cp_async_16({slot}, {gsrc})")
            else:
                emit(f"{indent}{name}_s = {slot}")
                emit(
                    f"{indent}{name}_w0, {name}_w1, {name}_w2, {name}_w3 = "
                    f"{rt}.ldg_v4_b32({gsrc})"
                )
                pending.append(
                    (
                        name,
                        cast_helper(
                            cast,
                            match.lhs_fake.dtype
                            if tag == "a"
                            else match.rhs_fake.dtype,
                        ),
                        packets,
                    )
                )

    def convert_pending() -> None:
        for name, helper, packets in pending:
            guard = packets < threads
            indent = "    " if guard else ""
            if guard:
                emit(f"if wm_tidx < {packets}:")
            emit(
                f"{indent}{helper}({name}_s, {name}_w0, {name}_w1, {name}_w2, {name}_w3)"
            )
        pending.clear()

    def pending_words() -> int:
        # each pending packet holds four 32-bit words per thread
        return 4 * len(pending)

    def issue_chunk(i: int, slot: int) -> None:
        """K chunk ``i`` of both operands into ring slot ``slot``, as one
        commit group."""
        # Cast packets wait in registers until they are converted; keep the
        # words in flight under a budget (a thread holding every chunk of a
        # K=256 int16 operand would carry 256 live words and spill) by
        # converting what is pending before issuing a chunk that would exceed
        # it. Converted packets reach shared memory ahead of the first
        # chunk's wait + barrier like the rest.
        if pending_words() >= _CAST_PACKET_WORDS_IN_FLIGHT:
            convert_pending()
        if match.lhs_m_major:
            a_gsrc = f"wm_a_g + cutlass.Int64({i * bk} + wm_prow) * {a_row} + cutlass.Int64(wm_pch * 16)"
        else:
            a_gsrc = f"wm_a_g + cutlass.Int64(wm_prow) * {a_row} + cutlass.Int64({i * bk * es} + wm_pch * 16)"
        issue(
            tag="a",
            chunk=i,
            tile=f"(wm_s_a + {slot * a_chunk})",
            packets=a_packets,
            cpr=cpr_a,
            row_bytes=ra,
            gsrc=a_gsrc,
            cast=match.lhs_cast,
        )
        if match.rhs_k_major:
            gsrc = f"wm_b_g + cutlass.Int64(wm_prow) * {b_row} + cutlass.Int64({i * bk * es} + wm_pch * 16)"
        else:
            gsrc = f"wm_b_g + cutlass.Int64({i * bk} + wm_prow) * {b_row} + cutlass.Int64(wm_pch * 16)"
        issue(
            tag="b",
            chunk=i,
            tile=f"(wm_s_b + {slot * b_chunk})",
            packets=b_packets,
            cpr=cpr_b,
            row_bytes=rb,
            gsrc=gsrc,
            cast=match.rhs_cast,
        )
        if i == ring - 1:
            # The aux packets: behind every operand packet of the entry
            # ring, in the group the K loop waits for last of them.
            for line in aux_packets:
                emit(line)
        emit("cute.arch.cp_async_commit_group()")

    for i in range(ring):
        issue_chunk(i, i)
    # The converted packets land in shared memory before the first chunk's
    # wait + barrier below, which publishes them like the cp.async packets.
    convert_pending()
    # ---- accumulators
    for am in range(atoms_m):
        for an in range(atoms_n):
            emit(
                "; ".join(
                    f"wm_acc_{am}_{an}_{j} = cutlass.Float32(0.0)" for j in range(4)
                )
            )
    # ---- per-lane ldmatrix row / chunk terms.
    if match.lhs_m_major:
        # A x4.trans over the [k][m] tile: lanes 0-7 (k rows 0-7, m chunk 0)
        # a0; 8-15 (k 0-7, m chunk 1) a1; 16-23 (k 8-15, m chunk 0) a2; 24-31
        # (k 8-15, m chunk 1) a3 -- the transposed delivery hands lane (g, c)
        # A[m = g][k = 2c, 2c + 1] of each 8x8 block, the row-major fragment.
        emit("wm_arow = wm_l8 + 8 * (wm_lq // 2)")
        emit(f"wm_achunk = wm_wmi * {wtm * es // 16} + wm_lq % 2")
    else:
        # A x4: lanes 0-7 rows 0-7 chunk 2s, 8-15 rows 8-15 chunk 2s, 16-23 rows
        # 0-7 chunk 2s+1, 24-31 rows 8-15 chunk 2s+1 -> (a0, a1, a2, a3).
        emit(f"wm_arow = wm_wmi * {wtm} + wm_l8 + 8 * (wm_lq % 2)")
        emit("wm_achunk = wm_lq // 2")
    if match.rhs_k_major:
        # x4 over two n-tiles: lanes 0-7 (n-tile j, chunk 2s) b0; 8-15 (j, 2s+1)
        # b1; 16-23 (j+1, 2s) b0; 24-31 (j+1, 2s+1) b1.  x2 uses lanes 0-15.
        emit(f"wm_brow = wm_wni * {wtn} + wm_l8 + 8 * (wm_lq // 2)")
        emit("wm_bchunk = wm_lq % 2")
    else:
        # x4.trans over two n-tiles: lanes 0-7 (k rows 0-7, n-tile j) b0; 8-15
        # (k rows 8-15, j) b1; 16-23 (k 0-7, j+1) b0; 24-31 (k 8-15, j+1) b1.
        emit("wm_brow = wm_l8 + 8 * (wm_lq % 2)")
        emit(f"wm_bchunk = (wm_wni * {wtn}) // 8 + wm_lq // 2")
    sync = "cute.arch.barrier()" if warps * k_split > 1 else "cute.arch.sync_warp()"

    def step_units(st: int, unit: int) -> str:
        """``unit`` times the K step a warp runs as its step ``st`` of a
        chunk: the step itself, or under a K split the step
        ``k_split * st + wm_ks`` of the round-robin deal."""
        if k_split == 1:
            return f"{unit * st}"
        return f"{unit * k_split * st} + {unit} * wm_ks"

    for i in range(nk):
        # Chunk i has landed once at most the groups issued after it are
        # pending: every later chunk on the whole-K path; on the ring the
        # ``ring - 1`` chunks behind it at entry, and from then on one fewer,
        # because the refill of iteration i (chunk ``i - 1 + ring``, into
        # the slot chunk ``i - 1`` leaves) is issued behind this wait.  The
        # barrier that publishes the packets also proves every warp is past
        # its reads of that slot.
        if ring == nk:
            newer = nk - 1 - i
        elif i == 0:
            newer = ring - 1
        else:
            newer = min(ring - 2, nk - 1 - i)
        emit(f"cute.arch.cp_async_wait_group({newer})")
        emit(sync)
        if ring < nk and i >= 1 and i - 1 + ring < nk:
            issue_chunk(i - 1 + ring, (i - 1) % ring)
        slot = i % ring
        for st in range(steps // k_split):
            for am in range(atoms_m):
                if match.lhs_m_major:
                    row = f"({step_units(st, 16)} + wm_arow)"
                    chunk = f"(wm_achunk + {am * 16 * es // 16})"
                    a_op = "ldmatrix_x4_trans"
                else:
                    row = f"(wm_arow + {am * 16})"
                    chunk = f"({step_units(st, 2)} + wm_achunk)"
                    a_op = "ldmatrix_x4"
                swz = _swizzled_chunk(row, chunk, cpr_a)
                emit(
                    f"wm_a_{am}_0, wm_a_{am}_1, wm_a_{am}_2, wm_a_{am}_3 = {rt}.{a_op}("
                    f"wm_s_a + {slot * a_chunk} + {row} * {ra} + {swz} * 16)"
                )
            an = 0
            while an < atoms_n:
                pair = an + 1 < atoms_n
                if match.rhs_k_major:
                    row = (
                        f"(wm_brow + {an * 8})"
                        if pair
                        else f"(wm_wni * {wtn} + {an * 8} + wm_l8)"
                    )
                    chunk = (
                        f"({step_units(st, 2)} + wm_bchunk)"
                        if pair
                        else f"({step_units(st, 2)} + wm_lq % 2)"
                    )
                    op = "ldmatrix_x4" if pair else "ldmatrix_x2"
                else:
                    row = f"({step_units(st, 16)} + wm_brow)"
                    chunk = (
                        f"(wm_bchunk + {an})"
                        if pair
                        else f"((wm_wni * {wtn} + {an * 8}) * {es} // 16)"
                    )
                    op = "ldmatrix_x4_trans" if pair else "ldmatrix_x2_trans"
                swz = _swizzled_chunk(row, chunk, cpr_b)
                address = f"wm_s_b + {slot * b_chunk} + {row} * {rb} + {swz} * 16"
                if pair:
                    emit(
                        f"wm_b_{an}_0, wm_b_{an}_1, wm_b_{an + 1}_0, wm_b_{an + 1}_1 = {rt}.{op}({address})"
                    )
                else:
                    emit(f"wm_b_{an}_0, wm_b_{an}_1 = {rt}.{op}({address})")
                an += 2 if pair else 1
            for am in range(atoms_m):
                for an in range(atoms_n):
                    acc = ", ".join(f"wm_acc_{am}_{an}_{j}" for j in range(4))
                    emit(
                        f"{acc} = {mma}(wm_a_{am}_0, wm_a_{am}_1, wm_a_{am}_2, wm_a_{am}_3, "
                        f"wm_b_{an}_0, wm_b_{an}_1, {acc})"
                    )
    if pdl:
        # The last MMA is issued: let the next kernel launch while this
        # CTA runs its epilogue (its own wait orders it after our stores).
        emit("cute.arch.griddepcontrol_launch_dependents()")
    if k_split > 1:
        # ---- the K-split warps' exchange: every thread publishes its
        # accumulators and adds those of the lanes that share its outputs,
        # the same lane of the atoms' other K-split warps. Each warp then
        # holds the whole sum (its own partial first: the order of the adds
        # differs by warp, and one warp's is stored), and the first K-split
        # warp stores.
        atoms = atoms_m * atoms_n
        for am in range(atoms_m):
            for an in range(atoms_n):
                acc = ", ".join(f"wm_acc_{am}_{an}_{j}" for j in range(4))
                emit(
                    f"{rt}.sts_v4_f32(wm_s_r + (wm_tidx * {atoms} + "
                    f"{am * atoms_n + an}) * 16, {acc})"
                )
        emit("cute.arch.barrier()")
        for other in range(1, k_split):
            emit(f"wm_peer_{other} = (wm_tidx + {other * 32 * warps}) % {threads}")
            for am in range(atoms_m):
                for an in range(atoms_n):
                    part = ", ".join(f"wm_part_{other}_{am}_{an}_{j}" for j in range(4))
                    emit(
                        f"{part} = {rt}.lds_v4_f32(wm_s_r + (wm_peer_{other} * "
                        f"{atoms} + {am * atoms_n + an}) * 16)"
                    )
        for am in range(atoms_m):
            for an in range(atoms_n):
                for j in range(4):
                    terms = " + ".join(
                        [f"wm_acc_{am}_{an}_{j}"]
                        + [
                            f"wm_part_{other}_{am}_{an}_{j}"
                            for other in range(1, k_split)
                        ]
                    )
                    emit(f"wm_acc_{am}_{an}_{j} = {terms}")
        emit("wm_stores = wm_ks == 0")
    # ---- epilogue: the staged aux words (their group is the entry ring's
    # last, which the K loop has waited for), then the chain of every store
    # on the fp32 fragments, then pairs.
    for line in aux_readback:
        emit(line)
    for si, store in enumerate(match.stores):
        odt = store.fake.dtype
        oes = odt.itemsize
        o_batch = store.strides[0] * oes if store.fake.ndim == 3 else 0
        o_row = store.strides[-2] * oes
        emit(
            f"wm_o{si} = {out_names[si]}.iterator.toint() + cutlass.Int64(wm_pb) * {o_batch} "
            f"+ cutlass.Int64(wm_row) * {o_row} + cutlass.Int64(wm_col) * {oes}"
        )
        for am in range(atoms_m):
            for an in range(atoms_n):
                values: list[str] = []
                for j in range(4):
                    carrier = f"wm_acc_{am}_{an}_{j}"
                    if store.chain.steps:
                        aux_locals: _LeafBindings = {
                            aux.leaf: aux_value[(si, li, am, an, j)]
                            for li, aux in enumerate(store.aux)
                        }
                        prelude, value = store.chain.render_prelude_and_expr(
                            carrier, df.new_var, "", aux_locals or None
                        )
                        for line in _scalar_epilogue(prelude).split("\n"):
                            if line.strip():
                                emit(line)
                        values.append(value)
                    else:
                        values.append(carrier)
                for half in range(2):
                    off = (am * 16 + 8 * half) * o_row + an * 8 * oes
                    lo, hi = values[2 * half], values[2 * half + 1]
                    address = f"wm_o{si} + cutlass.Int64({off})"
                    indent = ""
                    if (am, half) in row_selected:
                        # A grouped row union stores the rows some group owns
                        # (and a partial M tile its rows inside M); under a
                        # K split the first K-split warp stores them.
                        if k_split > 1:
                            emit(
                                f"wm_stores_{si}_{am}_{an}_{half} = wm_stores and "
                                f"{row_selected[(am, half)]}"
                            )
                            emit(f"if wm_stores_{si}_{am}_{an}_{half}:")
                        else:
                            emit(f"if {row_selected[(am, half)]}:")
                        indent = "    "
                    elif k_split > 1:
                        emit("if wm_stores:")
                        indent = "    "
                    if not out_pairs[si]:
                        scalar = {
                            torch.float32: "stg_f32",
                            torch.float16: "stg_f16",
                            torch.bfloat16: "stg_bf16",
                        }[odt]
                        emit(f"{indent}{rt}.{scalar}({address}, {lo})")
                        emit(f"{indent}{rt}.{scalar}({address} + {oes}, {hi})")
                    elif odt == torch.float32:
                        emit(f"{indent}{rt}.stg_v2_f32({address}, {lo}, {hi})")
                    else:
                        pack = "pack_f16x2" if odt == torch.float16 else "pack_bf16x2"
                        emit(
                            f"{indent}{rt}.stg_b32({address}, {rt}.{pack}({lo}, {hi}))"
                        )
    source = "\n".join(lines) + "\n"
    return list(ast.parse(textwrap.dedent(source)).body)


emit_warp_mma_gemm_body = statements_adapter(emit_warp_mma_gemm_device_body)


def _emit_pair_load(
    emit: Callable[[str], object],
    lo: str,
    hi: str,
    address: str,
    dtype: torch.dtype,
    rt: str,
    *,
    paired: bool = True,
) -> None:
    """Two adjacent elements at ``address`` as fp32 scalars (one pair load
    when the base is pair-aligned, two element loads otherwise)."""
    if not paired:
        _emit_scalar_load(emit, lo, address, dtype, rt)
        _emit_scalar_load(emit, hi, f"{address} + {dtype.itemsize}", dtype, rt)
    elif dtype == torch.float32:
        emit(f"{lo}, {hi} = {rt}.ldg_v2_f32({address})")
    else:
        unpack = "unpack_f16x2" if dtype == torch.float16 else "unpack_bf16x2"
        emit(f"{lo}, {hi} = {rt}.{unpack}({rt}.ldg_b32({address}))")


def _emit_scalar_load(
    emit: Callable[[str], object], value: str, address: str, dtype: torch.dtype, rt: str
) -> None:
    """One element at ``address`` as an fp32 scalar."""
    if dtype == torch.float32:
        emit(f"{value} = {rt}.ldg_f32({address})")
    elif dtype == torch.float16:
        emit(f"{value} = {rt}.ldg_f16_as_f32({address})")
    else:
        emit(f"{value} = {rt}.ldg_bf16_as_f32({address})")


def _aux_load_count(kind: str, atoms_m: int, atoms_n: int) -> int:
    """Loads one thread issues for an aux operand of ``kind``: a pair per
    column atom of a row, a scalar per row half of a column, a pair per row
    half and column atom of an exact-shape tile."""
    if kind in ("rowvec", "row0"):
        return atoms_n
    if kind == "colvec":
        return 2 * atoms_m
    return 2 * atoms_m * atoms_n


def warp_mma_aux_slot_bytes(
    *, loads: int, threads: int, ring_smem_bytes: int, tiles: int, num_sms: int
) -> int:
    """Shared bytes one thread owns for its staged aux loads, or 0 where the
    aux loads stay global loads at entry: the slots have to fit the CTA's
    budget behind the ring, and a grid the ring alone keeps resident
    (``warp_mma_tiles_resident``, by which the search plans its rings) has
    to stay resident with them."""
    if loads == 0:
        return 0
    per_thread = _AUX_SLOT_BYTES * loads
    total = ring_smem_bytes + threads * per_thread
    if total > WARP_MMA_SMEM_BUDGET:
        return 0
    if warp_mma_tiles_resident(
        tiles=tiles, smem_bytes=ring_smem_bytes, num_sms=num_sms
    ) and not warp_mma_tiles_resident(tiles=tiles, smem_bytes=total, num_sms=num_sms):
        return 0
    return per_thread


def _emit_staged_aux_load(
    emit: Callable[[str], object],
    packet: Callable[[str], object],
    readback: Callable[[str], object],
    index: int,
    values: tuple[str, ...],
    address: str,
    slot: str,
    dtype: torch.dtype,
    rt: str,
    *,
    paired: bool,
    span: tuple[str, int],
) -> None:
    """One aux load (an element, or two adjacent ones, at ``address``) through
    the thread's 8-byte shared ``slot``: ``emit`` takes its address terms,
    ``packet`` the ``cp.async`` copies and ``readback`` the shared loads.

    A packet copies an aligned 4-byte word.  An fp32 element is one; so is a
    16-bit pair whose base is provably pair-aligned (``paired``).  Any other
    16-bit address is a multiple of 2 (torch's element alignment): the copy
    starts at the word that holds the first element, takes the next word
    too where the pair straddles the two, and the readback picks the
    elements at the address's offset in its word.

    Such a word holds two bytes beside the element it is copied for: the
    operand's neighbouring element, or, at the operand's first or last
    element, bytes that are not the operand's and may lie past its
    allocation.  ``span`` is the operand's first byte and its length: a load
    whose words do not all lie inside copies nothing, and reads its
    elements from global memory, one predicated load each (a thread at the
    operand's edge under an odd pair offset; every other thread's predicate
    is off).  Those loads stand here, at entry, where the packets are
    issued, and the readback selects their registers: every read of an aux
    operand is then ahead of every store of the tile, which the body's
    order rests on where an aux operand shares storage with a store's
    destination (an in-place residual ``out[tile] = acc + out[tile]``, a
    value a row that is the output's first column).  A load at the
    readback would stand behind the stores of the tile's other warps: no
    barrier orders one warp's stores behind another warp's readback, while
    the packets are waited for ahead of a barrier of the K loop.
    """
    if dtype == torch.float32:
        packet(f"{rt}.cp_async_4({slot}, {address})")
        readback(f"{values[0]} = {rt}.lds_f32({slot})")
        if len(values) == 2:
            packet(f"{rt}.cp_async_4({slot} + 4, {address} + 4)")
            readback(f"{values[1]} = {rt}.lds_f32({slot} + 4)")
        return
    load = "lds_f16_as_f32" if dtype == torch.float16 else "lds_bf16_as_f32"
    if paired and len(values) == 2:
        packet(f"{rt}.cp_async_4({slot}, {address})")
        readback(f"{values[0]} = {rt}.{load}({slot})")
        readback(f"{values[1]} = {rt}.{load}({slot} + 2)")
        return
    first, nbytes = span
    # the bytes copied: one word, or two where the pair straddles them
    copied = "4 + 2 * wm_xr" + str(index) if len(values) == 2 else "4"
    direct = "ldg_f16_as_f32_pred" if dtype == torch.float16 else "ldg_bf16_as_f32_pred"
    emit(f"wm_xa{index} = {address}")
    emit(f"wm_xr{index} = cutlass.Int32(wm_xa{index} & 2)")
    emit(f"wm_xw{index} = wm_xa{index} - cutlass.Int64(wm_xr{index})")
    emit(
        f"wm_xi{index} = cutlass.Int32(1) if {first} <= wm_xw{index} and "
        f"wm_xw{index} + cutlass.Int64({copied}) <= {first} + {nbytes} "
        "else cutlass.Int32(0)"
    )
    packet(f"{rt}.cp_async_4_pred({slot}, wm_xw{index}, wm_xi{index})")
    emit(
        f"wm_xd{index}_0 = {rt}.{direct}(wm_xa{index}, cutlass.Int32(1) - wm_xi{index})"
    )
    readback(
        f"{values[0]} = {rt}.sel_ne_f32(wm_xi{index}, cutlass.Int32(0), "
        f"{rt}.{load}({slot} + wm_xr{index}), wm_xd{index}_0)"
    )
    if len(values) == 2:
        # the second word, or the first again where the pair is in it
        packet(
            f"{rt}.cp_async_4_pred({slot} + 4, "
            f"wm_xw{index} + cutlass.Int64(2 * wm_xr{index}), wm_xi{index})"
        )
        emit(
            f"wm_xd{index}_1 = {rt}.{direct}(wm_xa{index} + 2, "
            f"cutlass.Int32(1) - wm_xi{index})"
        )
        readback(
            f"{values[1]} = {rt}.sel_ne_f32(wm_xi{index}, cutlass.Int32(0), "
            f"{rt}.{load}({slot} + wm_xr{index} + 2), wm_xd{index}_1)"
        )
