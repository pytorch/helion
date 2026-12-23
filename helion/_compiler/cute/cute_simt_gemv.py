"""SIMT warp-reduction GEMV matmul family (``cute_matmul_family="simt_gemv"``).

For skinny decode GEMMs (``1 <= M <= 4``, K-major 16-bit weights ``B[K, N]``
with ``B.stride[0] == 1`` and ``K % 256 == 0``), tensor-core ``tcgen05`` tiles
pad ``M`` to 8 rows, require ``BN >= 64`` (leaving SMs idle on moderate ``N``,
e.g. ``1x6144x4096`` uses 96 of 152 SMs), and pay TMA/TMEM setup overhead.

``cute_matmul_family="simt_gemv"`` lowers the dense GEMM (or pure K-major
FP32->FP16/BF16 weight-cast prologue) directly to a flat SIMT reduction:

- Grid ``(N // bn, 1, 1)`` with ``bn in (2, 4, 8)``.
- Default warp-per-column path (dense 16-bit GEMMs, ``M in 2..4``,
  ``K % 1024 != 0``, or pre-SM100): block ``(32, bn, 1)``. Each warp owns one
  output column and streams 16-byte weight packets with ``L2::evict_first``
  while multiplying against L1-cached activation packets for all ``M`` rows,
  reducing across the 32 warp lanes with ``cute.arch.warp_reduction_sum``.
- Cooperative 8-warp multi-column path (SM100+, ``M == 1``, pure K-major
  FP32->FP16/BF16 B-cast with ``K % 1024 == 0``): block ``(32, 8, 1)``. All 8
  warps share one L1/L2-pinned activation packet across all ``bn`` output
  columns with 100%-coalesced 32B (8 fp32/lane when ``K % 2048 == 0`` and
  32B-aligned) or 16B (4 fp32/lane) weight loads, exact packed PTX rounding,
  and a tiny ``bn * 8 * 4B`` shared-memory warp merge behind one
  ``sync_threads()``.
- Uses the standard flat launcher so ``passes.pdl`` automatically adds
  ``griddepcontrol_wait`` / ``griddepcontrol_launch_dependents`` / ``use_pdl``
  when ``cute_pdl=True``.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING

import torch

from ... import exc
from ..compile_environment import CompileEnvironment
from .cache_policy_loads import PACKET_LOAD_HELPERS
from .cute_warp_mma_gemm import MATMUL_FAMILY_SIMT_GEMV
from .cute_warp_mma_gemm import _canonical_block_ids
from .cute_warp_mma_gemm import _k_loop_candidates
from .cute_warp_mma_gemm import _require_complete_root
from .cute_warp_mma_gemm import _static_int
from .cute_warp_mma_gemm import _static_strides
from .cute_warp_mma_gemm import warp_mma_store_matches
from .state import cute_codegen_state

_CUTLASS_DTYPE: dict[torch.dtype, str] = {
    torch.bfloat16: "cutlass.BFloat16",
    torch.float16: "cutlass.Float16",
    torch.float32: "cutlass.Float32",
}

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..device_function import DeviceFunction
    from ..generate_ast import GenerateAST
    from .cute_mma import _MmaOperandAnalysis
    from .tcgen05.operand_prologue import OperandPrologueMatch

SIMT_GEMV_MAX_M = 4
SIMT_GEMV_MIN_BM = 1
SIMT_GEMV_MIN_BN = 2
SIMT_GEMV_BN_CHOICES: tuple[int, ...] = (2, 4, 8)
SIMT_GEMV_K_STEP = 256
SIMT_GEMV_COOP_WARPS = 8
_IN_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)
_RHS_CAST_RAW_DTYPES: tuple[torch.dtype, ...] = (torch.float32,)
_OUT_DTYPES: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
)


@dataclasses.dataclass(frozen=True)
class SimtGemvPrologueBCastFacts:
    """Validated B-side pure-cast prologue facts for ``cute_matmul_family="simt_gemv"``."""

    orig_m: int | None
    orig_n: int | None
    orig_k: int | None
    lhs_fake: torch.Tensor
    rhs_fake: torch.Tensor
    lhs_dtype: torch.dtype
    rhs_dtype: torch.dtype
    rhs_raw_dtype: torch.dtype
    rhs_n_stride_dim: int


def is_simt_gemv_b_cast_prologue(prologue: OperandPrologueMatch) -> bool:
    """Whether ``prologue`` is a pure K-major ``fp32 -> fp16/bf16`` weight cast
    admitted by ``cute_matmul_family="simt_gemv"``."""
    from .tcgen05.operand_prologue import _TRANSPARENT_WRAPPERS

    if (
        prologue.is_batched
        or prologue.is_packed_int4
        or prologue.row_gather is not None
        or prologue.paired_k is not None
        or prologue.tma_shifted is not None
        or prologue.side_store is not None
        or prologue.mn_vecs
        or prologue.k_vecs
        or prologue.group_vecs
        or prologue.side_2d
        or prologue.scalars
        or prologue.raw_major != "k"
        or prologue.raw_dtype not in _RHS_CAST_RAW_DTYPES
        or prologue.mma_dtype not in _IN_DTYPES
    ):
        return False
    node: object = prologue.dag_root
    while isinstance(node, torch.fx.Node) and node.op == "call_function":
        if node.target in _TRANSPARENT_WRAPPERS and node.args:
            node = node.args[0]
            continue
        break
    if node is prologue.primary_2d.load_node:
        return True
    if (
        not isinstance(node, torch.fx.Node)
        or node.op != "call_function"
        or node.target is not torch.ops.prims.convert_element_type.default
        or len(node.args) < 2
        or node.args[1] is not prologue.mma_dtype
    ):
        return False
    src: object = node.args[0]
    while isinstance(src, torch.fx.Node) and src.op == "call_function":
        if src.target in _TRANSPARENT_WRAPPERS and src.args:
            src = src.args[0]
            continue
        break
    return src is prologue.primary_2d.load_node


def simt_gemv_prologue_b_cast_facts(
    operands: _MmaOperandAnalysis,
) -> SimtGemvPrologueBCastFacts | None:
    """Extract unswapped B-side pure-cast facts from an MMA operand pair
    (before or after ``swapped_view()``), or ``None`` if not eligible."""
    prologue = operands.prologue
    if prologue is None or operands.secondary_prologue is not None:
        return None
    if operands.leading_passthrough_block_id is not None:
        return None
    expected_side = "A" if operands.swapped else "B"
    if prologue.side != expected_side or not is_simt_gemv_b_cast_prologue(prologue):
        return None
    env = CompileEnvironment.current()
    act_op = operands.rhs if operands.swapped else operands.lhs
    expected_act_order = (1, 0) if operands.swapped else None
    if (
        act_op.source_to_logical_order != expected_act_order
        or act_op.cast_dtype is not None
    ):
        return None
    lhs_fake = act_op.source_fake
    rhs_fake = prologue.primary_2d.tensor
    if lhs_fake.ndim != 2 or rhs_fake.ndim != 2:
        return None
    if operands.swapped:
        orig_m = _static_int(env, act_op.matrix_cols)
        orig_n = _static_int(env, operands.lhs.matrix_rows)
        orig_k = _static_int(env, operands.lhs.matrix_cols)
    else:
        orig_m = _static_int(env, act_op.matrix_rows)
        orig_n = _static_int(env, operands.rhs.matrix_cols)
        orig_k = _static_int(env, act_op.matrix_cols)
    rhs_n_stride_dim = 0 if prologue.primary_2d.shape_mn_first else 1
    return SimtGemvPrologueBCastFacts(
        orig_m=orig_m,
        orig_n=orig_n,
        orig_k=orig_k,
        lhs_fake=lhs_fake,
        rhs_fake=rhs_fake,
        lhs_dtype=act_op.mma_dtype,
        rhs_dtype=prologue.mma_dtype,
        rhs_raw_dtype=prologue.raw_dtype,
        rhs_n_stride_dim=rhs_n_stride_dim,
    )


def simt_gemv_bm_for_m(m: int) -> int:
    """Smallest power-of-two ``block_m`` covering ``m`` in ``1..SIMT_GEMV_MAX_M``."""
    if m <= 1:
        return 1
    if m <= 2:
        return 2
    return 4


def simt_gemv_admission_reason(
    *,
    static_m: int | None,
    static_n: int | None,
    static_k: int | None,
    leading: int,
    lhs_dtype: torch.dtype,
    rhs_dtype: torch.dtype,
    lhs_major: str | None,
    rhs_major: str | None,
    lhs_strides: tuple[int, ...] | None,
    rhs_strides: tuple[int, ...] | None,
    operands_permuted: bool = False,
    operand_casts: bool = False,
    rhs_raw_dtype: torch.dtype | None = None,
    rhs_n_stride_dim: int = 1,
) -> str | None:
    """Why a dense GEMM cannot admit ``cute_matmul_family="simt_gemv"``, or ``None``."""
    raw_rhs_dt = rhs_dtype if rhs_raw_dtype is None else rhs_raw_dtype
    if leading != 1:
        return "simt_gemv requires an unbatched rank-2 GEMM"
    if operands_permuted or operand_casts:
        return "simt_gemv does not support permuted or cast operands"
    if lhs_dtype != rhs_dtype or lhs_dtype not in _IN_DTYPES:
        return "simt_gemv requires fp16 or bf16 operands"
    if raw_rhs_dt != lhs_dtype and raw_rhs_dt not in _RHS_CAST_RAW_DTYPES:
        return f"simt_gemv does not support raw B dtype {raw_rhs_dt}"
    expected_rhs_major = "row" if rhs_n_stride_dim == 0 else "col"
    if lhs_major != "row" or rhs_major != expected_rhs_major:
        return "simt_gemv requires K-contiguous A (row-major) and K-major B"
    if (
        static_m is None
        or static_n is None
        or static_k is None
        or not 1 <= static_m <= SIMT_GEMV_MAX_M
        or static_n < 16
        or static_n % 4 != 0
        or static_k < SIMT_GEMV_K_STEP
        or static_k % SIMT_GEMV_K_STEP != 0
    ):
        return (
            f"simt_gemv requires static 1 <= M <= {SIMT_GEMV_MAX_M}, N >= 16 "
            f"(multiple of 4), and K a positive multiple of {SIMT_GEMV_K_STEP}"
        )
    if lhs_strides is None or rhs_strides is None:
        return "simt_gemv requires static operand strides"
    if len(lhs_strides) != 2 or len(rhs_strides) != 2:
        return "simt_gemv requires rank-2 operand tensors"
    rhs_k_stride_dim = 1 - rhs_n_stride_dim
    if lhs_strides[1] != 1 or rhs_strides[rhs_k_stride_dim] != 1:
        return "simt_gemv requires unit K stride on A and B"
    if static_m > 1 and lhs_strides[0] % 8 != 0:
        return "simt_gemv requires 16-byte aligned A row stride when M > 1"
    if (rhs_strides[rhs_n_stride_dim] * raw_rhs_dt.itemsize) % 16 != 0:
        return "simt_gemv requires 16-byte aligned B column stride"
    return None


def simt_gemv_tile_reason(
    *, m: int, n: int, k: int, bm: int, bn: int, bk: int
) -> str | None:
    """Why ``(bm, bn, bk)`` is invalid for ``cute_matmul_family="simt_gemv"``."""
    want_bm = simt_gemv_bm_for_m(m)
    if bm != want_bm:
        return f"block_m must be {want_bm} for M={m} (got {bm})"
    if bn not in SIMT_GEMV_BN_CHOICES or n % bn != 0:
        return f"block_n must be in {SIMT_GEMV_BN_CHOICES} dividing N={n} (got {bn})"
    if bk <= 0 or bk & (bk - 1) or k % bk != 0:
        return f"block_k must be a power of two dividing K={k} (got {bk})"
    return None


@dataclasses.dataclass(frozen=True)
class CuteSimtGemvMatch:
    """Validated plan for one ``cute_matmul_family="simt_gemv"`` GEMM."""

    m: int
    n: int
    k: int
    bm: int
    bn: int
    bk: int
    in_dtype: torch.dtype
    out_dtype: torch.dtype
    lhs_fake: torch.Tensor
    rhs_fake: torch.Tensor
    out_fake: torch.Tensor
    lhs_strides: tuple[int, int]
    rhs_strides: tuple[int, int]
    out_strides: tuple[int, int]
    m_block_id: int
    n_block_id: int
    k_block_id: int
    rhs_raw_dtype: torch.dtype
    rhs_n_stride_dim: int = 1
    coop_k_elem: int = 0

    @property
    def n_warps(self) -> int:
        """Warps per CTA: ``SIMT_GEMV_COOP_WARPS`` in cooperative mode, else ``bn``."""
        return SIMT_GEMV_COOP_WARPS if self.coop_k_elem else self.bn


def host_function_has_plain_simt_gemv_epilogue(host_function: object) -> bool:
    """Bind-time check that the single-matmul root graph has only a plain
    store of the accumulator (optional cast, no pointwise ops or aux loads)."""
    from ..host_function import HostFunction

    assert isinstance(host_function, HostFunction)
    device_ir = host_function.device_ir
    if len(device_ir.root_ids) != 1:
        return False
    root_info = device_ir.graphs[device_ir.root_ids[0]]
    allowed_targets = {
        torch.ops.aten._to_copy.default,
        torch.ops.prims.convert_element_type.default,
    }
    store_count = 0
    for node in root_info.graph.nodes:
        if node.op in ("placeholder", "output", "get_attr"):
            continue
        if node.op == "call_function":
            name = getattr(node.target, "__name__", "")
            if name in ("store", "_store"):
                store_count += 1
                continue
            if node.target in allowed_targets or name in (
                "_for_loop",
                "for_loop",
                "_get_symnode",
                "_host_tensor",
                "_phi",
                "getitem",
                "new_var",
                "tile_index",
                "full",
                "zeros",
            ):
                continue
            return False
        if node.op == "call_method" and node.target == "to":
            continue
        return False
    return store_count == 1


def _decline(reason: str) -> exc.BackendUnsupported:
    return exc.BackendUnsupported("cute", f"simt_gemv: {reason}")


def detect_simt_gemv(
    fn: DeviceFunction, block_ids: list[int], *, config: Mapping[str, object]
) -> bool:
    """Match a plain rank-2 dense GEMM for ``cute_matmul_family="simt_gemv"``
    and record the plan on ``fn.cute_state.root_plans.simt_gemv_plan``."""
    from ..host_function import HostFunction
    from .cute_mma import _tcgen05_tma_matrix_major
    from .memory_ops import cute_tensor_base_is_aligned

    env = CompileEnvironment.current()
    device_ir = HostFunction.current().device_ir
    if len(device_ir.grid_block_ids) != 1:
        raise _decline("the kernel must have one root tile grid")
    root = _canonical_block_ids(env, tuple(device_ir.grid_block_ids[0]))
    assert root is not None
    if len(block_ids) != 1 or env.canonical_block_id(block_ids[0]) in root:
        raise _decline("the K reduction must be one device loop")
    k_block_id = env.canonical_block_id(block_ids[0])

    graphs = fn.codegen.codegen_graphs
    candidates = _k_loop_candidates(env, graphs, block_ids, allow_prologue=True)
    if len(candidates) != 1:
        raise _decline("the K loop must hold exactly one dense matmul")
    mma_node, candidate = candidates[0]
    if candidate.requires_accumulator_seed:
        raise _decline("the accumulator must start at zero")
    operands = candidate.operands
    lhs, rhs = operands.lhs, operands.rhs
    b_cast = simt_gemv_prologue_b_cast_facts(operands)
    if operands.prologue is not None or operands.all_prologues:
        if b_cast is None:
            raise _decline("operand prologues are not supported")
    if b_cast is None and (
        lhs.source_to_logical_order is not None
        or rhs.source_to_logical_order is not None
        or lhs.cast_dtype is not None
        or rhs.cast_dtype is not None
    ):
        raise _decline("permuted or cast operands are not supported")
    if rhs.rhs_is_grouped or rhs.grouped_k_mask is not None:
        raise _decline("grouped operands are not supported")
    if operands.leading_passthrough_block_id is not None:
        raise _decline("batched GEMMs are not supported")
    raw_m_bid = env.canonical_block_id(operands.m_block_id)
    raw_n_bid = env.canonical_block_id(operands.n_block_id)
    m_block_id, n_block_id = (
        (raw_n_bid, raw_m_bid) if operands.swapped else (raw_m_bid, raw_n_bid)
    )
    if root != (m_block_id, n_block_id):
        raise _decline("the root grid must tile (M, N) in that order")

    if b_cast is not None:
        lhs_fake = b_cast.lhs_fake
        rhs_fake = b_cast.rhs_fake
        lhs_mma_dtype = b_cast.lhs_dtype
        rhs_mma_dtype = b_cast.rhs_dtype
        rhs_raw_dtype = b_cast.rhs_raw_dtype
        rhs_n_stride_dim = b_cast.rhs_n_stride_dim
        m, n, k = b_cast.orig_m, b_cast.orig_n, b_cast.orig_k
    else:
        lhs_fake, rhs_fake = lhs.source_fake, rhs.source_fake
        lhs_mma_dtype = lhs.mma_dtype
        rhs_mma_dtype = rhs.mma_dtype
        rhs_raw_dtype = rhs.mma_dtype
        rhs_n_stride_dim = 1
        m = _static_int(env, lhs.matrix_rows)
        k = _static_int(env, lhs.matrix_cols)
        n = _static_int(env, rhs.matrix_cols)
    lhs_strides = _static_strides(env, lhs_fake)
    rhs_strides = _static_strides(env, rhs_fake)
    reason = simt_gemv_admission_reason(
        static_m=m,
        static_n=n,
        static_k=k,
        leading=1,
        lhs_dtype=lhs_mma_dtype,
        rhs_dtype=rhs_mma_dtype,
        lhs_major=_tcgen05_tma_matrix_major(lhs_fake),
        rhs_major=_tcgen05_tma_matrix_major(rhs_fake),
        lhs_strides=lhs_strides,
        rhs_strides=rhs_strides,
        rhs_raw_dtype=rhs_raw_dtype,
        rhs_n_stride_dim=rhs_n_stride_dim,
    )
    if reason is not None:
        raise _decline(reason)
    if not cute_tensor_base_is_aligned(
        env, lhs_fake, 16
    ) or not cute_tensor_base_is_aligned(env, rhs_fake, 16):
        raise _decline("A and B base pointers must be 16-byte aligned")
    assert m is not None and n is not None and k is not None
    assert lhs_strides is not None and rhs_strides is not None

    bm = env.block_sizes[m_block_id].from_config(config)  # pyrefly: ignore[bad-argument-type]
    bn = env.block_sizes[n_block_id].from_config(config)  # pyrefly: ignore[bad-argument-type]
    bk = env.block_sizes[k_block_id].from_config(config)  # pyrefly: ignore[bad-argument-type]
    if not (isinstance(bm, int) and isinstance(bn, int) and isinstance(bk, int)):
        raise _decline("block sizes must be static integers")
    t_reason = simt_gemv_tile_reason(m=m, n=n, k=k, bm=bm, bn=bn, bk=bk)
    if t_reason is not None:
        raise _decline(t_reason)

    # Require a single plain store of the accumulator (with optional cast) and
    # prove the root graph holds nothing else. Unswap operands when
    # analyze_cute_mma_node returned a swapped prologue view so store matching
    # checks the original (M, N) output layout.
    store_operands = operands.swapped_view() if operands.swapped else operands
    stores = warp_mma_store_matches(graphs, mma_node, store_operands, env=env)
    if len(stores) != 1:
        raise _decline("epilogue must be a single plain store of the accumulator")
    store = stores[0]
    if store.aux or store.chain.steps:
        raise _decline("pointwise/auxiliary epilogues are not supported")
    out_fake = store.fake
    if not isinstance(out_fake, torch.Tensor) or out_fake.ndim != 2:
        raise _decline("output must be a rank-2 tensor")
    if out_fake.dtype not in _OUT_DTYPES:
        raise _decline(f"output dtype {out_fake.dtype} is not supported")
    out_strides = store.strides
    if len(out_strides) != 2:
        raise _decline("output must have static rank-2 strides")
    # Confirm the output is distinct from the inputs (read-only .nc loads on B).
    if out_fake is lhs_fake or out_fake is rhs_fake:
        raise _decline("in-place output aliasing an operand is not supported")
    _require_complete_root(
        graphs,
        k_block_ids=block_ids,
        store_nodes={store.store_node},
    )

    cap = env.config_spec.target_device_capability
    is_sm100_plus = cap is not None and cap >= (10, 0)
    coop_k_elem = 0
    if is_sm100_plus and rhs_raw_dtype is torch.float32 and m == 1:
        # Cooperative 8-warp K-reduction: all 8 warps share one L1/L2-pinned
        # activation load across ``bn`` output columns with 100%-coalesced
        # 32B (8 fp32/lane) or 16B (4 fp32/lane) weight loads, avoiding
        # stride-2 sector gaps and eliminating register bloat on M=1 decode.
        if (
            k % 2048 == 0
            and rhs_strides[rhs_n_stride_dim] % 8 == 0
            and cute_tensor_base_is_aligned(env, rhs_fake, 32)
        ):
            coop_k_elem = 8
        elif k % 1024 == 0:
            coop_k_elem = 4

    fn.cute_state.root_plans.simt_gemv_plan = CuteSimtGemvMatch(
        m=m,
        n=n,
        k=k,
        bm=bm,
        bn=bn,
        bk=bk,
        in_dtype=lhs_mma_dtype,
        out_dtype=out_fake.dtype,
        lhs_fake=lhs_fake,
        rhs_fake=rhs_fake,
        out_fake=out_fake,
        lhs_strides=(lhs_strides[0], lhs_strides[1]),
        rhs_strides=(rhs_strides[0], rhs_strides[1]),
        out_strides=(out_strides[0], out_strides[1]),
        m_block_id=m_block_id,
        n_block_id=n_block_id,
        k_block_id=k_block_id,
        rhs_raw_dtype=rhs_raw_dtype,
        rhs_n_stride_dim=rhs_n_stride_dim,
        coop_k_elem=coop_k_elem,
    )
    return True


def _register_module_imports(cg: GenerateAST, imports: list[str]) -> None:
    """Append each import statement to ``cg.module_statements`` once."""
    existing = {ast.unparse(s) for s in cg.module_statements}
    for imp in imports:
        if imp not in existing:
            cg.module_statements.extend(ast.parse(imp).body)
            existing.add(imp)


def _weight_load_import(cg: GenerateAST, packet_bytes: int, name: str) -> str:
    """Keep the L2 eviction hint when a dependent launch needs coherent loads."""
    from .pdl_ops import pdl_allows_noncoherent_loads

    policy = (
        "nc_l2_first"
        if pdl_allows_noncoherent_loads(cg.device_function.config)
        else "l1_l2_first"
    )
    helper = next(
        row
        for row in PACKET_LOAD_HELPERS
        if row.family == policy and row.packet_bytes == packet_bytes
    )
    return dataclasses.replace(helper, name=name).import_line


def _codegen_simt_gemv_coop_fp32(
    cg: GenerateAST,
    match: CuteSimtGemvMatch,
    *,
    a_name: str,
    b_name: str,
    out_name: str,
    out_dt: str,
) -> list[str]:
    """Emit cooperative multi-warp multi-column M=1 FP32->16b B-cast GEMV."""
    assert match.m == 1 and match.coop_k_elem in (4, 8)
    n_warps = SIMT_GEMV_COOP_WARPS
    k_elem = match.coop_k_elem
    k_step = 32 * k_elem * n_warps
    n_steps = match.k // k_step
    unroll = min(n_steps, 2 if k_elem == 8 else 4)
    is_bf16 = match.in_dtype is torch.bfloat16
    round_fn = "round_f32x2_to_bf16_f32x2" if is_bf16 else "round_f32x2_to_fp16_f32x2"
    unpack_fn = "bf16x4_to_f32x4" if is_bf16 else "fp16x4_to_f32x4"
    ld_x_fn = (
        "load_v16b_l1_l2_evict_last" if k_elem == 8 else "load_v8b_l1_l2_evict_last"
    )

    _register_module_imports(
        cg,
        [
            "from cutlass._mlir import ir",
            "from cutlass.utils import SmemAllocator",
            _weight_load_import(cg, k_elem * 4, "_cute_simt_gemv_ld_w"),
            (
                "from helion._compiler.cute.l2_policy import "
                f"{ld_x_fn} as _cute_simt_gemv_ld_x"
            ),
            (
                "from helion._compiler.cute.device.ptx import "
                f"{round_fn} as _cute_simt_gemv_round2"
            ),
            (
                "from helion._compiler.cute.device.ptx import "
                f"{unpack_fn} as _cute_simt_gemv_unpack4"
            ),
        ],
    )

    lines: list[str] = [
        "_gv_smem_alloc = SmemAllocator()",
        (
            f"_gv_smem = _gv_smem_alloc.allocate_tensor(cutlass.Float32, "
            f"cute.make_layout(({match.bn * n_warps},)), byte_alignment=16)"
        ),
        "_gv_lane = cutlass.Int32(cute.arch.thread_idx()[0])",
        "_gv_warp = cutlass.Int32(cute.arch.thread_idx()[1])",
        (
            f"_gv_col0 = cutlass.Int64(cute.arch.block_idx()[0]) * "
            f"cutlass.Int64({match.bn})"
        ),
        f"_gv_x_vtype = ir.VectorType.get([{k_elem // 2}], cutlass.Uint32.mlir_type)",
        f"_gv_w_vtype = ir.VectorType.get([{k_elem}], cutlass.Float32.mlir_type)",
    ]
    for c in range(match.bn):
        lines.append(
            f"_gv_b_{c} = {b_name}.iterator + (_gv_col0 + cutlass.Int64({c})) * "
            f"cutlass.Int64({b_name}.layout.stride[{match.rhs_n_stride_dim}])"
        )
    for c in range(match.bn):
        lines.extend(
            (
                f"_gv_a_{c}_0 = cutlass.Float32(0.0)",
                f"_gv_a_{c}_1 = cutlass.Float32(0.0)",
            )
        )
    lines.extend(
        (
            (
                f"for _gv_step in cutlass.range(cutlass.Int32(0), "
                f"cutlass.Int32({n_steps}), 1, unroll={unroll}):"
            ),
            (
                f"    _gv_base = cutlass.Int64(_gv_step) * cutlass.Int64({k_step}) "
                f"+ cutlass.Int64(_gv_warp) * cutlass.Int64({32 * k_elem}) "
                f"+ cutlass.Int64(_gv_lane) * cutlass.Int64({k_elem})"
            ),
            f"    _gv_xv = _cute_simt_gemv_ld_x({a_name}.iterator + _gv_base, _gv_x_vtype)",
        )
    )
    for c in range(match.bn):
        lines.append(
            f"    _gv_w_{c} = _cute_simt_gemv_ld_w(_gv_b_{c} + _gv_base, _gv_w_vtype)"
        )
    for i in range(0, k_elem, 4):
        w_idx = i // 2
        lines.append(
            f"    _gv_x_{i}, _gv_x_{i + 1}, _gv_x_{i + 2}, _gv_x_{i + 3} = "
            f"_cute_simt_gemv_unpack4(cutlass.Uint32(_gv_xv[{w_idx}]), "
            f"cutlass.Uint32(_gv_xv[{w_idx + 1}]))"
        )
    for i in range(0, k_elem, 2):
        for c in range(match.bn):
            lines.extend(
                (
                    (
                        f"    _gv_wf0, _gv_wf1 = _cute_simt_gemv_round2("
                        f"cutlass.Float32(_gv_w_{c}[{i}]), "
                        f"cutlass.Float32(_gv_w_{c}[{i + 1}]))"
                    ),
                    f"    _gv_a_{c}_0 = _gv_a_{c}_0 + _gv_x_{i} * _gv_wf0",
                    f"    _gv_a_{c}_1 = _gv_a_{c}_1 + _gv_x_{i + 1} * _gv_wf1",
                )
            )
    for c in range(match.bn):
        lines.extend(
            (
                (
                    f"_gv_s_{c} = cutlass.Float32(cute.arch.warp_reduction_sum("
                    f"_gv_a_{c}_0 + _gv_a_{c}_1, threads_in_group=32))"
                ),
                "if _gv_lane == cutlass.Int32(0):",
                f"    _gv_smem[{c * n_warps} + _gv_warp] = _gv_s_{c}",
            )
        )
    val_expr = "_gv_tot" if match.out_dtype == torch.float32 else f"{out_dt}(_gv_tot)"
    lines.extend(
        (
            "cute.arch.sync_threads()",
            f"if _gv_warp == cutlass.Int32(0) and _gv_lane < cutlass.Int32({match.bn}):",
            "    _gv_tot = cutlass.Float32(0.0)",
            f"    for _gv_wi in cutlass.range_constexpr({n_warps}):",
            f"        _gv_tot = _gv_tot + _gv_smem[_gv_lane * {n_warps} + _gv_wi]",
            (
                f"    ({out_name}.iterator + (_gv_col0 + cutlass.Int64(_gv_lane)) * "
                f"cutlass.Int64({out_name}.layout.stride[1])).store({val_expr})"
            ),
        )
    )
    return lines


def codegen_simt_gemv(cg: GenerateAST) -> bool:
    """Emit the device body for ``cute_matmul_family="simt_gemv"``."""
    df = cg.device_function
    match = df.cute_state.root_plans.simt_gemv_plan
    if match is None:
        return False

    env = CompileEnvironment.current()
    a_arg = df.tensor_arg(match.lhs_fake)
    b_arg = df.tensor_arg(match.rhs_fake)
    out_arg = df.tensor_arg(match.out_fake)
    if out_arg.name in (a_arg.name, b_arg.name):
        raise _decline("in-place output aliasing an operand is not supported")
    df.placeholder_args.update((a_arg.name, b_arg.name, out_arg.name))

    cap = env.config_spec.target_device_capability
    use_evict_first = cap is not None and cap >= (10, 0)
    in_dt = _CUTLASS_DTYPE[match.in_dtype]
    rhs_raw_dt = _CUTLASS_DTYPE[match.rhs_raw_dtype]
    out_dt = _CUTLASS_DTYPE[match.out_dtype]
    a_name, b_name, out_name = a_arg.name, b_arg.name, out_arg.name
    rhs_shape = (
        [match.n, match.k] if match.rhs_n_stride_dim == 0 else [match.k, match.n]
    )
    rhs_align_bytes = 32 if match.coop_k_elem == 8 else 16

    # Publish full launch contract (dtypes, sizes, strides, and alias guard)
    # so raw compile_config launches refuse wrong dtypes, truncated M/K/N,
    # transposed strides, under-aligned pointers, or outputs aliasing inputs.
    df.cute_state.tcgen05.compiled_dtypes[a_name] = in_dt
    df.cute_state.tcgen05.compiled_dtypes[b_name] = rhs_raw_dt
    df.cute_state.tcgen05.compiled_dtypes[out_name] = out_dt
    cute_codegen_state(cg).wrapper_plans.append(
        {
            "kind": "helion_mma_dag_alias",
            "family": MATMUL_FAMILY_SIMT_GEMV,
            "tensor_names": [a_name, b_name, out_name],
            "stored": [False, False, True],
            "stride_names": [a_name, b_name, out_name],
            "held_sizes": [
                [match.m, match.k],
                rhs_shape,
                [match.m, match.n],
            ],
            "held_strides": [
                list(match.lhs_strides),
                list(match.rhs_strides),
                list(match.out_strides),
            ],
            "held_stored": [False, False, True],
            "exact_dtypes": True,
            "aligned_bytes": {a_name: 16, b_name: rhs_align_bytes},
            "compiled_dtypes": {
                a_name: str(match.in_dtype),
                b_name: str(match.rhs_raw_dtype),
                out_name: str(match.out_dtype),
            },
            "compiled_sizes": {
                a_name: [match.m, match.k],
                b_name: rhs_shape,
                out_name: [match.m, match.n],
            },
            "compiled_strides": {
                a_name: list(match.lhs_strides),
                b_name: list(match.rhs_strides),
                out_name: list(match.out_strides),
            },
        }
    )

    if match.coop_k_elem:
        lines = _codegen_simt_gemv_coop_fp32(
            cg,
            match,
            a_name=a_name,
            b_name=b_name,
            out_name=out_name,
            out_dt=out_dt,
        )
        df.body = list(ast.parse("\n".join(lines)).body)
        df.preamble = []
        return True

    imports = ["from cutlass._mlir import ir"]
    if use_evict_first:
        imports.append(_weight_load_import(cg, 16, "_cute_simt_gemv_ld16_evict_first"))
    _register_module_imports(cg, imports)

    n_steps = match.k // SIMT_GEMV_K_STEP

    is_fp32_cast = match.rhs_raw_dtype is torch.float32
    ld_w = "_cute_simt_gemv_ld16_evict_first" if use_evict_first else "cute.arch.load"
    # FP32 cast streams 2x 16B weight packets per step: bounding unroll to 4
    # keeps register pressure low (high warp occupancy) instead of fully
    # unrolling 16 steps into 128+ live FP32 registers.
    loop_hdr = (
        f"for _gv_step in cutlass.range_constexpr({n_steps}):"
        if (n_steps <= 16 and not is_fp32_cast) or n_steps <= 4
        else f"for _gv_step in cutlass.range(cutlass.Int32(0), cutlass.Int32({n_steps}), 1, unroll=4):"
    )
    lines: list[str] = [
        "_gv_lane = cutlass.Int32(cute.arch.thread_idx()[0])",
        (
            f"_gv_col = cutlass.Int64(cute.arch.block_idx()[0]) * "
            f"cutlass.Int64({match.bn}) + cutlass.Int64(cute.arch.thread_idx()[1])"
        ),
        "_gv_vtype = ir.VectorType.get([8], cutlass.Uint16.mlir_type)",
        (
            f"_gv_b_row = {b_name}.iterator + _gv_col * "
            f"cutlass.Int64({b_name}.layout.stride[{match.rhs_n_stride_dim}])"
        ),
    ]
    if is_fp32_cast:
        lines.append("_gv_w_vtype = ir.VectorType.get([4], cutlass.Float32.mlir_type)")
    for r in range(match.m):
        lines.append(f"_gv_acc_{r} = cutlass.Float32(0.0)")
    lines.extend(
        (
            loop_hdr,
            (
                "    _gv_base = cutlass.Int64(_gv_step) * cutlass.Int64(256) "
                "+ cutlass.Int64(_gv_lane) * cutlass.Int64(8)"
            ),
        )
    )
    if is_fp32_cast:
        lines.extend(
            (
                f"    _gv_wv0 = {ld_w}(_gv_b_row + _gv_base, _gv_w_vtype)",
                f"    _gv_wv1 = {ld_w}(_gv_b_row + _gv_base + cutlass.Int64(4), _gv_w_vtype)",
            )
        )
    else:
        lines.append(f"    _gv_wv = {ld_w}(_gv_b_row + _gv_base, _gv_vtype)")
    for r in range(match.m):
        x_ptr = (
            f"{a_name}.iterator + _gv_base"
            if r == 0
            else (
                f"{a_name}.iterator + cutlass.Int64({r}) * "
                f"cutlass.Int64({a_name}.layout.stride[0]) + _gv_base"
            )
        )
        lines.append(f"    _gv_xv_{r} = cute.arch.load({x_ptr}, _gv_vtype)")
    if is_fp32_cast:
        lines.extend(
            (
                "    for _gv_v in cutlass.range_constexpr(4):",
                f"        _gv_wf0 = cutlass.Float32({in_dt}(cutlass.Float32(_gv_wv0[_gv_v])))",
            )
        )
        for r in range(match.m):
            lines.append(
                f"        _gv_acc_{r} = _gv_acc_{r} + "
                f"cutlass.Float32(cutlass.Uint16(_gv_xv_{r}[_gv_v]).bitcast({in_dt})) * _gv_wf0"
            )
        lines.append(
            f"        _gv_wf1 = cutlass.Float32({in_dt}(cutlass.Float32(_gv_wv1[_gv_v])))"
        )
        for r in range(match.m):
            lines.append(
                f"        _gv_acc_{r} = _gv_acc_{r} + "
                f"cutlass.Float32(cutlass.Uint16(_gv_xv_{r}[_gv_v + 4]).bitcast({in_dt})) * _gv_wf1"
            )
    else:
        lines.extend(
            (
                "    for _gv_v in cutlass.range_constexpr(8):",
                (
                    f"        _gv_wf = cutlass.Float32("
                    f"cutlass.Uint16(_gv_wv[_gv_v]).bitcast({in_dt}))"
                ),
            )
        )
        for r in range(match.m):
            lines.append(
                f"        _gv_acc_{r} = _gv_acc_{r} + "
                f"cutlass.Float32(cutlass.Uint16(_gv_xv_{r}[_gv_v]).bitcast({in_dt})) * _gv_wf"
            )
    for r in range(match.m):
        lines.append(
            f"_gv_acc_{r} = cutlass.Float32("
            f"cute.arch.warp_reduction_sum(_gv_acc_{r}, threads_in_group=32))"
        )
    lines.append("if _gv_lane == cutlass.Int32(0):")
    for r in range(match.m):
        out_ptr = (
            f"{out_name}.iterator + _gv_col * cutlass.Int64({out_name}.layout.stride[1])"
            if r == 0
            else (
                f"{out_name}.iterator + cutlass.Int64({r}) * "
                f"cutlass.Int64({out_name}.layout.stride[0]) "
                f"+ _gv_col * cutlass.Int64({out_name}.layout.stride[1])"
            )
        )
        val_expr = (
            f"_gv_acc_{r}"
            if match.out_dtype == torch.float32
            else f"{out_dt}(_gv_acc_{r})"
        )
        lines.append(f"    ({out_ptr}).store({val_expr})")

    df.body = list(ast.parse("\n".join(lines)).body)
    df.preamble = []
    return True
