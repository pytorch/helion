"""SIMT warp-reduction GEMV matmul family (``cute_matmul_family="simt_gemv"``).

For skinny decode GEMMs (``1 <= M <= 4``, K-major 16-bit weights ``B[K, N]``
with ``B.stride[0] == 1`` and ``K % 256 == 0``), tensor-core ``tcgen05`` tiles
pad ``M`` to 8 rows, require ``BN >= 64`` (leaving SMs idle on moderate ``N``,
e.g. ``1x6144x4096`` uses 96 of 152 SMs), and pay TMA/TMEM setup overhead.

``cute_matmul_family="simt_gemv"`` lowers the dense GEMM directly to a
warp-per-column SIMT reduction:

- Grid ``(N // bn, 1, 1)``, block ``(32, bn, 1)`` with ``bn in (2, 4, 8)``.
- Each warp owns one output column ``col`` and streams 16-byte (8-element)
  weight packets with ``L2::evict_first`` (so streaming weights do not evict a
  preceding norm's small ``[M, K]`` activation from L2) while multiplying
  against L1-cached activation packets for all ``M`` rows.
- Each row's FP32 partial is reduced across the 32 warp lanes with
  ``cute.arch.warp_reduction_sum`` and written by lane 0.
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

SIMT_GEMV_MAX_M = 4
SIMT_GEMV_MIN_BM = 1
SIMT_GEMV_MIN_BN = 2
SIMT_GEMV_BN_CHOICES: tuple[int, ...] = (2, 4, 8)
SIMT_GEMV_K_STEP = 256
_IN_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)
_OUT_DTYPES: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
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
) -> str | None:
    """Why a dense GEMM cannot admit ``cute_matmul_family="simt_gemv"``, or ``None``."""
    if leading != 1:
        return "simt_gemv requires an unbatched rank-2 GEMM"
    if operands_permuted or operand_casts:
        return "simt_gemv does not support permuted or cast operands"
    if lhs_dtype != rhs_dtype or lhs_dtype not in _IN_DTYPES:
        return "simt_gemv requires fp16 or bf16 operands"
    if lhs_major != "row" or rhs_major != "col":
        return "simt_gemv requires K-contiguous A (row-major) and K-major B (col-major)"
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
    if lhs_strides[1] != 1 or rhs_strides[0] != 1:
        return "simt_gemv requires unit K stride on A and B"
    if static_m > 1 and lhs_strides[0] % 8 != 0:
        return "simt_gemv requires 16-byte aligned A row stride when M > 1"
    if rhs_strides[1] % 8 != 0:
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
    candidates = _k_loop_candidates(env, graphs, block_ids)
    if len(candidates) != 1:
        raise _decline("the K loop must hold exactly one dense matmul")
    mma_node, candidate = candidates[0]
    if candidate.requires_accumulator_seed:
        raise _decline("the accumulator must start at zero")
    operands = candidate.operands
    lhs, rhs = operands.lhs, operands.rhs
    if (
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
    m_block_id = env.canonical_block_id(operands.m_block_id)
    n_block_id = env.canonical_block_id(operands.n_block_id)
    if root != (m_block_id, n_block_id):
        raise _decline("the root grid must tile (M, N) in that order")

    lhs_fake, rhs_fake = lhs.source_fake, rhs.source_fake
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
        lhs_dtype=lhs.mma_dtype,
        rhs_dtype=rhs.mma_dtype,
        lhs_major=_tcgen05_tma_matrix_major(lhs_fake),
        rhs_major=_tcgen05_tma_matrix_major(rhs_fake),
        lhs_strides=lhs_strides,
        rhs_strides=rhs_strides,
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
    # prove the root graph holds nothing else.
    stores = warp_mma_store_matches(graphs, mma_node, operands, env=env)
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

    fn.cute_state.root_plans.simt_gemv_plan = CuteSimtGemvMatch(
        m=m,
        n=n,
        k=k,
        bm=bm,
        bn=bn,
        bk=bk,
        in_dtype=lhs.mma_dtype,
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
    )
    return True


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
    # Register module-level imports once.
    existing_imports = {ast.unparse(s) for s in cg.module_statements}
    imports = ["from cutlass._mlir import ir"]
    if use_evict_first:
        imports.append(
            "from helion._compiler.cute.readonly_packet_load_helpers import "
            "load_nc_l2_evict_first_16b as _cute_simt_gemv_ld16_evict_first"
        )
    for imp in imports:
        if imp not in existing_imports:
            cg.module_statements.extend(ast.parse(imp).body)
            existing_imports.add(imp)

    in_dt = _CUTLASS_DTYPE[match.in_dtype]
    out_dt = _CUTLASS_DTYPE[match.out_dtype]
    n_steps = match.k // SIMT_GEMV_K_STEP
    a_name, b_name, out_name = a_arg.name, b_arg.name, out_arg.name

    # Publish full launch contract (dtypes, sizes, strides, and alias guard)
    # so raw compile_config launches refuse wrong dtypes, truncated M/K/N,
    # transposed strides, or outputs aliasing inputs.
    df.cute_state.tcgen05.compiled_dtypes[a_name] = in_dt
    df.cute_state.tcgen05.compiled_dtypes[b_name] = in_dt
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
                [match.k, match.n],
                [match.m, match.n],
            ],
            "held_strides": [
                list(match.lhs_strides),
                list(match.rhs_strides),
                list(match.out_strides),
            ],
            "held_stored": [False, False, True],
            "exact_dtypes": True,
            "aligned_bytes": {a_name: 16, b_name: 16},
            "compiled_dtypes": {
                a_name: str(match.in_dtype),
                b_name: str(match.in_dtype),
                out_name: str(match.out_dtype),
            },
            "compiled_sizes": {
                a_name: [match.m, match.k],
                b_name: [match.k, match.n],
                out_name: [match.m, match.n],
            },
            "compiled_strides": {
                a_name: list(match.lhs_strides),
                b_name: list(match.rhs_strides),
                out_name: list(match.out_strides),
            },
        }
    )

    ld_w = "_cute_simt_gemv_ld16_evict_first" if use_evict_first else "cute.arch.load"
    loop_hdr = (
        f"for _gv_step in cutlass.range_constexpr({n_steps}):"
        if n_steps <= 16
        else f"for _gv_step in cutlass.range(cutlass.Int32(0), cutlass.Int32({n_steps}), 1, unroll=4):"
    )
    lines: list[str] = [
        "_gv_lane = cutlass.Int32(cute.arch.thread_idx()[0])",
        (
            f"_gv_col = cutlass.Int64(cute.arch.block_idx()[0]) * "
            f"cutlass.Int64({match.bn}) + cutlass.Int64(cute.arch.thread_idx()[1])"
        ),
        "_gv_vtype = ir.VectorType.get([8], cutlass.Uint16.mlir_type)",
        f"_gv_b_row = {b_name}.iterator + _gv_col * cutlass.Int64({b_name}.layout.stride[1])",
    ]
    for r in range(match.m):
        lines.append(f"_gv_acc_{r} = cutlass.Float32(0.0)")
    lines.extend(
        (
            loop_hdr,
            (
                "    _gv_base = cutlass.Int64(_gv_step) * cutlass.Int64(256) "
                "+ cutlass.Int64(_gv_lane) * cutlass.Int64(8)"
            ),
            f"    _gv_wv = {ld_w}(_gv_b_row + _gv_base, _gv_vtype)",
        )
    )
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
