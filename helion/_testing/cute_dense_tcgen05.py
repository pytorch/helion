"""Shared CPU targets, kernels and parsers for dense tcgen05 schedule tests."""

from __future__ import annotations

import ast
from contextlib import ExitStack
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch

from .._compiler.cute.dense_aligned_n import dense_aligned_n_defaults
from . import cpu_render_target
from . import default_cute_mma_support
from . import patch_cute_mma_support
from . import patch_target_facts
from .cute_codegen import forbid_cuda_work
from .cute_population_contracts import _cpu_target
import helion
from helion._compiler import compile_environment
from helion._compiler.cute import target_facts
from helion._compiler.cute.autotune.heuristics.cute_product_tile import (
    CuteProductTileHeuristic,
)
from helion._hardware import HardwareInfo
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Generator

    from helion.autotuner.config_generation import ConfigGeneration
    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

# ``cpu_codegen_target`` reports the full opt-in capacity as the AB budget.
# ``gb300_target`` restores the production probes, including the 28 KiB AB
# reserve, so selection is priced on the real budget.
_REAL_CAPACITY = target_facts.per_cta_smem_capacity_bytes
_REAL_BUDGET = target_facts.per_cta_smem_budget_bytes
_GB300_PROPERTIES = SimpleNamespace(
    name="NVIDIA GB300",
    major=10,
    minor=3,
    multi_processor_count=152,
    shared_memory_per_block=49152,
    shared_memory_per_block_optin=232448,
)


@contextmanager
def blackwell_capability(capability: tuple[int, int]) -> Generator[None, None, None]:
    """Report ``capability`` to helion, torch and inductor device queries."""
    with (
        patch_target_facts(capability=capability),
        patch("torch.cuda.get_device_capability", return_value=capability),
        patch(
            "torch._inductor.runtime.hints.DeviceProperties.create",
            return_value=SimpleNamespace(
                type="cuda",
                index=0,
                cc=capability[0] * 10 + capability[1],
                warp_size=32,
                multi_processor_count=152,
            ),
        ),
    ):
        yield


def _cpu_hardware_info(device: torch.device | None = None) -> HardwareInfo:
    # Promotion cache keys include product identity. Derive it from the
    # patched capability so nested GB300 targets stay consistent.
    capability = compile_environment.target_device_capability(
        device if device is not None else torch.device("cuda:0")
    )
    assert capability is not None
    major, minor = capability
    return HardwareInfo(
        device_kind="cuda",
        hardware_name="NVIDIA GB300" if (major, minor) == (10, 3) else "NVIDIA B200",
        runtime_version=str(torch.version.cuda),
        compute_capability=f"sm{major}{minor}",
    )


@contextmanager
def cpu_codegen_target(
    capability: tuple[int, int] = (10, 0),
) -> Generator[None, None, None]:
    """Generate CuTe source for a 152-SM Blackwell device without CUDA work.

    ``cpu_render_target`` (CUDA hidden, the ``_lazy_init`` guard, native
    compilation forbidden) with the default tcgen05-on MMA support record, the
    full opt-in capacity as the AB and reduction budgets, the inputs traced as
    ``cuda:0`` tensors of a 152-SM device and the product identity derived
    from ``capability``.
    """
    with cpu_render_target(
        mma_support=default_cute_mma_support(),
        fake_device_sm_count=152,
        capability=capability,
        matmul_num_sm=152,
        smem_budget_bytes=232448,
        reduction_smem_budget_bytes=232448,
        hardware=_cpu_hardware_info,
    ):
        yield


@contextmanager
def gb300_target() -> Generator[None, None, None]:
    """CPU codegen against the production GB300 SMEM capacity and AB reserve."""
    with (
        cpu_codegen_target((10, 3)),
        patch.object(target_facts, "per_cta_smem_capacity_bytes", _REAL_CAPACITY),
        patch.object(target_facts, "per_cta_smem_budget_bytes", _REAL_BUDGET),
        patch("torch.cuda.is_available", return_value=True),
        patch("torch.cuda.get_device_properties", return_value=_GB300_PROPERTIES),
    ):
        device = torch.device("cuda:0")
        assert target_facts.per_cta_smem_capacity_bytes(device) == 232448
        assert target_facts.per_cta_smem_budget_bytes(device) == 203776
        yield


def tcgen05_overlay_base(spec: ConfigSpec) -> dict[str, object]:
    """The config a test overlays the keys of a tcgen05 tile on: the
    autotune-off default, or the spec's own default where the promoted one
    is another family's tile (a GEMM of one row takes the register-MMA
    family's, ``CuteTcgen05DefaultTileHeuristic._single_row_default``) or a
    cluster that splits K (``cute_product_tile``), which a tile that names no
    family or no split would be read as."""
    default = spec.default_config()
    if default.config.get(
        "cute_matmul_family", "tcgen05"
    ) != "tcgen05" or default.config.get("tcgen05_split_k_cluster"):
        default = spec._base_default_config()
    return dict(default.config)


@contextmanager
def gb300_with_tensor_cores() -> Generator[None, None, None]:
    """A whole GB300 whose tensor cores run every program that CuTe has for them, to bind
    and to render for without one."""
    with (
        gb300_target(),
        patch_cute_mma_support(default_cute_mma_support(tcgen05_tf32=True)),
        patch_target_facts(num_sm=152),
        forbid_cuda_work(),
    ):
        yield


@contextmanager
def without_product_tile_default() -> Generator[None, None, None]:
    """Keep the defaults that other rules have for products, such as the pairs of
    ``cute_tcgen05_default``, also where ``cute_product_tile`` has a faster tile."""
    with patch.object(CuteProductTileHeuristic, "promote_seed_to_default", False):
        yield


def _wrapper_plan_assignments(
    source: str,
) -> Generator[list[dict[str, object]], None, None]:
    for node in ast.parse(source).body:
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Attribute) and t.attr == "_helion_cute_wrapper_plans"
            for t in node.targets
        ):
            yield ast.literal_eval(node.value)


def wrapper_plans(source: str) -> list[dict[str, object]]:
    """Return the host launcher descriptors recorded in generated source."""
    return next(_wrapper_plan_assignments(source))


def scaled_args(
    m: int = 64,
    n: int = 4096,
    k: int = 4096,
    *,
    mode: int = 3,
    dtype: torch.dtype = torch.float8_e4m3fn,
    scale_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, ...]:
    """K-major operands; bit 1 of ``mode`` selects a row scale, bit 0 a column."""
    return (
        torch.empty((m, k), dtype=dtype),
        torch.empty((n, k), dtype=dtype).T,
        torch.empty((m,) if mode & 2 else (), dtype=scale_dtype),
        torch.empty((n,) if mode & 1 else (), dtype=scale_dtype),
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def group_maximum(
    x: torch.Tensor, wt: torch.Tensor, sf: torch.Tensor, width: hl.constexpr
) -> torch.Tensor:
    m, k = x.size()
    _, n = wt.size()
    y = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n], block_size=[None, width]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], wt[tk, tn])
        peak = torch.amax(acc, 1)
        sf[tm, tn.id] = peak
        y[tm, tn] = (acc - peak[:, None]).to(x.dtype)
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled_mm(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    """Scalar or vector row/column scales, as in the scaled_mm pretuned kernel."""
    m, k = a.shape
    n = b.shape[1]
    scalar_a = hl.constexpr(scale_a.ndim == 0)
    scalar_b = hl.constexpr(scale_b.ndim == 0)
    row_scale = scale_a.reshape(-1, 1).expand(m, n)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        if scalar_a:
            tile_a = scale_a[()]
        else:
            tile_a = row_scale[rows, cols]
        if scalar_b:
            tile_b = scale_b[()]
        else:
            tile_b = scale_b[cols]
        out[rows, cols] = (acc * tile_a * tile_b).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled_mm_into(
    a: torch.Tensor,
    b: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``scaled_mm`` (vector scales) writing an argument output."""
    m, k = a.shape
    n = b.shape[1]
    row_scale = scale_a.reshape(-1, 1).expand(m, n)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = (acc * row_scale[rows, cols] * scale_b[cols]).to(
            torch.bfloat16
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled_mm_column_major(
    b_t: torch.Tensor,
    a_t: torch.Tensor,
    scale_a: torch.Tensor,
    scale_b: torch.Tensor,
) -> torch.Tensor:
    """A physical ``B.T @ A.T`` GEMM storing through a logical output's view.

    Operand swapping and axis selection are explicit in this frontend. The
    compiler sees ordinary (N, M) tiles and a column-major output, with scales
    still multiplied in their original ``acc * scale_a * scale_b`` order.
    """
    n, k = b_t.shape
    m = a_t.shape[1]
    scalar_a = hl.constexpr(scale_a.ndim == 0)
    scalar_b = hl.constexpr(scale_b.ndim == 0)
    physical_row_scale = scale_b.reshape(-1, 1).expand(n, m)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=b_t.device)
    out_t = out.T
    for rows, cols in hl.tile((n, m)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(b_t[rows, inner], a_t[inner, cols], acc=acc)
        if scalar_a:
            tile_a = scale_a[()]
        else:
            tile_a = scale_a[cols]
        if scalar_b:
            tile_b = scale_b[()]
        else:
            tile_b = physical_row_scale[rows, cols]
        out_t[rows, cols] = (acc * tile_a * tile_b).to(torch.bfloat16)
    return out


def column_major_args(
    m: int = 256,
    n: int = 2048,
    k: int = 4096,
    *,
    mode: int = 3,
    dtype: torch.dtype = torch.float8_e4m3fn,
    scale_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, ...]:
    """Pass physical operand views and the original logical scale arguments."""
    a, b, scale_a, scale_b = scaled_args(
        m, n, k, mode=mode, dtype=dtype, scale_dtype=scale_dtype
    )
    return b.T, a.T, scale_a, scale_b


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled_mm_fp32(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    """``scaled_mm`` with an FP32 output."""
    m, k = a.shape
    n = b.shape[1]
    scalar_a = hl.constexpr(scale_a.ndim == 0)
    scalar_b = hl.constexpr(scale_b.ndim == 0)
    row_scale = scale_a.reshape(-1, 1).expand(m, n)
    out = torch.empty((m, n), dtype=torch.float32, device=a.device)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        if scalar_a:
            tile_a = scale_a[()]
        else:
            tile_a = row_scale[rows, cols]
        if scalar_b:
            tile_b = scale_b[()]
        else:
            tile_b = scale_b[cols]
        out[rows, cols] = (acc * tile_a * tile_b).to(torch.float32)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def vector_scaled_mm(
    a: torch.Tensor, b: torch.Tensor, scale_a: torch.Tensor, scale_b: torch.Tensor
) -> torch.Tensor:
    """Vector scales through a read-only expanded view, without constexpr flags."""
    m, k = a.shape
    n = b.shape[1]
    sa = scale_a.reshape(-1, 1).expand(m, n)
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = (acc * sa[rows, cols] * scale_b[cols]).to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_padded_to_whole_tiles(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``x @ w`` into a destination padded to whole 128-column tiles, sized
    with ``helion.cdiv`` in the host code; the padding stays unwritten."""
    m, k = x.size()
    _, n = w.size()
    out = torch.empty([m, helion.cdiv(n, 128) * 128], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


def padded_mm_pair_config(bound: BoundKernel) -> helion.Config:
    """``mm_padded_to_whole_tiles``'s default config on the 256x128 CTA pair,
    which stores whole and edge tiles through TMA (the default at N = 1000
    is a flat SIMT tile)."""
    config = {
        key: value
        for key, value in bound.config_spec.default_config().config.items()
        if key not in ("tcgen05_persistence_model", "tcgen05_cta_group")
    }
    config.update(
        block_sizes=[256, 128, 64],
        tcgen05_cluster_m=2,
        pid_type="persistent_interleaved",
    )
    return helion.Config.from_dict(config)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def plain_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def plain_mm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``plain_mm`` with Inductor's calling convention: an argument output."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = acc.to(out.dtype)


# torch's default reduced-precision flags (True, True), through helion.inductor:
# the K-split cluster's exchange may carry 16-bit partials
# (``tcgen05_split_k_exchange``).
plain_mm_into_output = helion.kernel(
    plain_mm_into.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    split_k_reduction="output",
)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def bias_mm_into(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    """Inductor's addmm epilogue: an FP32 accumulator plus a bias row."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (bias[cols].to(torch.float32) + acc).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def bias_residual_mm_into(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    residual: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """A bias row and a residual of the output's shape added to the FP32
    accumulator (the residual block's addmm)."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (
            acc + bias[cols].to(torch.float32) + residual[rows, cols].to(torch.float32)
        ).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def relu_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """An elementwise op of the FP32 accumulator: ``torch.relu(acc)``."""
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = torch.relu(acc).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def promoted_bias_mm_into(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, out: torch.Tensor
) -> None:
    """``acc + bias``: the 16-bit row joins the FP32 accumulator unrounded, so a
    ``pre_acc_wait`` epilogue stages it promoted to FP32."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + bias[cols]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scale_bias_mm_into(
    a: torch.Tensor,
    b: torch.Tensor,
    scale: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """Two row operands: a per-column scale and a bias row."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (
            acc * scale[cols].to(torch.float32) + bias[cols].to(torch.float32)
        ).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def output_reading_mm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """An argument output that the epilogue also reads."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc * out[rows, cols].to(torch.float32)).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def output_alias_reading_mm(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    """``output_reading_mm`` reading the output through a host-side view."""
    m, k = a.shape
    n = b.shape[1]
    alias = out.view(m, n)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc * alias[rows, cols].to(torch.float32)).to(torch.bfloat16)


def bf16_mm_args(
    m: int,
    n: int,
    k: int,
    *,
    rhs_k_major: bool = True,
    lhs_k_major: bool = True,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random 16-bit operands and an argument output for ``plain_mm_into``.

    ``lhs_k_major=False`` gives an M-major A (``x.T`` of a weight gradient)."""
    a = (
        torch.randn((m, k), dtype=torch.bfloat16, device=device)
        if lhs_k_major
        else torch.randn((k, m), dtype=torch.bfloat16, device=device).T
    )
    b = (
        torch.randn((n, k), dtype=torch.bfloat16, device=device).T
        if rhs_k_major
        else torch.randn((k, n), dtype=torch.bfloat16, device=device)
    )
    return a, b, torch.empty((m, n), dtype=torch.bfloat16, device=device)


def clustered_edge_config(grouping: int) -> helion.Config:
    """A static scheduler publishing full tiles before fringe tiles in 2x2 clusters."""
    return helion.Config(
        block_sizes=[256, 256, 128],
        l2_groupings=[grouping],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=2,
        tcgen05_ab_stages=2,
        tcgen05_acc_stages=1,
        tcgen05_strategy="role_local_with_scheduler",
        tcgen05_warp_spec_scheduler_warps=1,
        tcgen05_warp_spec_c_input_warps=1,
    )


def bind_bf16_mm(kernel: helion.Kernel, shape: tuple[int, int, int]) -> BoundKernel:
    """An isolated binding of ``plain_mm_into`` or ``bias_mm_into`` over bf16
    operands of ``shape`` (M, N, K), with b stored [K, N] (N-major)."""
    a, b, out = bf16_mm_args(*shape, rhs_k_major=False)
    args = (
        (a, b, torch.empty((shape[1],), dtype=torch.bfloat16), out)
        if kernel is bias_mm_into
        else (a, b, out)
    )
    return kernel._bind_isolated(args)


def clc_fringe_config(**changes: object) -> helion.Config:
    """The CLC 256x256 CTA pair (hardware multicast CLC delivering responses
    directly to both CTAs' local response slots), the CuTe default of a bf16
    GEMM whose N is narrower than the tile (``plain_mm_into`` over
    131072x144x288): every tile is a fringe tile, stored by the epilogue warps
    through the predicated SIMT store, which no named barrier keeps in step."""
    return helion.Config.from_dict(
        {
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "l2_groupings": [4],
            "cute_pdl": True,
            "tcgen05_ab_stages": 5,
            "tcgen05_cluster_m": 2,
            "tcgen05_persistence_model": "clc_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
        }
        | changes
    )


def aligned_n_bf16_config(**changes: object) -> helion.Config:
    """The 16-bit aligned-N pair: a 192-wide physical N behind the 256 carrier."""
    return helion.Config.from_dict(
        {
            **dense_aligned_n_defaults(),
            "tcgen05_tile_n": 192,
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_ab_stages": 7,
            "tcgen05_c_stages": 2,
        }
        | changes
    )


def paired_m_hybrid_store_config() -> helion.Config:
    """Two 256-row TMA stores per work tile, SIMT stores on the N fringe."""
    return aligned_n_bf16_config(
        block_sizes=[512, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_tile_n=96,
        l2_groupings=[32],
        tcgen05_ab_stages=4,
        tcgen05_c_stages=4,
        tcgen05_aux_load_mode="simt",
        tcgen05_aux_load_placement="pre_acc_wait",
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def column_scale_mm_into(
    a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    """A per-column FP32 scale of the accumulator into ``out``."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc * scale[cols]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def one_plus_scale_mm_into(
    a: torch.Tensor, b: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    """An operand that enters the epilogue through an expression of its own."""
    m, k = a.shape
    for rows, cols in hl.tile((m, b.shape[1])):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc * (1.0 + scale[cols].to(torch.float32))).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def residual_mm_into(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor, out: torch.Tensor
) -> None:
    """A residual of the output's shape, added to the FP32 accumulator."""
    m, k = a.shape
    for rows, cols in hl.tile((m, b.shape[1])):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + residual[rows, cols]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mask_mm_into(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, out: torch.Tensor
) -> None:
    """A Boolean mask of the output's shape."""
    m, k = a.shape
    for rows, cols in hl.tile((m, b.shape[1])):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc * mask[rows, cols].to(torch.float32)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def extra_store_mm(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    second = torch.empty_like(out)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = acc.to(torch.bfloat16)
        second[rows, cols] = (acc + 1).to(torch.bfloat16)
    return out, second


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def atomic_output_mm(
    a: torch.Tensor, b: torch.Tensor, counter: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = acc.to(torch.bfloat16)
        hl.atomic_add(counter, [0], 1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def user_bound_mm(a: torch.Tensor, b: torch.Tensor, maximum: int) -> torch.Tensor:
    """A user-registered K block size bounded above by ``maximum``."""
    m, k = a.shape
    n = b.shape[1]
    block_k = hl.register_block_size(32, maximum)
    out = torch.empty((m, n), device=a.device, dtype=torch.bfloat16)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def unsupported_epilogue_mm(
    a: torch.Tensor, b: torch.Tensor, aux: torch.Tensor, kind: hl.constexpr
) -> torch.Tensor:
    """Epilogue variants used to test dense aligned-N admission boundaries
    (``dense_gemm.prove_dense_gemm_facts``; 16-bit fused sub/residual/square
    variants are admitted while non-dense patterns such as cross-axis ops stay
    outside)."""
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        if kind == "sub":
            result = acc - aux[cols]
        elif kind == "residual":
            result = acc * aux[rows, cols]
        else:
            result = acc * (aux[cols] * aux[cols])
        out[rows, cols] = result.to(torch.bfloat16)
    return out


def batched_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``bmm(a, b)``, undecorated: callers pick the kernel settings."""
    batch, m, k = a.shape
    _, _, n = b.shape
    out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)
    return out


def bind_bmm(
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    *,
    a_m_major: bool = False,
    b_k_major: bool = False,
) -> BoundKernel:
    """``batched_gemm`` bound on CPU over ``(batch, m, n, k)``; an M-major A
    is a transposed [B, K, M] tensor, a K-major B a transposed [B, N, K]
    one."""
    batch, m, n, k = shape
    a = torch.empty((batch, k, m) if a_m_major else (batch, m, k), dtype=dtype)
    b = torch.empty((batch, n, k) if b_k_major else (batch, k, n), dtype=dtype)
    args = (a.transpose(1, 2) if a_m_major else a, b.mT if b_k_major else b)
    return helion.kernel(batched_gemm, backend="cute", static_shapes=True).bind(args)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def plain_bmm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``torch.bmm(a, b)`` into ``out``, in helion.inductor's bmm form (rank-3
    tiles and ``torch.baddbmm``)."""
    batch, m, k = a.shape
    n = b.shape[2]
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)


def transposed_bmm_args(
    batch: int, m: int, n: int, k: int, *, b_k_major: bool = False
) -> tuple[torch.Tensor, ...]:
    """``plain_bmm_into``'s operands for helion.inductor's transposed product
    of a bf16 bmm over a row-major a and an N-major b (a K-major b with
    ``b_k_major``), without values: out[i].T (n x m, column-major) = b[i].T @
    a[i].T."""
    a = torch.empty((batch, m, k), dtype=torch.bfloat16)
    b = (
        torch.empty((batch, n, k), dtype=torch.bfloat16).mT
        if b_k_major
        else torch.empty((batch, k, n), dtype=torch.bfloat16)
    )
    out = torch.empty((batch, m, n), dtype=torch.bfloat16)
    return b.mT, a.mT, out.mT


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def scaled_bmm_into(
    a: torch.Tensor, b: torch.Tensor, mask: torch.Tensor, out: torch.Tensor
) -> None:
    """Attention scores ``bmm(a, b) * 0.125 + mask`` into ``out``, a view
    whose rows may be padded past N (softmax's 1001-element rows)."""
    batch, m, k = a.shape
    n = b.shape[2]
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = (
            acc * 0.125 + mask[tile_m, tile_n].to(torch.float32)
        ).to(torch.bfloat16)


def scaled_bmm_args(
    batch: int, m: int, n: int, k: int, *, row: int, device: torch.device | str
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """``scaled_bmm_into``'s operands -- a bf16 ``[batch, m, k]`` A, a
    K-major ``[batch, k, n]`` B, an ``[m, n]`` mask and an output whose rows
    hold ``row`` elements -- and the padded ``[batch, m, row]`` buffer the
    output views (``row > n`` pads its rows)."""
    a = torch.randn(batch, m, k, device=device, dtype=torch.bfloat16)
    b = torch.randn(batch, n, k, device=device, dtype=torch.bfloat16).mT
    mask = torch.randn(m, n, device=device, dtype=torch.bfloat16)
    padded = torch.empty(batch, m, row, device=device, dtype=torch.bfloat16)
    return (a, b, mask, padded[..., :n]), padded


def make_bias_residual_gelu_kernel() -> Kernel[torch.Tensor]:
    @helion.kernel(backend="cute")
    def cute_matmul_bias_residual_gelu(
        x: torch.Tensor,
        y: torch.Tensor,
        bias: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        m, k = x.size()
        _, n = y.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile([m, n]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
            out[tile_m, tile_n] = torch.nn.functional.gelu(
                1.25 * acc + 0.5 * residual[tile_m, tile_n] + bias[tile_n],
                approximate="tanh",
            ).to(x.dtype)
        return out

    return cute_matmul_bias_residual_gelu


def make_tcgen05_persistent_config(**overrides: object) -> helion.Config:
    """Build a ``helion.Config`` for the tcgen05 + TMA pipeline path."""
    defaults: dict[str, object] = {
        "block_sizes": [128, 256, 16],
        "l2_groupings": [1],
        "loop_orders": [[0, 1]],
        "num_stages": 2,
        "num_warps": 8,
        "pid_type": "flat",
        "tcgen05_cluster_m": 1,
        "tcgen05_ab_stages": 2,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
    }
    defaults.update(overrides)
    return helion.Config(**defaults)  # type: ignore[arg-type]


@helion.kernel(backend="cute", static_shapes=True)
def matmul_colvec_transposed(
    x: torch.Tensor, wt: torch.Tensor, b_col: torch.Tensor
) -> torch.Tensor:
    """``x @ wt + b`` computed transposed: the product's buffer is ``out.t()``,
    an M-major store in the kernel's frame, and the bias is that frame's
    per-row (column-vector) operand, ``b_col = b.unsqueeze(1).expand(n, m)``."""
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out_t = out.t()
    w = wt.t()
    x_t = x.t()
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w[tile_n, tile_k], x_t[tile_k, tile_m])
        out_t[tile_n, tile_m] = (acc + b_col[tile_n, tile_m].to(torch.float32)).to(
            out_t.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def matmul_residual_transposed(
    x: torch.Tensor, wt: torch.Tensor, res: torch.Tensor
) -> torch.Tensor:
    """``x @ wt + res`` computed transposed: an M-major store of ``out.t()``
    and an exact-shape residual read as ``res.t()`` in the kernel's frame."""
    m, k = x.size()
    _, n = wt.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out_t = out.t()
    w = wt.t()
    x_t = x.t()
    res_t = res.t()
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w[tile_n, tile_k], x_t[tile_k, tile_m])
        out_t[tile_n, tile_m] = (acc + res_t[tile_n, tile_m].to(torch.float32)).to(
            out_t.dtype
        )
    return out


def sole_block_scaled_plan(source: str) -> dict[str, object]:
    (plans,) = _wrapper_plan_assignments(source)
    (plan,) = plans
    assert plan["kind"] == "block_scaled_mma"
    return plan


@contextmanager
def sm100_target() -> Generator[None, None, None]:
    """A 148-SM B200 without CUDA work (tcgen05 on for 16-bit and fp8)."""
    with ExitStack() as stack:
        stack.enter_context(_cpu_target())
        stack.enter_context(patch_cute_mma_support(default_cute_mma_support()))
        stack.enter_context(
            patch.object(
                target_facts, "per_cta_smem_capacity_bytes", return_value=232448
            )
        )
        stack.enter_context(
            patch(
                "helion._hardware.get_hardware_info",
                return_value=HardwareInfo(
                    device_kind="cuda",
                    hardware_name="NVIDIA B200",
                    runtime_version="13.0",
                    compute_capability="sm100",
                ),
            )
        )
        stack.enter_context(
            patch(
                "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
                return_value=148,
            )
        )
        yield


@helion.kernel(backend="cute", static_shapes=True)
def split_k_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def split_k_gemm_fp8(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def bind_split_k_gemm(
    m: int, n: int, k: int, dtype: torch.dtype = torch.bfloat16
) -> BoundKernel[torch.Tensor]:
    a = torch.empty(m, k, dtype=dtype)
    if dtype is torch.float8_e4m3fn:
        # fp8 tcgen05 operands are K-major on both sides.
        b = torch.empty(n, k, dtype=dtype).T
        return split_k_gemm_fp8.bind((a, b))
    return split_k_gemm.bind((a, torch.empty(k, n, dtype=dtype)))


def sample_search_configs(gen: ConfigGeneration, count: int) -> list[dict[str, object]]:
    return [dict(gen.unflatten(gen.random_flat()).config) for _ in range(count)]


def require_blackwell_tcgen05_runtime() -> None:
    """Skip unless the current CUDA device is an SM100/SM103 Blackwell GPU with
    CUDA >= 13 and tcgen05 F16/BF16 MMA support."""
    import pytest

    from helion._compiler.cute.mma_support import get_cute_mma_support
    from helion._testing import DEVICE

    if not torch.cuda.is_available():
        pytest.skip("requires CUDA GPU")
    cuda_ver = torch.version.cuda
    if cuda_ver is None or int(cuda_ver.split(".")[0]) < 13:
        pytest.skip("tcgen05 grouped runtime needs CUDA >= 13")
    with torch.cuda.device(DEVICE):
        major, minor = torch.cuda.get_device_capability(DEVICE)
    if (major, minor) not in ((10, 0), (10, 3)):
        pytest.skip(
            f"tcgen05 grouped worklist requires sm_100/sm_103, got {(major, minor)}"
        )
    if not get_cute_mma_support().tcgen05_f16bf16:
        pytest.skip("tcgen05 F16/BF16 MMA is not supported on this machine")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def masked_gemm_columns(
    a: torch.Tensor,
    b: torch.Tensor,
    mask: torch.Tensor,
    zero_on_true: hl.constexpr,
    reduce_fp32: hl.constexpr,
    fill: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    part = torch.empty((helion.cdiv(m, 128), n), device=a.device, dtype=torch.float32)
    for tm, tn in hl.tile([m, n], block_size=[128, None]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
        if zero_on_true:
            x = torch.where(mask[tm, tn], fill, acc)
        else:
            x = torch.where(mask[tm, tn], acc, fill)
        out[tm, tn] = x.to(a.dtype)
        if reduce_fp32:
            part[tm.id, tn] = x.sum(0)
        else:
            part[tm.id, tn] = x.to(a.dtype).float().sum(0)
    return out, part
