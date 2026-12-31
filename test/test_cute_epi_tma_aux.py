"""``tcgen05_aux_load_mode="epi_tma"``: exact-shape auxiliary tiles staged through
the per-subtile SMEM aux rings by the epilogue warps themselves.

CPU renders (fake sm100) pin the structure -- the first ring stages are
issued before the accumulator wait, every later stage one subtile ahead of its
read, no producer warp -- and the SMEM model / normalizer that keeps the AB
ring deep beside the rings. The GPU cases check numerics against torch on the
one-CTA and the two-CTA pair families.
"""

from __future__ import annotations

from typing import Any
from typing import NamedTuple

import pytest
import torch

from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import surface

pytest.importorskip("cutlass")
pytest.importorskip("cutlass.cute")

import helion
from helion import exc
from helion._compiler.compile_environment import tensor_input_sources
from helion._compiler.cute.memory_ops import _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY
from helion._compiler.cute.memory_ops import _captured_tma_operand_signature
from helion._compiler.cute.pipeline_smem import Tcgen05PipelineSmemFacts
from helion._compiler.cute.pipeline_smem import max_pipeline_ab_stages
from helion._compiler.cute.pipeline_smem import pipeline_smem_bytes
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_SIMT
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_TMA
from helion._compiler.cute.tcgen05_constants import TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import tcgen05_aux_ring_smem_bytes_per_cta
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_aux import cpu_codegen
from helion._testing.cute_aux import epilogue_gemm
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import aligned_n_bf16_config
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
import helion.language as hl
from helion.runtime.cute.plan_facts import tcgen05_static_tensor_maps

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

MODE = TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
EPI_TMA = TCGEN05_AUX_LOAD_MODE_EPI_TMA


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gated_gemm(
    a: torch.Tensor, b: torch.Tensor, g: torch.Tensor, d: torch.Tensor
) -> torch.Tensor:
    """Two exact-shape auxiliary tiles: ``c = g * d + a @ b.T``."""
    m, k = a.size()
    n = b.size(0)
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_n, tile_k].T)
        c[tile_m, tile_n] = g[tile_m, tile_n] * d[tile_m, tile_n] + acc.to(a.dtype)
    return c


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_gemm(a: torch.Tensor, b: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """One exact-shape auxiliary tile: ``c = a @ b + r``."""
    m, k = a.size()
    n = b.size(1)
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        c[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(a.dtype)
    return c


_GLOBAL_RESIDUAL: torch.Tensor


def _global_residual_gemm_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``c = a @ b + r`` with ``r`` a module global: no key of the binding
    describes it."""
    m, k = a.size()
    n = b.size(1)
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        c[tile_m, tile_n] = (
            acc + _GLOBAL_RESIDUAL[tile_m, tile_n].to(torch.float32)
        ).to(a.dtype)
    return c


def _global_view_residual_gemm_fn(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``c = a @ b + r`` with ``r`` a view that the host code makes of a
    module global."""
    m, k = a.size()
    n = b.size(1)
    r = _GLOBAL_RESIDUAL[0]
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        c[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(a.dtype)
    return c


def _global_residual_gemm(
    r: torch.Tensor, fn: object = _global_residual_gemm_fn
) -> object:
    """A fresh kernel of ``fn`` over the module global set to ``r`` (a kernel
    reads a global's value at its first bind)."""
    global _GLOBAL_RESIDUAL
    _GLOBAL_RESIDUAL = r
    return helion.kernel(
        fn,  # type: ignore[arg-type]
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _restrided_residual_gemm(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    """``c = a @ b + r`` with ``r`` an argument that the host code restrides
    in place by a module global's strides: no change while the global has
    the argument's strides, as at the bind."""
    m, k = a.size()
    n = b.size(1)
    r.as_strided_((m, n), _GLOBAL_RESIDUAL.stride())
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        c[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(a.dtype)
    return c


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_residual_gemm(
    a: torch.Tensor, b: torch.Tensor, r3: torch.Tensor
) -> torch.Tensor:
    """``c = a @ b + r`` with ``r`` a view that the host code makes of an
    argument."""
    m, k = a.size()
    n = b.size(1)
    r = r3[0]
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        c[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(a.dtype)
    return c


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_into(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor, out: torch.Tensor
) -> None:
    """``out = a @ b + r`` with ``r`` and ``out`` of any float dtypes."""
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plain_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        c[tile_m, tile_n] = acc.to(a.dtype)
    return c


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bias_residual_gelu_gemm(
    a: torch.Tensor, b: torch.Tensor, bias: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    """A math-bound epilogue (erf) over a row vector and an exact-shape tile."""
    m, k = a.size()
    n = b.size(1)
    c = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        val = acc + r[tile_m, tile_n].to(torch.float32)
        val = val + bias[tile_n].to(torch.float32)
        c[tile_m, tile_n] = torch.nn.functional.gelu(val)
    return c


def _captured_residual_args(
    r: torch.Tensor, k: int = 512
) -> tuple[torch.Tensor, torch.Tensor, object]:
    m, n = r.shape
    return (
        torch.empty((m, k), dtype=r.dtype, device=r.device),
        torch.empty((k, n), dtype=r.dtype, device=r.device),
        lambda acc, tile: acc + r[tile[0], tile[1]],
    )


class _SelectedResidual(NamedTuple):
    """A callable record whose captured residual is one of two fields, chosen
    by a third: the record's key and its prepared guard read the fields (the
    numeric one by type), not the closure its ``__closure__`` property
    builds."""

    second: bool
    residuals: tuple[torch.Tensor, torch.Tensor]

    @property
    def fn(self) -> Any:
        r = self.residuals[self.second]
        return lambda acc, tile: acc + r[tile[0], tile[1]]

    def __call__(self, acc: torch.Tensor, tile: tuple[torch.Tensor, ...]) -> Any:
        return self.fn(acc, tile)

    @property
    def __closure__(self) -> tuple[Any, ...] | None:
        return self.fn.__closure__


def _gated_args(m: int = 4096, n: int = 1024, k: int = 512) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty((m, k), dtype=torch.float16),
        torch.empty((n, k), dtype=torch.float16),
        torch.empty((m, n), dtype=torch.float16),
        torch.empty((m, n), dtype=torch.float16),
    )


def _one_cta(**overrides: object) -> dict[str, object]:
    return {
        "block_sizes": [128, 128, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 4,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_persistence_model": "static_persistent",
        MODE: EPI_TMA,
        **overrides,
    }


def _pair(**overrides: object) -> dict[str, object]:
    return {
        "block_sizes": [256, 128, 64],
        "pid_type": "persistent_blocked",
        "tcgen05_cta_group": "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 6,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_persistence_model": "static_persistent",
        MODE: EPI_TMA,
        **overrides,
    }


def _producer_warp_tma(**overrides: object) -> dict[str, object]:
    """The pre-existing producer-warp ring (``tma``): with_scheduler + C-input warp."""
    return {
        "block_sizes": [256, 256, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_cta_group": "auto",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 2,
        "tcgen05_acc_stages": 1,
        "tcgen05_c_stages": 4,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_strategy": "role_local_with_scheduler",
        "tcgen05_warp_spec_scheduler_warps": 1,
        "tcgen05_warp_spec_c_input_warps": 1,
        "tcgen05_persistence_model": "static_persistent",
        MODE: TCGEN05_AUX_LOAD_MODE_TMA,
        **overrides,
    }


def _illegal_aux_views(
    m: int, n: int, *, device: torch.device | str = "cpu", randn: bool = False
) -> dict[str, torch.Tensor]:
    """Rank-2 (m, n) fp16 views no row-major TensorMap may address."""

    def make(*shape: int) -> torch.Tensor:
        if randn:
            return torch.randn(*shape, device=device, dtype=torch.float16)
        return torch.empty(shape, device=device, dtype=torch.float16)

    return {
        # A 2-byte base offset (the row stride stays a 16-byte multiple).
        "offset_base": make(m, n + 8)[:, 1 : n + 1],
        # No unit stride.
        "inner_stride_2": make(m, 2 * n)[:, ::2],
        # Aligned, but the contiguous axis is the first one.
        "column_major": make(n, m).T,
        # Unit last stride, row stride (n + 4) * 2 bytes off a 16-byte multiple.
        "row_stride_off_16": make(m, n + 4)[:, :n],
    }


def _render(
    kernel: object, args: tuple[torch.Tensor, ...], config: dict[str, object]
) -> str:
    with cpu_codegen():
        return kernel._bind_isolated(args).to_code(helion.Config.from_dict(config))  # type: ignore[attr-defined]


def _normalize(
    kernel: object,
    args: tuple[torch.Tensor, ...],
    config: dict[str, object],
    *,
    fix: bool,
) -> dict[str, object]:
    normalized = dict(config)
    with cpu_codegen():
        bound = kernel._bind_isolated(args)  # type: ignore[attr-defined]
        with bound.env:
            bound.config_spec.normalize(normalized, _fix_invalid=fix)
    return normalized


def _epilogue(code: str) -> str:
    """The epilogue role's text: from the first store-side setup line on."""
    start = code.index("tcgen05_aux_gmem_tile_0 = cute.local_tile(")
    return code[start:]


def test_one_cta_render_prefetches_before_the_accumulator_wait() -> None:
    code = _render(_gated_gemm, _gated_args(), _one_cta())
    # The ring and its TMA pipeline, sized by the epilogue tile, two rings.
    assert (
        "tcgen05_aux_pipeline = cutlass.pipeline.PipelineTmaAsync.create(num_stages=2"
        in code
    )
    assert "tcgen05_aux_smem_layout_1 = " in code
    # No producer warp: the epilogue warps own the ring.
    assert "tcgen05_c_input_warp_valid" not in code
    assert "tcgen05_warp_spec_c_input_warps" not in code
    epilogue = _epilogue(code)
    prefetch = epilogue.index(
        "for _tcgen05_aux_prefetch in cutlass.range(min(2, tcgen05_subtile_count), unroll_full=True):"
    )
    acc_wait = epilogue.index(
        "tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)"
    )
    consumer = epilogue.index(
        "tcgen05_aux_pipeline.consumer_wait(tcgen05_aux_pipeline_consumer_state)"
    )
    release = epilogue.index(
        "tcgen05_aux_pipeline.consumer_release(tcgen05_aux_pipeline_consumer_state)"
    )
    refill = epilogue.index("if _tcgen05_subtile + 2 < tcgen05_subtile_count:")
    assert prefetch < acc_wait < consumer < release < refill
    # Warp 0 issues both rings' loads of the same subtile into one stage:
    # the prefetch, the refill one ring ahead and, on the static persistent
    # walk, the last refills' load of the next tile's first subtiles.
    assert (
        epilogue.count(
            "tcgen05_aux_pipeline.producer_acquire(tcgen05_aux_pipeline_producer_state)"
        )
        == 3
    )
    assert (
        "tcgen05_aux_next_tma_gmem_part_1[None, cutlass.Int32(_tcgen05_subtile "
        "+ min(2, tcgen05_subtile_count) - tcgen05_subtile_count)]"
    ) in epilogue
    assert (
        "tcgen05_aux_tma_gmem_part_1[None, cutlass.Int32(_tcgen05_subtile + 2)]"
        in epilogue
    )
    assert (
        "tcgen05_aux_tma_gmem_part_0[None, cutlass.Int32(_tcgen05_aux_prefetch)]"
        in epilogue
    )
    assert (
        "(128, 128), (tile_offset_0 // cutlass.Int32(128), tile_offset_1 // cutlass.Int32(128))"
        in epilogue
    )
    assert code.count("'kind': 'tcgen05_aux_tma'") == 2


def test_pair_render_loads_the_per_cta_half_of_the_tile() -> None:
    code = _render(_gated_gemm, _gated_args(), _pair())
    epilogue = _epilogue(code)
    assert "CtaGroup.TWO" in code
    assert (
        "(128, 128), (tile_offset_0 // cutlass.Int32(256) * cutlass.Int32(2) + "
        "cute.arch.make_warp_uniform(cute.arch.block_idx_in_cluster()) % cutlass.Int32(2), "
        "tile_offset_1 // cutlass.Int32(128))"
    ) in epilogue
    prefetch = epilogue.index("for _tcgen05_aux_prefetch in cutlass.range(")
    acc_wait = epilogue.index(
        "tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)"
    )
    assert prefetch < acc_wait


def test_pre_acc_wait_placement_reads_the_ring_before_the_accumulator() -> None:
    code = _render(
        _gated_gemm, _gated_args(), _pair(tcgen05_aux_load_placement="pre_acc_wait")
    )
    epilogue = _epilogue(code)
    consumer = epilogue.index("tcgen05_aux_pipeline.consumer_wait(")
    acc_wait = epilogue.index(
        "tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)"
    )
    assert consumer < acc_wait


def test_single_ring_residual_renders_one_tma_plan() -> None:
    args = (
        torch.empty((4096, 512), dtype=torch.float16),
        torch.empty((512, 1024), dtype=torch.float16),
        torch.empty((4096, 1024), dtype=torch.float16),
    )
    code = _render(_residual_gemm, args, _pair())
    assert code.count("'kind': 'tcgen05_aux_tma'") == 1
    assert "tcgen05_aux_smem_layout_1" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="full")
def _gated_pair(x: torch.Tensor, w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``examples/se_block.py``'s forward: two outputs, ``out`` reads ``x``."""
    m, n = x.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    s = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(n):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
        sigmoid_result = torch.sigmoid(acc.to(x.dtype))
        s[tile_m, tile_n] = sigmoid_result
        x_tile = x[tile_m, tile_n].to(torch.float32)
        out[tile_m, tile_n] = (2.0 * x_tile * sigmoid_result).to(x.dtype)
    return out, s


def test_smem_model_prices_the_rings() -> None:
    facts = Tcgen05PipelineSmemFacts(
        2, 2, 232448, exact_aux_itemsizes=(2, 2), ring_aux_itemsizes=(2, 2)
    )
    kwargs = {"bm": 256, "bn": 128, "bk": 64, "c_stages": 2, "acc_stages": 2}
    simt = pipeline_smem_bytes(facts, ab_stages=6, **kwargs)
    staged = pipeline_smem_bytes(facts, ab_stages=6, aux_load_mode=EPI_TMA, **kwargs)
    # Two rings of two (128, 32) fp16 subtiles (8 KiB each) and their barriers.
    assert staged - simt == 2 * 2 * 8192 + 2 * 2 * 8
    assert max_pipeline_ab_stages(facts, **kwargs) == 8
    assert max_pipeline_ab_stages(facts, aux_load_mode=EPI_TMA, **kwargs) == 7
    assert (
        max_pipeline_ab_stages(facts, aux_load_mode=EPI_TMA, aux_stages=4, **kwargs)
        == 6
    )
    wide = {"bm": 256, "bn": 256, "bk": 64, "c_stages": 2, "acc_stages": 2}
    assert max_pipeline_ab_stages(facts, **wide) == 6
    assert max_pipeline_ab_stages(facts, aux_load_mode=EPI_TMA, **wide) == 4
    # A single ring on the same tile leaves one more stage.
    single = Tcgen05PipelineSmemFacts(
        2, 2, 232448, exact_aux_itemsizes=(2,), ring_aux_itemsizes=(2,)
    )
    assert max_pipeline_ab_stages(single, aux_load_mode=EPI_TMA, **wide) == 5
    # A rank-2 boolean mask beside a non-boolean staged operand rides no ring: the one ring's
    # stages.
    masked = Tcgen05PipelineSmemFacts(
        2, 2, 232448, exact_aux_itemsizes=(1, 2), ring_aux_itemsizes=(2,)
    )
    assert max_pipeline_ab_stages(masked, aux_load_mode=EPI_TMA, **wide) == 5


# source only: the CPU lane
def test_rings_are_priced_in_their_own_dtype() -> None:
    """Each staged operand's ring holds the epilogue subtile in the operand's
    dtype: beside a (128, 32) FP32-output subtile a bf16 residual stages 8 KiB
    per stage and an FP32 one 16 KiB."""
    assert (
        tcgen05_aux_ring_smem_bytes_per_cta(
            epi_tile_m=128, epi_tile_n=32, aux_stages=2, ring_itemsizes=(2, 4)
        )
        == 2 * 8192 + 2 * 16384 + 2 * 2 * 8
    )
    bf16 = torch.bfloat16
    with cpu_codegen():
        bound = _residual_into._bind_isolated(
            (
                torch.empty((4096, 512), dtype=bf16),
                torch.empty((512, 1024), dtype=bf16),
                torch.empty((4096, 1024), dtype=bf16),
                torch.empty((4096, 1024), dtype=torch.float32),
            )
        )
    state = bound.config_spec._cute_tcgen05_config
    assert state.exact_shape_aux_kernel_detected
    assert state.pipeline_smem_facts is not None
    assert state.pipeline_smem_facts.exact_aux_itemsizes == (2,)


# source only: the CPU lane
def test_mixed_dtype_ring_stages_the_epilogue_subtile() -> None:
    """A bf16 residual of an FP32 output stages through a bf16 ring of the
    kernel's (FP32-sized) epilogue subtile, and the host TMA atom is built on
    that same subtile (``epi_dtype``): sized from the residual's dtype its box
    was (128, 64) beside the kernel's (128, 32) stage and wrote past the ring
    (an illegal address on B200)."""
    bf16 = torch.bfloat16
    code = _render(
        _residual_into,
        (
            torch.empty((4096, 512), dtype=bf16),
            torch.empty((512, 1024), dtype=bf16),
            torch.empty((4096, 1024), dtype=bf16),
            torch.empty((4096, 1024), dtype=torch.float32),
        ),
        _pair(block_sizes=[256, 256, 64], tcgen05_ab_stages=4),
    )
    assert (
        "make_smem_layout_epi(cutlass.BFloat16, "
        "cutlass.utils.layout.LayoutEnum.ROW_MAJOR, tcgen05_epi_tile, 2)"
    ) in code
    assert "'input_dtype': 'cutlass.BFloat16', 'epi_dtype': 'cutlass.Float32'" in code


def test_normalizer_keeps_the_ring_at_the_deepest_fitting_depth() -> None:
    args = _gated_args()
    # The paired pipeline's complete proof clamps the sampled depth ...
    fixed = _normalize(_gated_gemm, args, _pair(tcgen05_ab_stages=8), fix=True)
    assert fixed["tcgen05_ab_stages"] == 7 and fixed[MODE] == EPI_TMA
    # ... and refuses an explicit one with the limit.
    with pytest.raises(exc.InvalidConfig, match="maximum AB stages: 7"):
        _normalize(_gated_gemm, args, _pair(tcgen05_ab_stages=8), fix=False)
    assert (
        _normalize(_gated_gemm, args, _pair(tcgen05_ab_stages=7), fix=False)[MODE]
        == EPI_TMA
    )
    # The one-CTA arena model does the same for the 128x256 tile (48 KiB per
    # AB stage, 32 KiB of C ring, 64 KiB of aux rings).
    one = _one_cta(block_sizes=[128, 256, 64], tcgen05_ab_stages=4)
    fixed = _normalize(_gated_gemm, args, one, fix=True)
    assert fixed["tcgen05_ab_stages"] == 2 and fixed[MODE] == EPI_TMA
    with pytest.raises(exc.InvalidConfig, match="at most 2 AB stages"):
        _normalize(_gated_gemm, args, one, fix=False)
    # The register hoist is a SIMT-only knob: dropped beside the ring.
    fixed = _normalize(
        _gated_gemm,
        args,
        _pair(
            tcgen05_aux_load_placement="pre_acc_wait", tcgen05_aux_fragment_hoist=True
        ),
        fix=True,
    )
    assert fixed[MODE] == EPI_TMA and fixed["tcgen05_aux_fragment_hoist"] is False
    # The ring replaces the producer warp: a sample carrying both keeps the
    # ring and drops the warp; an explicit config is refused.
    # Dropping the warp widens the pair to ``cta_group="auto"``, whose arena
    # holds four AB stages beside the rings (strict normalization refuses
    # five): the ring's stages are judged on that final tile.
    for key in ("tcgen05_warp_spec_c_input_warps", "tcgen05_warp_spec_store_warps"):
        fixed = _normalize(_gated_gemm, args, _pair(**{key: 1}), fix=True)
        assert fixed[MODE] == EPI_TMA and fixed[key] == 0
        assert fixed["tcgen05_ab_stages"] == 4
        # the repaired sample is one strict normalization keeps
        assert _normalize(_gated_gemm, args, dict(fixed), fix=False) == fixed
        fixed = _normalize(_gated_gemm, args, _one_cta(**{key: 1}), fix=True)
        assert fixed[MODE] == EPI_TMA and fixed[key] == 0
        with pytest.raises(exc.InvalidConfig, match="replaces the aux producer warp"):
            _normalize(_gated_gemm, args, _one_cta(**{key: 1}), fix=False)


def test_normalizer_refuses_the_ring_without_an_exact_shape_operand() -> None:
    args = (
        torch.empty((4096, 512), dtype=torch.float16),
        torch.empty((512, 1024), dtype=torch.float16),
    )
    with pytest.raises(exc.InvalidConfig, match="exact-shape auxiliary"):
        _normalize(_plain_gemm, args, _one_cta(), fix=False)
    fixed = _normalize(_plain_gemm, args, _one_cta(), fix=True)
    assert fixed[MODE] == TCGEN05_AUX_LOAD_MODE_SIMT
    # Deeper ring depths are priced only by the epilogue-issued ring.
    gated = _gated_args()
    with pytest.raises(exc.InvalidConfig, match="only available with"):
        _normalize(
            _gated_gemm,
            gated,
            _pair(tcgen05_aux_stages=4, **{MODE: TCGEN05_AUX_LOAD_MODE_SIMT}),
            fix=False,
        )
    assert (
        _normalize(_gated_gemm, gated, _pair(tcgen05_aux_stages=4), fix=False)[
            "tcgen05_aux_stages"
        ]
        == 4
    )


def test_search_surface_and_seeds() -> None:
    with cpu_codegen():
        bound = _gated_gemm._bind_isolated(_gated_args())
        state = bound.config_spec._cute_tcgen05_config
        facts = state.pipeline_smem_facts
        assert facts is not None and facts.exact_aux_itemsizes == (2, 2)
        assert state.rowvec_aux_facts is not None
        assert state.rowvec_aux_facts.exact_aux_itemsizes == (2, 2)
        assert state.exact_aux_tma_provable
        assert surface.epi_tma_search_enabled(state)
        fragment = surface.aux_load_mode_autotune_fragments(state)[MODE]
        assert EPI_TMA in fragment.choices  # type: ignore[attr-defined]
        seed_configs = [
            seed
            for seed in seeds._paired_pipeline_seed_configs(state)
            if seed.config.get(MODE) == EPI_TMA
        ]
    # One twin per 256-row pair tile and placement, at the deepest fitting
    # ring beside the aux rings; the 128-row pair tile stays on SIMT reads.
    assert all(seed.block_sizes[0] == 256 for seed in seed_configs)
    depths = {
        (
            tuple(seed.block_sizes),
            seed.config["tcgen05_aux_load_placement"],
        ): seed.config["tcgen05_ab_stages"]
        for seed in seed_configs
    }
    assert depths[((256, 128, 64), "post_acc_wait")] == 7
    assert depths[((256, 128, 64), "pre_acc_wait")] == 7
    assert depths[((256, 256, 64), "post_acc_wait")] == 4
    assert depths[((256, 256, 128), "post_acc_wait")] == 2


@pytest.mark.parametrize("view", sorted(_illegal_aux_views(1, 1)))
def test_tma_illegal_aux_views_keep_the_staged_modes_off(view: str) -> None:
    """Both staged modes bulk-load the aux tile through a row-major TensorMap.

    An operand without a 16-byte base, 16-byte outer strides and a contiguous
    last axis is proved illegal at bind time (the search surface, the seeds and
    the normalizer keep both modes off) and refused by codegen regardless.
    """
    a, b, _g, d = _gated_args()
    g = _illegal_aux_views(4096, 1024)[view]
    args = (a, b, g, d)
    with cpu_codegen():
        bound = _gated_gemm._bind_isolated(args)
        state = bound.config_spec._cute_tcgen05_config
        assert state.exact_shape_aux_kernel_detected
        assert not state.exact_aux_tma_provable
        assert not surface.epi_tma_search_enabled(state)
        assert not surface._aux_tma_search_enabled(state)
        assert surface.aux_load_mode_autotune_fragments(state) == {}
        assert all(
            seed.config.get(MODE, TCGEN05_AUX_LOAD_MODE_SIMT)
            == TCGEN05_AUX_LOAD_MODE_SIMT
            for seed in bound.config_spec.compiler_seed_configs
        )
    with pytest.raises(exc.InvalidConfig, match="TMA-legal auxiliary tensors"):
        _normalize(_gated_gemm, args, _one_cta(), fix=False)
    assert _normalize(_gated_gemm, args, _one_cta(), fix=True)[MODE] == (
        TCGEN05_AUX_LOAD_MODE_SIMT
    )
    # Codegen proves the staged descriptors itself (fails closed even if the
    # bind-time fact were wrong), on the epilogue-issued and the
    # producer-warp ring alike.
    for config in (_one_cta(), _producer_warp_tma()):
        with cpu_codegen():
            bound = _gated_gemm._bind_isolated(args)
            bound.config_spec._cute_tcgen05_config.exact_aux_tma_provable = True
            with pytest.raises(
                exc.BackendUnsupported, match="TMA-legal auxiliary tensors"
            ):
                bound.to_code(helion.Config.from_dict(config))


def test_register_producer_copy_width_follows_the_operand_rows() -> None:
    """The C-input warp's register (SIMT) copy of an exact-shape operand is
    a vector along the operand's last dimension, 128 bits where CuTe admits
    it. For contiguous rows the width is asked of CuTe at its compile time,
    from the launch tensor (rows off 16 bytes take what they hold, the
    repair of a ``tma`` sample leaves the warp on register reads there). A
    strided or a column-major operand has no contiguous run, and one whose
    traced strides do not hold proves none: single elements."""
    m, n, k = 4096, 1024, 512
    a = torch.empty((m, k), dtype=torch.float16)
    b = torch.empty((k, n), dtype=torch.float16)
    config = _producer_warp_tma(**{MODE: TCGEN05_AUX_LOAD_MODE_SIMT})
    layout = "_cute_aux_copy_layout(cute.size(tcgen05_epi_tile[0]), cute.size(tcgen05_epi_tile[1]), 16"
    at_launch = (
        f"{layout}, _cute_aux_launch_copy_bits(tcgen05_aux_gmem_tile_0, 16, 128)))"
    )
    # (a runtime layout of an operand that no argument supplies: one element)
    unguarded = (
        f"{layout}, _cute_aux_launch_copy_bits(tcgen05_aux_gmem_tile_0, 16, 16)))"
    )
    one_element = f"{layout}, 16))"
    residual = torch.empty((m, n), dtype=a.dtype)
    views = _illegal_aux_views(m, n)
    repaired = _normalize(
        _residual_gemm, (a, b, views["offset_base"]), _producer_warp_tma(), fix=True
    )
    assert repaired[MODE] == TCGEN05_AUX_LOAD_MODE_SIMT
    assert repaired["tcgen05_warp_spec_c_input_warps"] == 1
    for r, call in (
        (residual, at_launch),
        (views["offset_base"], at_launch),
        (views["row_stride_off_16"], at_launch),
        (views["inner_stride_2"], one_element),
        (views["column_major"], one_element),
    ):
        assert call in _render(_residual_gemm, (a, b, r), config)
    # A module global, which no key of the binding describes: the generated
    # code reads it at each launch, at whatever strides it has then. A baked
    # layout is CuTe's to verify at the launch; a runtime layout, whose
    # compiled kernel a later strided tensor behind the name would reuse,
    # takes single elements. So does every view that the host code makes,
    # of the global or of an argument: its strides can come from a value
    # that no key holds.
    assert unguarded in _render(_global_residual_gemm(residual), (a, b), config)
    assert unguarded in _render(
        _global_residual_gemm(residual[None], _global_view_residual_gemm_fn),
        (a, b),
        config,
    )
    assert unguarded in _render(_view_residual_gemm, (a, b, residual[None]), config)
    # An argument itself, in a kernel whose host code could restride it
    # behind the dispatch (an in-place call that changes nothing at the
    # bind): single elements as well.
    global _GLOBAL_RESIDUAL
    _GLOBAL_RESIDUAL = residual
    assert unguarded in _render(_restrided_residual_gemm, (a, b, residual), config)
    # Code that runs without the binding's guards on the residual's strides
    # (an Inductor render of a dynamic-shape graph) proves no contiguous run.
    with cpu_codegen():
        bound = _residual_gemm._bind_isolated((a, b, residual))
        with bound.env.without_dispatch_guards(
            tensor_input_sources({"r": residual}, [residual])
        ):
            code = bound.to_code(helion.Config.from_dict(config))
    assert one_element in code


def test_captured_residual_is_tma_provable() -> None:
    """An exact-shape operand that the epilogue callable captures is read
    from the callable's closure cell on every call. The binding keys its
    pointer and stride residues under a key of its own, so the staged modes
    are offered for it as for an argument."""
    r = torch.empty((4096, 1024), dtype=torch.float16)
    with cpu_codegen():
        bound = epilogue_gemm._bind_isolated(_captured_residual_args(r))
        state = bound.config_spec._cute_tcgen05_config
        assert state.exact_shape_aux_kernel_detected
        assert state.exact_aux_tma_provable
        assert surface._aux_tma_search_enabled(state)
        specialization = bound.env.runtime_input_specializations[
            _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY
        ]
        assert [source.name for source in specialization.sources] == [
            "L['epilogue'].__closure__[0].cell_contents"
        ]
        code = bound.to_code(helion.Config.from_dict(_producer_warp_tma()))
    assert "tcgen05_aux_tma_atom_0" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _epilogue_gemm_like(
    a: torch.Tensor, b: torch.Tensor, like: torch.Tensor, epilogue: object
) -> torch.Tensor:
    """``epilogue_gemm`` with its output laid out as ``like``: the ring of a
    column-major residual needs an output of the residual's layout."""
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty_like(like, dtype=a.dtype)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = epilogue(acc, (rows, cols))  # type: ignore[operator]
    return out


def test_captured_column_major_residual_takes_the_column_major_ring() -> None:
    """A column-major residual that the epilogue callable captures reaches
    the epilogue's ring of a column-major residual as an argument does: the
    capture's key holds its base and stride residues, which the
    column-major proof reads.  The producer warp's TensorMap ring stays
    behind the row-major proof, and a capture whose outer stride is off 16
    bytes loses the ring."""

    def args(r: torch.Tensor) -> tuple[object, ...]:
        return (
            torch.empty((512, 512), dtype=torch.bfloat16).T,
            torch.empty((768, 512), dtype=torch.bfloat16).T,
            r,
            lambda acc, tile: (acc + r[tile[0], tile[1]].to(torch.float32)).to(r.dtype),
        )

    config = aligned_n_bf16_config(
        tcgen05_tile_n=224, tcgen05_ab_stages=4, tcgen05_aux_load_mode="epi_tma"
    )
    with cpu_codegen():
        residual = torch.empty((768, 512), dtype=torch.bfloat16).T
        bound = _epilogue_gemm_like._bind_isolated(args(residual))
        state = bound.config_spec._cute_tcgen05_config
        assert state.exact_shape_aux_kernel_detected
        assert not state.exact_aux_tma_provable
        assert surface.epi_tma_search_enabled(state)
        assert not surface._aux_tma_search_enabled(state)
        assert (
            _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY
            in bound.env.runtime_input_specializations
        )
        aux, _ab, dest = wrapper_plans(bound.to_code(config))
        assert aux["kind"] == "tcgen05_aux_tma"
        assert aux["c_column_major"] and dest["d_column_major"]
        (tensor_map,) = tcgen05_static_tensor_maps(aux)
        assert tensor_map.contiguous == 0
        padded = torch.empty((768, 513), dtype=torch.bfloat16)[:, :512].T
        other = _epilogue_gemm_like._bind_isolated(args(padded))
        assert not surface.epi_tma_search_enabled(
            other.config_spec._cute_tcgen05_config
        )
        with pytest.raises(exc.InvalidConfig, match="TMA-legal auxiliary"):
            other.to_code(config)


def test_captured_residual_at_a_second_base_residue_binds_once() -> None:
    """The trace keys the capture, as it keys an argument, so a capture of
    the same dtype, shape and strides at another base residue gets one
    cached binding of its own (a key the facts hook added after the trace
    made each such call a fresh, uncached binding)."""
    kernel = helion.kernel(
        epilogue_gemm.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    m, n = 4096, 1024
    aligned = torch.empty((m, n), dtype=torch.float16)
    # 16 bytes into a flat buffer: the strides of ``aligned``, a base at
    # another residue of the key's 32 bytes that a TensorMap may still address.
    offset = torch.empty((m * n + 8,), dtype=torch.float16)[8:].view(m, n)
    assert offset.stride() == aligned.stride()
    assert offset.data_ptr() % 32 != aligned.data_ptr() % 32
    with cpu_codegen():
        bound = kernel.bind(_captured_residual_args(aligned))
        rebound = kernel.bind(_captured_residual_args(offset))
        assert rebound is not bound
        assert not rebound.env.requires_fresh_binding
        assert rebound.config_spec._cute_tcgen05_config.exact_aux_tma_provable
        assert kernel.bind(_captured_residual_args(offset)) is rebound
        assert kernel.bind(_captured_residual_args(aligned)) is bound


def test_captured_residual_prepared_guard_follows_the_argument_pins() -> None:
    """A prepared call re-reads the pointer residue, and off a 16-byte
    boundary the storage's prefix, where the prepared argument guard pins
    the cell (a plain function's cells). A callable record's
    ``__closure__`` property is not walked by that guard, so its capture
    re-evaluates the whole signature (no prepared fact guard)."""
    first = torch.empty((4096, 1024), dtype=torch.float16)
    second = torch.empty((4096, 1025), dtype=torch.float16)[:, :1024]
    a, b, function = _captured_residual_args(first)
    record = _SelectedResidual(False, (first, second))
    key = _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY
    with cpu_codegen():
        for epilogue, pinned in ((function, True), (record, False)):
            bound = epilogue_gemm._bind_isolated((a, b, epilogue))
            assert bound.config_spec._cute_tcgen05_config.exact_aux_tma_provable
            specialization = bound.env.runtime_input_specializations[key]
            assert (specialization.prepared_guard_factory is not None) is pinned
            # What the callable's key leaves open rides with the alignment
            # signature: nothing for a function's cell, the dtype and (this
            # kernel has static shapes) the shape behind a record.
            ((_alignment, extra),) = (
                bound.env.bound_runtime_input_specialization_results[key]
            )
            assert extra == (None if pinned else (torch.float16, (4096, 1024)))
    # A kernel with dynamic shapes keys the rank, as its base key keeps an
    # argument's sizes open.
    ((_alignment, extra),) = _captured_tma_operand_signature(
        (first,), cells_pinned=False, static_shapes=False
    )
    assert extra == (torch.float16, 2)


@pytest.mark.parametrize("view", sorted(_illegal_aux_views(1, 1)))
def test_captured_tma_illegal_views_keep_the_staged_modes_off(view: str) -> None:
    r = _illegal_aux_views(4096, 1024)[view]
    with cpu_codegen():
        bound = epilogue_gemm._bind_isolated(_captured_residual_args(r))
        state = bound.config_spec._cute_tcgen05_config
        assert state.exact_shape_aux_kernel_detected
        assert not state.exact_aux_tma_provable
        assert not surface._aux_tma_search_enabled(state)
        with pytest.raises(
            (exc.InvalidConfig, exc.BackendUnsupported),
            match="TMA-legal auxiliary tensors",
        ):
            bound.to_code(helion.Config.from_dict(_producer_warp_tma()))


def test_captured_row_vector_keys_no_alignment() -> None:
    """Only operands a TensorMap may address are keyed: a captured bias row
    (staged by a predicated copy or read per subtile) adds no dispatch guard,
    and neither does an argument, which the input specialization covers."""
    bias = torch.empty((1024,), dtype=torch.float16)
    a = torch.empty((4096, 512), dtype=torch.float16)
    b = torch.empty((512, 1024), dtype=torch.float16)
    with cpu_codegen():
        bound = epilogue_gemm._bind_isolated(
            (a, b, lambda acc, tile: acc + bias[tile[1]])
        )
        assert (
            _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY
            not in bound.env.runtime_input_specializations
        )
        bound = _residual_gemm._bind_isolated(
            (a, b, torch.empty((4096, 1024), dtype=torch.float16))
        )
        assert bound.config_spec._cute_tcgen05_config.exact_aux_tma_provable
        assert (
            _CAPTURED_TMA_ALIGNMENT_SPECIALIZATION_KEY
            not in bound.env.runtime_input_specializations
        )


def test_math_bound_epilogue_seeds_the_grouped_register_reads() -> None:
    """Beside the staged families' seeds, a math-bound epilogue with an
    exact-shape operand keeps a seed on register reads with two epilogue warp
    groups over (128, 32) subtiles, on the 2x2 cluster and on the 2x1 pair,
    at a ring the search repair leaves alone. The 2x2 form is capped at the
    co-resident clusters and walks the 24 M tiles as one group under an L2
    swizzle of four. A plain residual has none."""
    m, n, k = 6144, 6144, 6144
    args = (
        torch.empty((m, k), dtype=torch.float16),
        torch.empty((k, n), dtype=torch.float16),
        torch.empty((n,), dtype=torch.float16),
        torch.empty((m, n), dtype=torch.float16),
    )

    def grouped(config: dict[str, object]) -> bool:
        return (
            config.get("tcgen05_epi_warp_groups") == 2
            and config.get("tcgen05_epi_subtile_n") == 32
        )

    with cpu_codegen():
        bound = _bias_residual_gelu_gemm._bind_isolated(args)
        state = bound.config_spec._cute_tcgen05_config
        assert state.exact_aux_tma_provable
        grouped_seeds = [
            seed.config
            for seed in seeds._epilogue_group_seed_configs(state)
            if grouped(seed.config)
        ]
        assert [seed["tcgen05_cluster_n"] for seed in grouped_seeds] == [2, 1]
        for seed in grouped_seeds:
            assert seed["block_sizes"] == [256, 256, 64]
            assert seed[MODE] == TCGEN05_AUX_LOAD_MODE_SIMT
            assert seed["tcgen05_ab_stages"] >= 4
            projected = dict(seed)
            with bound.env:
                bound.config_spec.normalize(projected, _fix_invalid=True)
            assert grouped(projected)
            assert projected["tcgen05_ab_stages"] == seed["tcgen05_ab_stages"]
            assert projected["tcgen05_cluster_n"] == seed["tcgen05_cluster_n"]
            assert projected[MODE] == TCGEN05_AUX_LOAD_MODE_SIMT
            if seed["tcgen05_cluster_n"] == 2:
                walk = {
                    "l2_groupings": [32],
                    "tcgen05_l2_swizzle_size": 4,
                    "tcgen05_persistent_grid_cap": "resident_clusters",
                }
                assert {key: projected[key] for key in walk} == walk
            else:
                assert projected["tcgen05_persistent_grid_cap"] == "sm_pairs"
        assert any(
            grouped(seed.config) for seed in bound.config_spec.compiler_seed_configs
        )
        # (the staged families are seeded beside it)
        assert any(
            seed.config.get(MODE) == EPI_TMA
            for seed in bound.config_spec.compiler_seed_configs
        )
        plain = _residual_gemm._bind_isolated((args[0], args[1], args[3]))
        assert not seeds._epilogue_group_seed_configs(
            plain.config_spec._cute_tcgen05_config
        )
        # 25 N tiles pair into no 2x2 cluster: the pair alone is seeded.
        odd_n = _bias_residual_gelu_gemm._bind_isolated(
            (
                args[0],
                torch.empty((k, 6400), dtype=torch.float16),
                torch.empty((6400,), dtype=torch.float16),
                torch.empty((m, 6400), dtype=torch.float16),
            )
        )
        assert [
            seed.config["tcgen05_cluster_n"]
            for seed in seeds._epilogue_group_seed_configs(
                odd_n.config_spec._cute_tcgen05_config
            )
        ] == [1]


def test_the_grouped_register_reads_leave_the_default_to_the_paired_pipeline() -> None:
    """The default-tile heuristic walks ``seeds.autotune_seed_configs`` and
    keeps the first seed of a tie. The grouped register-read pair ties with
    the paired pipeline's pair on a whole-tile GEMM with a transcendental
    epilogue, so the family stands behind the paired-pipeline seeds and the
    autotune-off default is the paired pipeline's tile."""
    m, n, k = 6144, 6144, 6144
    args = (
        torch.empty((m, k), dtype=torch.float16),
        torch.empty((k, n), dtype=torch.float16),
        torch.empty((n,), dtype=torch.float16),
        torch.empty((m, n), dtype=torch.float16),
    )
    with gb300_target(), forbid_cuda_work():
        bound = _bias_residual_gelu_gemm._bind_isolated(args)
        state = bound.config_spec._cute_tcgen05_config
        ordered = [seed.config for seed in seeds.autotune_seed_configs(state)]
        grouped = [
            index
            for index, seed in enumerate(ordered)
            if seed.get("tcgen05_epi_warp_groups") == 2
            and seed.get("tcgen05_epi_subtile_n") == 32
        ]
        paired = [
            index
            for index, seed in enumerate(ordered)
            if seed.get("tcgen05_cta_group") == "two"
            and seed.get("pid_type") == "persistent_blocked"
        ]
        assert grouped and paired and min(grouped) > min(paired)
        default = bound.config_spec.default_config().config
    assert default["block_sizes"] == [256, 256, 64]
    assert default["pid_type"] == "persistent_blocked"
    assert default["tcgen05_cta_group"] == "two"
    assert default["tcgen05_ab_stages"] == 5
    assert default["tcgen05_epi_subtile_n"] is None


def _ragged_bias_residual_gelu_args(
    m: int = 5000, n: int = 5000, k: int = 5000
) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
        torch.empty((n,), dtype=torch.bfloat16),
        torch.empty((m, n), dtype=torch.bfloat16),
    )


def test_producer_pair_stages_the_configured_subtile() -> None:
    """``tcgen05_epi_subtile_n`` on the producer warp's pair narrows its ring
    with the C ring: the plan's epilogue tile cuts both, the ring's TensorMap
    takes the same box, and the 32 KiB the two rings give back are a sixth
    64-deep AB stage beside one 16-bit residual. Register reads behind the
    C-input warp and the epilogue warp groups keep the with-source subtile."""
    subtile = TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
    narrow_tile = "(cute.make_layout(128), cute.make_layout(32))"
    with cpu_codegen():
        bound = _bias_residual_gelu_gemm._bind_isolated(
            _ragged_bias_residual_gelu_args()
        )
        state = bound.config_spec._cute_tcgen05_config
        producer = _producer_warp_tma(
            tcgen05_cluster_n=2,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_persistence_model="clc_persistent",
        )
        narrow = producer | {subtile: 32}
        assert repair.aux_tma_edge_pair_ab_stages(state, dict(producer)) == 5
        assert repair.aux_tma_edge_pair_ab_stages(state, dict(narrow)) == 6
        for config, stages in ((producer, 5), (narrow, 6)):
            with bound.env:
                bound.config_spec.normalize(
                    dict(config) | {"tcgen05_ab_stages": stages}
                )
            with (
                bound.env,
                pytest.raises((exc.InvalidConfig, exc.BackendUnsupported)),
            ):
                bound.config_spec.normalize(
                    dict(config) | {"tcgen05_ab_stages": stages + 1}
                )
        sampled = dict(narrow) | {"tcgen05_ab_stages": 3}
        with bound.env:
            bound.config_spec.normalize(sampled, _fix_invalid=True)
        assert sampled[subtile] == 32 and sampled["tcgen05_ab_stages"] == 6
        # (the schedule's own refusal: of the scheduler strategy on the
        # stack's base, of the C-input warp where CLC admits that strategy)
        for refused, reason in (
            (
                narrow | {MODE: TCGEN05_AUX_LOAD_MODE_SIMT},
                "the configured epilogue subtile requires",
            ),
            (
                narrow | {"tcgen05_epi_warp_groups": 2},
                "the configured epilogue subtile requires",
            ),
            # the 32-bit outputs' subtile: the ring ran the 16-bit ones alone
            (narrow | {subtile: 16}, "the configured epilogue subtile requires"),
            (narrow | {subtile: 48}, "must be one of"),
        ):
            assert reason in str(repair.epi_subtile_refusal(state, dict(refused)))
        code = bound.to_code(helion.Config.from_dict(narrow | {"tcgen05_ab_stages": 6}))
        plain = bound.to_code(
            helion.Config.from_dict(producer | {"tcgen05_ab_stages": 5})
        )
    assert f"tcgen05_epi_tile = {narrow_tile}" in code
    assert f"tcgen05_store_epi_tile = {narrow_tile}" in code
    # the store's TensorMap plan and the ring's (``emit_aux_tma``)
    assert "'epi_tile_m': 128, 'epi_tile_n': 32" in code
    assert "'epi_tile': [128, 32]" in code
    assert "make_tma_umma_pipeline(num_stages=6" in code
    assert narrow_tile not in plain and "'epi_tile_n'" not in plain
    assert "'epi_tile'" not in plain
    assert "make_tma_umma_pipeline(num_stages=5" in plain


def test_ragged_producer_pair_seeds_the_narrow_subtile() -> None:
    """The deep CLC seed of a ragged GEMM with a 16-bit residual has a twin
    at the (128, 32) subtile and the sixth AB stage it frees, on the widest
    cluster the shape pairs; the search repair leaves it alone. The family
    holds the shapes with a K tail alone, whose whole output tiles take the
    TMA store: the twin renders there too."""
    subtile = TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
    narrow_tile = "(cute.make_layout(128), cute.make_layout(32))"
    for shape, cluster_n in (
        ((5000, 5000, 5000), 2),
        ((1512, 2096, 520), None),
        ((2048, 2048, 520), 2),
    ):
        with cpu_codegen():
            bound = _bias_residual_gelu_gemm._bind_isolated(
                _ragged_bias_residual_gelu_args(*shape)
            )
            state = bound.config_spec._cute_tcgen05_config
            family = [seed.config for seed in seeds.autotune_seed_configs(state)]
            narrow = [seed for seed in family if seed.get(subtile) == 32]
            assert len(narrow) == 1
            (seed,) = narrow
            assert seed["block_sizes"] == [256, 256, 64]
            assert seed[MODE] == TCGEN05_AUX_LOAD_MODE_TMA
            assert seed.get("tcgen05_cluster_n") == cluster_n
            assert seed["tcgen05_ab_stages"] == 6
            twin = next(
                other
                for other in family
                if other is not seed
                and other["block_sizes"] == seed["block_sizes"]
                and other.get("tcgen05_cluster_n") == cluster_n
                and other.get(MODE) == TCGEN05_AUX_LOAD_MODE_TMA
            )
            assert twin.get(subtile) is None and twin["tcgen05_ab_stages"] == 5
            projected = dict(seed)
            with bound.env:
                bound.config_spec.normalize(projected, _fix_invalid=True)
            assert projected[subtile] == 32 and projected["tcgen05_ab_stages"] == 6
            if shape == (2048, 2048, 520):
                code = bound.to_code(helion.Config.from_dict(seed))
                assert f"tcgen05_epi_tile = {narrow_tile}" in code
                assert "'epi_tile_m': 128, 'epi_tile_n': 32" in code
                assert "'epi_tile': [128, 32]" in code
                assert "make_tma_umma_pipeline(num_stages=6" in code


def test_whole_tile_residual_seeds_the_resident_cluster_walk() -> None:
    """A whole-tile GEMM with an exact-shape operand keeps one seed on the
    static 2x2 cluster's walk: the co-resident clusters, the M tiles as one
    group, an L2 swizzle of four, register reads on the deep K tile, at a
    ring the search repair leaves alone. An odd N tile count, a ragged
    shape (the edge + K-tail family, or a partial last M tile alone) and a
    plain GEMM get none."""
    walk = {
        "tcgen05_persistent_grid_cap": "resident_clusters",
        "l2_groupings": [32],
        "tcgen05_l2_swizzle_size": 4,
    }

    def residual_args(m: int, n: int, k: int) -> tuple[torch.Tensor, ...]:
        return (
            torch.empty((m, k), dtype=torch.bfloat16),
            torch.empty((k, n), dtype=torch.bfloat16),
            torch.empty((m, n), dtype=torch.bfloat16),
        )

    with cpu_codegen():
        bound = _residual_gemm._bind_isolated(residual_args(6144, 6144, 6144))
        state = bound.config_spec._cute_tcgen05_config
        (seed,) = (
            seed.config for seed in seeds._resident_cluster_walk_seed_configs(state)
        )
        assert seed["block_sizes"] == [256, 256, 64]
        assert seed["tcgen05_cluster_n"] == 2
        assert seed[MODE] == TCGEN05_AUX_LOAD_MODE_SIMT
        assert seed["tcgen05_ab_stages"] == 6
        assert {key: seed[key] for key in walk} == walk
        # (every seed of the family also launches as a dependent)
        assert seed | {"cute_pdl": True} in [
            found.config for found in seeds.autotune_seed_configs(state)
        ]
        projected = dict(seed)
        with bound.env:
            bound.config_spec.normalize(projected, _fix_invalid=True)
        assert {key: projected[key] for key in walk} == walk
        assert projected["tcgen05_cluster_n"] == 2
        assert projected["tcgen05_ab_stages"] == 6
        assert projected[MODE] == TCGEN05_AUX_LOAD_MODE_SIMT
        for other in (
            # 25 N tiles
            _residual_gemm._bind_isolated(residual_args(6144, 6400, 6144)),
            # the edge + K-tail family
            _residual_gemm._bind_isolated(residual_args(5000, 5000, 5000)),
            # a partial last M tile
            _residual_gemm._bind_isolated(residual_args(6100, 6144, 6144)),
            _plain_gemm._bind_isolated(residual_args(6144, 6144, 6144)[:2]),
        ):
            assert not seeds._resident_cluster_walk_seed_configs(
                other.config_spec._cute_tcgen05_config
            )


def test_shared_fanout_takes_the_ring() -> None:
    """The two-output fanout family (``se_block_fwd``) keeps the shared
    schedule with the epilogue-issued ring; sharing one C ring across both
    outputs preserves all four AB stages at bk=128 beside the ``x`` ring."""
    args = (
        torch.empty((4096, 1024), dtype=torch.float16),
        torch.empty((1024, 1024), dtype=torch.float16),
    )
    config = {
        "block_sizes": [256, 128, 128],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 4,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_epilogue_fanout": "shared",
        "tcgen05_aux_load_placement": "pre_acc_wait",
        MODE: EPI_TMA,
    }
    fixed = _normalize(_gated_pair, args, config, fix=True)
    assert fixed["tcgen05_epilogue_fanout"] == "shared"
    assert fixed[MODE] == EPI_TMA and fixed["tcgen05_ab_stages"] == 4
    code = _render(_gated_pair, args, dict(config, tcgen05_ab_stages=4))
    epilogue = _epilogue(code)
    assert code.count("'kind': 'tcgen05_aux_tma'") == 1
    prefetch = epilogue.index("for _tcgen05_aux_prefetch in cutlass.range(")
    loop = epilogue.index("for _tcgen05_subtile in cutlass.range(")
    acc_wait = epilogue.index(
        "tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)"
    )
    assert prefetch < loop < acc_wait


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0), reason="tcgen05 requires an sm_100 GPU")
@pytest.mark.cuda
@pytest.mark.parametrize(
    "config",
    (
        _one_cta(),
        _one_cta(tcgen05_aux_load_placement="pre_acc_wait"),
        _pair(),
        _pair(tcgen05_aux_load_placement="pre_acc_wait", tcgen05_aux_stages=3),
    ),
    ids=("one_cta", "one_cta_pre", "pair", "pair_pre_s3"),
)
def test_gpu_numerics(config: dict[str, object]) -> None:
    torch.manual_seed(0)
    # Several output tiles per CTA (and per CTA pair) on 148 SMs, so the ring
    # state is carried across tiles.
    m, n, k = 4096, 2048, 256
    a = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
    b = torch.randn(n, k, device=DEVICE, dtype=torch.float16)
    g = torch.randn(m, n, device=DEVICE, dtype=torch.float16)
    d = torch.rand(m, n, device=DEVICE, dtype=torch.float16)
    bound = _gated_gemm.bind((a, b, g, d))
    bound.set_config(helion.Config.from_dict(config))
    out = bound(a, b, g, d)
    expected = torch.addmm(g * d, a, b.T)
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-1)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0), reason="tcgen05 requires an sm_100 GPU")
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("residual_dtype", "out_dtype", "mode"),
    (
        # a narrower operand than the output, both producers
        (torch.bfloat16, torch.float32, EPI_TMA),
        (torch.bfloat16, torch.float32, TCGEN05_AUX_LOAD_MODE_TMA),
        # a wider one (its ring holds the 16-bit output's wider subtile)
        (torch.float32, torch.bfloat16, EPI_TMA),
        (torch.float32, torch.bfloat16, TCGEN05_AUX_LOAD_MODE_TMA),
    ),
    ids=(
        "bf16_to_f32_epi_tma",
        "bf16_to_f32_tma",
        "f32_to_bf16_epi_tma",
        "f32_to_bf16_tma",
    ),
)
def test_gpu_mixed_dtype_rings(
    residual_dtype: torch.dtype, out_dtype: torch.dtype, mode: str
) -> None:
    """Exact-shape operands of another dtype than the output stage through
    their own rings and match torch."""
    torch.manual_seed(0)
    m, n, k = 2048, 1024, 256
    a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)
    r = torch.randn(m, n, device=DEVICE, dtype=residual_dtype)
    out = torch.empty(m, n, device=DEVICE, dtype=out_dtype)
    bound = _residual_into.bind((a, b, r, out))
    config = (
        _pair(block_sizes=[256, 256, 64], tcgen05_ab_stages=3)
        if mode == EPI_TMA
        else _producer_warp_tma()
    )
    bound.set_config(helion.Config.from_dict({**config, MODE: mode}))
    bound(a, b, r, out)
    expected = (torch.mm(a.float(), b.float()) + r.float()).to(out_dtype)
    torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-1)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0), reason="tcgen05 requires an sm_100 GPU")
@pytest.mark.cuda
@pytest.mark.parametrize("view", sorted(_illegal_aux_views(1, 1)))
def test_gpu_tma_illegal_aux_views_are_refused(view: str) -> None:
    torch.manual_seed(0)
    m, n, k = 4096, 1024, 256
    a = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
    b = torch.randn(n, k, device=DEVICE, dtype=torch.float16)
    d = torch.rand(m, n, device=DEVICE, dtype=torch.float16)
    g = _illegal_aux_views(m, n, device=DEVICE, randn=True)[view]
    bound = _gated_gemm.bind((a, b, g, d))
    assert not bound.config_spec._cute_tcgen05_config.exact_aux_tma_provable
    for config in (_one_cta(), _producer_warp_tma()):
        with pytest.raises(
            (exc.InvalidConfig, exc.BackendUnsupported),
            match="TMA-legal auxiliary tensors",
        ):
            bound.set_config(helion.Config.from_dict(config))
    # The repaired sample reads the view through the register path.
    fixed = _one_cta()
    with bound.env:
        bound.config_spec.normalize(fixed, _fix_invalid=True)
    assert fixed[MODE] == TCGEN05_AUX_LOAD_MODE_SIMT
    bound.set_config(helion.Config.from_dict(fixed))
    out = bound(a, b, g, d)
    torch.testing.assert_close(out, torch.addmm(g * d, a, b.T), rtol=2e-2, atol=2e-1)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires a Blackwell tcgen05 pair",
)
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_gpu_column_major_residual_clips_the_last_tile(dtype: torch.dtype) -> None:
    # Different extents expose an accidental transpose. The last physical
    # 224-column tile has only 96 valid columns in both the load and store.
    def matrix(rows: int, cols: int) -> torch.Tensor:
        return torch.randint(-2, 3, (cols, rows), device=DEVICE, dtype=dtype).T

    a, b, r = matrix(512, 384), matrix(384, 768), matrix(512, 768)
    out = torch.empty_like(r)
    bound = _residual_into.bind((a, b, r, out))
    bound.set_config(
        aligned_n_bf16_config(
            tcgen05_tile_n=224, tcgen05_ab_stages=4, tcgen05_aux_load_mode="epi_tma"
        )
    )
    bound(a, b, r, out)
    expected = torch.addmm(r.float(), a.float(), b.float()).to(dtype)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0), reason="tcgen05 requires an sm_100 GPU")
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("view", "shape"),
    [
        *((view, (2048, 1024, 256)) for view in sorted(_illegal_aux_views(1, 1))),
        ("base_and_pitch_off", (2048, 1024, 256)),
        # partial tiles: CuTe gets the layouts at run time
        ("inner_stride_2", (1512, 2096, 520)),
        ("offset_base", (1512, 2096, 520)),
    ],
)
def test_gpu_register_producer_reads_unaligned_rows(
    view: str, shape: tuple[int, int, int]
) -> None:
    """The C-input warp on register reads of an operand whose rows are off
    16 bytes or whose last dimension is not unit-stride (what the search
    repair makes of a ``tma`` sample there) compiles and matches torch, as
    an argument and as a module global, on whole and on partial tiles."""
    torch.manual_seed(0)
    m, n, k = shape
    a = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
    b = torch.randn(k, n, device=DEVICE, dtype=torch.float16)
    if view == "base_and_pitch_off":
        # a base 8 bytes off and a row pitch of 2058 bytes
        r = torch.randn(m, n + 5, device=DEVICE, dtype=torch.float16)[:, 4 : 4 + n]
    else:
        r = _illegal_aux_views(m, n, device=DEVICE, randn=True)[view]
    expected = (torch.mm(a.float(), b.float()) + r.float()).to(torch.float16)
    for kernel, args in (
        (_residual_gemm, (a, b, r)),
        # (no key of the binding describes a module global)
        (_global_residual_gemm(r), (a, b)),
    ):
        bound = kernel._bind_isolated(args)  # type: ignore[attr-defined]
        config = _producer_warp_tma()
        bound.config_spec.normalize(config, _fix_invalid=True)
        assert config[MODE] == TCGEN05_AUX_LOAD_MODE_SIMT
        assert config["tcgen05_warp_spec_c_input_warps"] == 1
        fn = bound.compile_config(helion.Config.from_dict(config), allow_print=False)
        torch.testing.assert_close(fn(*args), expected, rtol=2e-2, atol=2e-1)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0), reason="tcgen05 requires an sm_100 GPU")
@pytest.mark.cuda
def test_gpu_captured_residual_dispatch() -> None:
    """Calls whose captured residual has the bound base alignment share one
    binding and its staged (TMA) code; a capture of the same strides at
    another base residue binds apart, once, where the staged modes are
    refused."""
    torch.manual_seed(0)
    m, n, k = 4096, 1024, 256
    a = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
    b = torch.randn(k, n, device=DEVICE, dtype=torch.float16)

    def call_args(r: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, object]:
        return (a, b, lambda acc, tile: acc + r[tile[0], tile[1]])

    def expected(r: torch.Tensor) -> torch.Tensor:
        return (torch.mm(a.float(), b.float()) + r.float()).to(torch.float16)

    aligned = [torch.randn(m, n, device=DEVICE, dtype=torch.float16) for _ in range(2)]
    config = helion.Config.from_dict(_producer_warp_tma())
    bound = epilogue_gemm.bind(call_args(aligned[0]))
    assert bound.config_spec._cute_tcgen05_config.exact_aux_tma_provable
    bound.set_config(config)
    assert "tcgen05_aux_tma_atom_0" in bound.to_code(config)
    for r in (*aligned, aligned[0]):
        args = call_args(r)
        assert epilogue_gemm.bind(args) is bound
        torch.testing.assert_close(bound(*args), expected(r), rtol=2e-2, atol=2e-1)
    # One element into a flat buffer: the strides of ``aligned`` (so the
    # same base key) at a base no TensorMap addresses.
    offset = torch.randn(m * n + 1, device=DEVICE, dtype=torch.float16)[1:].view(m, n)
    assert offset.stride() == aligned[0].stride()
    rebound = epilogue_gemm.bind(call_args(offset))
    assert rebound is not bound
    assert not rebound.env.requires_fresh_binding
    assert epilogue_gemm.bind(call_args(offset)) is rebound
    assert not rebound.config_spec._cute_tcgen05_config.exact_aux_tma_provable
    with pytest.raises(
        (exc.InvalidConfig, exc.BackendUnsupported),
        match="TMA-legal auxiliary tensors",
    ):
        rebound.set_config(config)
    # The repaired sample reads the view through the register path.
    fixed = _one_cta()
    with rebound.env:
        rebound.config_spec.normalize(fixed, _fix_invalid=True)
    assert fixed[MODE] == TCGEN05_AUX_LOAD_MODE_SIMT
    rebound.set_config(helion.Config.from_dict(fixed))
    args = call_args(offset)
    torch.testing.assert_close(rebound(*args), expected(offset), rtol=2e-2, atol=2e-1)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0), reason="tcgen05 requires an sm_100 GPU")
@pytest.mark.cuda
@pytest.mark.parametrize("other", ["row_pitch", "dtype"])
def test_gpu_captured_residual_behind_a_record_is_guarded_whole(other: str) -> None:
    """A callable record that picks its captured residual by a field the
    prepared guard pins by type alone: after calls on the staged (TMA) code
    of the first residual, a call whose record captures a same-shaped
    residual with a row pitch no TensorMap addresses, or of another dtype,
    binds apart and stores the right result."""
    torch.manual_seed(0)
    m, n, k = 4096, 1024, 256
    a = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
    b = torch.randn(k, n, device=DEVICE, dtype=torch.float16)
    first = torch.randn(m, n, device=DEVICE, dtype=torch.float16)
    if other == "row_pitch":
        second = torch.randn(m, n + 1, device=DEVICE, dtype=torch.float16)[:, :n]
    else:
        second = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
    assert first.data_ptr() % 32 == second.data_ptr() % 32

    def expected(r: torch.Tensor) -> torch.Tensor:
        return (torch.mm(a.float(), b.float()) + r.float()).to(torch.float16)

    kernel = helion.kernel(
        epilogue_gemm.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    args = (a, b, _SelectedResidual(False, (first, second)))
    config = helion.Config.from_dict(_producer_warp_tma())
    bound = kernel.bind(args)
    bound.set_config(config)
    assert "tcgen05_aux_tma_atom_0" in bound.to_code(config)
    for _call in range(3):
        torch.testing.assert_close(kernel(*args), expected(first), rtol=2e-2, atol=2e-1)
    flipped = (a, b, _SelectedResidual(True, (first, second)))
    for _call in range(2):
        out = kernel(*flipped)
        torch.testing.assert_close(out, expected(second), rtol=2e-2, atol=2e-1)
    assert kernel.bind(flipped) is not bound


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0), reason="tcgen05 requires an sm_100 GPU")
@pytest.mark.cuda
def test_gpu_rolled_loop_and_narrow_rings_on_the_ragged_producer_pair() -> None:
    """The deep CLC seed of a ragged math-bound GEMM (partial M and N tiles, a
    K tail, the producer warp's ring, a staged row vector) leaves its subtile
    loop to the store lowering, which rolls it under the erf; rolled, it
    stores what the unrolled loop stores, bit for bit, and so does its twin
    at the (128, 32) subtile."""
    torch.manual_seed(0)
    m, n, k = 1512, 2096, 520
    a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16) / k**0.5
    bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
    r = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
    args = (a, b, bias, r)
    expected = torch.nn.functional.gelu(
        a.float() @ b.float() + r.float() + bias.float()
    ).to(torch.bfloat16)
    kernel = helion.kernel(
        _bias_residual_gelu_gemm.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
    )
    bound = kernel._bind_isolated(args)
    loop = TCGEN05_EPI_SUBTILE_LOOP_CONFIG_KEY
    seed = next(
        seed.config
        for seed in seeds.autotune_seed_configs(bound.config_spec._cute_tcgen05_config)
        if seed.config.get(MODE) == TCGEN05_AUX_LOAD_MODE_TMA
        and seed.config.get("tcgen05_persistence_model") == "clc_persistent"
        and seed.config["block_sizes"] == [256, 256, 64]
    )
    assert loop not in seed
    outputs = []
    for form in ("rolled", "unrolled"):
        config = helion.Config.from_dict({**seed, loop: form})
        bound.config_spec.normalize(config)
        assert config.config[loop] == form
        assert ("unroll=1):" in bound.to_code(config)) == (form == "rolled")
        fn = bound.compile_config(config, allow_print=False)
        outputs.append(fn(*args))
        torch.cuda.synchronize()
    torch.testing.assert_close(outputs[0], expected, rtol=2e-2, atol=2e-2)
    assert torch.equal(outputs[0], outputs[1])
    # The seed's twin at the (128, 32) subtile and six AB stages: the same
    # chain over eight subtiles a tile, through narrower rings.
    subtile = TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
    narrow = next(
        seed.config
        for seed in seeds.autotune_seed_configs(bound.config_spec._cute_tcgen05_config)
        if seed.config.get(subtile) == 32
    )
    assert narrow["tcgen05_ab_stages"] == 6
    config = helion.Config.from_dict(dict(narrow))
    bound.config_spec.normalize(config)
    assert config.config[subtile] == 32 and config.config["tcgen05_ab_stages"] == 6
    fn = bound.compile_config(config, allow_print=False)
    for _launch in range(2):
        out = fn(*args)
        torch.cuda.synchronize()
        assert torch.equal(out, outputs[0])


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0), reason="tcgen05 requires an sm_100 GPU")
@pytest.mark.cuda
def test_gpu_narrow_rings_on_a_k_tail_only_producer_pair() -> None:
    """Whole output tiles over a K tail: every tile of the producer pair
    takes the TMA store, so the deep CLC seed's twin at the (128, 32)
    subtile renders there too and stores the bits of the with-source one."""
    torch.manual_seed(0)
    m, n, k = 2048, 2048, 520
    a = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
    b = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16) / k**0.5
    bias = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)
    r = torch.randn(m, n, device=DEVICE, dtype=torch.bfloat16)
    args = (a, b, bias, r)
    expected = torch.nn.functional.gelu(
        a.float() @ b.float() + r.float() + bias.float()
    ).to(torch.bfloat16)
    bound = _bias_residual_gelu_gemm._bind_isolated(args)
    subtile = TCGEN05_EPI_SUBTILE_N_CONFIG_KEY
    family = [
        seed.config
        for seed in seeds.autotune_seed_configs(bound.config_spec._cute_tcgen05_config)
    ]
    narrow = next(seed for seed in family if seed.get(subtile) == 32)
    deep = next(
        seed
        for seed in family
        if seed.get(subtile) is None
        and seed["block_sizes"] == narrow["block_sizes"]
        and seed.get("tcgen05_cluster_n") == narrow.get("tcgen05_cluster_n")
        and seed.get(MODE) == TCGEN05_AUX_LOAD_MODE_TMA
    )
    assert narrow["tcgen05_ab_stages"] == deep["tcgen05_ab_stages"] + 1
    outputs = []
    for seed in (deep, narrow):
        config = helion.Config.from_dict(dict(seed))
        bound.config_spec.normalize(config)
        assert config.config.get(subtile) == seed.get(subtile)
        fn = bound.compile_config(config, allow_print=False)
        outputs.append(fn(*args))
        torch.cuda.synchronize()
    torch.testing.assert_close(outputs[0], expected, rtol=2e-2, atol=2e-2)
    assert torch.equal(outputs[0], outputs[1])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_residual_epi_tma(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    batch, m, k = a.size()
    n = b.size(2)
    out = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_l, tile_m, tile_k], b[tile_l, tile_k, tile_n]
            )
        y = acc.to(a.dtype).to(torch.float32)
        out[tile_l, tile_m, tile_n] = (
            y + r[tile_l, tile_m, tile_n].to(torch.float32)
        ).to(a.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_mask_epi_tma(
    q: torch.Tensor, kt: torch.Tensor, mask: torch.Tensor, scale: float
) -> torch.Tensor:
    batch, m, k = q.size()
    n = kt.size(2)
    out = torch.empty([batch, m, n], dtype=q.dtype, device=q.device)
    for tile_l, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, q[tile_l, tile_m, tile_k], kt[tile_l, tile_k, tile_n]
            )
        s = acc.to(q.dtype).to(torch.float32) * scale
        out[tile_l, tile_m, tile_n] = (
            s.to(q.dtype).to(torch.float32)
            + mask[tile_m, tile_n].to(torch.float32)[None, :, :]
        ).to(q.dtype)
    return out


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 10,
    reason="tcgen05 requires an sm_100 GPU",
)
def test_gpu_batched_rank3_and_broadcast_mask_epi_tma_match_torch() -> None:
    torch.manual_seed(0)
    a = torch.randn((4, 512, 128), device=DEVICE, dtype=torch.bfloat16) * 0.25
    b = torch.randn((4, 128, 512), device=DEVICE, dtype=torch.bfloat16) * 0.25
    r3 = torch.randn((4, 512, 512), device=DEVICE, dtype=torch.bfloat16)
    mask2 = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16)

    epi_cfg = {
        "block_sizes": [1, 256, 256, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_strategy": "role_local_monolithic",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 5,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        MODE: EPI_TMA,
        "tcgen05_aux_stages": 2,
    }
    bk3 = _batched_residual_epi_tma._bind_isolated((a, b, r3))
    cfg3 = dict(bk3.config_spec.default_config().config) | epi_cfg
    bk3.config_spec.normalize(cfg3, _fix_invalid=False)
    got3 = bk3.compile_config(helion.Config(**cfg3), allow_print=False)(a, b, r3)
    ref3 = (torch.bmm(a, b).to(torch.bfloat16).float() + r3.float()).to(torch.bfloat16)
    torch.testing.assert_close(got3, ref3, rtol=1e-2, atol=2e-2)

    bk2 = _batched_mask_epi_tma._bind_isolated((a, b, mask2, 0.125))
    cfg2 = dict(bk2.config_spec.default_config().config) | epi_cfg
    bk2.config_spec.normalize(cfg2, _fix_invalid=False)
    got2 = bk2.compile_config(helion.Config(**cfg2), allow_print=False)(
        a, b, mask2, 0.125
    )
    ref2 = (
        (torch.bmm(a, b).float() * 0.125).to(torch.bfloat16).float()
        + mask2.float()[None, :, :]
    ).to(torch.bfloat16)
    torch.testing.assert_close(got2, ref2, rtol=1e-2, atol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="tcgen05 requires an sm_100 GPU",
)
def test_gpu_clc_and_scheduler_warp_cross_tile_epi_tma() -> None:
    """Multi-wave mailbox cross-tile epi_tma matches torch for batched CLC
    (rank-3 residual and rank-2 broadcast mask, acc_stages=1) and static
    scheduler-warp batched residual."""
    torch.manual_seed(1)
    # L=48, 512x512 -> 192 tiles (>2 tiles per CTA pair on both B200 and GB300)
    # so cross-tile prefetch executes across multiple waves and sentinel exit.
    a = torch.randn((48, 512, 64), device=DEVICE, dtype=torch.bfloat16) * 0.25
    b = (
        torch.randn((48, 512, 64), device=DEVICE, dtype=torch.bfloat16) * 0.25
    ).transpose(1, 2)
    r3 = torch.randn((48, 512, 512), device=DEVICE, dtype=torch.bfloat16)
    mask2 = torch.randn((512, 512), device=DEVICE, dtype=torch.bfloat16)

    clc_cfg = {
        "block_sizes": [1, 256, 256, 64],
        "indexing": ["tensor_descriptor"] * 4,
        "pid_type": "persistent_interleaved",
        "tcgen05_persistence_model": "clc_persistent",
        "tcgen05_strategy": "role_local_with_scheduler",
        "tcgen05_warp_spec_scheduler_warps": 1,
        "tcgen05_sched_stage_count": 4,
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_cta_group": "auto",
        "tcgen05_ab_stages": 3,
        "tcgen05_acc_stages": 1,
        "tcgen05_c_stages": 4,
        MODE: EPI_TMA,
        "tcgen05_aux_stages": 4,
    }
    bk3 = _batched_residual_epi_tma._bind_isolated((a, b, r3))
    cfg3 = dict(bk3.config_spec.default_config().config) | clc_cfg
    bk3.config_spec.normalize(cfg3, _fix_invalid=False)
    got3 = bk3.compile_config(helion.Config(**cfg3), allow_print=False)(a, b, r3)
    ref3 = (torch.bmm(a, b).to(torch.bfloat16).float() + r3.float()).to(torch.bfloat16)
    torch.testing.assert_close(got3, ref3, rtol=1e-2, atol=2e-2)

    sched_warp_cfg = clc_cfg | {
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_sched_stage_count": 1,
    }
    cfg_sw = dict(bk3.config_spec.default_config().config) | sched_warp_cfg
    bk3.config_spec.normalize(cfg_sw, _fix_invalid=False)
    got_sw = bk3.compile_config(helion.Config(**cfg_sw), allow_print=False)(a, b, r3)
    torch.testing.assert_close(got_sw, ref3, rtol=1e-2, atol=2e-2)

    bk2 = _batched_mask_epi_tma._bind_isolated((a, b, mask2, 0.125))
    cfg2 = dict(bk2.config_spec.default_config().config) | clc_cfg
    bk2.config_spec.normalize(cfg2, _fix_invalid=False)
    got2 = bk2.compile_config(helion.Config(**cfg2), allow_print=False)(
        a, b, mask2, 0.125
    )
    ref2 = (
        (torch.bmm(a, b).float() * 0.125).to(torch.bfloat16).float()
        + mask2.float()[None, :, :]
    ).to(torch.bfloat16)
    torch.testing.assert_close(got2, ref2, rtol=1e-2, atol=2e-2)
