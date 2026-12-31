"""``tcgen05_aux_load_mode="epi_tma"``: exact-shape auxiliary tiles staged through
the per-subtile SMEM aux rings by the epilogue warps themselves.

CPU renders (fake sm100) pin the structure -- the first ring stages are
issued before the accumulator wait, every later stage one subtile ahead of its
read, no producer warp -- and the SMEM model / normalizer that keeps the AB
ring deep beside the rings. The GPU cases check numerics against torch on the
one-CTA and the two-CTA pair families.
"""

from __future__ import annotations

import pytest
import torch

from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import surface

pytest.importorskip("cutlass")
pytest.importorskip("cutlass.cute")

import helion
from helion import exc
from helion._compiler.compile_environment import tensor_input_sources
from helion._compiler.cute.pipeline_smem import Tcgen05PipelineSmemFacts
from helion._compiler.cute.pipeline_smem import max_pipeline_ab_stages
from helion._compiler.cute.pipeline_smem import pipeline_smem_bytes
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_EPI_TMA
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_SIMT
from helion._compiler.cute.tcgen05_constants import TCGEN05_AUX_LOAD_MODE_TMA
from helion._compiler.cute.tcgen05_constants import tcgen05_aux_ring_smem_bytes_per_cta
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_aux import cpu_codegen
from helion._testing.cute_dense_tcgen05 import aligned_n_bf16_config
import helion.language as hl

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
    # ring and drops the warp (ahead of the aux-TMA full-tile projection,
    # which would otherwise take a repaired SIMT pair sample onto the
    # producer-warp ``tma`` regime); an explicit config is refused.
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
