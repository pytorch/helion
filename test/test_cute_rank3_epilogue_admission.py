"""CPU tests for rank-3 broadcast-aux, slice-tiled layout-store, and fixed-block tcgen05 admission."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.aux_tensor import analyze_tcgen05_matmul_store_chains
from helion._compiler.cute.materialized_mma import _region_row_operands
from helion._compiler.cute.tcgen05_config import facts
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import BATCHED_BIAS_AXES
from helion._testing.cute_dense_tcgen05 import batched_bias_bmm
from helion._testing.cute_dense_tcgen05 import bind_bmm
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_bmm_into
from helion._testing.cute_row_reduction import mm_rowsum
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _scores_mask_kernel(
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
        s = (
            s.to(q.dtype).to(torch.float32)
            + mask[tile_m, tile_n].to(torch.float32)[None, :, :]
        )
        out[tile_l, tile_m, tile_n] = s.to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _baddbmm_alibi_kernel(
    q: torch.Tensor, kt: torch.Tensor, alibi: torch.Tensor, scale: float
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
        bias = alibi[tile_l, 0, tile_n].to(torch.float32)[:, None, :]
        out[tile_l, tile_m, tile_n] = (acc * scale + bias).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _baddbmm_scaled_alibi_kernel(
    q: torch.Tensor, kt: torch.Tensor, alibi: torch.Tensor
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
        bias = 0.5 * alibi[tile_l, 0, tile_n].to(torch.float32)[:, None, :]
        out[tile_l, tile_m, tile_n] = (acc + bias).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _bmm_store_nchw_kernel(
    xi: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    out_t: torch.Tensor,
    relu: hl.constexpr,
) -> torch.Tensor:
    batch, hw, k = xi.size()
    n = w.size(0)
    for tile_l, tile_m, tile_n in hl.tile([batch, hw, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, xi[tile_l.begin, tile_m, tile_k], w[tile_n, tile_k].T
            )
        y = (acc.to(xi.dtype).to(torch.float32) + b[tile_n].to(torch.float32)).to(
            xi.dtype
        )
        if relu:
            y = torch.relu(y)
        out_t[tile_l.begin, tile_m, tile_n] = y
    return out_t


@helion.kernel(backend="cute", static_shapes=True)
def _qkv_head_split_kernel(
    x: torch.Tensor,
    w3: torch.Tensor,
    b3: torch.Tensor,
    out3: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    m, k = x.size()
    h, d, _ = w3.size()
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, x[tile_m, tile_k], w3[tile_h.begin, tile_d, tile_k].T
            )
        y = (
            acc.to(x.dtype).to(torch.float32)
            + b3[tile_h.begin, tile_d].to(torch.float32)
        ).to(x.dtype)
        out3[tile_h.begin, tile_m, tile_d] = (y.to(torch.float32) * scale).to(x.dtype)
    return out3


@helion.kernel(backend="cute", static_shapes=True)
def _pv_head_merge_kernel(
    p: torch.Tensor, v: torch.Tensor, out3: torch.Tensor
) -> torch.Tensor:
    h, m, k = p.size()
    d = v.size(2)
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, 128, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, p[tile_h.begin, tile_m, tile_k], v[tile_h.begin, tile_k, tile_d]
            )
        out3[tile_h.begin, tile_m, tile_d] = acc.to(p.dtype)
    return out3


@helion.kernel(backend="cute", static_shapes=True)
def _wrong_axis_mask_kernel(
    q: torch.Tensor, kt: torch.Tensor, mask: torch.Tensor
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
        out[tile_l, tile_m, tile_n] = (
            acc + mask[tile_l, tile_m].to(torch.float32)[:, :, None]
        ).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scaled_operand_kernel(
    a: torch.Tensor,
    s: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``torch.baddbmm(bias, a * s, b)`` for a bias [M, 1]."""
    for tile_l, tile_m, tile_n in hl.tile(out.shape):
        acc = hl.zeros([tile_l, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(2)):
            scale = s[tile_l, tile_m, tile_k].to(torch.float32)
            scaled = (a[tile_l, tile_m, tile_k] * scale).to(a.dtype)
            acc = torch.baddbmm(acc, scaled, b[tile_l, tile_k, tile_n])
        row = bias[tile_m].to(torch.float32)
        out[tile_l, tile_m, tile_n] = (row[:, None] + acc).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _scaled_rows_kernel(
    q: torch.Tensor, kt: torch.Tensor, stats: torch.Tensor, form: hl.constexpr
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
        if form == "third axis":
            row = stats[tile_l, 1, tile_m]
        else:
            row = stats[tile_l, tile_m]
        scale = torch.rsqrt(row + 1e-5)
        columns = scale.unsqueeze(-1) if form == "unsqueeze" else scale[:, :, None]
        out[tile_l, tile_m, tile_n] = (acc * columns).to(q.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _wrong_leading_bias_kernel(
    x: torch.Tensor, w3: torch.Tensor, b3: torch.Tensor, out3: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    h, d, _ = w3.size()
    for tile_h, tile_m, tile_d in hl.tile([h, m, d], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_d], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, x[tile_m, tile_k], w3[tile_h.begin, tile_d, tile_k].T
            )
        out3[tile_h.begin, tile_m, tile_d] = (acc + b3[0, tile_d].to(torch.float32)).to(
            x.dtype
        )
    return out3


def test_rank3_broadcast_aux_subscripts_admitted_and_rendered() -> None:
    with gb300_target(), forbid_cuda_work():
        q = torch.empty((16, 1024, 128), dtype=torch.bfloat16)
        kt = torch.empty((16, 1024, 128), dtype=torch.bfloat16).transpose(1, 2)
        mask = torch.empty((1024, 1024), dtype=torch.bfloat16)
        bk_scores = _scores_mask_kernel._bind_isolated((q, kt, mask, 0.125))
        tc_scores = bk_scores.config_spec._cute_tcgen05_config
        assert tc_scores.search_enabled
        assert len(bk_scores.config_spec.compiler_seed_configs) > 0
        code_scores = bk_scores.to_code(bk_scores.config_spec.compiler_seed_configs[0])
        assert "tcgen05_tma_store_atom" in code_scores

        alibi = torch.empty((16, 1, 1024), dtype=torch.bfloat16)
        for kernel, args in (
            (_baddbmm_alibi_kernel, (q, kt, alibi, 0.125)),
            (_baddbmm_scaled_alibi_kernel, (q, kt, alibi)),
        ):
            bk = kernel._bind_isolated(args)
            tc = bk.config_spec._cute_tcgen05_config
            assert tc.search_enabled
            assert tc.pipeline_smem_facts is not None
            assert len(bk.config_spec.compiler_seed_configs) > 0
            code = bk.to_code(bk.config_spec.compiler_seed_configs[0])
            assert "tcgen05_tma_store_atom" in code
            assert "cute.crd2idx(" in code
            assert "stride=(0, 1)" in code


def _mma_node(bound: object) -> torch.fx.Node:
    (node,) = (
        n
        for info in bound.host_function.device_ir.graphs  # type: ignore[attr-defined]
        for n in info.graph.nodes
        if n.op == "call_function"
        and n.target in (torch.ops.aten.addmm.default, torch.ops.aten.baddbmm.default)
    )
    return node


def _mma_store_chains_admitted(bound: object) -> bool:
    hf = bound.host_function  # type: ignore[attr-defined]
    with hf, bound.env:  # type: ignore[attr-defined]
        return (
            analyze_tcgen05_matmul_store_chains(hf.device_ir.graphs, _mma_node(bound))
            is not None
        )


def test_rank3_broadcast_aux_negatives_rejected() -> None:
    with gb300_target(), forbid_cuda_work():
        # [:, :, None] broadcasts over N (column vector), never rowvec/exact.
        # Whole tiles leave it to the thread-local epilogue.
        q = torch.empty((8, 512, 64), dtype=torch.bfloat16)
        kt = torch.empty((8, 512, 64), dtype=torch.bfloat16).transpose(1, 2)
        mask_lm = torch.empty((8, 512), dtype=torch.bfloat16)
        bk_col = _wrong_axis_mask_kernel._bind_isolated((q, kt, mask_lm))
        assert not _mma_store_chains_admitted(bk_col)

        # Non-unit dim 1 on (L, 2, N) or non-contiguous trailing stride != 1.
        alibi_bad_dim = torch.empty((8, 2, 512), dtype=torch.bfloat16)
        bk_bad_dim = _baddbmm_alibi_kernel._bind_isolated((q, kt, alibi_bad_dim, 0.125))
        assert not _mma_store_chains_admitted(bk_bad_dim)

        alibi_strided = torch.empty((8, 1, 1024), dtype=torch.bfloat16)[:, :, ::2]
        bk_strided = _baddbmm_alibi_kernel._bind_isolated((q, kt, alibi_strided, 0.125))
        assert not _mma_store_chains_admitted(bk_strided)

        # Static leading index b3[0, tile_d] does not match store's tile_h.begin.
        x = torch.empty((512, 256), dtype=torch.bfloat16)
        w3 = torch.empty((8, 64, 256), dtype=torch.bfloat16)
        b3 = torch.empty((8, 64), dtype=torch.bfloat16)
        out3 = torch.empty((8, 512, 64), dtype=torch.bfloat16)
        bk_bad_b3 = _wrong_leading_bias_kernel._bind_isolated((x, w3, b3, out3))
        assert not _mma_store_chains_admitted(bk_bad_b3)


def _batched_bias_args(
    form: str, *, batch: int, m: int, n: int, k: int
) -> tuple[torch.Tensor, ...]:
    pitch = -(n // -8) * 8
    sizes = {"b": batch, "m": m, "n": n}
    return (
        torch.empty((batch, m, -(k // -8) * 8), dtype=torch.bfloat16)[:, :, :k],
        torch.empty((batch, k, pitch), dtype=torch.bfloat16)[:, :, :n],
        torch.empty([sizes[d] for d in BATCHED_BIAS_AXES[form]], dtype=torch.bfloat16),
        torch.empty((batch, m, pitch), dtype=torch.bfloat16)[:, :, :n],
    )


@pytest.mark.parametrize(
    ("form", "view"),
    (
        ("[M, 1]", "make_tensor(bias.iterator, {layout}, stride=(1, 0)))"),
        ("[B, M, 1]", "make_tensor({matrix}, {layout}, stride=(1, 0)))"),
        ("[B, 1, 1]", "make_tensor({matrix}, {layout}, stride=(0, 0)))"),
        (
            "[B, 1, N]",
            (
                "make_tensor(bias.iterator + cute.crd2idx("
                "(cutlass.Int32(tile_offset_0), cutlass.Int32(0)), bias.layout), "
                "{layout}, stride=(0, 1)))"
            ),
        ),
    ),
)
def test_batched_bias_on_partial_tiles(form: str, view: str) -> None:
    """``baddbmm`` of [4, 1000, 221] keeps the tile of the plain product with any
    bias. Each bias is a view of the matrix at the tile's own batch."""
    with gb300_target(), forbid_cuda_work():
        args = _batched_bias_args(form, batch=4, m=1000, n=221, k=740)
        bound = batched_bias_bmm._bind_isolated((*args, form))
        assert _mma_store_chains_admitted(bound)
        config = bound.config_spec.default_config()
        a, b, _bias, out = args
        plain = plain_bmm_into._bind_isolated((a, b, out))
        assert config.block_sizes == plain.config_spec.default_config().block_sizes
        code = bound.to_code(config)
    assert "cutlass.utils.blackwell_helpers" in code
    expected = view.format(
        layout="cute.make_layout((1000, 221)",
        matrix="bias.iterator + cutlass.Int32(tile_offset_0) * bias.stride[0]",
    )
    assert expected in code


@pytest.mark.parametrize("form", BATCHED_BIAS_AXES)
def test_batched_bias_on_whole_tiles_stays_with_the_threads(form: str) -> None:
    # The threads can load the bias for their own values on whole tiles and
    # whole K steps. K = 1000 leaves a partial step, they store no fp32
    # result, and TMA loads their A by rows. The epilogue shared by the CTA
    # takes all three.
    def fp32_result(a, b, bias, out):
        return a, b, bias, out.float()

    def k_major(a, b, bias, out):
        return torch.empty((4, 512, 1024), dtype=a.dtype).mT, b, bias, out

    with gb300_target(), forbid_cuda_work():
        for k, change, shared in (
            (512, None, False),
            (1000, None, True),
            (512, fp32_result, True),
            (512, k_major, True),
        ):
            args = _batched_bias_args(form, batch=4, m=1024, n=512, k=k)
            args = args if change is None else change(*args)
            bound = batched_bias_bmm._bind_isolated((*args, form))
            assert _mma_store_chains_admitted(bound) == shared
            code = bound.to_code(bound.config_spec.default_config())
            assert "cutlass.utils.blackwell_helpers" in code
            assert ("tcgen05_epi_position" in code) != shared


@pytest.mark.parametrize("form", ("subscript", "unsqueeze", "third axis"))
def test_batched_row_statistics_are_read_once_per_row(form: str) -> None:
    with gb300_target(), forbid_cuda_work():
        q = torch.empty((8, 1000, 512), dtype=torch.bfloat16)
        kt = torch.empty((8, 512, 512), dtype=torch.bfloat16)
        axis = (2,) if form == "third axis" else ()
        bound = _scaled_rows_kernel._bind_isolated(
            (q, kt, torch.empty((8, *axis, 1000)), form)
        )
        # The view of a tile's own rows starts at its batch alone.
        assert _mma_store_chains_admitted(bound) == (not axis)
        code = bound.to_code(bound.config_spec.default_config())
    view = "stats.iterator + cutlass.Int32(tile_offset_0) * stats.stride[0]"
    assert (view in code) == (not axis)


def test_transformed_operand_and_batched_bias_stay_with_the_threads() -> None:
    with gb300_target(), forbid_cuda_work():
        a, b, bias, out = _batched_bias_args("[M, 1]", batch=4, m=1024, n=512, k=512)
        bound = _scaled_operand_kernel._bind_isolated((a, a, b, bias, out))
        assert not _mma_store_chains_admitted(bound)
        code = bound.to_code(bound.config_spec.default_config())
    assert "cutlass.utils.blackwell_helpers" in code
    assert "tcgen05_epi_position" in code


def test_batched_row_bias_is_staged_for_all_columns() -> None:
    # The bias [4, 1, 221] is a row of 221 values for each of 4 matrices.
    with gb300_target(), forbid_cuda_work():
        args = _batched_bias_args("[B, 1, N]", batch=4, m=1000, n=221, k=740)
        bound = batched_bias_bmm._bind_isolated((*args, "[B, 1, N]"))
        with bound.host_function, bound.env:
            graphs = bound.host_function.device_ir.graphs
            rows = _region_row_operands(_mma_node(bound), graphs)
    assert rows == ((torch.bfloat16, 221),)


def test_batched_bias_of_another_extent_is_not_read_as_rows() -> None:
    # Seven matrices do not index a bias of eight. A row count that
    # differs from M would read past the end of the bias.
    with gb300_target(), forbid_cuda_work():
        for form in BATCHED_BIAS_AXES:
            a, b, bias, out = _batched_bias_args(form, batch=8, m=500, n=512, k=512)
            for axis in range(bias.ndim):
                shape = [d + 8 * (i == axis) for i, d in enumerate(bias.shape)]
                longer = torch.empty(shape, dtype=bias.dtype)
                bound = batched_bias_bmm._bind_isolated((a, b, longer, out, form))
                assert not _mma_store_chains_admitted(bound), (form, axis)


def test_slice_tiled_nchw_and_head_split_admitted_with_tma_and_seeds() -> None:
    with gb300_target(), forbid_cuda_work():
        # NCHW column-major layout store with ragged M=3136 (49 * 64) and K=64.
        xi = torch.empty((8, 3136, 64), dtype=torch.bfloat16)
        w = torch.empty((256, 64), dtype=torch.bfloat16)
        b = torch.empty((256,), dtype=torch.bfloat16)
        out_nchw = torch.empty((8, 256, 3136), dtype=torch.bfloat16)
        bk_nchw = _bmm_store_nchw_kernel._bind_isolated(
            (xi, w, b, out_nchw.transpose(1, 2), True)
        )
        tc_nchw = bk_nchw.config_spec._cute_tcgen05_config
        assert tc_nchw.search_enabled
        assert tc_nchw.matmul_leading_work_multiplier == 8
        assert tc_nchw.pipeline_smem_facts is not None
        assert tc_nchw.output_edge_persistent_admitted
        assert len(bk_nchw.config_spec.compiler_seed_configs) > 0
        code_nchw = bk_nchw.to_code(bk_nchw.config_spec.compiler_seed_configs[0])
        assert "tcgen05_tma_store_atom" in code_nchw

        # QKV head split (row-major) and kT (column-major) with 3-D .T weight
        # and per-batch 2-D rowvec bias b3[tile_h.begin, tile_d].
        x = torch.empty((4096, 4096), dtype=torch.bfloat16)
        w3 = torch.empty((32, 128, 4096), dtype=torch.bfloat16)
        b3 = torch.empty((32, 128), dtype=torch.bfloat16)
        for transposed in (False, True):
            out = (
                torch.empty((32, 128, 4096), dtype=torch.bfloat16).transpose(1, 2)
                if transposed
                else torch.empty((32, 4096, 128), dtype=torch.bfloat16)
            )
            bk = _qkv_head_split_kernel._bind_isolated((x, w3, b3, out, 0.125))
            tc = bk.config_spec._cute_tcgen05_config
            assert tc.search_enabled
            assert tc.matmul_leading_work_multiplier == 32
            assert tc.pipeline_smem_facts is not None
            assert len(bk.config_spec.compiler_seed_configs) >= 20
            code = bk.to_code(bk.config_spec.compiler_seed_configs[0])
            assert "'rhs_tma_order': (1, 2, 0)" in code
            assert "tcgen05_tma_store_atom" in code
            assert "cute.crd2idx(" in code


def test_fixed_block_size_head_merge_seeds_and_deep_ab_envelope() -> None:
    with gb300_target(), forbid_cuda_work():
        h, m, k, d = 32, 4096, 4096, 128
        p = torch.empty((h, m, k), dtype=torch.bfloat16)
        v = torch.empty((h, k, d), dtype=torch.bfloat16)
        o = torch.empty((m, h * d), dtype=torch.bfloat16)
        bk = _pv_head_merge_kernel._bind_isolated(
            (p, v, o.view(m, h, d).permute(1, 0, 2))
        )
        tc = bk.config_spec._cute_tcgen05_config
        assert tc.search_enabled
        assert tc.matmul_fixed_block_sizes == (128, None, None)
        assert tc.ab_stages_three_search_constraints is not None
        seeds = bk.config_spec.compiler_seed_configs
        assert len(seeds) >= 4
        for seed in seeds:
            cfg = dict(seed.config)
            assert len(cfg["block_sizes"]) == 2
            bk.config_spec.normalize(cfg, _fix_invalid=False)
            assert facts._matmul_config_view(tc, cfg, writable=True) is None
            view = facts._matmul_config_view(tc, cfg)
            assert view is not None
            assert view[0][view[1]] == 128
        # Deep one-CTA ab=6 config normalizes strictly and renders TMA store.
        cm1_cfg = dict(bk.config_spec.default_config().config) | {
            "block_sizes": [128, 64],
            "tcgen05_cluster_m": 1,
            "tcgen05_ab_stages": 6,
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
        }
        bk.config_spec.normalize(cm1_cfg, _fix_invalid=False)
        code = bk.to_code(helion.Config(**cm1_cfg))
        assert "tcgen05_tma_store_atom" in code


@helion.kernel(backend="cute", static_shapes=True)
def _pinned_m_mm_kernel(
    a: torch.Tensor, b: torch.Tensor, bm: hl.constexpr
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(a.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _pinned_m_residual_mm_kernel(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor, bm: hl.constexpr
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[bm, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + r[tile_m, tile_n].to(torch.float32)).to(a.dtype)
    return out


def test_pinned_matmul_axes_handle_aligned_n_epi_tma_default_and_seeds() -> None:
    with gb300_target(), forbid_cuda_work():
        # Rank-2 matmuls with a pinned axis keep _matmul_block_fragments as None
        # (so aligned-N and grouped GEMM guards stay unchanged).
        a1 = torch.empty((256, 256), dtype=torch.bfloat16)
        b1 = torch.empty((256, 192), dtype=torch.bfloat16)
        bk1 = _pinned_m_mm_kernel._bind_isolated((a1, b1, 128))
        assert (
            facts._matmul_block_fragments(bk1.config_spec._cute_tcgen05_config) is None
        )

        # 2-D residual add with pinned M=256 builds default_config() cleanly.
        a2 = torch.empty((8192, 1024), dtype=torch.bfloat16)
        b2 = torch.empty((1024, 4096), dtype=torch.bfloat16)
        r2 = torch.empty((8192, 4096), dtype=torch.bfloat16)
        bk2 = _pinned_m_residual_mm_kernel._bind_isolated((a2, b2, r2, 256))
        default2 = bk2.config_spec.default_config()
        assert len(default2.config["block_sizes"]) == 2
        bk2.config_spec.normalize(dict(default2.config), _fix_invalid=False)

        # Pinned M=64 plain matmul never emits None block_sizes or trips assertions.
        a3 = torch.empty((1500, 384), dtype=torch.bfloat16)
        b3 = torch.empty((384, 384), dtype=torch.bfloat16)
        bk3 = _pinned_m_mm_kernel._bind_isolated((a3, b3, 64))
        for seed in bk3.config_spec.compiler_seed_configs:
            assert isinstance(seed.config.get("block_sizes"), list)
            assert len(seed.config["block_sizes"]) == 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_residual_epi_tma_cpu(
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


def test_batched_rank3_and_broadcast_mask_epi_tma_render_and_price_smem() -> None:
    """Batched rank-3 residuals and batch-broadcast 2-D masks both enter
    ``epi_tma`` with accurate SMEM ring pricing and 3-D vs 2-D TMA views,
    while producer-warp ``c_input_warps=1`` stays off rank-3 rings."""
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, 1024, 256), dtype=torch.bfloat16)
        b = torch.empty((8, 256, 1024), dtype=torch.bfloat16)
        r3 = torch.empty((8, 1024, 1024), dtype=torch.bfloat16)
        mask2 = torch.empty((1024, 1024), dtype=torch.bfloat16)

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
            "tcgen05_aux_load_mode": "epi_tma",
            "tcgen05_aux_stages": 2,
        }

        bk3 = _batched_residual_epi_tma_cpu._bind_isolated((a, b, r3))
        cfg3 = dict(bk3.config_spec.default_config().config) | epi_cfg
        bk3.config_spec.normalize(cfg3, _fix_invalid=False)
        code3 = bk3.to_code(helion.Config(**cfg3))
        assert "'kind': 'tcgen05_aux_tma'" in code3
        assert "'c_leading_passthrough': True" in code3
        assert "_3d = cute.local_tile(" in code3
        with pytest.raises(helion.exc.InvalidConfig, match="shared memory|SMEM"):
            bk3.config_spec.normalize(
                dict(cfg3, tcgen05_ab_stages=6), _fix_invalid=False
            )

        # Producer-warp c_input_warps=1 + simt renders cleanly with no aux ring.
        c_in_cfg = dict(bk3.config_spec.default_config().config) | {
            "block_sizes": [1, 128, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_warp_spec_c_input_warps": 1,
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 4,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_aux_load_mode": "simt",
            "tcgen05_aux_stages": 2,
        }
        bk3.config_spec.normalize(c_in_cfg, _fix_invalid=False)
        code_c_in = bk3.to_code(helion.Config(**c_in_cfg))
        assert "tcgen05_aux_pipeline" not in code_c_in

        bk2 = _scores_mask_kernel._bind_isolated((a, b, mask2, 0.125))
        cfg2 = dict(bk2.config_spec.default_config().config) | epi_cfg
        bk2.config_spec.normalize(cfg2, _fix_invalid=False)
        code2 = bk2.to_code(helion.Config(**cfg2))
        assert "'kind': 'tcgen05_aux_tma'" in code2
        assert "'c_leading_passthrough': True" not in code2
        assert "_3d = cute.local_tile(" not in code2
        with pytest.raises(helion.exc.InvalidConfig, match="shared memory|SMEM"):
            bk2.config_spec.normalize(
                dict(cfg2, tcgen05_ab_stages=6), _fix_invalid=False
            )

        # Batch-broadcast rank-2 mask still prices and renders its producer ring
        # under c_input_warps=1 + simt at deeper AB stages (ab=4).
        c_in_cfg2 = dict(bk2.config_spec.default_config().config) | {
            "block_sizes": [1, 128, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_warp_spec_c_input_warps": 1,
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 4,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "tcgen05_aux_load_mode": "simt",
            "tcgen05_aux_stages": 2,
        }
        bk2.config_spec.normalize(c_in_cfg2, _fix_invalid=False)
        code_c_in2 = bk2.to_code(helion.Config(**c_in_cfg2))
        assert "tcgen05_aux_pipeline" in code_c_in2


@helion.kernel(backend="cute", static_shapes=True)
def _batched_partials(
    a: torch.Tensor,
    b: torch.Tensor,
    columns: hl.constexpr,
    out: torch.Tensor | None,
    scale: torch.Tensor | None,
    n_first: hl.constexpr = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    batch, m, k = a.size()
    n = b.size(2)
    if n_first:
        block_x = hl.register_block_size(n)
        block_y = hl.register_block_size(m)
    else:
        block_y = hl.register_block_size(m)
        block_x = hl.register_block_size(n)
    rows = torch.empty(
        [batch, m, helion.cdiv(n, block_x)], dtype=torch.float32, device=a.device
    )
    if columns:
        cols = torch.empty(
            [batch, helion.cdiv(m, block_y), n], dtype=torch.float32, device=a.device
        )
    for z, y, x in hl.tile([batch, m, n], block_size=[1, block_y, block_x]):
        acc = hl.zeros([y, x], dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[z.begin, y, r], b[z.begin, r, x])
        if scale is not None:
            acc = acc * scale[z.begin, y, x].float()
        if out is not None:
            out[z.begin, y, x] = acc.to(out.dtype)
        rows[z.begin, y, x.id] = torch.sum(acc, -1)
        if columns:
            cols[z.begin, y.id, x] = torch.sum(acc, -2)
    if columns:
        return rows, cols
    return rows


@pytest.mark.parametrize(
    ("m", "n", "k", "bn"), [(1024, 512, 128, 256), (128, 256, 64, 64)]
)
@pytest.mark.parametrize("n_first", [False, True])
def test_batched_row_partials_reuse_wide_seed(
    m: int, n: int, k: int, bn: int, n_first: bool
) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, m, k), dtype=torch.bfloat16)
        b = torch.empty((8, k, n), dtype=torch.bfloat16)
        bound = _batched_partials._bind_isolated((a, b, False, None, None, n_first))
        config = bound.config_spec.default_config()
        assert config.block_sizes[0 if n_first else 1] == bn
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


@pytest.mark.parametrize(("k", "bk"), [(80, 16), (96, 32), (128, 64)])
def test_batched_column_partials_with_matrix_store_keep_one_cta(
    k: int, bk: int
) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((512, 128, k), dtype=torch.bfloat16)
        b = torch.empty((512, k, 128), dtype=torch.bfloat16)
        out = torch.empty((512, 128, 128), dtype=torch.bfloat16)
        bound = _batched_partials._bind_isolated((a, b, True, out, None))
        spec = bound.config_spec
        assert spec.tcgen05.has_col_reduction_sink
        config = spec.default_config()
        assert config.block_sizes == [128, 128, bk]
        assert config.config["tcgen05_cluster_m"] == 1
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True)
def _bounded_column_partials(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    row_min: hl.constexpr,
    row_max: hl.constexpr,
    low: hl.constexpr,
    high: hl.constexpr,
) -> torch.Tensor:
    batch, m, k = a.shape
    n = b.size(2)
    block_m = hl.register_block_size(row_min, row_max)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(low, high)
    cols = torch.empty(
        [batch, helion.cdiv(m, block_m), n], dtype=torch.float32, device=a.device
    )
    for z, y, x in hl.tile([batch, m, n], block_size=[1, block_m, block_n]):
        acc = hl.zeros([y, x], dtype=torch.float32)
        for r in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[z.begin, y, r], b[z.begin, r, x])
        out[z.begin, y, x] = acc.to(out.dtype)
        cols[z.begin, y.id, x] = torch.sum(acc, -2)
    return cols


@pytest.mark.parametrize("limit", [32, 64, 128])
def test_column_exchange_respects_registered_m(limit: int) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((3, 1000, 256), dtype=torch.float16)
        b = torch.empty((3, 256, 128), dtype=a.dtype)
        out = torch.empty((3, 1000, 128), dtype=a.dtype)
        bound = _bounded_column_partials._bind_isolated((a, b, out, 16, limit, 16, 64))
        cfg = bound.config_spec.default_config()
        assert 16 <= cfg.block_sizes[0] <= limit
        code = bound.to_code(cfg)
        if limit < 128:
            assert "dot_product_0" in code
        else:
            assert "cute.gemm(" in code


@pytest.mark.parametrize(
    ("k", "bounds", "expected"),
    [(96, (16, 16), [16]), (128, (16, 32), [32]), (80, (32, 64), [64, 64])],
)
def test_batched_column_partials_use_a_registered_k_divisor(
    k: int, bounds: tuple[int, int], expected: list[int]
) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((128, 128, k), dtype=torch.float16)
        b = torch.empty((128, k, 128), dtype=a.dtype)
        out = torch.empty((128, 128, 128), dtype=a.dtype)
        bound = _bounded_column_partials._bind_isolated((a, b, out, 128, 128, *bounds))
        # Both native packets can project to the same divisor. It
        # should appear only once, and never below the requested K.
        # K = 80 has no divisor in its bounds. Flat tiles of 128 and of
        # 64 columns run its last 16 elements in a partial tile.
        seeds = bound.config_spec.compiler_seed_configs
        assert [seed.block_sizes[-1] for seed in seeds] == expected
        for seed in seeds:
            assert (seed.config["pid_type"] == "flat") is (k == 80)
            assert "tcgen05_acc_pipeline" in bound.to_code(seed)


@pytest.mark.parametrize("columns", [False, True])
def test_short_k_batched_partials_keep_epilogue_tma(columns: bool) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((128, 128, 32), dtype=torch.bfloat16)
        b = torch.empty((128, 32, 128), dtype=torch.bfloat16)
        scale = torch.empty((128, 128, 128), dtype=torch.bfloat16)
        out = torch.empty_like(scale, dtype=torch.float32)
        bound = _batched_partials._bind_isolated((a, b, columns, out, scale))
        config = bound.config_spec.default_config()
        assert config.config["tcgen05_aux_load_mode"] == "epi_tma"
        assert config.config["tcgen05_epi_subtile_n"] == 32
        assert "tcgen05_aux_pipeline" in bound.to_code(config)


@pytest.mark.parametrize(("dtype", "stages"), [(torch.bfloat16, 5), (torch.float32, 4)])
def test_batched_column_partials_size_the_auxiliary_ring(
    dtype: torch.dtype, stages: int
) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((128, 128, 512), dtype=torch.bfloat16)
        b = torch.empty((128, 512, 128), dtype=a.dtype)
        scale = torch.empty((128, 128, 128), dtype=dtype)
        out = torch.empty_like(scale, dtype=torch.float32)
        bound = _batched_partials._bind_isolated((a, b, True, out, scale))
        spec = bound.config_spec
        config = spec.default_config()
        assert config["tcgen05_aux_load_mode"] == "epi_tma"
        assert config["tcgen05_epi_subtile_n"] == 32
        assert config["tcgen05_ab_stages"] == stages
        assert "tcgen05_aux_pipeline" in bound.to_code(config)
        if dtype == torch.float32:
            with pytest.raises(helion.exc.InvalidConfig, match="shared memory|SMEM"):
                spec.normalize(
                    dict(config.config, tcgen05_ab_stages=5), _fix_invalid=False
                )


@helion.kernel(backend="cute", static_shapes=True)
def _batched_residual(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for z, y, x in hl.tile(list(out.shape)):
        acc = hl.zeros([z, y, x], dtype=torch.float32)
        for r in hl.tile(a.size(2)):
            acc = torch.baddbmm(acc, a[z, y, r], b[z, r, x])
        out[z, y, x] = (acc + residual[z, y, x]).to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("batch", "m", "n", "k", "columns"),
    [
        (8, 1000, 192, 512, 64),
        (8, 130, 256, 256, 256),
        (8, 272, 256, 256, 256),
        (8, 278, 256, 768, 256),
    ],
)
def test_ragged_batch_with_a_residual_starts_on_tcgen05(
    batch: int, m: int, n: int, k: int, columns: int
) -> None:
    # The search offers CTA pairs for these rows, but no pair has a seed beside
    # a residual. The default was the scalar tile of 64x16x16.
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((batch, m, k), dtype=torch.bfloat16)
        b = torch.empty((batch, k, n), dtype=torch.bfloat16)
        out = torch.empty((batch, m, n), dtype=torch.bfloat16)
        bound = _batched_residual._bind_isolated((a, b, torch.empty_like(out), out))
        spec = bound.config_spec
        default = spec.default_config()
        # The search has the one seed that the default is taken from.
        (seed,) = spec.compiler_seed_configs
        assert default.block_sizes == seed.block_sizes == [1, 64, columns, 64]
        assert "tcgen05" in bound.to_code(default)


@pytest.mark.parametrize("columns", [False, True])
def test_batched_partials_at_both_matrix_edges(columns: bool) -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, 272, 128), dtype=torch.float16)
        b = torch.empty((8, 128, 240), dtype=torch.float16)
        bound = _batched_partials._bind_isolated((a, b, columns, None, None))
        config = bound.config_spec.default_config()
        assert bound.config_spec.tcgen05.has_col_reduction_sink is columns
        assert config.block_sizes[0] == 128
        assert config.config["tcgen05_cluster_m"] == 1
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


@pytest.mark.parametrize(
    ("shape", "b_k_major"),
    [((2, 1008, 528, 128), True), ((8, 272, 240, 128), False)],
)
def test_batched_plain_store_at_both_matrix_edges(
    shape: tuple[int, int, int, int], b_k_major: bool
) -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bmm(shape, torch.float16, b_k_major=b_k_major)
        config = bound.config_spec.default_config()
        assert not bound.config_spec.tcgen05.has_reduction_sink
        assert config.block_sizes[:2] == [1, 128]
        assert config.config["tcgen05_cluster_m"] == 1
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


def test_batched_plain_store_keeps_a_full_64_row_tile() -> None:
    with gb300_target(), forbid_cuda_work():
        bound = bind_bmm((4, 192, 224, 64), torch.bfloat16, b_k_major=True)
        config = bound.config_spec.default_config()
        assert config.block_sizes[:2] == [1, 64]
        assert "tcgen05_acc_pipeline" in bound.to_code(config)


def test_batched_edge_seeds_preserve_paired_tiles() -> None:
    with gb300_target(), forbid_cuda_work():
        pair = bind_bmm((8, 272, 256, 128), torch.float16)
        a = torch.empty((528, 64), dtype=torch.float16)
        b = torch.empty((64, 1024), dtype=torch.float16)
        rows = mm_rowsum._bind_isolated((a, b))
        # The batched store has a two-CTA tile. A sum without a batch
        # already has its own pairs, even when M is not a multiple of 128.
        for bound in (pair, rows):
            seeds = bound.config_spec.compiler_seed_configs
            assert seeds and all(s.config["tcgen05_cluster_m"] == 2 for s in seeds)


def test_batched_edge_seeds_require_an_exact_store() -> None:
    with gb300_target(), forbid_cuda_work():
        a = torch.empty((8, 272, 128), dtype=torch.float16)
        b = torch.empty((8, 128, 240), dtype=torch.float16)
        out = torch.empty((8, 280, 240), dtype=torch.float16)
        bound = plain_bmm_into._bind_isolated((a, b, out))
        # out[:, 272:, :] lies outside the product.
        assert not bound.config_spec.compiler_seed_configs


def _beside_a_transform(
    x: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
    side: torch.Tensor,
) -> None:
    for z, m, n in hl.tile(out.shape):
        acc = hl.zeros([z, m, n], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = torch.baddbmm(acc, x[z, m, k], w[z, k, n])
        residual = r[z, m, n].to(torch.float32)
        out[z, m, n] = (residual + acc).to(out.dtype)
        side[z, m, n] = ((residual + s[z, m, n]) * c[n]).to(side.dtype)


def _beside_a_row(
    x: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
    side: torch.Tensor,
) -> None:
    for z, m, n in hl.tile(out.shape):
        acc = hl.zeros([z, m, n], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = torch.baddbmm(acc, x[z, m, k], w[z, k, n])
        row = r[z, 0, n].to(torch.float32)
        out[z, m, n] = (row.reshape(z, 1, n) * acc).to(out.dtype)
        side[z, 0, n] = (row * s[z, 0, n]).to(side.dtype)


def _beside_a_loop(
    x: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
    side: torch.Tensor,
) -> None:
    for z, m, n in hl.tile(out.shape):
        acc = hl.zeros([z, m, n], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = torch.baddbmm(acc, x[z, m, k], w[z, k, n])
        out[z, m, n] = (r[z, m, n] + acc).to(out.dtype)
        total = hl.zeros([z, m], dtype=torch.float32)
        for i in hl.tile(s.size(2)):
            total = total + s[z, m, i].to(torch.float32).sum(-1)
        side[z, m, 0] = total.to(side.dtype)


def _beside_a_sum_of_a_tile(
    x: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
    side: torch.Tensor,
) -> None:
    for z, m, n in hl.tile(out.shape):
        acc = hl.zeros([z, m, n], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = torch.baddbmm(acc, x[z, m, k], w[z, k, n])
        out[z, m, n] = (r[z, m, n] + acc).to(out.dtype)
        total = s[z.begin, m.begin, n].to(torch.float32).sum(-1)
        side[z.begin, m.begin, n.begin] = total.to(side.dtype)


def _beside_an_element(
    x: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
    side: torch.Tensor,
) -> None:
    for z, m, n in hl.tile(out.shape):
        acc = hl.zeros([z, m, n], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = torch.baddbmm(acc, x[z, m, k], w[z, k, n])
        out[z, m, n] = (r[z, m, n] + acc).to(out.dtype)
        side[z.begin, m.begin, n.begin] = c[n.begin].to(side.dtype)


def _beside_a_constant(
    x: torch.Tensor,
    w: torch.Tensor,
    r: torch.Tensor,
    s: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
    side: torch.Tensor,
) -> None:
    for z, m, n in hl.tile(out.shape):
        acc = hl.zeros([z, m, n], dtype=torch.float32)
        for k in hl.tile(x.size(2)):
            acc = torch.baddbmm(acc, x[z, m, k], w[z, k, n])
        out[z, m, n] = (r[z, m, n] + acc).to(out.dtype)
        side[z, m, n] = 1.0


def _bind_beside(body: object, batch: int, m: int, n: int, k: int) -> BoundKernel:
    kernel = helion.kernel(body, backend="cute", static_shapes=True)
    x, w = torch.empty(batch, m, k), torch.empty(batch, n, k)
    r = torch.empty(batch, m, n)
    tensors = (x, w, r, r.clone(), torch.empty(n), r.clone(), r.clone())
    x, w, *rest = (tensor.to(torch.bfloat16) for tensor in tensors)
    with gb300_target(), forbid_cuda_work():
        return kernel._bind_isolated((x, w.mT, *rest))


@pytest.mark.parametrize(
    ("body", "batch", "m", "n", "k"),
    [
        (_beside_a_transform, 3, 67, 64, 64),
        (_beside_a_row, 2, 1, 128, 136),
        (_beside_a_loop, 3, 67, 64, 64),
        (_beside_a_sum_of_a_tile, 3, 67, 64, 64),
        (_beside_a_constant, 3, 67, 64, 64),
    ],
)
def test_a_store_that_the_epilogue_does_not_take(
    body: object, batch: int, m: int, n: int, k: int
) -> None:
    # side reads nothing of the product. The code around the pipeline runs once
    # per thread and has no element of a tile to load or store:
    #     load reads per-element tile coordinates beside a collective matmul
    bound = _bind_beside(body, batch, m, n, k)
    with gb300_target(), forbid_cuda_work():
        assert not bound.config_spec.tcgen05.search_enabled
        assert "tcgen05" not in bound.to_code(bound.config_spec.default_config())


def test_a_store_of_one_element_leaves_the_pipeline() -> None:
    # Every thread can store it: side[tile_offset, tile_offset_1, ...] = ...
    bound = _bind_beside(_beside_an_element, 4, 256, 256, 256)
    with gb300_target(), forbid_cuda_work():
        assert bound.config_spec.tcgen05.search_enabled
        assert "tcgen05" in bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="cute", static_shapes=True)
def _batch_of_w(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for z, m, n in hl.tile(out.shape, block_size=[1, None, None]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(x.size(1)):
            acc = torch.addmm(acc, x[m, k], w[z.begin, k, n])
        out[z.begin, m, n] = acc.to(out.dtype)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("x_in_rows", [False, True])
@pytest.mark.parametrize("w_in_rows", [False, True])
def test_one_x_for_a_batch_of_w_runs_by_default(
    dtype: torch.dtype, x_in_rows: bool, w_in_rows: bool
) -> None:
    # TMA loads the x of a batch only by rows. A pair of CTAs over the columns
    # of x compiled, and its launch raised: "Helion CuTe persistent + tcgen05
    # currently supports runtime execution only for validated ...".
    x = torch.empty(512, 256) if x_in_rows else torch.empty(256, 512).T
    w = torch.empty(8, 256, 512) if w_in_rows else torch.empty(8, 512, 256).mT
    args = (tensor.to(dtype) for tensor in (x, w, torch.empty(8, 512, 512)))
    with gb300_target(), forbid_cuda_work():
        bound = _batch_of_w._bind_isolated(tuple(args))
        code = bound.to_code(bound.config_spec.default_config())
    assert bound.config_spec.tcgen05.matmul_operands_tma_provable == x_in_rows
    assert "cute.gemm(" in code
    assert "raise RuntimeError('Helion CuTe persistent" not in code
