"""Tests for unpadded cumulative grouped offsets, capped-M MoE carrier tiles,
and device-offsets GROUPED_MAILBOX CLC scheduling."""

from __future__ import annotations

import ast
from copy import deepcopy

import pytest
import torch

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_configs
from helion._testing import DEVICE
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import require_blackwell_tcgen05_runtime
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gmm_unpadded_load_bm128(
    x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    rows, k = x.shape
    groups, n, _ = w.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([rows, n], dtype=x.dtype, device=x.device)
    for g_tile, r_tile, c_tile in hl.tile(
        [groups, rows, n], block_size=[1, block_m, block_n]
    ):
        g = g_tile.index.sum()
        start = hl.load(offs, [g - 1], extra_mask=g > 0)
        end = offs[g]
        extent = end - start
        row_idx = start + r_tile.index
        valid = r_tile.index < extent
        acc = hl.zeros([r_tile, c_tile], dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            lhs = hl.load(x, [row_idx, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, lhs, w[g, c_tile, inner].T)
        hl.store(out, [row_idx, c_tile], acc.to(x.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gmm_unpadded_load_borrowed_out(
    x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    rows, k = x.shape
    groups, n, _ = w.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    for g_tile, r_tile, c_tile in hl.tile(
        [groups, rows, n], block_size=[1, block_m, block_n]
    ):
        g = g_tile.index.sum()
        start = hl.load(offs, [g - 1], extra_mask=g > 0)
        end = offs[g]
        extent = end - start
        row_idx = start + r_tile.index
        valid = r_tile.index < extent
        acc = hl.zeros([r_tile, c_tile], dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            lhs = hl.load(x, [row_idx, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, lhs, w[g, c_tile, inner].T)
        hl.store(out, [row_idx, c_tile], acc.to(x.dtype), extra_mask=valid[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gmm_unpadded_where_bm128(
    x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    rows, k = x.shape
    groups, n, _ = w.shape
    block_m = hl.register_block_size(128)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64)
    out = torch.empty([rows, n], dtype=x.dtype, device=x.device)
    for g_tile, r_tile, c_tile in hl.tile(
        [groups, rows, n], block_size=[1, block_m, block_n]
    ):
        g = g_tile.index.sum()
        prev_idx = torch.clamp(g - 1, min=0)
        start = torch.where(g > 0, offs[prev_idx], 0)
        end = offs[g]
        extent = end - start
        row_idx = start + r_tile.index
        valid = r_tile.index < extent
        acc = hl.zeros([r_tile, c_tile], dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            lhs = hl.load(x, [row_idx, inner], extra_mask=valid[:, None])
            acc = torch.addmm(acc, lhs, w[g, c_tile, inner].T)
        hl.store(out, [row_idx, c_tile], acc.to(x.dtype), extra_mask=valid[:, None])
    return out


def _clc_config(source_m_tile: int, cluster_m: int) -> helion.Config:
    cfg: dict[str, object] = {
        "block_sizes": [128, 128, 64],
        "loop_orders": [[0, 1, 2]],
        "l2_groupings": [1],
        "pid_type": "persistent_interleaved",
        "tcgen05_grouped_mode": "worklist_nm",
        "tcgen05_grouped_worklist_source_m_tile": source_m_tile,
        "tcgen05_cluster_m": cluster_m,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 4,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
        "tcgen05_grouped_full_allocation_a": True,
        "tcgen05_strategy": "role_local_with_scheduler",
        "tcgen05_warp_spec_scheduler_warps": 1,
        "tcgen05_persistence_model": "clc_persistent",
        "tcgen05_sched_stage_count": 2,
        "cute_pdl": True,
    }
    return helion.Config(**cfg)


@pytest.mark.parametrize(
    "kernel", [_gmm_unpadded_load_bm128, _gmm_unpadded_where_bm128]
)
def test_unpadded_offs_and_bm128_moe_decode_seeds(kernel: helion.Kernel) -> None:
    groups, rows, k, n = 128, 1024, 512, 512
    args = (
        torch.empty((rows, k), dtype=torch.bfloat16),
        torch.empty((groups, n, k), dtype=torch.bfloat16),
        torch.arange(rows // groups, rows + 1, rows // groups, dtype=torch.int32),
    )
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(args)
        seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        assert seeds
        smts = {
            s.get("tcgen05_grouped_worklist_source_m_tile")
            for s in seeds
            if s.get("tcgen05_grouped_mode") == "worklist_nm"
        }
        assert {8, 16, 32, 128, 224, 256}.issubset(smts)
        assert all(
            s["block_sizes"][0] == 128
            for s in seeds
            if s.get("tcgen05_grouped_mode") == "worklist_nm"
        )
        code = bound.to_code(seeds[0])
    ast.parse(code)
    assert "'offsets_implicit_zero': True" in code
    assert "'device_layout_dtype': 'torch.int32'" in code
    assert "if tcgen05_grouped_metadata_group > cutlass.Int32(0):" in code


@pytest.mark.parametrize(("source_m_tile", "cluster_m"), [(32, 1), (224, 2)])
def test_device_offsets_grouped_mailbox_clc_codegen(
    source_m_tile: int, cluster_m: int
) -> None:
    groups, rows, k, n = 8, 2048, 512, 512
    args = (
        torch.empty((rows, k), dtype=torch.bfloat16),
        torch.empty((groups, n, k), dtype=torch.bfloat16),
        torch.arange(rows // groups, rows + 1, rows // groups, dtype=torch.int32),
    )
    with gb300_target(), forbid_cuda_work():
        bound = _gmm_unpadded_load_bm128._bind_isolated(args)
        code = bound.to_code(_clc_config(source_m_tile, cluster_m))
    ast.parse(code)
    assert "'grouped_mailbox_clc': True" in code
    assert "'offsets_implicit_zero': True" in code
    assert "'device_layout_dtype': 'torch.int32'" in code
    assert "'use_pdl': True" in code
    assert "clc_response" in code
    # Cross-proxy fence must immediately follow clc_response before the next query.
    lines = [line.strip() for line in code.splitlines()]
    resp_idx = next(i for i, ln in enumerate(lines) if "cute.arch.clc_response(" in ln)
    assert lines[resp_idx + 1] == "cute.arch.fence_view_async_shared()"
    assert "create_initial_search_state" in code
    if cluster_m == 2:
        assert "PipelineClcFetchAsync" in code
        assert "multicast=True" in code
    else:
        assert "_cute_issue_clc_query_nomulticast" in code
        # Refusing cute_pdl=False prevents launching a PDL CLC kernel without
        # its predecessor griddepcontrol_wait barrier.
        no_pdl = deepcopy(_clc_config(source_m_tile, cluster_m))
        no_pdl.config["cute_pdl"] = False
        with gb300_target(), forbid_cuda_work():
            bound_no_pdl = _gmm_unpadded_load_bm128._bind_isolated(args)
            with pytest.raises(helion.exc.BackendUnsupported, match="cute_pdl=True"):
                bound_no_pdl.to_code(no_pdl)


@pytest.mark.parametrize("bad_rows", [48, 4001])
def test_search_plan_rejects_non_32_multiple_packed_rows(bad_rows: int) -> None:
    groups, k, n = 8, 512, 512
    args = (
        torch.empty((bad_rows, k), dtype=torch.bfloat16),
        torch.empty((groups, n, k), dtype=torch.bfloat16),
        torch.full((groups,), bad_rows, dtype=torch.int32),
    )
    with gb300_target(), forbid_cuda_work():
        bound = _gmm_unpadded_load_bm128._bind_isolated(args)
        assert not bound.config_spec.tcgen05.search_enabled


def test_search_repair_preserves_narrow_carrier_tile() -> None:
    groups, rows, k, n = 32, 4000, 2880, 2880
    args = (
        torch.empty((rows, k), dtype=torch.bfloat16),
        torch.empty((groups, n, k), dtype=torch.bfloat16),
        torch.arange(rows // groups, rows + 1, rows // groups, dtype=torch.int32)[
            :groups
        ],
    )
    with gb300_target(), forbid_cuda_work():
        bound = _gmm_unpadded_load_bm128._bind_isolated(args)
        seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        wl_seed = next(
            s for s in seeds if s.get("tcgen05_grouped_mode") == "worklist_nm"
        )
        repaired = deepcopy(wl_seed)
        bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert (
            repaired["block_sizes"][0] == bound.config_spec.tcgen05.grouped_carrier_bm
        )
        assert (
            repaired["block_sizes"][1] == bound.config_spec.tcgen05.grouped_carrier_bn
        )
        assert "'device_layout_dtype': 'torch.int32'" in bound.to_code(repaired)


def test_grouped_mailbox_clc_defaults_sched_stage_count_cpu() -> None:
    """Flat-surface grouped mailbox CLC configs omit tcgen05_sched_stage_count;
    normalization populates 4 for 2-CTA and 2 for 1-CTA (idempotently), while
    preserving an explicit caller override."""
    args = (
        torch.empty((2048, 512), dtype=torch.bfloat16),
        torch.empty((8, 512, 512), dtype=torch.bfloat16),
        torch.empty((8,), dtype=torch.int32),
    )
    with gb300_target(), forbid_cuda_work():
        bound = _gmm_unpadded_load_bm128._bind_isolated(args)
        seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        base = next(
            s
            for s in seeds
            if s.get("tcgen05_grouped_mode") == "worklist_nm"
            and s.get("tcgen05_cluster_m") == 2
        )
        clc2 = deepcopy(base)
        clc2.config.update(
            {
                "tcgen05_grouped_worklist_orientation": "mn",
                "tcgen05_grouped_worklist_source_m_tile": 256,
                "tcgen05_grouped_worklist_mma_n": 256,
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_persistence_model": "clc_persistent",
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
            }
        )
        clc2.config.pop("tcgen05_sched_stage_count", None)
        bound.config_spec.normalize(clc2.config, _fix_invalid=True)
        assert clc2.config.get("tcgen05_sched_stage_count") == 4
        clc2_twice = deepcopy(clc2)
        bound.config_spec.normalize(clc2_twice.config, _fix_invalid=True)
        assert clc2.config == clc2_twice.config
        code_clc2 = bound.to_code(clc2)
        ast.parse(code_clc2)
        assert "PipelineClcFetchAsync" in code_clc2
        assert "'device_layout_dtype': 'torch.int32'" in code_clc2

        clc1 = deepcopy(clc2)
        clc1.config.update(
            {
                "tcgen05_cluster_m": 1,
                "tcgen05_grouped_worklist_source_m_tile": 128,
                "tcgen05_grouped_worklist_mma_n": 128,
            }
        )
        clc1.config.pop("tcgen05_sched_stage_count", None)
        bound.config_spec.normalize(clc1.config, _fix_invalid=True)
        assert clc1.config.get("tcgen05_sched_stage_count") == 2
        code_clc1 = bound.to_code(clc1)
        ast.parse(code_clc1)
        assert "_cute_issue_clc_query_nomulticast" in code_clc1
        assert "'device_layout_dtype': 'torch.int32'" in code_clc1

        # Padded [G+1] offsets under N,M full-allocation-A CLC also name
        # device_layout_dtype so newly compiling CLC plans do not reach
        # cute-grouped-launch-reads-offsets-of-another-integer-type.
        @helion.kernel(backend="cute", static_shapes=True)
        def _gmm_padded_offsets_clc(
            x: torch.Tensor, w: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            m, k_ = x.shape
            e, n_, _ = w.shape
            out = torch.empty((m, n_), dtype=x.dtype, device=x.device)
            for gt, rt, ct in hl.tile([e, m, n_], block_size=[1, None, None]):
                g = gt.index.sum()
                start = offsets[g]
                extent = offsets[g + 1] - start
                row_idx = start + rt.index
                valid = rt.index < extent
                acc = hl.zeros([rt, ct], dtype=torch.float32)
                for kt in hl.tile(k_):
                    acc = torch.addmm(
                        acc,
                        hl.load(x, [row_idx, kt], extra_mask=valid[:, None]),
                        w[g, ct, kt].T,
                    )
                hl.store(
                    out, [row_idx, ct], acc.to(out.dtype), extra_mask=valid[:, None]
                )
            return out

        padded_args = (
            torch.empty((2048, 512), dtype=torch.bfloat16),
            torch.empty((8, 512, 512), dtype=torch.bfloat16),
            torch.empty((9,), dtype=torch.int32),
        )
        padded_bound = _gmm_padded_offsets_clc._bind_isolated(padded_args)
        padded_clc = _clc_config(32, 1)
        padded_clc.config["block_sizes"] = [256, 128, 64]
        padded_code = padded_bound.to_code(padded_clc)
        ast.parse(padded_code)
        assert "'device_layout_dtype': 'torch.int32'" in padded_code

        explicit_one = deepcopy(clc2)
        explicit_one.config["tcgen05_sched_stage_count"] = 1
        bound.config_spec.normalize(explicit_one.config, _fix_invalid=True)
        assert explicit_one.config.get("tcgen05_sched_stage_count") == 1

        # Search repair restores acc_stages=2 and clears stale scheduler-warp
        # state when a worklist config mutates back to static_persistent.
        mutated = deepcopy(clc2)
        mutated.config["tcgen05_acc_stages"] = 1
        mutated.config["tcgen05_persistence_model"] = "static_persistent"
        bound.config_spec.normalize(mutated.config, _fix_invalid=True)
        assert mutated.config.get("tcgen05_acc_stages") == 2
        assert mutated.config.get("tcgen05_warp_spec_scheduler_warps") == 0
        assert mutated.config.get("tcgen05_strategy") == "role_local_monolithic"

        # Narrow-carrier device-offset worklists (e.g. N=2880 -> carrier_bn=64)
        # restrict tcgen05_grouped_mode search_choices to ("worklist_nm",).
        narrow_args = (
            torch.empty((2048, 512), dtype=torch.bfloat16),
            torch.empty((8, 2880, 512), dtype=torch.bfloat16),
            torch.empty((8,), dtype=torch.int32),
        )
        narrow_bound = _gmm_unpadded_load_bm128._bind_isolated(narrow_args)
        gm_frag = narrow_bound.config_spec._flat_fields().get("tcgen05_grouped_mode")
        assert gm_frag is not None
        assert getattr(gm_frag, "search_choices", None) == ("worklist_nm",)

        # A wider-dtype zero in torch.where (e.g. int64 zero beside int32
        # offsets) promotes start/extent arithmetic to int64, so it must NOT
        # match the int32 device-segments implicit-zero worklist.
        @helion.kernel(backend="cute", static_shapes=True)
        def _gmm_where_wider_zero(
            x_in: torch.Tensor, w_in: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            m_, k_ = x_in.shape
            e_, n_, _ = w_in.shape
            out_ = torch.empty((m_, n_), device=x_in.device, dtype=x_in.dtype)
            bm = hl.register_block_size(128)
            bn = hl.register_block_size(128)
            for gt, rt, ct in hl.tile([e_, m_, n_], block_size=[1, bm, bn]):
                g = gt.index.sum()
                zero = hl.full([], 0, dtype=torch.int64)
                raw = torch.where(g > 0, offsets[torch.clamp(g - 1, min=0)], zero)
                start = torch.clamp_min(raw, 0)
                extent = torch.clamp_min(
                    torch.clamp_min(offsets[g] - raw, 0) + torch.clamp_max(raw, 0), 0
                )
                row_idx = start + rt.index
                valid = rt.index < extent
                acc = hl.zeros([rt, ct], dtype=torch.float32)
                for kt in hl.tile(k_):
                    acc = torch.addmm(
                        acc,
                        hl.load(x_in, [row_idx, kt], extra_mask=valid[:, None]),
                        w_in[g, ct, kt].T,
                    )
                hl.store(
                    out_, [row_idx, ct], acc.to(out_.dtype), extra_mask=valid[:, None]
                )
            return out_

        wide_bound = _gmm_where_wider_zero._bind_isolated(
            (
                torch.empty((256, 64), dtype=torch.bfloat16),
                torch.empty((2, 128, 64), dtype=torch.bfloat16),
                torch.empty((2,), dtype=torch.int32),
            )
        )
        wide_seeds = compiler_seed_configs(
            wide_bound.env, wide_bound.host_function.device_ir
        )
        assert not any(
            s.get("tcgen05_grouped_mode") == "worklist_nm" for s in wide_seeds
        )


def _ref_grouped_mm(
    x: torch.Tensor, w: torch.Tensor, offs: torch.Tensor
) -> torch.Tensor:
    out = torch.empty((x.shape[0], w.shape[1]), device=x.device, dtype=x.dtype)
    for g in range(w.shape[0]):
        s = 0 if g == 0 else int(offs[g - 1].item())
        e = int(offs[g].item())
        if e > s:
            out[s:e] = (x[s:e].float() @ w[g].float().T).to(x.dtype)
    return out


@pytest.mark.cuda
def test_unpadded_offs_borrowed_out_and_clc_gpu() -> None:
    require_blackwell_tcgen05_runtime()
    torch.manual_seed(0)
    groups, rows, k, n = 8, 2048, 512, 512
    x = torch.randn((rows, k), device=DEVICE, dtype=torch.bfloat16) * 0.25
    w = torch.randn((groups, n, k), device=DEVICE, dtype=torch.bfloat16) * 0.25
    counts = torch.tensor(
        [17, 3, 0, 500, 128, 0, 1363, 37], device=DEVICE, dtype=torch.int32
    )
    offs = counts.cumsum(0, dtype=torch.int32)
    ref = _ref_grouped_mm(x, w, offs)

    # 1. Both unpadded-offset forms (hl.load & torch.where) with non-empty first
    # and last groups plus empty interior groups; also verify wrong layout dtype
    # refusal (int64 passed to an int32-bound unpadded worklist) on the same
    # compiled kernel (compiling each config once).
    for k_base in (_gmm_unpadded_load_bm128, _gmm_unpadded_where_bm128):
        bk = k_base._bind_isolated((x, w, offs))
        seeds = compiler_seed_configs(bk.env, bk.host_function.device_ir)
        assert seeds
        compiled = bk.compile_config(seeds[0])
        torch.testing.assert_close(compiled(x, w, offs), ref, atol=2e-2, rtol=2e-2)
        if k_base is _gmm_unpadded_load_bm128:
            bad_offs = offs.to(torch.int64) + (1 << 32)
            with pytest.raises(helion.exc.BackendUnsupported, match="element type"):
                compiled(x, w, bad_offs)

    # 2. Caller-provided output (borrowed-output check) under one-CTA seed.
    out_buf = torch.empty((rows, n), device=DEVICE, dtype=torch.bfloat16)
    bk_b = _gmm_unpadded_load_borrowed_out._bind_isolated((x, w, offs, out_buf))
    seeds_b = compiler_seed_configs(bk_b.env, bk_b.host_function.device_ir)
    one_cta_b = next(s for s in seeds_b if s.get("tcgen05_cluster_m") == 1)
    assert "'borrowed_d_dtype'" in bk_b.to_code(one_cta_b)
    kfn_b = helion.kernel(
        _gmm_unpadded_load_borrowed_out.fn, config=one_cta_b, static_shapes=True
    )
    torch.testing.assert_close(kfn_b(x, w, offs, out_buf), ref, atol=2e-2, rtol=2e-2)

    # 3. N,M full-allocation-A 1-CTA (smt=32) and 2-CTA (smt=224) plus M,N
    # 1-CTA (128x128) and 2-CTA (256x256) safe dynamic-D GROUPED_MAILBOX CLC,
    # including back-to-back PDL launches sharing the output pipeline.
    for smt, cm in ((32, 1), (224, 2)):
        kfn_clc = helion.kernel(
            _gmm_unpadded_load_bm128.fn,
            config=_clc_config(smt, cm),
            static_shapes=True,
        )
        out1 = kfn_clc(x, w, offs)
        out2 = kfn_clc(x, w, offs)
        torch.testing.assert_close(out1, ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(out2, ref, atol=2e-2, rtol=2e-2)

    bk_mn = _gmm_unpadded_load_bm128._bind_isolated((x, w, offs))
    mn_base = next(
        s
        for s in compiler_seed_configs(bk_mn.env, bk_mn.host_function.device_ir)
        if s.get("tcgen05_grouped_mode") == "worklist_nm"
        and s.get("tcgen05_cluster_m") == 2
    )
    for cm, smt, mma_n in ((2, 256, 256), (1, 128, 128)):
        mn_clc = deepcopy(mn_base)
        mn_clc.config.update(
            {
                "tcgen05_grouped_worklist_orientation": "mn",
                "tcgen05_grouped_worklist_source_m_tile": smt,
                "tcgen05_grouped_worklist_mma_n": mma_n,
                "tcgen05_cluster_m": cm,
                "tcgen05_cluster_n": 1,
                "tcgen05_persistence_model": "clc_persistent",
                "tcgen05_strategy": "role_local_with_scheduler",
                "tcgen05_warp_spec_scheduler_warps": 1,
                "cute_pdl": True,
            }
        )
        mn_clc.config.pop("tcgen05_sched_stage_count", None)
        bk_mn.config_spec.normalize(mn_clc.config, _fix_invalid=True)
        assert mn_clc.config.get("tcgen05_persistence_model") == "clc_persistent"
        kfn_mn_clc = helion.kernel(
            _gmm_unpadded_load_bm128.fn,
            config=mn_clc,
            static_shapes=True,
        )
        torch.testing.assert_close(kfn_mn_clc(x, w, offs), ref, atol=2e-2, rtol=2e-2)

    # 4. Immutable rank-3 [N,K,G] B descriptor on contiguous MN-major weights
    # (explicit M,N full-allocation-A and bounded D-shift variants).
    @helion.kernel(backend="cute", static_shapes=True)
    def _gmm_padded_mn_major(
        x_in: torch.Tensor, w_in: torch.Tensor, offsets: torch.Tensor
    ) -> torch.Tensor:
        m_, k_ = x_in.shape
        e_, n_, _ = w_in.shape
        out_ = torch.empty((m_, n_), device=x_in.device, dtype=x_in.dtype)
        for gt, rt, ct in hl.tile([e_, m_, n_], block_size=[1, None, None]):
            g = gt.index.sum()
            start = offsets[g]
            extent = offsets[g + 1] - start
            row_idx = start + rt.index
            valid = rt.index < extent
            acc = hl.zeros([rt, ct], dtype=torch.float32)
            for kt in hl.tile(k_):
                acc = torch.addmm(
                    acc,
                    hl.load(x_in, [row_idx, kt], extra_mask=valid[:, None]),
                    w_in[g, ct, kt].T,
                )
            hl.store(out_, [row_idx, ct], acc.to(out_.dtype), extra_mask=valid[:, None])
        return out_

    w_mn = torch.randn((groups, k, n), device=DEVICE, dtype=torch.bfloat16).transpose(
        1, 2
    )
    offs_pad = torch.cat([torch.zeros((1,), device=DEVICE, dtype=torch.int32), offs])
    ref_mn = _ref_grouped_mm(x, w_mn, offs)
    bk_mn_b = _gmm_padded_mn_major._bind_isolated((x, w_mn, offs_pad))
    mn_b_base = next(
        s
        for s in compiler_seed_configs(bk_mn_b.env, bk_mn_b.host_function.device_ir)
        if s.get("tcgen05_grouped_mode") == "worklist_nm"
        and s.get("tcgen05_cluster_m") == 2
    )
    for d_shift in (False, True):
        mn_b_cfg = deepcopy(mn_b_base)
        mn_b_cfg.config.update(
            {
                "tcgen05_grouped_worklist_orientation": "mn",
                "tcgen05_grouped_worklist_source_m_tile": 256,
                "tcgen05_grouped_worklist_mma_n": 256,
                "tcgen05_cluster_m": 2,
                "tcgen05_cluster_n": 1,
                "tcgen05_ab_stages": 6,
                "tcgen05_grouped_full_allocation_a": True,
                "tcgen05_grouped_d_shift": d_shift,
            }
        )
        bk_mn_b.config_spec.normalize(mn_b_cfg.config)
        assert mn_b_cfg.config.get("tcgen05_grouped_full_allocation_a") is True
        assert bool(mn_b_cfg.config.get("tcgen05_grouped_d_shift", False)) is d_shift
        compiled_mn = bk_mn_b.compile_config(mn_b_cfg)
        torch.testing.assert_close(
            compiled_mn(x, w_mn, offs_pad), ref_mn, atol=2e-2, rtol=2e-2
        )
