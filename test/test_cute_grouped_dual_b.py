"""CPU codegen and Blackwell GPU tests for grouped dual-B shared-A worklists,
1-CTA M,N worklists, narrow-carrier K128, and small-M carrier admission."""

from __future__ import annotations

import ast
from functools import cache
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

import helion
from helion import exc
from helion._compiler.autotuner_heuristics import compiler_seed_configs
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTcgen05GroupedWorklistHeuristic,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_OUTPUT_REGISTERS
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._testing import DEVICE
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import require_blackwell_tcgen05_runtime
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _grouped_dual_b_swiglu(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    rows, k = x.shape
    groups, n, _ = wg.shape
    out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    bm = hl.register_block_size(128)
    bn = hl.register_block_size(128)
    for g_tile, tm, tn in hl.tile([groups, rows, n], block_size=[1, bm, bn]):
        gi = g_tile.index.sum()
        end = offs[gi]
        start = hl.load(offs, [gi - 1], extra_mask=gi > 0)
        count = end - start
        valid = tm.index < count
        r = start + tm.index
        acc_g = hl.zeros([tm, tn], dtype=torch.float32)
        acc_u = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = hl.load(x, [r, tk], extra_mask=valid[:, None])
            b_gate = wg[gi, tn, tk]
            b_up = wu[gi, tn, tk]
            acc_g = torch.addmm(acc_g, a, b_gate.T)
            acc_u = torch.addmm(acc_u, a, b_up.T)
        val = (F.silu(acc_g) * acc_u).to(out.dtype)
        hl.store(out, [r, tn], val, extra_mask=valid[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _grouped_dual_b_geglu(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    offs: torch.Tensor,
    up_policy: hl.constexpr = None,
    branch: hl.constexpr = None,
) -> torch.Tensor:
    rows, k = x.shape
    groups, n, _ = wg.shape
    out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    for g_tile, tm, tn in hl.tile([groups, rows, n], block_size=[1, None, None]):
        gi = g_tile.index.sum()
        if branch == "before":
            if tn.block_size > 128:
                hl.device_print("wide", offs[0])
            else:
                hl.device_print("narrow", offs[1])
        start = offs[gi]
        end = offs[gi + 1]
        count = end - start
        valid = tm.index < count
        r = start + tm.index
        acc_g = hl.zeros([tm, tn], dtype=torch.float32)
        acc_u = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = hl.load(x, [r, tk], extra_mask=valid[:, None])
            acc_g = torch.addmm(acc_g, a, wg[gi, tn, tk].T)
            up = hl.load(wu, [gi, tn, tk], eviction_policy=up_policy)
            acc_u = torch.addmm(acc_u, a, up.T)
        val = (F.gelu(acc_g) * acc_u).to(out.dtype)
        if branch == "after":
            if tn.block_size > 128:
                hl.device_print("wide", offs[0])
            else:
                hl.device_print("narrow", offs[1])
        hl.store(out, [r, tn], val, extra_mask=valid[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _grouped_plain_narrow_carrier(
    x: torch.Tensor,
    w: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    rows, k = x.shape
    groups, n, _ = w.shape
    out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    bm = hl.register_block_size(128)
    bn = hl.register_block_size(128)
    for g_tile, tm, tn in hl.tile([groups, rows, n], block_size=[1, bm, bn]):
        gi = g_tile.index.sum()
        end = offs[gi]
        start = hl.load(offs, [gi - 1], extra_mask=gi > 0)
        count = end - start
        valid = tm.index < count
        r = start + tm.index
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = hl.load(x, [r, tk], extra_mask=valid[:, None])
            acc = torch.addmm(acc, a, w[gi, tn, tk].T)
        hl.store(out, [r, tn], acc.to(out.dtype), extra_mask=valid[:, None])
    return out


def _dual_b_cfg(
    *,
    cluster_m: int,
    cluster_n: int,
    source_m: int,
    mma_n: int,
    carrier_bm: int = 128,
    carrier_bn: int = 128,
    ab_stages: int = 4,
) -> helion.Config:
    cfg: dict[str, object] = {
        "block_sizes": [carrier_bm, carrier_bn, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_grouped_mode": "worklist_nm",
        "tcgen05_grouped_worklist_orientation": "mn",
        "tcgen05_grouped_worklist_source_m_tile": source_m,
        "tcgen05_grouped_worklist_mma_n": mma_n,
        "tcgen05_cluster_m": cluster_m,
        "tcgen05_cluster_n": cluster_n,
        "tcgen05_ab_stages": ab_stages,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_sched_stage_count": 2 if cluster_m == 1 else 1,
    }
    if cluster_m == 1:
        cfg["tcgen05_warp_register_reallocation"] = False
    return helion.Config(**cfg)  # type: ignore[arg-type]


@helion.kernel(backend="cute", static_shapes=True, fp_contraction=False)
def _grouped_dual_b_swiglu_no_fma(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    rows, k = x.shape
    groups, n, _ = wg.shape
    out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    bm = hl.register_block_size(128)
    bn = hl.register_block_size(128)
    for g_tile, tm, tn in hl.tile([groups, rows, n], block_size=[1, bm, bn]):
        gi = g_tile.index.sum()
        end = offs[gi]
        start = hl.load(offs, [gi - 1], extra_mask=gi > 0)
        count = end - start
        valid = tm.index < count
        r = start + tm.index
        acc_g = hl.zeros([tm, tn], dtype=torch.float32)
        acc_u = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = hl.load(x, [r, tk], extra_mask=valid[:, None])
            acc_g = torch.addmm(acc_g, a, wg[gi, tn, tk].T)
            acc_u = torch.addmm(acc_u, a, wu[gi, tn, tk].T)
        val = (F.silu(acc_g) * acc_u).to(out.dtype)
        hl.store(out, [r, tn], val, extra_mask=valid[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _grouped_dual_b_geglu_bf16_round(
    x: torch.Tensor,
    wg: torch.Tensor,
    wu: torch.Tensor,
    offs: torch.Tensor,
) -> torch.Tensor:
    rows, k = x.shape
    groups, n, _ = wg.shape
    out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
    for g_tile, tm, tn in hl.tile([groups, rows, n], block_size=[1, None, None]):
        gi = g_tile.index.sum()
        start = offs[gi]
        end = offs[gi + 1]
        count = end - start
        valid = tm.index < count
        r = start + tm.index
        acc_g = hl.zeros([tm, tn], dtype=torch.float32)
        acc_u = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            a = hl.load(x, [r, tk], extra_mask=valid[:, None])
            acc_g = torch.addmm(acc_g, a, wg[gi, tn, tk].T)
            acc_u = torch.addmm(acc_u, a, wu[gi, tn, tk].T)
        val = (F.gelu(acc_g.to(torch.bfloat16)).float() * acc_u).to(out.dtype)
        hl.store(out, [r, tn], val, extra_mask=valid[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _staged_epilogue_scalar_silu(
    x: torch.Tensor,
    w: torch.Tensor,
) -> torch.Tensor:
    m, k = x.shape
    n, _ = w.shape
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
        row_sum = torch.sum(acc, 1)
        row_silu = row_sum / (1.0 + torch.exp(-row_sum))
        out[tm, tn] = (acc * row_silu[:, None]).to(out.dtype)
    return out


_SWIGLU_CPU_BIND_CACHE: dict[str, object] = {}


def _shared_swiglu_cpu_bind() -> tuple[object, list[helion.Config]]:
    if "bound" not in _SWIGLU_CPU_BIND_CACHE:
        groups, rows, k, n = 8, 1024, 512, 512
        args = (
            torch.empty((rows, k), dtype=torch.bfloat16),
            torch.empty((groups, n, k), dtype=torch.bfloat16),
            torch.empty((groups, n, k), dtype=torch.bfloat16),
            torch.arange(rows // groups, rows + 1, rows // groups, dtype=torch.int32),
        )
        with gb300_target(), forbid_cuda_work():
            bound = _grouped_dual_b_swiglu._bind_isolated(args)
            seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        _SWIGLU_CPU_BIND_CACHE["bound"] = bound
        _SWIGLU_CPU_BIND_CACHE["seeds"] = seeds
    return (
        _SWIGLU_CPU_BIND_CACHE["bound"],
        _SWIGLU_CPU_BIND_CACHE["seeds"],  # type: ignore[return-value]
    )


@pytest.mark.parametrize(
    ("cluster_m", "cluster_n", "source_m", "mma_n"),
    [(2, 1, 256, 256), (2, 2, 256, 256), (1, 1, 128, 256), (1, 1, 64, 128)],
)
def test_grouped_dual_b_swiglu_codegen(
    cluster_m: int, cluster_n: int, source_m: int, mma_n: int
) -> None:
    bound, seeds = _shared_swiglu_cpu_bind()
    assert seeds
    assert all(s.get("tcgen05_grouped_mode") == "worklist_nm" for s in seeds)
    with gb300_target(), forbid_cuda_work():
        src = bound.to_code(  # type: ignore[attr-defined]
            _dual_b_cfg(
                cluster_m=cluster_m,
                cluster_n=cluster_n,
                source_m=source_m,
                mma_n=mma_n,
            )
        )
    ast.parse(src)
    assert "'grouped_dual_b': True" in src
    assert "'rhs2_idx':" in src
    assert "'device_layout_dtype': 'torch.int32'" in src
    assert "_cute_silu_exact_f32x2" in src
    if cluster_m == 1:
        assert "'grouped_dual_b_1cta': True" in src


@pytest.mark.parametrize(
    ("cluster_m", "up_policy", "expected"),
    [
        (1, "streaming", {"evict_last", "evict_first"}),
        (2, "streaming", set()),
        (2, "l2_last", {"evict_last"}),
    ],
)
def test_two_grouped_weights_keep_their_load_policies(
    cluster_m: int, up_policy: str, expected: set[str]
) -> None:
    bound, _ = _shared_swiglu_cpu_bind()
    cfg = _dual_b_cfg(
        cluster_m=cluster_m,
        cluster_n=1,
        source_m=128 * cluster_m,
        mma_n=128 * cluster_m,
    )
    slots = bound.config_spec.load_eviction_policies.length  # type: ignore[attr-defined]
    dimensions = bound.config_spec.iter_search_dimensions()  # type: ignore[attr-defined]
    policies = next(
        dim.values for dim in dimensions if dim.name == "load_eviction_policies"
    )
    assert policies is not None
    opposing = [""] * (slots - 2) + ["l2_last", "streaming"]
    assert opposing in policies
    generation = ConfigGeneration(bound.config_spec)  # type: ignore[attr-defined]
    searched = generation.unflatten(
        generation.flatten(
            helion.Config(**(cfg.config | {"load_eviction_policies": opposing}))
        )
    )
    if cluster_m == 1:
        assert searched["load_eviction_policies"] == opposing
    else:
        assert not searched.get("load_eviction_policies")
    # The carrier begins at M=16. Repair selects its physical width and the
    # correct one- or two-CTA source tile before resolving the copy policies.
    for supplied in (True, False):
        sampled = cfg.config | {
            "block_sizes": [16, 128, 64],
            "load_eviction_policies": opposing,
        }
        if not supplied:
            sampled.pop("tcgen05_grouped_worklist_source_m_tile")
        repaired = generation.unflatten(generation.flatten(helion.Config(**sampled)))
        assert repaired.block_sizes == [128, 128, 64]
        assert repaired["tcgen05_cluster_m"] == cluster_m
        assert repaired["tcgen05_grouped_worklist_source_m_tile"] == 128 * cluster_m
        assert repaired.get("load_eviction_policies") == (
            opposing if cluster_m == 1 else None
        )
        assert generation.unflatten(generation.flatten(repaired)) == repaired
    cfg.config["load_eviction_policies"] = ("",) * (slots - 2) + ("l2_last", up_policy)
    with gb300_target(), forbid_cuda_work():
        code = bound.to_code(cfg)  # type: ignore[attr-defined]
    assert "'grouped_dual_b': True" in code
    hints = {
        ast.unparse(kw.value).removeprefix("_cute_tma_l2_").removesuffix("()")
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "cute.copy"
        for kw in node.keywords
        if kw.arg == "cache_policy"
    }
    assert hints == expected


@cache
def _geglu_cpu_bind(
    branch: str | None = None,
) -> tuple[BoundKernel[torch.Tensor], tuple[torch.Tensor, ...]]:
    args = (
        torch.empty((1024, 256), dtype=torch.bfloat16),
        torch.empty((4, 256, 256), dtype=torch.bfloat16),
        torch.empty((4, 256, 256), dtype=torch.bfloat16),
        torch.arange(0, 1025, 256, dtype=torch.int32),
    )
    with gb300_target(), forbid_cuda_work():
        return _grouped_dual_b_geglu._bind_isolated((*args, None, branch)), args


def _hinted_copy_descriptors(code: str) -> set[tuple[str, str]]:
    copies = set()
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "cute.copy":
            keywords = {kw.arg: ast.unparse(kw.value) for kw in node.keywords}
            if "cache_policy" in keywords:
                copies.add((keywords.get("tma_desc_ptr", ""), keywords["cache_policy"]))
    return copies


@pytest.mark.parametrize("ctas", [1, 2])
def test_weight_loaded_after_the_first_addmm_keeps_its_policy(ctas: int) -> None:
    bound, _ = _geglu_cpu_bind()
    cfg = _dual_b_cfg(
        cluster_m=ctas,
        cluster_n=1,
        source_m=128 * ctas,
        mma_n=128 * ctas,
        carrier_bm=256,
    )
    with gb300_target(), forbid_cuda_work():
        initial = [""] * (bound.config_spec.load_eviction_policies.length - 2)
        cfg.config["load_eviction_policies"] = initial + (
            ["", "streaming"] if ctas == 1 else ["l2_last", "l2_last"]
        )
        src = bound.to_code(cfg)
    assert "'grouped_dual_b': True" in src
    assert _hinted_copy_descriptors(src) == {
        (
            "tcgen05_grouped_tensormap_b2_desc_ptr"
            if ctas == 1
            else "tcgen05_grouped_tensormap_b_desc_ptr",
            "_cute_tma_l2_evict_first()" if ctas == 1 else "_cute_tma_l2_evict_last()",
        )
    }


@pytest.mark.parametrize(("branch", "slot"), [("after", 4), ("before", 5)])
def test_delayed_weight_across_a_folded_branch(branch: str, slot: int) -> None:
    # The diagnostic prints keep a scalar load in each arm. At 128 columns
    # only the second arm runs. Its slot shifts even if the weight's does not.
    bound, _ = _geglu_cpu_bind(branch)
    with gb300_target(), forbid_cuda_work():
        cfg = _dual_b_cfg(
            cluster_m=1, cluster_n=1, source_m=128, mma_n=128, carrier_bm=256
        )
        policies = [""] * bound.config_spec.load_eviction_policies.length
        assert len(policies) == 7
        policies[slot] = "streaming"
        cfg.config["load_eviction_policies"] = policies
        src = bound.to_code(cfg)
    assert "'grouped_dual_b': True" in src
    assert _hinted_copy_descriptors(src) == {
        ("tcgen05_grouped_tensormap_b2_desc_ptr", "_cute_tma_l2_evict_first()")
    }


@pytest.mark.parametrize(
    ("form", "hinted"), [("scalar", True), ("full", True), ("short", False)]
)
def test_uniform_policy_does_not_need_the_delayed_weight_position(
    form: str, hinted: bool
) -> None:
    bound, _ = _geglu_cpu_bind()
    cfg = _dual_b_cfg(cluster_m=2, cluster_n=1, source_m=256, mma_n=256, carrier_bm=256)
    slots = bound.config_spec.load_eviction_policies.length
    cfg.config["load_eviction_policies"] = (
        "l2_last"
        if form == "scalar"
        else ["l2_last"] * (slots if form == "full" else slots - 1)
    )
    # The search may not know the slot before choosing the block sizes.
    # A complete uniform policy must survive that transfer.
    with gb300_target(), forbid_cuda_work():
        source = bound.to_code(cfg)
        spec = bound.config_spec
        sites = spec.tcgen05.grouped_tma_policy_sites
        assert sites[2] is not None
        with patch.object(
            spec.tcgen05,
            "grouped_tma_policy_sites",
            (*sites[:2], sites[2]._replace(stable=False)),
        ):
            generation = ConfigGeneration(spec)
            transferred = generation.unflatten(generation.flatten(cfg))
            transferred_source = bound.to_code(transferred)
    shared = ("tcgen05_grouped_tensormap_b_desc_ptr", "_cute_tma_l2_evict_last()")
    for program in (source, transferred_source):
        assert (shared in _hinted_copy_descriptors(program)) is hinted


@pytest.mark.parametrize("held", [1, 2])
def test_geometry_overrides_select_the_effective_weight_policies(held: int) -> None:
    bound, _ = _shared_swiglu_cpu_bind()
    sampled = 3 - held
    cfg = _dual_b_cfg(
        cluster_m=sampled, cluster_n=1, source_m=128 * sampled, mma_n=128 * sampled
    ).config
    overrides = _dual_b_cfg(
        cluster_m=held, cluster_n=1, source_m=128 * held, mma_n=128 * held
    ).config
    overrides["tcgen05_warp_register_reallocation"] = held == 2
    slots = bound.config_spec.load_eviction_policies.length  # type: ignore[attr-defined]
    key = "load_eviction_policies"
    opposing = [""] * (slots - 2) + ["l2_last", "streaming"]
    proposal = helion.Config(**(cfg | {key: opposing}))
    gen = ConfigGeneration(bound.config_spec, overrides=overrides)  # type: ignore[attr-defined]
    chosen = gen.unflatten(gen.flatten(proposal))
    assert chosen.get(key) == (opposing if held == 1 else None)
    assert gen.unflatten(gen.flatten(chosen)) == chosen
    assert gen.layer_overrides(proposal).get(key) == chosen.get(key)
    spec = bound.config_spec  # type: ignore[attr-defined]
    external, _ = spec.search_proposal(proposal, overrides)
    assert gen.layer_overrides(external).get(key) == chosen.get(key)
    ordinary, changed = spec.search_proposal(proposal, {})
    assert ordinary.get(key) == (opposing if sampled == 1 else None)
    assert (key in changed) == (sampled == 2)
    bm, bn, bk = overrides["block_sizes"]
    for sizes in ((bm, bn, bk), [[bm, bn], bk], ((bm, bn), bk)):
        alternate = overrides | {"block_sizes": sizes}
        alternate_gen = ConfigGeneration(spec, overrides=alternate)
        admitted, _ = spec.search_proposal(proposal, alternate)
        assert alternate_gen.layer_overrides(admitted) == gen.layer_overrides(external)
        assert alternate_gen.unflatten(alternate_gen.flatten(proposal)) == chosen
    # A user-held policy is applied after projection, even if the two-CTA
    # copy must emit its neutral hint for the two different priorities.
    pinned = ConfigGeneration(bound.config_spec, overrides=overrides | {key: opposing})  # type: ignore[attr-defined]
    assert pinned.unflatten(pinned.flatten(proposal))[key] == opposing
    pinned_proposal, _ = spec.search_proposal(proposal, overrides | {key: opposing})
    assert pinned.layer_overrides(pinned_proposal)[key] == opposing


def test_grouped_llm_and_flat_search_share_policy_identity() -> None:
    bound, _ = _shared_swiglu_cpu_bind()
    spec = bound.config_spec  # type: ignore[attr-defined]
    generation = ConfigGeneration(spec)
    key = "load_eviction_policies"
    a_only = ["", "", "l2_last", "", ""]
    opposing = ["", "", "l2_last", "l2_last", "streaming"]
    cfg = _dual_b_cfg(cluster_m=2, cluster_n=1, source_m=256, mma_n=256)
    direct = helion.Config.from_dict(cfg.config | {key: a_only})
    conflicting = helion.Config.from_dict(cfg.config | {key: opposing})
    admitted, changes = spec.search_proposal(conflicting, {})
    assert admitted == spec.search_proposal(direct, {})[0]
    sampled = generation.unflatten(generation.flatten(conflicting))
    assert admitted.get(key) == sampled.get(key) == a_only
    assert key in changes
    for flag in ("cute_wide_packet_hints", "cute_scalar_load_hints"):
        assert admitted[flag] is sampled[flag] is True
        assert flag in changes
    sparse = helion.Config.from_dict({"block_sizes": cfg.block_sizes, key: opposing})
    assert not spec.search_proposal(sparse, {})[0].get(key)
    assert not generation.unflatten(generation.flatten(sparse)).get(key)


def test_authored_load_priority_owns_no_grouped_policy_slot() -> None:
    _, args = _geglu_cpu_bind()
    with gb300_target(), forbid_cuda_work():
        bound = _grouped_dual_b_geglu._bind_isolated((*args, "evict_last"))
        slots = bound.config_spec.tcgen05.grouped_tma_policy_sites
        assert slots[1] is not None and slots[1].stable and slots[2] is None
        cfg = _dual_b_cfg(
            cluster_m=2, cluster_n=1, source_m=256, mma_n=256, carrier_bm=256
        )
        count = bound.config_spec.load_eviction_policies.length
        cfg.config["load_eviction_policies"] = ["l2_last"] * count
        generation = ConfigGeneration(bound.config_spec)
        transferred = generation.unflatten(generation.flatten(cfg))
        assert not transferred["load_eviction_policies"][slots[1].index]
        assert _hinted_copy_descriptors(bound.to_code(cfg)) == _hinted_copy_descriptors(
            bound.to_code(transferred)
        )


def test_grouped_dual_b_geglu_fp_contraction_and_scalar_silu_codegen() -> None:
    groups, rows, k, n = 4, 1024, 256, 256
    bound, args = _geglu_cpu_bind()
    cfg = _dual_b_cfg(
        cluster_m=2,
        cluster_n=1,
        source_m=256,
        mma_n=256,
        carrier_bm=256,
        carrier_bn=128,
    )
    with gb300_target(), forbid_cuda_work():
        src = bound.to_code(cfg)
        src_bf16 = _grouped_dual_b_geglu_bf16_round._bind_isolated(args).to_code(cfg)
        args_unpad = (
            torch.empty((rows, k), dtype=torch.bfloat16),
            torch.empty((groups, n, k), dtype=torch.bfloat16),
            torch.empty((groups, n, k), dtype=torch.bfloat16),
            torch.arange(rows // groups, rows + 1, rows // groups, dtype=torch.int32),
        )
        src_nofma = _grouped_dual_b_swiglu_no_fma._bind_isolated(args_unpad).to_code(
            _dual_b_cfg(cluster_m=2, cluster_n=1, source_m=256, mma_n=256)
        )
        # Scalar SiLU over a row reduction must fall through to PointwiseLowering
        # rather than failing lower_fx_dag_to_tensorssa.
        b_staged = _staged_epilogue_scalar_silu._bind_isolated(
            (
                torch.empty((256, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16),
            )
        )
        staged_seeds = compiler_seed_configs(
            b_staged.env, b_staged.host_function.device_ir
        )
        tc_staged = next(
            s for s in staged_seeds if s.get("tcgen05_ab_stages") is not None
        )
        src_staged = b_staged.to_code(tc_staged)
    ast.parse(src)
    ast.parse(src_bf16)
    ast.parse(src_nofma)
    ast.parse(src_staged)
    assert "'grouped_dual_b': True" in src
    assert "'device_layout_dtype': 'torch.int32'" in src
    assert "_cute_gelu_erf_exact_f32x2(" in src
    # bf16 GELU rounds to BFloat16 before widening back for downstream fp32 mul.
    assert ".to(cutlass.BFloat16).to(cutlass.Float32)" in src_bf16
    # fp_contraction=False emits separate ops rather than fma_packed_f32x2 SiLU.
    assert "_cute_silu_exact_f32x2" not in src_nofma
    assert "1.0 + cute.math.exp(" in src_nofma
    # Staged epilogue lowered the scalar row-reduction SiLU through tcgen05 stage 1b.
    assert "tcgen05_st_tTR_rAcc" in src_staged
    assert "tcgen05_st_s1b" in src_staged
    assert "cute.math.exp(" in src_staged


def test_grouped_dual_b_config_validation_and_repair() -> None:
    bound, _ = _shared_swiglu_cpu_bind()
    with gb300_target(), forbid_cuda_work():
        spec = bound.config_spec  # type: ignore[attr-defined]
        bad_nm = _dual_b_cfg(cluster_m=2, cluster_n=1, source_m=256, mma_n=256)
        bad_nm.config["tcgen05_grouped_worklist_orientation"] = "nm"
        with pytest.raises(exc.InvalidConfig, match="orientation='mn'"):
            spec.normalized_config(bad_nm)
        bad_tile = _dual_b_cfg(cluster_m=2, cluster_n=1, source_m=128, mma_n=256)
        with pytest.raises(exc.InvalidConfig, match="grouped dual-B"):
            spec.normalized_config(bad_tile)
        bad_bk = _dual_b_cfg(cluster_m=2, cluster_n=1, source_m=256, mma_n=256)
        bad_bk.config["block_sizes"] = [128, 128, 128]
        with pytest.raises(exc.InvalidConfig, match="block_k=64"):
            spec.normalized_config(bad_bk)


def test_small_m_carrier_and_double_edge_1cta_mn_and_narrow_k128() -> None:
    # Small-M S=32 buffer gets worklist seeds and names device_layout_dtype.
    groups, rows, k, n = 4, 32, 256, 256
    args = (
        torch.empty((rows, k), dtype=torch.bfloat16),
        torch.empty((groups, n, k), dtype=torch.bfloat16),
        torch.tensor([8, 16, 24, 32], dtype=torch.int32),
    )
    with gb300_target(), forbid_cuda_work():
        bound = _grouped_plain_narrow_carrier._bind_isolated(args)
        seeds = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        wl_seeds = [s for s in seeds if s.get("tcgen05_grouped_mode") == "worklist_nm"]
        assert wl_seeds
        src = bound.to_code(wl_seeds[0])
        assert "'device_layout_dtype': 'torch.int32'" in src

    # Partial-M, partial-N shape (S=4000, N=5760) renders 1-CTA M,N cleanly
    # and admits narrow-carrier ab_tile_k=128 on N,M.
    args_edge = (
        torch.empty((4000, 512), dtype=torch.bfloat16),
        torch.empty((8, 5760, 512), dtype=torch.bfloat16),
        torch.arange(500, 4001, 500, dtype=torch.int32),
    )
    with gb300_target(), forbid_cuda_work():
        bound_e = _grouped_plain_narrow_carrier._bind_isolated(args_edge)
        cfg_1cta = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_grouped_mode="worklist_nm",
            tcgen05_grouped_worklist_orientation="mn",
            tcgen05_grouped_worklist_source_m_tile=128,
            tcgen05_grouped_worklist_mma_n=256,
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_sched_stage_count=2,
            tcgen05_warp_register_reallocation=False,
        )
        src_1cta = bound_e.to_code(cfg_1cta)
        ast.parse(src_1cta)
        assert "'device_layout_dtype': 'torch.int32'" in src_1cta
        cfg_k128 = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_grouped_mode="worklist_nm",
            tcgen05_grouped_worklist_orientation="nm",
            tcgen05_grouped_worklist_source_m_tile=224,
            tcgen05_grouped_ab_tile_k=128,
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=3,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_sched_stage_count=1,
        )
        src_k128 = bound_e.to_code(cfg_k128)
        ast.parse(src_k128)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("cluster_m", "cluster_n", "source_m", "mma_n"),
    [
        (2, 1, 256, 256),
        (2, 1, 256, 128),
        (2, 2, 256, 256),
        (1, 1, 128, 256),
        (1, 1, 64, 128),
    ],
)
def test_grouped_dual_b_swiglu_blackwell_gpu(
    cluster_m: int, cluster_n: int, source_m: int, mma_n: int
) -> None:
    require_blackwell_tcgen05_runtime()
    torch.manual_seed(0)
    groups, k, n = 8, 512, 512
    counts = [160, 0, 96, 256, 32, 0, 128, 352]
    rows = sum(counts)
    offs = (
        torch.tensor(counts, dtype=torch.int32, device=DEVICE).cumsum(0).to(torch.int32)
    )
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=DEVICE) * 0.1
    wg = torch.randn((groups, n, k), dtype=torch.bfloat16, device=DEVICE) * 0.1
    wu = torch.randn((groups, n, k), dtype=torch.bfloat16, device=DEVICE) * 0.1

    cfg = _dual_b_cfg(
        cluster_m=cluster_m,
        cluster_n=cluster_n,
        source_m=source_m,
        mma_n=mma_n,
    )
    bound = _grouped_dual_b_swiglu.bind((x, wg, wu, offs))
    compiled = bound.compile_config(cfg)
    actual = compiled(x, wg, wu, offs)

    ref = torch.empty_like(actual)
    pos = 0
    for g, c in enumerate(counts):
        if c > 0:
            xg = x[pos : pos + c].float()
            gate = xg @ wg[g].float().T
            up = xg @ wu[g].float().T
            ref[pos : pos + c] = (F.silu(gate) * up).to(x.dtype)
        pos += c
    torch.testing.assert_close(actual, ref, rtol=1e-2, atol=2e-2)
    if cluster_m == 2 and cluster_n == 1 and mma_n == 256:
        # Misaligned second weight tensor and wrong offset dtype must be refused at launch.
        wu_bad = torch.empty((groups, n, k + 1), dtype=torch.bfloat16, device=DEVICE)[
            :, :, 1:
        ]
        with pytest.raises(exc.BackendUnsupported, match="second weights"):
            compiled(x, wg, wu_bad, offs)
        with pytest.raises(exc.BackendUnsupported, match="element type"):
            compiled(x, wg, wu, offs.to(torch.int64) + (1 << 32))


@pytest.mark.cuda
def test_grouped_1cta_mn_double_edge_and_geglu_bf16_round_gpu() -> None:
    require_blackwell_tcgen05_runtime()
    torch.manual_seed(1)
    # 1. Non-dual-B 1-CTA M,N on double-edge shape (4000 x 5760), both
    # source_m=128 and source_m=64 against per-group reference.
    groups, k, n = 8, 256, 5760
    counts = [410, 0, 730, 512, 19, 899, 640, 790]
    rows = sum(counts)
    assert rows == 4000
    offs = (
        torch.tensor(counts, dtype=torch.int32, device=DEVICE).cumsum(0).to(torch.int32)
    )
    x = torch.randn((rows, k), dtype=torch.bfloat16, device=DEVICE) * 0.1
    w = torch.randn((groups, n, k), dtype=torch.bfloat16, device=DEVICE) * 0.1
    ref = torch.empty((rows, n), dtype=torch.bfloat16, device=DEVICE)
    pos = 0
    for g, c in enumerate(counts):
        if c > 0:
            ref[pos : pos + c] = (x[pos : pos + c].float() @ w[g].float().T).to(x.dtype)
        pos += c
    bound_edge = _grouped_plain_narrow_carrier.bind((x, w, offs))
    for source_m, mma_n in ((128, 256), (64, 128)):
        cfg_1cta = helion.Config(
            block_sizes=[128, 128, 64],
            pid_type="persistent_interleaved",
            tcgen05_grouped_mode="worklist_nm",
            tcgen05_grouped_worklist_orientation="mn",
            tcgen05_grouped_worklist_source_m_tile=source_m,
            tcgen05_grouped_worklist_mma_n=mma_n,
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=4,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_sched_stage_count=2,
            tcgen05_warp_register_reallocation=False,
        )
        out = bound_edge.compile_config(cfg_1cta)(x, w, offs)
        torch.testing.assert_close(out, ref, rtol=1e-2, atol=2e-2)

    # 2. GeGLU with explicit bf16 rounding on GELU: acc_g=1.0, acc_u=3.0 must
    # preserve bf16 rounding (2.515625, not unrounded 2.53125).
    g_cnt, r_cnt, k_g, n_g = 2, 256, 64, 256
    offs_pad = torch.tensor([0, 128, 256], dtype=torch.int32, device=DEVICE)
    x_one = torch.full((r_cnt, k_g), 1.0 / k_g, dtype=torch.bfloat16, device=DEVICE)
    wg_one = torch.ones((g_cnt, n_g, k_g), dtype=torch.bfloat16, device=DEVICE)
    wu_three = torch.full((g_cnt, n_g, k_g), 3.0, dtype=torch.bfloat16, device=DEVICE)
    cfg_g = _dual_b_cfg(
        cluster_m=2,
        cluster_n=1,
        source_m=256,
        mma_n=256,
        carrier_bm=256,
        carrier_bn=128,
    )
    out_geglu = _grouped_dual_b_geglu.bind(
        (x_one, wg_one, wu_three, offs_pad)
    ).compile_config(cfg_g)(x_one, wg_one, wu_three, offs_pad)
    out_bf16 = _grouped_dual_b_geglu_bf16_round.bind(
        (x_one, wg_one, wu_three, offs_pad)
    ).compile_config(cfg_g)(x_one, wg_one, wu_three, offs_pad)
    expected_fp32 = (
        F.gelu(torch.ones((1,), dtype=torch.float32, device=DEVICE)) * 3.0
    ).to(torch.bfloat16)
    expected_bf16 = (
        F.gelu(torch.ones((1,), dtype=torch.bfloat16, device=DEVICE)).float() * 3.0
    ).to(torch.bfloat16)
    assert expected_bf16.item() == 2.515625
    assert expected_fp32.item() == 2.53125
    torch.testing.assert_close(
        out_geglu, expected_fp32.expand_as(out_geglu), atol=0.0, rtol=0.0
    )
    torch.testing.assert_close(
        out_bf16, expected_bf16.expand_as(out_bf16), atol=0.0, rtol=0.0
    )


def test_grouped_dual_b_nm_full_alloc_normalization_is_idempotent() -> None:
    """Normalizing a sampled N,M dual-B config with full_allocation_a=True must
    rewrite orientation to M,N before the M,N full-allocation checks run so
    calling normalize twice produces the exact same config."""
    with gb300_target(), forbid_cuda_work():
        bk, seeds = _shared_swiglu_cpu_bind()
        assert seeds
        sample = dict(seeds[0].config)
        sample.update(
            {
                "tcgen05_grouped_mode": "worklist_nm",
                "tcgen05_grouped_worklist_orientation": "nm",
                "tcgen05_grouped_full_allocation_a": True,
            }
        )
        once = dict(sample)
        bk.config_spec.normalize(once, _fix_invalid=True)
        twice = dict(once)
        bk.config_spec.normalize(twice, _fix_invalid=True)
        assert once == twice
        assert once.get("tcgen05_grouped_worklist_orientation") == "mn"
        assert once.get("tcgen05_grouped_full_allocation_a") is not True


def test_grouped_dual_b_seeds_respect_standing_k_block_filter() -> None:
    """Dual-B seeds must pass through ``_at_a_k_block_that_stands`` so a bind
    where BK64 stands (per-element side statement at BK64 only, while BK128
    does not stand) keeps its dual-B analysis with ``per_element_block_k=(64,)``
    and emits no BK64 dual-B seeds instead of promoting an uncompilable BK64
    default."""

    @helion.kernel(backend="cute", static_shapes=True)
    def _dual_b_bk64_stands(
        x: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        offs: torch.Tensor,
        seen: torch.Tensor,
        bias: torch.Tensor,
    ) -> torch.Tensor:
        rows, k = x.shape
        groups, n, _ = wg.shape
        out = torch.empty((rows, n), dtype=x.dtype, device=x.device)
        bm = hl.register_block_size(256)
        bn = hl.register_block_size(128)
        bk = hl.register_block_size(64, 128)
        for g_tile, tm, tn in hl.tile([groups, rows, n], block_size=[1, bm, bn]):
            gi = g_tile.index.sum()
            end = offs[gi]
            start = hl.load(offs, [gi - 1], extra_mask=gi > 0)
            count = end - start
            valid = tm.index < count
            r = start + tm.index
            if bk < 128:
                seen[tm] = bias[tm]
            acc_g = hl.zeros([tm, tn], dtype=torch.float32)
            acc_u = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k, block_size=bk):
                a = hl.load(x, [r, tk], extra_mask=valid[:, None])
                acc_g = torch.addmm(acc_g, a, wg[gi, tn, tk].T)
                acc_u = torch.addmm(acc_u, a, wu[gi, tn, tk].T)
            val = (F.silu(acc_g) * acc_u).to(out.dtype)
            hl.store(out, [r, tn], val, extra_mask=valid[:, None])
        return out

    e, rows, k, n = 8, 512, 256, 256
    args = (
        torch.empty((rows, k), dtype=torch.bfloat16),
        torch.empty((e, n, k), dtype=torch.bfloat16),
        torch.empty((e, n, k), dtype=torch.bfloat16),
        torch.empty((e,), dtype=torch.int32),
        torch.empty((rows,), dtype=torch.float32),
        torch.empty((rows,), dtype=torch.float32),
    )
    with gb300_target(), forbid_cuda_work():
        bk = _dual_b_bk64_stands._bind_isolated(args)
        eligible = CuteTcgen05GroupedWorklistHeuristic._eligible_inputs(
            bk.env, bk.host_function.device_ir
        )
        assert eligible is not None
        _, analysis = eligible
        assert analysis.dual_b
        assert analysis.seed_facts.per_element_block_k == (64,)
        seeds = compiler_seed_configs(bk.env, bk.host_function.device_ir)
        assert all(
            s.get("tcgen05_grouped_mode") != "worklist_nm"
            for s in seeds
            if s["block_sizes"][2] == 64
        )


def test_grouped_dual_b_guards_and_narrow_search_plan_cpu() -> None:
    """Verify: (1) MN-major dual-B is declined cleanly; (2) static_shapes=False
    dual-B renders its fallback default cleanly; (3) a two-output gate+up
    kernel compiles cleanly on the fallback path; (4) N=768 omits cluster_n=2
    mma_n=256 dual-B seeds; (5) unregistered block_size=[1, None, None] grouped
    binds with rows=4000 / 96 do not turn on narrow-carrier tcgen05 search; and
    (6) 2-CTA GROUPED_MAILBOX CLC SMEM accounts for fetch barriers + responses."""

    @helion.kernel(backend="cute", static_shapes=True)
    def _two_output_gate_up(
        x: torch.Tensor,
        wg: torch.Tensor,
        wu: torch.Tensor,
        offs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        rows, k = x.shape
        groups, n, _ = wg.shape
        out_g = torch.empty((rows, n), dtype=x.dtype, device=x.device)
        out_u = torch.empty((rows, n), dtype=x.dtype, device=x.device)
        bm = hl.register_block_size(128)
        bn = hl.register_block_size(128)
        for g_tile, tm, tn in hl.tile([groups, rows, n], block_size=[1, bm, bn]):
            gi = g_tile.index.sum()
            end = offs[gi]
            start = hl.load(offs, [gi - 1], extra_mask=gi > 0)
            valid = tm.index < (end - start)
            r = start + tm.index
            acc_g = hl.zeros([tm, tn], dtype=torch.float32)
            acc_u = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                a = hl.load(x, [r, tk], extra_mask=valid[:, None])
                acc_g = torch.addmm(acc_g, a, wg[gi, tn, tk].T)
                acc_u = torch.addmm(acc_u, a, wu[gi, tn, tk].T)
            hl.store(out_g, [r, tn], acc_g.to(out_g.dtype), extra_mask=valid[:, None])
            hl.store(out_u, [r, tn], acc_u.to(out_u.dtype), extra_mask=valid[:, None])
        return out_g, out_u

    @helion.kernel(backend="cute", static_shapes=True)
    def _unregistered_padded_gmm(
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
            hl.store(out, [row_idx, ct], acc.to(out.dtype), extra_mask=valid[:, None])
        return out

    with gb300_target(), forbid_cuda_work():
        e, rows, k, n = 8, 512, 256, 768
        x = torch.empty((rows, k), dtype=torch.bfloat16)
        offs = torch.empty((e,), dtype=torch.int32)
        # 1. MN-major dual-B is declined cleanly.
        wg_mn = torch.empty((e, k, n), dtype=torch.bfloat16).transpose(1, 2)
        wu_mn = torch.empty((e, k, n), dtype=torch.bfloat16).transpose(1, 2)
        bk_mn = _grouped_dual_b_swiglu._bind_isolated((x, wg_mn, wu_mn, offs))
        assert not bk_mn.config_spec.tcgen05.grouped_dual_b
        ast.parse(bk_mn.to_code(bk_mn.config_spec.default_config()))

        # 2. static_shapes=False dual-B on K-major weights exercises the
        #    _seed_configs gate (no worklist seeds promoted; fallback compiles).
        wg_k = torch.empty((e, n, k), dtype=torch.bfloat16)
        wu_k = torch.empty((e, n, k), dtype=torch.bfloat16)
        k_dyn = helion.kernel(_grouped_dual_b_swiglu.fn, static_shapes=False)
        bk_dyn = k_dyn._bind_isolated((x, wg_k, wu_k, offs))
        assert (
            bk_dyn.config_spec.default_config().config.get("tcgen05_grouped_mode")
            is None
        )
        ast.parse(bk_dyn.to_code(bk_dyn.config_spec.default_config()))

        # 3. Two-output gate+up kernel compiles cleanly on fallback.
        bk_two = _two_output_gate_up._bind_isolated((x, wg_k, wu_k, offs))
        assert not bk_two.config_spec.tcgen05.grouped_dual_b
        ast.parse(bk_two.to_code(bk_two.config_spec.default_config()))

        # 4. N=768 emits worklist_nm dual-B seeds including (2, 2, 256, 128)
        #    while omitting cluster_n=2 mma_n=256 (768 % 512 != 0).
        bk_768 = _grouped_dual_b_swiglu._bind_isolated((x, wg_k, wu_k, offs))
        seeds_768 = compiler_seed_configs(bk_768.env, bk_768.host_function.device_ir)
        assert seeds_768
        assert all(s.get("tcgen05_grouped_mode") == "worklist_nm" for s in seeds_768)
        assert any(
            s.get("tcgen05_cluster_m") == 2
            and s.get("tcgen05_cluster_n") == 2
            and s.get("tcgen05_grouped_worklist_mma_n") == 128
            for s in seeds_768
        )
        assert not any(
            s.get("tcgen05_cluster_n") == 2
            and s.get("tcgen05_grouped_worklist_mma_n") == 256
            for s in seeds_768
        )

        # 5. Unregistered block_size=[1, None, None] grouped binds at 4000 / 96
        #    rows do not enter the narrow-carrier search_plan branch.
        for unreg_rows in (4000, 96):
            bk_u = _unregistered_padded_gmm._bind_isolated(
                (
                    torch.empty((unreg_rows, 512), dtype=torch.bfloat16),
                    torch.empty((8, 512, 512), dtype=torch.bfloat16),
                    torch.empty((9,), dtype=torch.int32),
                )
            )
            assert not bk_u.config_spec.tcgen05.search_enabled

    # 6. Both 1-CTA and 2-CTA mailbox CLC SMEM account for fetch barriers +
    #    responses, which ptxas lays out behind every aligned ring, whatever the
    #    group_count, and codegen's SMEM check passes mailbox_clc=True.
    for cm in (1, 2):
        deltas = [
            tcgen05_grouped_worklist_smem_bytes(
                group_count=gc,
                device_split_sizes=True,
                sched_stage_count=4 if cm == 2 else 2,
                bm=256 if cm == 2 else 128,
                bn=256 if cm == 2 else 128,
                bk=64,
                dtype_bytes=2,
                ab_stages=7 if cm == 2 else 4,
                acc_stages=2,
                c_stages=2,
                cluster_m=cm,
                immutable_ab_tensormaps=True,
                immutable_d_tensormap=True,
                output_staging=TCGEN05_GROUPED_OUTPUT_REGISTERS,
                mailbox_clc=True,
            )
            - tcgen05_grouped_worklist_smem_bytes(
                group_count=gc,
                device_split_sizes=True,
                sched_stage_count=4 if cm == 2 else 2,
                bm=256 if cm == 2 else 128,
                bn=256 if cm == 2 else 128,
                bk=64,
                dtype_bytes=2,
                ab_stages=7 if cm == 2 else 4,
                acc_stages=2,
                c_stages=2,
                cluster_m=cm,
                immutable_ab_tensormaps=True,
                immutable_d_tensormap=True,
                output_staging=TCGEN05_GROUPED_OUTPUT_REGISTERS,
                mailbox_clc=False,
            )
            for gc in range(1, 16)
        ]
        assert deltas == [32 if cm == 1 else 64] * 15

    # Codegen passes mailbox_clc=plan.tcgen05_grouped_plan.mailbox_clc.
    with (
        gb300_target(),
        forbid_cuda_work(),
        patch(
            "helion._compiler.cute.cute_mma.tcgen05_grouped_worklist_smem_bytes",
            wraps=tcgen05_grouped_worklist_smem_bytes,
        ) as spy_smem,
    ):
        bk_clc_spy = _unregistered_padded_gmm._bind_isolated(
            (
                torch.empty((2048, 512), dtype=torch.bfloat16),
                torch.empty((8, 512, 512), dtype=torch.bfloat16),
                torch.empty((9,), dtype=torch.int32),
            )
        )
        clc_cfg = next(
            s
            for s in compiler_seed_configs(
                bk_clc_spy.env, bk_clc_spy.host_function.device_ir
            )
            if s.get("tcgen05_grouped_mode") == "worklist_nm"
            and s.get("tcgen05_cluster_m") == 2
        )
        clc_cfg = helion.Config(
            **(
                dict(clc_cfg.config)
                | {
                    "tcgen05_grouped_worklist_orientation": "mn",
                    "tcgen05_grouped_worklist_source_m_tile": 256,
                    "tcgen05_grouped_worklist_mma_n": 256,
                    "tcgen05_cluster_m": 2,
                    "tcgen05_cluster_n": 1,
                    "tcgen05_persistence_model": "clc_persistent",
                    "tcgen05_strategy": "role_local_with_scheduler",
                    "tcgen05_warp_spec_scheduler_warps": 1,
                    "tcgen05_sched_stage_count": 4,
                    "cute_pdl": True,
                }
            )
        )
        bk_clc_spy.config_spec.normalize(clc_cfg.config, _fix_invalid=True)
        spy_smem.reset_mock()
        ast.parse(bk_clc_spy.to_code(clc_cfg))
        assert any(
            call.kwargs.get("mailbox_clc") is True for call in spy_smem.call_args_list
        )
