"""Per-root persistent split-K (``tcgen05_region_split_k``) on separate and
merged launches of independent GEMM roots.

On a separate per-root launch, ``tcgen05_region_split_k[r]`` becomes that
launch's ``tcgen05_split_k`` (on the static schedulers or the CLC schedule,
where each role reads the unit's split from mailbox slot 2).  On a merged
launch (``tcgen05_merge_roots``), the roots' units concatenate longest
per-unit K first (``merged_roots.merge_stage_launches``) and the split is
decoded from the merged unit index (``merged_roots._split_unit_decode``).
CPU pins: merged decode and workspace plan, separate CLC mailbox read,
normalizer refusals (envelope keys, one split root per merged launch, CLC
grid-z cap), sum before epilogue conversion, and merged split seeds.
"""

from __future__ import annotations

import ast
import functools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.autotune.heuristics.cute_materialized import (
    CuteMaterializedMmaHeuristic,
)
from helion._compiler.cute.tcgen05_config import seeds as tcgen05_seeds
from helion._compiler.cute.tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_REGION_SPLIT_K_CONFIG_KEY
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import stage_sources
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _linear_backward(
    x: torch.Tensor, w: torch.Tensor, dy: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    t, ki = x.size()
    no = w.size(0)
    dx = torch.empty([t, ki], dtype=x.dtype, device=x.device)
    dw = torch.empty([no, ki], dtype=x.dtype, device=x.device)
    for tile_t, tile_k in hl.tile([t, ki]):
        acc = hl.zeros([tile_t, tile_k], dtype=torch.float32)
        for tile_n in hl.tile(no):
            acc = torch.addmm(acc, dy[tile_t, tile_n], w[tile_n, tile_k])
        dx[tile_t, tile_k] = acc.to(x.dtype)
    for tile_o, tile_i in hl.tile([no, ki]):
        acc = hl.zeros([tile_o, tile_i], dtype=torch.float32)
        for tile_r in hl.tile(t):
            acc = torch.addmm(acc, dy[tile_r, tile_o].T, x[tile_r, tile_i])
        dw[tile_o, tile_i] = acc.to(x.dtype)
    return dx, dw


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_wgrads(
    dy: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    t, no = dy.size()
    ki = x0.size(1)
    dw0 = torch.empty([no, ki], dtype=x0.dtype, device=x0.device)
    dw1 = torch.empty([no, ki], dtype=x1.dtype, device=x1.device)
    for tile_o, tile_i in hl.tile([no, ki]):
        acc = hl.zeros([tile_o, tile_i], dtype=torch.float32)
        for tile_r in hl.tile(t):
            acc = torch.addmm(acc, dy[tile_r, tile_o].T, x0[tile_r, tile_i])
        dw0[tile_o, tile_i] = acc.to(x0.dtype)
    for tile_o, tile_i in hl.tile([no, ki]):
        acc = hl.zeros([tile_o, tile_i], dtype=torch.float32)
        for tile_r in hl.tile(t):
            acc = torch.addmm(acc, dy[tile_r, tile_o].T, x1[tile_r, tile_i])
        dw1[tile_o, tile_i] = acc.to(x1.dtype)
    return dw0, dw1


@functools.cache
def _bound(t: int, no: int, ki: int) -> BoundKernel[Any]:
    """``_linear_backward``: dX = dY W (t x ki, K = no) and dW = dY^T X
    (no x ki, K = t)."""
    args = (
        torch.empty(t, ki, dtype=torch.bfloat16),
        torch.empty(no, ki, dtype=torch.bfloat16),
        torch.empty(t, no, dtype=torch.bfloat16),
    )
    with cpu_target():
        return _linear_backward._bind_isolated(args)


def _merged_config(pid_type: str, splits: list[int]) -> helion.Config:
    """The merged launch on 128x256 pairs; the roots in program order (dX,
    then dW)."""
    return helion.Config(
        block_sizes=[128, 256, 64] * 2,
        pid_type="flat",
        tcgen05_merge_roots=True,
        tcgen05_region_pid_types=[pid_type] * 2,
        tcgen05_region_ab_stages=[6, 6],
        tcgen05_region_split_k=splits,
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_persistence_model="non_persistent",
        indexing=["tensor_descriptor"] * 6,
    )


@functools.cache
def _merged_stage(pid_type: str, splits: tuple[int, ...]) -> str:
    """dgrad_wgrad 6's merged stage module: dX 8192x1024 (K 1024) beside dW
    1024x1024 (K 8192), each 128x256 pair tile."""
    bound = _bound(8192, 1024, 1024)
    with cpu_target():
        (stage,) = stage_sources(bound.to_code(_merged_config(pid_type, list(splits))))
    return stage


def _role_blocks(stage: str) -> list[ast.If]:
    kernel = next(
        node
        for node in ast.parse(stage).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    return [
        node
        for node in kernel.body
        if isinstance(node, ast.If) and "warp" in ast.unparse(node.test)
    ]


@pytest.mark.parametrize("pid_type", ["persistent_blocked", "persistent_clc"])
def test_split_root_reads_its_split_from_the_merged_unit(pid_type: str) -> None:
    # dW's 32 tiles in two splits are the merged launch's first 64 units
    # (split-major: split 0 of every tile, then split 1), ahead of dX's 256
    # tiles: (64 + 256) units of two-CTA clusters.
    stage = _merged_stage(pid_type, (1, 2))
    assert "PersistentTileSchedulerParams((640, 1, 1), (2, 1, 1))" in stage
    roles = [ast.unparse(role) for role in _role_blocks(stage)]
    decode = (
        "virtual_pid = tcgen05_merged_tile\n"
        "{indent}tcgen05_split_k_idx = virtual_pid // cutlass.Int32(32)\n"
        "{indent}virtual_pid = virtual_pid - tcgen05_split_k_idx * cutlass.Int32(32)"
    )
    walking = [
        source
        for source in roles
        if "tcgen05_merged_tile < cutlass.Int32(64)" in source
    ]
    # the TMA-load, MMA and epilogue roles decode the same unit alike
    assert len(walking) == 3
    for source in walking:
        indent = source.split("virtual_pid = tcgen05_merged_tile\n")[1]
        indent = indent[: len(indent) - len(indent.lstrip())]
        assert decode.format(indent=indent) in source
        # the work tile's dim 2 is no longer read (the merged problem has
        # none)
        assert ".tile_idx[2]" not in source
        assert "_mailbox[2]" not in source
        assert "virtual_pid = tcgen05_merged_tile - cutlass.Int32(64)" in source


def test_merged_launch_holds_one_split_workspace() -> None:
    stage = _merged_stage("persistent_blocked", (1, 2))
    kernel = next(
        node
        for node in ast.parse(stage).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    params = [arg.arg for arg in kernel.args.args]
    # dW's workspace pointer under its root's name, in its plan's place
    assert "tcgen05_split_k_workspace_r1" in params
    plans_line = next(
        line for line in stage.splitlines() if "_helion_cute_wrapper_plans = " in line
    )
    plans = ast.literal_eval(plans_line.split(" = ", 1)[1])
    (split_plan,) = [p for p in plans if p["kind"] == "helion_tcgen05_split_k"]
    assert split_plan["param"] == "tcgen05_split_k_workspace_r1"
    assert split_plan["splits"] == 2
    # 32 pair tiles, two CTA slots each, 64 x 256 fp32 slabs per CTA
    assert split_plan["tiles"] == 64
    assert split_plan["tile_elems"] == 64 * 256


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_batched_gemms(
    a: torch.Tensor, b0: torch.Tensor, b1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, m, k = a.size()
    n = b0.size(2)
    c0 = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    c1 = torch.empty([batch, m, n], dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b0[tile_b, tile_k, tile_n]
            )
        c0[tile_b, tile_m, tile_n] = acc.to(a.dtype)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b1[tile_b, tile_k, tile_n]
            )
        c1[tile_b, tile_m, tile_n] = acc.to(a.dtype)
    return c0, c1


def test_separate_clc_launch_reads_its_split_from_the_mailbox() -> None:
    # Separate per-root launches (tcgen05_merge_roots=False) with CLC: root 0
    # stays unsplit while root 1 reads its split from mailbox slot 2 across all
    # three roles and puts the split count in the CLC scheduler problem's dim 2.
    config = helion.Config.from_dict(
        {
            **_merged_config("persistent_clc", [1, 2]).config,
            TCGEN05_MERGE_ROOTS_CONFIG_KEY: False,
        }
    )
    with cpu_target():
        bound = _bound(8192, 1024, 1024)
        bound.config_spec.normalize(helion.Config.from_dict(config.config))
        stages = stage_sources(bound.to_code(config))
    assert len(stages) == 2
    assert "tcgen05_split_k_idx" not in stages[0]
    for role in range(3):
        assert (
            f"tcgen05_split_k_idx = cutlass.Int32(tcgen05_role_local_{role}_mailbox[2])"
            in stages[1]
        )
    assert ", 1 * 2), (2, 1, 1))" in stages[1]
    plans_line = next(
        line
        for line in stages[1].splitlines()
        if "_helion_cute_wrapper_plans = " in line
    )
    plans = ast.literal_eval(plans_line.split(" = ", 1)[1])
    (split_plan,) = [p for p in plans if p["kind"] == "helion_tcgen05_split_k"]
    assert split_plan["splits"] == 2
    assert split_plan["persistent"] is True


def test_region_split_k_refusals_and_clc_grid_z_cap() -> None:
    bound = _bound(8192, 1024, 1024)
    base = _merged_config("persistent_blocked", [1, 2]).config
    # Strict normalization refuses non-persistent regions, envelope mismatches
    # (epi warp groups, round subtiles, num_sm_multiplier) and too few K tiles;
    # fix_invalid repairs each split away to a strictly valid config.
    refused = [
        (
            {
                **base,
                TCGEN05_MERGE_ROOTS_CONFIG_KEY: False,
                "tcgen05_region_pid_types": ["persistent_blocked", "inherit"],
                "tcgen05_region_ab_stages": [6, 3],
            },
            "persistent region pipeline",
        ),
        ({**base, "tcgen05_epi_warp_groups": 2}, "one epilogue warp group"),
        ({**base, "tcgen05_epi_round_subtiles": 2}, "one subtile a round"),
        ({**base, "num_sm_multiplier": 2}, "num_sm_multiplier=1"),
    ]
    with cpu_target():
        for raw, match in refused:
            with pytest.raises(exc.InvalidConfig, match=match):
                bound.config_spec.normalize(helion.Config.from_dict(raw))
            repaired = helion.Config.from_dict(raw)
            bound.config_spec.normalize(repaired, _fix_invalid=True)
            assert TCGEN05_REGION_SPLIT_K_CONFIG_KEY not in repaired.config
            bound.config_spec.normalize(helion.Config.from_dict(repaired.config))
        # Partial edge tiles (both roots' M not divisible by bm=128 so the
        # merge itself admits them) and too few K tiles (t=128 -> 2 K tiles <
        # split 3) are refused and repaired.
        partial = _bound(8256, 1088, 1024)
        with pytest.raises(exc.InvalidConfig, match="whole tiles"):
            partial.config_spec.normalize(helion.Config.from_dict(base))
        repaired_partial = helion.Config.from_dict(base)
        partial.config_spec.normalize(repaired_partial, _fix_invalid=True)
        assert TCGEN05_REGION_SPLIT_K_CONFIG_KEY not in repaired_partial.config

        short_k = _bound(128, 1024, 1024)
        short_cfg = _merged_config("persistent_blocked", [1, 3]).config
        with pytest.raises(exc.InvalidConfig, match="at least 3 K tiles"):
            short_k.config_spec.normalize(helion.Config.from_dict(short_cfg))
        repaired_short = helion.Config.from_dict(short_cfg)
        short_k.config_spec.normalize(repaired_short, _fix_invalid=True)
        assert TCGEN05_REGION_SPLIT_K_CONFIG_KEY not in repaired_short.config

        # A sibling root's partial tile under tcgen05_merge_roots clears
        # tcgen05_static_full_tiles for the whole merged launch, so splitting
        # the whole-tile dW root beside a partial-M dX (8256x1024x1024 on
        # 256-row pairs) must be refused and repaired away too.
        sibling_edge = _bound(8256, 1024, 1024)
        sibling_edge_cfg = {
            **base,
            "block_sizes": [256, 256, 64, 256, 256, 64],
            "tcgen05_region_ab_stages": [4, 4],
        }
        with pytest.raises(exc.InvalidConfig, match="every root of a merged launch"):
            sibling_edge.config_spec.normalize(
                helion.Config.from_dict(sibling_edge_cfg)
            )
        rep_sib = helion.Config.from_dict(sibling_edge_cfg)
        sibling_edge.config_spec.normalize(rep_sib, _fix_invalid=True)
        assert TCGEN05_REGION_SPLIT_K_CONFIG_KEY not in rep_sib.config

        # Batched roots (including batch size 1, which still has a leading
        # passthrough axis) are refused.
        for batch in (2, 1):
            batched_args = (
                torch.empty(batch, 1024, 8192, dtype=torch.bfloat16),
                torch.empty(batch, 8192, 1024, dtype=torch.bfloat16),
                torch.empty(batch, 8192, 1024, dtype=torch.bfloat16),
            )
            batched = _two_batched_gemms._bind_isolated(batched_args)
            batched_cfg = {
                **base,
                "block_sizes": [1, 128, 256, 64, 1, 128, 256, 64],
                TCGEN05_MERGE_ROOTS_CONFIG_KEY: False,
            }
            with pytest.raises(exc.InvalidConfig, match="unbatched"):
                batched.config_spec.normalize(helion.Config.from_dict(batched_cfg))
            repaired_batched = helion.Config.from_dict(batched_cfg)
            batched.config_spec.normalize(repaired_batched, _fix_invalid=True)
            assert TCGEN05_REGION_SPLIT_K_CONFIG_KEY not in repaired_batched.config

        # CLC resident-cluster reducer bound: splitting a root with >= resident
        # clusters of output tiles (16384 tiles on 128x256 pairs >> 74 pairs)
        # under persistent_clc is refused so reducers cannot occupy every SM.
        huge = _two_wgrads._bind_isolated(
            (
                torch.empty(8192, 16384, dtype=torch.bfloat16),
                torch.empty(8192, 32768, dtype=torch.bfloat16),
                torch.empty(8192, 32768, dtype=torch.bfloat16),
            )
        )
        for merge in (True, False):
            clc_cfg = {
                **_merged_config("persistent_clc", [4, 1]).config,
                TCGEN05_MERGE_ROOTS_CONFIG_KEY: merge,
            }
            with pytest.raises(exc.InvalidConfig, match="resident clusters"):
                huge.config_spec.normalize(helion.Config.from_dict(clc_cfg))
            repaired_clc = helion.Config.from_dict(clc_cfg)
            huge.config_spec.normalize(repaired_clc, _fix_invalid=True)
            assert TCGEN05_REGION_SPLIT_K_CONFIG_KEY not in repaired_clc.config

        # CLC grid-z cap: a small split root (1024x1024 on 128x256 -> 32 tiles
        # < 74 pairs, 128 split units) merged with a large unsplit dX sibling
        # (2095104x1024 -> 65472 tiles): 65472 + 32 = 65504 unsplit clusters
        # fits grid z (<= 65535), while 65472 + 128 = 65600 crosses 65535.
        # Patch materialized_matmul_shapes on the small binding to avoid
        # allocating multi-GB host tensors in a CPU-only test.
        cap_state = bound.config_spec._cute_tcgen05_config
        orig_shapes = cap_state.materialized_matmul_shapes
        try:
            cap_state.materialized_matmul_shapes = (
                (2095104, 1024, 1024),
                orig_shapes[1],
            )
            cap_cfg = {
                **_merged_config("persistent_clc", [1, 4]).config,
                TCGEN05_MERGE_ROOTS_CONFIG_KEY: True,
            }
            with pytest.raises(exc.InvalidConfig, match="grid z"):
                bound.config_spec.normalize(helion.Config.from_dict(cap_cfg))
            repaired_cap = helion.Config.from_dict(cap_cfg)
            bound.config_spec.normalize(repaired_cap, _fix_invalid=True)
            assert TCGEN05_REGION_SPLIT_K_CONFIG_KEY not in repaired_cap.config
        finally:
            cap_state.materialized_matmul_shapes = orig_shapes

        # Reserved SMs: repair, seeds, and codegen all read the same
        # reserved-adjusted config_spec.num_sm. With 64 available SMs (32
        # pairs), a 32-tile dW root (1024x1024 on 128x256) no longer satisfies
        # tiles < num_sm // 2 under persistent_clc, so repair refuses it and
        # seeds._merged_split(greedy=True) declines it.
        orig_num_sm = bound.config_spec.num_sm
        try:
            bound.config_spec.num_sm = 64
            clc_32 = {
                **_merged_config("persistent_clc", [1, 2]).config,
                TCGEN05_MERGE_ROOTS_CONFIG_KEY: True,
            }
            with pytest.raises(exc.InvalidConfig, match="resident clusters"):
                bound.config_spec.normalize(helion.Config.from_dict(clc_32))
            assert (
                tcgen05_seeds._merged_split(cap_state, 128, 256, 64, 74, greedy=True)
                is None
            )
        finally:
            bound.config_spec.num_sm = orig_num_sm


def test_a_merged_launch_splits_one_root() -> None:
    # The launcher holds one split workspace a launch: the strict normalizer
    # refuses a second split root, the repairing one keeps the longest K's.
    args = (
        torch.empty(8192, 1024, dtype=torch.bfloat16),
        torch.empty(8192, 1024, dtype=torch.bfloat16),
        torch.empty(8192, 1024, dtype=torch.bfloat16),
    )
    with cpu_target():
        bound = _two_wgrads._bind_isolated(args)
        config = _merged_config("persistent_blocked", [2, 3])
        with pytest.raises(exc.InvalidConfig, match="splits at most one root"):
            bound.config_spec.normalize(helion.Config.from_dict(config.config))
        repaired = helion.Config.from_dict(config.config)
        bound.config_spec.normalize(repaired, _fix_invalid=True)
    # (both roots run K = 8192: the first split one stays)
    assert repaired.config[TCGEN05_REGION_SPLIT_K_CONFIG_KEY] == [2, 1]


def test_the_reducer_sums_before_the_epilogue_math() -> None:
    stage = _merged_stage("persistent_blocked", (1, 2))
    (epi,) = [
        source
        for source in map(ast.unparse, _role_blocks(stage))
        if "tcgen05_sk_bar" in source
    ]
    split_branch = epi[: epi.index("virtual_pid = tcgen05_merged_tile - ")]
    read = split_branch.index("cute.copy(tcgen05_tiled_copy_t2r")
    add = split_branch.index(
        "tcgen05_sk_view.store(tcgen05_sk_part0.load() + tcgen05_sk_view.load())"
    )
    convert = split_branch.index("tcgen05_tRS_rAcc.load().to(cutlass.BFloat16)")
    assert read < add < convert


def _merge_seeds(bound: BoundKernel[Any]) -> list[helion.Config]:
    with cpu_target(), bound.env:
        seeds = CuteMaterializedMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    return [s for s in seeds if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True]


def test_merged_seeds_split_the_long_k_root() -> None:
    # dgrad_wgrad 6: dW's few long tiles bound the static sweep's finish on
    # both the static tile (256x256x64 -> [1, 4]) and the imbalanced CLC tile
    # (128x256x64 -> [1, 2])
    seeds = _merge_seeds(_bound(8192, 1024, 1024))
    split_seeds = [
        (
            tuple(s.config["block_sizes"][:3]),
            s.config.get("tcgen05_region_pid_types"),
            s.config[TCGEN05_REGION_SPLIT_K_CONFIG_KEY],
        )
        for s in seeds
        if TCGEN05_REGION_SPLIT_K_CONFIG_KEY in s.config
    ]
    assert split_seeds
    for _tile, _pids, split in split_seeds:
        assert split[0] == 1 and split[1] > 1
    assert (
        (128, 256, 64),
        ["persistent_blocked", "persistent_blocked"],
        [1, 2],
    ) in split_seeds


def test_merged_seeds_leave_balanced_roots_whole() -> None:
    # dgrad_wgrad 0 (4096x2048x2048 beside 2048x2048x4096): both roots'
    # tiles fill the waves alike, so no split twin
    seeds = _merge_seeds(_bound(4096, 2048, 2048))
    assert seeds
    assert all(s.config.get(TCGEN05_REGION_SPLIT_K_CONFIG_KEY) is None for s in seeds)
