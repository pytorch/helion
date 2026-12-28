from __future__ import annotations

import ast

import pytest
import torch

from test._cute_grouped_gemm_split_sizes import _assert_device_offsets_output
from test._cute_grouped_gemm_split_sizes import _device_offsets_kernel
from test._cute_grouped_gemm_split_sizes import _device_split_sizes_kernel
from test._cute_grouped_gemm_split_sizes import _make_device_offsets_args
from test._cute_grouped_gemm_split_sizes import _require_runtime_cuda13_sm100
from test._cute_grouped_gemm_split_sizes import _selected_config

import helion
from helion._compiler.cute.tcgen05.scheduler_pids import (
    _build_sched_pipeline_consumer_release_block,
)
from helion._testing import DEVICE
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_aux import aux_config as _config
from helion._testing.cute_aux import cpu_codegen
from helion._testing.cute_aux import rank_two_aux
from helion._testing.cute_aux import rank_two_code
from helion._testing.cute_aux import rank_two_inputs
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import clc_fringe_config
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion.exc import InvalidConfig
import helion.language as hl

pytestmark = skipUnlessBackends(["cute"])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plain_matmul(lhs: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
    m, k = lhs.shape
    n = rhs.shape[1]
    out = torch.empty((m, n), dtype=lhs.dtype, device=lhs.device)
    for mi, ni in hl.tile([m, n]):
        acc = hl.zeros([mi, ni], dtype=torch.float32)
        for ki in hl.tile(k):
            acc = torch.addmm(acc, lhs[mi, ki], rhs[ki, ni])
        out[mi, ni] = acc.to(out.dtype)
    return out


def _assert_all_lane_releases(code: str, *, arrivals: int) -> None:
    tree = ast.parse(code)
    parent = {
        child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)
    }
    releases = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "consumer_release"
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id == "tcgen05_sched_pipeline"
    ]
    assert len(releases) >= 6  # At least MMA, AB-load, epi; tile + terminal.
    for release in releases:
        ancestor = parent[release]
        while ancestor in parent:
            if isinstance(ancestor, ast.If):
                assert "lane_idx" not in ast.unparse(ancestor.test), code
            ancestor = parent[ancestor]
    assert (
        "tcgen05_sched_pipeline_consumer_group = "
        "cutlass.pipeline.CooperativeGroup(cutlass.pipeline.Agent.Thread, "
        f"cutlass.Int32({arrivals}))"
    ) in code


def test_scheduler_release_helper_orders_every_reading_lane() -> None:
    nodes = _build_sched_pipeline_consumer_release_block(
        sched_pipeline="pipe", sched_consumer_state="state"
    )
    assert [ast.unparse(node) for node in nodes] == [
        "pipe.consumer_release(state)",
        "state.advance()",
        "cute.arch.sync_warp()",
    ]
    other = _build_sched_pipeline_consumer_release_block(
        sched_pipeline="pipe", sched_consumer_state="state"
    )
    assert all(first is not second for first, second in zip(nodes, other, strict=True))


@pytest.mark.parametrize("wait_mode", ["normal", "warp_leader"])
@pytest.mark.parametrize("load_mode", ["simt", "tma"])
@pytest.mark.parametrize("tile", [[64, 256, 64], [128, 128, 64]])
def test_scheduler_aux_consumers_release_all_lanes(
    wait_mode: str, load_mode: str, tile: list[int]
) -> None:
    code = rank_two_code(
        rank_two_inputs(),
        _config(
            block_sizes=tile,
            tcgen05_aux_load_mode=load_mode,
            tcgen05_sched_consumer_wait_mode=wait_mode,
        ),
    )
    # Both rank-two AUX transports stage through the C-input warp.
    _assert_all_lane_releases(code, arrivals=7 * 32)
    # The aux-data pipeline is a distinct lifetime protocol; its per-warp
    # release/count must not be changed by the scheduler-mailbox fix.
    assert "tcgen05_aux_pipeline.consumer_release" in code


@pytest.mark.parametrize("cluster_n", [1, 2])
@pytest.mark.parametrize("clc", [False, True])
@pytest.mark.parametrize("inert_c_input", [0, 1])
def test_scheduler_thread_count_preserves_cluster_routing(
    cluster_n: int, clc: bool, inert_c_input: int
) -> None:
    args = (
        torch.empty((1024, 256), dtype=torch.bfloat16),
        torch.empty((256, 1024), dtype=torch.bfloat16),
    )
    config = _config(
        block_sizes=[256, 256, 128],
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=cluster_n,
        tcgen05_warp_spec_c_input_warps=inert_c_input,
        tcgen05_aux_load_mode="simt",
    )
    if clc:
        config.config["tcgen05_persistence_model"] = "clc_persistent"
    with cpu_codegen():
        _plain_matmul.reset()
        code = _plain_matmul.bind(args).to_code(config)
    if clc and inert_c_input == 0:
        # Direct multicast CLC (`PipelineClcFetchAsync`) releases with one
        # elected lane per consumer warp after `sync_warp()`, so arrivals equal
        # consumer warps x cluster size (6 * 2 * cluster_n).
        assert "cutlass.pipeline.PipelineClcFetchAsync.create(" in code
        assert (
            "tcgen05_sched_pipeline_consumer_group = cutlass.pipeline.CooperativeGroup("
            f"cutlass.pipeline.Agent.Thread, cutlass.Int32({6 * 2 * cluster_n}))"
        ) in code
        assert code.count("tcgen05_sched_pipeline.consumer_release(") == 3
        assert "with cute.arch.elect_one():\n" in code
    else:
        _assert_all_lane_releases(code, arrivals=6 * 32 * (2 * cluster_n if clc else 1))
        assert ("consumer_mask=cutlass.Int32(0)" in code) == clc
    assert "defer_sync=True" in code
    assert "tcgen05_c_input_warp_valid" not in code
    assert ("cute.arch.clc_response" in code) == clc


@pytest.mark.parametrize("wait_mode", ["normal", "warp_leader"])
def test_scheduler_staged_mailbox_releases_all_lanes(wait_mode: str) -> None:
    args = (
        torch.empty((1024, 256), dtype=torch.bfloat16),
        torch.empty((256, 1024), dtype=torch.bfloat16),
    )
    config = _config(
        block_sizes=[256, 256, 128],
        tcgen05_cluster_m=2,
        tcgen05_aux_load_mode="simt",
        tcgen05_warp_spec_c_input_warps=0,
        tcgen05_persistence_model="clc_persistent",
        tcgen05_sched_stage_count=2,
        tcgen05_sched_consumer_wait_mode=wait_mode,
    )
    with cpu_codegen():
        _plain_matmul.reset()
        code = _plain_matmul.bind(args).to_code(config)
    if wait_mode == "normal":
        assert "cutlass.pipeline.PipelineClcFetchAsync.create(" in code
        assert (
            "tcgen05_clc_response_smem_ptr + tcgen05_sched_pipeline_consumer_state.index"
            in code
        )
        assert (
            "tcgen05_sched_pipeline_consumer_group = cutlass.pipeline.CooperativeGroup("
            "cutlass.pipeline.Agent.Thread, cutlass.Int32(12))"
        ) in code
    else:
        _assert_all_lane_releases(code, arrivals=6 * 32 * 2)
        assert "tcgen05_sched_pipeline_consumer_state.index]" in code


@pytest.mark.parametrize("wait_mode", ["normal", "warp_leader"])
def test_scheduler_simt_aux_producer_participates(wait_mode: str) -> None:
    args = tuple(torch.empty((256, 256), dtype=torch.bfloat16) for _ in range(3))
    with cpu_codegen():
        rank_two_aux.reset()
        code = rank_two_aux.bind(args).to_code(
            _config(
                block_sizes=[128, 128, 64],
                tcgen05_aux_load_mode="simt",
                tcgen05_sched_consumer_wait_mode=wait_mode,
            )
        )
    _assert_all_lane_releases(code, arrivals=7 * 32)
    assert "tcgen05_c_input_warp_valid" in code
    assert "tcgen05_aux_pipeline.consumer_release" in code


def test_grouped_worklist_mailbox_releases_all_lanes() -> None:
    split_sizes = torch.tensor((0, 1, 127, 224, 256, 449, 0, 991), dtype=torch.int32)
    args = (
        torch.empty((2048, 128), dtype=torch.bfloat16),
        torch.empty((8, 224, 128), dtype=torch.bfloat16),
        split_sizes,
    )
    config = _selected_config(128)
    with cpu_codegen():
        _device_split_sizes_kernel.reset()
        code = _device_split_sizes_kernel.bind(args).to_code(config)
    _assert_all_lane_releases(code, arrivals=6 * 32)
    assert "tcgen05_grouped_selected_sched" in code
    assert "worklist_metadata" in code


def _one_cta_worklist_config(sched_stages: int) -> helion.Config:
    config = _selected_config(64, source_m_tile=16)
    config.config["tcgen05_cluster_m"] = 1
    if sched_stages > 1:
        config.config["tcgen05_sched_stage_count"] = sched_stages
    return config


def test_grouped_worklist_staged_mailbox_releases_all_lanes() -> None:
    split_sizes = torch.tensor((0, 1, 127, 224, 256, 449, 0, 991), dtype=torch.int32)
    args = (
        torch.empty((2048, 128), dtype=torch.bfloat16),
        torch.empty((8, 224, 128), dtype=torch.bfloat16),
        split_sizes,
    )
    with cpu_codegen():
        _device_split_sizes_kernel.reset()
        code = _device_split_sizes_kernel.bind(args).to_code(
            _one_cta_worklist_config(2)
        )
    _assert_all_lane_releases(code, arrivals=6 * 32)
    assert "PipelineAsync.create(num_stages=2" in code
    assert "cute.make_layout((9, 2), stride=(1, 9))" in code
    assert "tcgen05_sched_pipeline_consumer_state.index]" in code
    assert "tcgen05_sched_pipeline_producer_state.index]" in code


def test_grouped_worklist_staged_mailbox_requires_one_cta() -> None:
    split_sizes = torch.tensor((0, 1, 127, 224, 256, 449, 0, 991), dtype=torch.int32)
    args = (
        torch.empty((2048, 128), dtype=torch.bfloat16),
        torch.empty((8, 224, 128), dtype=torch.bfloat16),
        split_sizes,
    )
    config = _selected_config(64)
    config.config["tcgen05_sched_stage_count"] = 2
    with cpu_codegen():
        _device_split_sizes_kernel.reset()
        bound = _device_split_sizes_kernel.bind(args)
        with pytest.raises(InvalidConfig, match="tcgen05_sched_stage_count > 1"):
            bound.config_spec.normalize(dict(config.config), _fix_invalid=False)


def test_grouped_worklist_staged_mailbox_runtime() -> None:
    _require_runtime_cuda13_sm100()
    # Ragged and empty experts over many waves: the producer publishes tiles
    # into both mailbox stages while consumers release them out of phase.
    args = _make_device_offsets_args((0, 224, 17, 0, 449, 1, 256, 1101), n=224, k=128)
    outputs = []
    for stages in (1, 2):
        _device_offsets_kernel.reset()
        bound = _device_offsets_kernel.bind(args)
        bound.set_config(_one_cta_worklist_config(stages))
        result = bound(*args)
        _assert_device_offsets_output(result, args)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = bound(*args)
        captured.fill_(float("nan"))
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(captured, result)
        outputs.append(result)
    assert torch.equal(outputs[0], outputs[1])


@skipUnlessCuteAvailable("requires the supported CuTe runtime")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires TCgen05 GPU")
@pytest.mark.parametrize(
    "cluster_n,clc,stages",
    [(1, False, 1), (2, False, 1), (1, True, 1), (1, True, 2), (2, True, 1)],
    ids=["static-2x1", "static-2x2", "clc-2x1", "clc-2x1-stage2", "clc-2x2"],
)
def test_clustered_scheduler_multiwave_runtime(
    cluster_n: int, clc: bool, stages: int
) -> None:
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires a TCgen05-capable GPU")
    # 512 logical tiles require multiple waves on SM100/SM103. CLC additionally
    # routes every lane's empty-barrier arrival to the cluster leader.
    config = _config(
        block_sizes=[256, 256, 128],
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=cluster_n,
        tcgen05_aux_load_mode="simt",
        tcgen05_warp_spec_c_input_warps=0,
        tcgen05_sched_stage_count=stages,
    )
    if clc:
        config.config["tcgen05_persistence_model"] = "clc_persistent"
    for seed in range(5):
        torch.manual_seed(seed)
        lhs = torch.randn((8192, 256), dtype=torch.bfloat16, device=DEVICE) * 0.1
        rhs = torch.randn((256, 4096), dtype=torch.bfloat16, device=DEVICE) * 0.1
        before = (lhs.clone(), rhs.clone())
        expected = lhs.double() @ rhs.double()
        bound = _plain_matmul.bind((lhs, rhs))
        bound.set_config(config)
        first = bound(lhs, rhs)
        repeated = bound(lhs, rhs)
        assert torch.equal(repeated, first)
        torch.testing.assert_close(first.double(), expected, atol=0.002, rtol=0.02)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = bound(lhs, rhs)
        graph.replay()
        assert torch.equal(captured, first)
        for _ in range(3):
            assert torch.equal(bound(lhs, rhs), first)
            captured.fill_(float("nan"))
            graph.replay()
            assert torch.equal(captured, first)
        assert torch.equal(lhs, before[0])
        assert torch.equal(rhs, before[1])


@skipUnlessCuteAvailable("requires the supported CuTe runtime")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires TCgen05 GPU")
def test_clc_peer_cta_writes_every_tile_it_reads_from_the_mailbox() -> None:
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires a TCgen05-capable GPU")
    # bf16 131072x144x288: 512 tiles of 256x256 over a 144-column output.
    # With a mailbox read issued right before the CTA-scoped release, the
    # leader's next st.async could land in the peer CTA's mailbox before the
    # read: 7 of 300 calls (GB300) left that warp's 32 rows of the peer CTA's
    # half of a tile at the NaN the output was filled with.
    torch.manual_seed(0)
    lhs, rhs, out = bf16_mm_args(131072, 144, 288, device=DEVICE)
    bound = plain_mm_into.bind((lhs, rhs, out))
    bound.set_config(clc_fringe_config())
    for _ in range(300):
        lhs.normal_()
        rhs.normal_()
        out.fill_(float("nan"))
        bound(lhs, rhs, out)
        torch.testing.assert_close(
            out.float(), torch.mm(lhs, rhs).float(), atol=0.06, rtol=0.02
        )


@skipUnlessCuteAvailable("requires the supported CuTe runtime")
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires TCgen05 GPU")
@pytest.mark.parametrize("cluster_n", [1, 2])
def test_clc_tiles_add_the_row_bias_of_their_own_columns(cluster_n: int) -> None:
    if torch.cuda.get_device_capability()[0] < 10:
        pytest.skip("requires a TCgen05-capable GPU")
    # bf16 4096x8192x64 + a row bias: 512 tiles of 256x256, several per CTA
    # pair, each handed out by the CLC scheduler; the epilogue loads the bias
    # of the columns of the tile it was handed (a search of a row-bias GEMM
    # samples this schedule).  The bias dominates the product, so a tile
    # that took another tile's columns is far outside the tolerance.
    torch.manual_seed(0)
    lhs, rhs, out = bf16_mm_args(4096, 8192, 64, rhs_k_major=False, device=DEVICE)
    bias = (
        torch.arange(8192, device=DEVICE, dtype=torch.float32).sub_(4096.0) / 4.0
    ).to(torch.bfloat16)
    bound = bias_mm_into.bind((lhs, rhs, bias, out))
    config = clc_fringe_config(tcgen05_cluster_n=cluster_n)
    assert "issue_clc_query" in bound.to_triton_code(config)
    bound.set_config(config)
    expected = torch.mm(lhs, rhs).float() + bias.float()
    for _ in range(3):
        out.fill_(float("nan"))
        bound(lhs, rhs, bias, out)
        torch.testing.assert_close(out.float(), expected, atol=0.5, rtol=0.02)
