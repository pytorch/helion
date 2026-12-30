from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from test._cute_grouped_gemm_split_sizes import _device_split_sizes_kernel
from test._cute_grouped_gemm_split_sizes import _selected_config

from .test_cute_scheduler_mailbox import _plain_matmul
import helion
from helion._compiler.cute import cutedsl_compat
from helion._compiler.cute import tcgen05_constants
from helion._testing import cute_epilogue
from helion._testing import cute_offline
from helion._testing import skipUnlessBackends
from helion._testing.cute_aux import aux_config as _config
from helion._testing.cute_aux import cpu_codegen
from helion._testing.cute_aux import rank_two_code
from helion._testing.cute_aux import rank_two_inputs
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute import sass_check

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def _literal_int(node: ast.expr) -> int:
    if isinstance(node, ast.Call):
        assert ast.unparse(node.func) == "cutlass.Int32"
        assert len(node.args) == 1 and not node.keywords
        node = node.args[0]
    assert isinstance(node, ast.Constant) and type(node.value) is int
    return node.value


def _assert_full_empty_storage(code: str) -> dict[str, int]:
    """Check each pipeline object against its declared storage, not padding."""
    tree = ast.parse(code)
    allocations = {}
    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func) == "cute.arch.alloc_smem"
            and ast.unparse(node.value.args[0]) == "cutlass.Int64"
        ):
            continue
        allocations[node.targets[0].id] = _literal_int(node.value.args[1])
    # The AB / accumulator pipelines' constructor follows the launch: a
    # clustered kernel (its ``_helion_cute_cluster_shape`` attribute names a
    # cluster of more than one CTA) builds them through the runtime's no-init
    # constructors (``_tcgen05_prologue_runtime``), a one-CTA kernel through
    # the DSL constructors; the other pipelines keep the DSL constructors.
    cluster_shape = next(
        (
            ast.literal_eval(node.value)
            for node in ast.walk(tree)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == "_helion_cute_cluster_shape"
        ),
        (1, 1, 1),
    )
    clustered = math.prod(cluster_shape) > 1
    ab_acc_constructors = (
        {
            "_helion_tc_pro.make_tma_umma_pipeline",
            "_helion_tc_pro.make_umma_async_pipeline",
        }
        if clustered
        else {
            "cutlass.pipeline.PipelineTmaUmma.create",
            "cutlass.pipeline.PipelineUmmaAsync.create",
        }
    )
    accepted = ab_acc_constructors | {
        f"cutlass.pipeline.{kind}.create"
        for kind in ("PipelineAsync", "PipelineTmaAsync", "PipelineClcFetchAsync")
    }
    pipelines = {}
    seen_ab_acc = False
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        constructor = ast.unparse(node.func)
        if constructor not in accepted:
            continue
        seen_ab_acc = seen_ab_acc or constructor in ab_acc_constructors
        kwargs = {keyword.arg: keyword.value for keyword in node.keywords}
        storage = kwargs["barrier_storage"]
        assert isinstance(storage, ast.Name)
        stages = _literal_int(kwargs["num_stages"])
        assert allocations[storage.id] >= 2 * stages, (
            storage.id,
            allocations[storage.id],
            stages,
        )
        pipelines[storage.id] = stages
    assert pipelines
    assert seen_ab_acc, (clustered, sorted(pipelines))
    return pipelines


def test_storage_check_rejects_old_underallocation_without_padding_credit() -> None:
    code = """
bars = cute.arch.alloc_smem(cutlass.Int64, cutlass.Int32(2))
unrelated_padding = cute.arch.alloc_smem(cutlass.Int64, cutlass.Int32(16))
pipe = cutlass.pipeline.PipelineTmaUmma.create(num_stages=2, barrier_storage=bars)
"""
    with pytest.raises(AssertionError):
        _assert_full_empty_storage(code)


@pytest.mark.parametrize("stages", [1, 2, 3])
@pytest.mark.parametrize("cluster_m", [1, 2])
def test_ab_full_empty_allocation_all_stages_and_cta_groups(
    stages: int, cluster_m: int
) -> None:
    args = (
        torch.empty((1024, 256), dtype=torch.bfloat16),
        torch.empty((256, 1024), dtype=torch.bfloat16),
    )
    config = _config(
        block_sizes=[128 * cluster_m, 256, 64],
        tcgen05_cluster_m=cluster_m,
        tcgen05_ab_stages=stages,
        tcgen05_aux_load_mode="simt",
        tcgen05_warp_spec_c_input_warps=0,
    )
    with cpu_codegen():
        code = _plain_matmul._bind_isolated(args).to_code(config)
    pipelines = _assert_full_empty_storage(code)
    assert pipelines["tcgen05_ab_pipeline_mbars"] == stages


@pytest.mark.parametrize("wait_mode", ["normal", "warp_leader"])
@pytest.mark.parametrize("sched_stages", [1, 2])
def test_clc_full_empty_allocations(wait_mode: str, sched_stages: int) -> None:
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
        tcgen05_sched_stage_count=sched_stages,
        tcgen05_sched_consumer_wait_mode=wait_mode,
    )
    with cpu_codegen():
        code = _plain_matmul._bind_isolated(args).to_code(config)
    pipelines = _assert_full_empty_storage(code)
    # Direct multicast CLC (`wait_mode="normal"`) defaults to at least 2
    # PipelineClcFetchAsync stages so the scheduler overlaps Tile 1+ without
    # stalling on epilogue.
    expected_stages = max(2, sched_stages) if wait_mode == "normal" else sched_stages
    assert pipelines["tcgen05_sched_pipeline_mbars"] == expected_stages
    assert pipelines["tcgen05_ab_pipeline_mbars"] == 2


@pytest.mark.parametrize("stages", [1, 2, 3])
def test_auxiliary_full_empty_allocations(stages: int) -> None:
    # Three 64-deep 128x128 stages (96 KiB) fit beside the producer's ring.
    code = rank_two_code(
        rank_two_inputs(),
        _config(block_sizes=[128, 128, 64], tcgen05_ab_stages=stages),
    )
    pipelines = _assert_full_empty_storage(code)
    assert pipelines["tcgen05_ab_pipeline_mbars"] == stages
    assert "tcgen05_aux_pipeline_mbars" in pipelines


@pytest.mark.parametrize("block_k", [64, 128])
def test_grouped_full_empty_allocations(block_k: int) -> None:
    args = (
        torch.empty((2048, 128), dtype=torch.bfloat16),
        torch.empty((8, 224, 128), dtype=torch.bfloat16),
        torch.tensor((0, 1, 127, 224, 256, 449, 0, 991), dtype=torch.int32),
    )
    with cpu_codegen():
        code = _device_split_sizes_kernel._bind_isolated(args).to_code(
            _selected_config(block_k)
        )
    pipelines = _assert_full_empty_storage(code)
    assert pipelines["tcgen05_ab_pipeline_mbars"] == (7 if block_k == 64 else 3)


@pytest.mark.parametrize("stages", [1, 2, 3, 7, 12])
def test_grouped_accounting_charges_both_barrier_arrays(stages: int) -> None:
    append = tcgen05_constants._append_aligned_tcgen05_smem
    with patch.object(
        tcgen05_constants, "_append_aligned_tcgen05_smem", wraps=append
    ) as allocations:
        tcgen05_constants.tcgen05_grouped_worklist_smem_bytes(
            group_count=8,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=256,
            bn=224,
            bk=64,
            dtype_bytes=2,
            ab_stages=stages,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
        )
    # This precedes the output TensorMap and C ring. Their 128/1024-byte
    # alignment can hide a wrong AB size in the final total at common depths.
    assert allocations.call_args_list[-3].args[1:] == (2 * stages * 8, 8)


def test_existing_grouped_cap_boundary_is_preserved() -> None:
    def footprint(group_count: int) -> int:
        return tcgen05_constants.tcgen05_grouped_worklist_smem_bytes(
            group_count=group_count,
            device_split_sizes=True,
            sched_stage_count=1,
            bm=256,
            bn=224,
            bk=64,
            dtype_bytes=2,
            ab_stages=7,
            acc_stages=2,
            c_stages=2,
            cluster_m=2,
        )

    assert footprint(8) == 227 * 1024
    assert footprint(51) > 227 * 1024


def test_the_grouped_worklist_keeps_its_one_and_two_stage_mailbox() -> None:
    """The one-CTA grouped N,M worklist's staged mailbox runs the one and two
    stages its runtime tests cover: four are refused, and the search's repair
    drops them."""
    with cpu_codegen():
        split_sizes = torch.tensor(
            (0, 1, 127, 224, 256, 449, 0, 991), dtype=torch.int32
        )
        args = (
            torch.empty((2048, 128), dtype=torch.bfloat16),
            torch.empty((8, 224, 128), dtype=torch.bfloat16),
            split_sizes,
        )
        one_cta = {
            **_selected_config(64, source_m_tile=16).config,
            "tcgen05_cluster_m": 1,
        }
        _device_split_sizes_kernel.reset()
        spec = _device_split_sizes_kernel.bind(args).config_spec
        two = {**one_cta, "tcgen05_sched_stage_count": 2}
        spec.normalize(two, _fix_invalid=False)
        assert two["tcgen05_sched_stage_count"] == 2
        four = {**one_cta, "tcgen05_sched_stage_count": 4}
        with pytest.raises(
            InvalidConfig,
            match="tcgen05_sched_stage_count > 2 is not supported by the grouped N,M",
        ):
            spec.normalize(dict(four), _fix_invalid=False)
        spec.normalize(four, _fix_invalid=True)
        assert "tcgen05_sched_stage_count" not in four


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_matmuls_in_a_loop(
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    first_out: torch.Tensor,
    second_out: torch.Tensor,
) -> None:
    m, k = a.shape
    n = b.shape[1]
    block_k = hl.register_block_size(k)
    for tile_m, tile_n in hl.tile([m, n]):
        for _ in hl.tile(3, block_size=1):
            first = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                first = torch.addmm(first, a[tile_m, tile_k], b[tile_k, tile_n])
            second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                second = torch.addmm(second, c[tile_m, tile_k], b[tile_k, tile_n])
            first_out[tile_m, tile_n] = first
            second_out[tile_m, tile_n] = second


def test_a_loop_that_sets_barriers_up_again_loads_once_per_warp(
    tmp_path: Path,
) -> None:
    """With a branch of one thread around ``mbarrier.inval``, ptxas issued TMA
    loads in a loop over the threads, up to 1.5x slower (``end_pass``)."""
    if cutedsl_compat.nvdisasm_path() is None:
        pytest.skip("nvdisasm is not installed")
    args = (
        torch.empty((256, 128), dtype=torch.bfloat16),
        torch.empty((128, 128), dtype=torch.bfloat16),
        torch.empty((256, 128), dtype=torch.bfloat16),
        torch.empty((256, 128)),
        torch.empty((256, 128)),
    )
    with cute_epilogue.gb300_render_target():
        bound = _two_matmuls_in_a_loop._bind_isolated(args)
        code = bound.to_code(bound.config_spec.default_config())
    source = tmp_path / "loop.py"
    source.write_text(code)
    (cubin,) = cute_offline.offline_cubins(
        source,
        _two_matmuls_in_a_loop.name,
        args,
        target=cute_epilogue.gb300_render_target,
        arch="sm_103a",
        num_sm=152,
    )
    sass = "\n".join(sass_check.instructions(sass_check.disassemble(cubin)))
    assert "SYNCS.CCTL.IV" in sass and "UTMALDG" in sass
    assert "BRA.U.ANY" not in sass
