"""CPU checks of the operand L2 prefetches ahead of the dependent-launch wait.

A one-tile CTA whose A and B rows hold at most
``TCGEN05_OPERAND_L2_PREFETCH_MAX_LINES`` 128-byte lines (a one-CTA tile up to
``tcgen05_one_cta_l2_prefetch_max_lines``) prefetches them into L2 from its
A/B-load warps before ``griddepcontrol_wait``, K-major rows shared by several
tiles split among them (``cute_mma._build_operand_l2_prefetch``), or, beside a
clustered kernel's hoisted one-shot TMA-load role, from its last epilogue warp
behind the tensor-memory allocation barrier and only while the launch's
dependency is pending (``tcgen05_side_l2_prefetch_warp``), and a flat
one-CTA kernel's
epilogue warps prefetch its CTA's footprint there
(``cute_mma._build_flat_operand_l2_prefetch``). A grid of larger footprints
that leaves at least ``TCGEN05_PDL_L2_WARMUP_CTAS`` SMs idle, in its one wave
or in the previous call's last wave, has its first CTAs warm the first
k-blocks of every A and B row instead (``cute_mma._build_pdl_l2_warmup``).
A grid of 2x2 clusters of at most one CTA per SM takes both as the pair grid
does. A grid of whole tiles, at most two per CTA, whose CTAs each fill more
than half an SM and mostly start late has each CTA bulk-prefetch the head of
its first tile's K loop instead (``tcgen05_tma_l2_prefetch_kblocks``,
``cute_mma._build_tma_l2_prefetch``). Checked on the GB300 target (whose CPU
model counts 148 SMs for the grid).
"""

from __future__ import annotations

import ast
import functools
import types
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.ast_extension import statement_from_string
from helion._compiler.cute.cute_mma import _build_tma_l2_prefetch
from helion._compiler.cute.cute_mma import _gate_l2_prefetch_batches
from helion._compiler.cute.cute_mma import _InitialPrefetchTmaArgs
from helion._compiler.cute.cute_mma import _tcgen05_pdl_l2_warmup_kblocks
from helion._compiler.cute.tcgen05_constants import tcgen05_last_wave_idle_sms
from helion._compiler.cute.tcgen05_constants import tcgen05_tma_l2_prefetch_kblocks
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_bmm_into
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import transposed_bmm_args
from helion._testing.cute_dense_tcgen05 import without_product_tile_default
import helion.language as hl
from helion.runtime.cute.host_wrappers.context import HostWrapperContext
from helion.runtime.cute.host_wrappers.tcgen05 import emit_d_tma
from helion.runtime.cute.launch_descriptor import wrapper_plan_bakes_tensor_shapes

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@functools.cache
@without_product_tile_default()
def _default_code(m: int, n: int, k: int, **overrides: object) -> str:
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(bf16_mm_args(m, n, k))
        values = {**bound.config_spec.default_config().config, **overrides}
        return bound.to_code(helion.Config(**values))


_PENDING = "not cute.arch.mbarrier_test_wait(tcgen05_l2_warm_release, cutlass.Int32(0))"


def _side_prefetch_block(code: str) -> str:
    """The block in which an epilogue warp issues the operand prefetch of a
    hoisted one-shot kernel: from its ``if`` to the last line under it."""
    lines = code.splitlines()
    params = next(
        index
        for index, line in enumerate(lines)
        if "_l2_pf_tile_sched_params = " in line
    )
    # the warp, then the test that the dependency is pending
    assert lines[params - 2].startswith("    if "), lines[params - 2]
    assert lines[params - 1] == f"        if {_PENDING}:", lines[params - 1]
    end = next(
        index
        for index in range(params, len(lines))
        if not lines[index].startswith("        ")
    )
    return "\n".join(lines[params - 2 : end])


def test_a_small_one_tile_footprint_lands_in_l2_before_the_wait() -> None:
    # bf16 1500x384x384 on 72 pairs of 128x64: each CTA's 64 A rows and 32 B
    # rows hold 6 lines each (576 in all), prefetched by the TMA-load warp
    # ahead of its dependent-launch wait, each shared row's lines split among
    # the tiles that read it.
    code = _default_code(1500, 384, 384)
    pf = code.index("tcgen05_l2_pf_rank = ")
    wait = code.index("cute.arch.griddepcontrol_wait()", pf)
    assert (
        code.index(
            "tcgen05_ab_pipeline.producer_acquire(",
            code.index("tcgen05_tma_initial_full_tile = "),
        )
        < pf
    )
    block = code[pf:wait]
    assert "for tcgen05_l2_pf_i in cutlass.range_constexpr(2):" in block
    assert (
        "tcgen05_l2_pf_index = tile_offset_0 + tcgen05_l2_pf_rank * cutlass.Int32(64)"
        " + tcgen05_l2_pf_row"
    ) in block
    # (each row at the operand's own row stride: A's stride[0], B's
    # stride[1] for its K-major [K, N])
    assert (
        "cute.arch.prefetch((a.iterator + tcgen05_l2_pf_index * "
        "cutlass.Int64(a.layout.stride[0]) + cutlass.Int32(64) * "
        "tcgen05_l2_pf_k).llvm_ptr, cache_level='L2')"
    ) in block
    assert (
        "b.iterator + tcgen05_l2_pf_index_1 * cutlass.Int64(b.layout.stride[1])"
    ) in block
    # A's rows are read by the 6 tiles along N, B's by the 12 along M: each
    # tile prefetches one of a row's 6 lines, its index along the sharing
    # axis mod 6.
    assert (
        "tcgen05_l2_pf_line = _helion_tc_pro.mod_nonneg("
        "_helion_tc_pro.floordiv_nonneg(tile_offset_1, 64), 6)"
    ) in block
    assert "for tcgen05_l2_pf_r in cutlass.range_constexpr(1):" in block
    assert (
        "tcgen05_l2_pf_k = tcgen05_l2_pf_line + cutlass.Int32(6) * "
        "cutlass.Int32(tcgen05_l2_pf_r)"
    ) in block
    assert (
        "tcgen05_l2_pf_line_1 = _helion_tc_pro.mod_nonneg("
        "_helion_tc_pro.floordiv_nonneg(tile_offset_0, 128), 6)"
    ) in block
    # Two A/B-load warps share the rows (64 lanes).
    two = _default_code(1500, 384, 384, tcgen05_warp_spec_ab_load_warps=2)
    assert (
        "tcgen05_l2_pf_lane = cute.arch.lane_idx() + cutlass.Int32(32) * "
        "tcgen05_ab_load_rank"
    ) in two
    assert "for tcgen05_l2_pf_i in cutlass.range_constexpr(1):" in two


def test_fewer_sharers_than_lines_take_turns_over_a_row() -> None:
    # bf16 1500x256x384 on 48 pairs of 128x64: A's rows (6 lines) are read by
    # the 4 tiles along N, so a tile takes two turns, lines t and t + 4 of
    # its index t, and the last tiles' second turn falls past the row.  B's
    # rows have 12 readers for their 6 lines: one turn.
    code = _default_code(1500, 256, 384)
    pf = code.index("tcgen05_l2_pf_rank = ")
    block = code[pf : code.index("cute.arch.griddepcontrol_wait()", pf)]
    assert (
        "tcgen05_l2_pf_line = _helion_tc_pro.mod_nonneg("
        "_helion_tc_pro.floordiv_nonneg(tile_offset_1, 64), 4)"
    ) in block
    assert "for tcgen05_l2_pf_r in cutlass.range_constexpr(2):" in block
    assert (
        "tcgen05_l2_pf_k = tcgen05_l2_pf_line + cutlass.Int32(4) * "
        "cutlass.Int32(tcgen05_l2_pf_r)\n"
        "                            if tcgen05_l2_pf_k < cutlass.Int32(6):\n"
        "                                cute.arch.prefetch((a.iterator"
    ) in block
    assert "for tcgen05_l2_pf_r_1 in cutlass.range_constexpr(1):" in block
    assert "if tcgen05_l2_pf_k_1 < " not in block


def test_a_prefetching_one_tile_kernel_keeps_the_prefix_join() -> None:
    # 1500x384x384 (an M edge keeps it off the one-shot form) prefetches its
    # operands ahead of the dependent-launch wait, so its TMA-load role stays
    # behind the prefix's cluster join; 1500x384x1536 (2304 lines per CTA,
    # past the prefetch window) hoists the role and joins at its first tile
    # (``tcgen05_hoist_persistent_tma_role``).
    guarded_join = (
        "if tcgen05_ab_producer_state.count == cutlass.Int32(0):\n"
        "                cutlass.pipeline.pipeline_init_wait("
    )
    prefetching = _default_code(1500, 384, 384)
    assert "tcgen05_l2_pf_" in prefetching
    assert guarded_join not in prefetching
    assert "\n    cutlass.pipeline.pipeline_init_wait(" in prefetching
    hoisted = _default_code(1500, 384, 1536)
    assert "tcgen05_l2_pf_" not in hoisted
    assert guarded_join in hoisted
    assert "\n    cutlass.pipeline.pipeline_init_wait(" not in hoisted


def test_a_hoisted_one_shot_role_leaves_the_prefetch_to_an_epilogue_warp() -> None:
    # bf16 2048x256x512 on 64 full pair tiles of 128x64 (one tile per CTA, no
    # edge: the one-shot kernel, whose TMA-load role block sits right behind
    # the cluster's init arrive). Its TMA-load warp (5) goes from its init
    # wait and first acquire straight to the dependent-launch wait and its
    # loads, and arrives on the release barrier behind its first stage's
    # loads. The last of the four epilogue warps (3) initializes that
    # barrier, and behind the tensor-memory allocation barrier it binds the
    # CTA's tile under names of its own and issues the prefetch, the block
    # and each batch of lines only while the barrier is pending.
    code = _default_code(2048, 256, 512)
    arrive = code.index("cutlass.pipeline.pipeline_init_arrive(")
    warp = (
        "    if cute.arch.make_warp_uniform(cute.arch.warp_idx()) == "
        "cutlass.Int32({}):\n"
    )
    role = code.index(warp.format(5), arrive)
    block = _side_prefetch_block(code)
    side = code.index(block)
    # the barrier: allocated and initialized by the prefetching warp ahead of
    # the cluster's rendezvous (warp 0's init chain is the longest)
    init = (
        "    tcgen05_l2_warm_release = cute.arch.alloc_smem(cutlass.Int64, 1)\n"
        "    if tcgen05_warp_idx == cutlass.Int32(3):\n"
        "        with cute.arch.elect_one():\n"
        "            cute.arch.mbarrier_init(tcgen05_l2_warm_release, 1)\n"
    )
    assert code.index(init) < arrive
    # the TMA-load role: no prefetch; the wait, the first stage's loads, the
    # arrive (no producer count: the stage has advanced it), the second stage
    alloc_wait = code.index("tcgen05_tmem_allocator.wait_for_alloc()")
    assert role < alloc_wait < side
    role_block = code[role:alloc_wait]
    assert "cute.arch.prefetch(" not in role_block
    wait = role_block.index("cute.arch.griddepcontrol_wait()")
    first_stage = role_block.index("cute.copy(tma_atom_a, ", wait)
    release = role_block.index(
        "        if tcgen05_tma_warp:\n"
        "            with cute.arch.elect_one():\n"
        "                cute.arch.mbarrier_arrive(tcgen05_l2_warm_release)\n"
    )
    assert first_stage < release < role_block.index("cute.copy(tma_atom_a, ", release)
    assert code.count("cute.arch.mbarrier_arrive(tcgen05_l2_warm_release)") == 1
    # the block: behind the allocation barrier, ahead of the pointer retrieval
    assert side < code.index("tcgen05_tmem_allocator.retrieve_ptr(")
    assert block.startswith(warp.format(3) + f"        if {_PENDING}:\n")
    assert "cute.arch.griddepcontrol_wait()" not in block
    # the warp's own scheduler and tile: the role's parameters, renamed
    # coordinates (it binds the tile's offsets again in its epilogue role)
    for line in (
        "_l2_pf_tile_sched = cutlass.utils.StaticPersistentTileScheduler.create(",
        "_l2_pf_work_tile = ",
        "virtual_pid_l2_pf = ",
        "tile_offset_0_l2_pf = pid_0_l2_pf * _BLOCK_SIZE_0",
        "tile_offset_1_l2_pf = pid_1_l2_pf * _BLOCK_SIZE_1",
        (
            "tcgen05_l2_pf_index = tile_offset_0_l2_pf + tcgen05_l2_pf_rank * "
            "cutlass.Int32(64) + tcgen05_l2_pf_row"
        ),
    ):
        assert line in block, line
    assert "tile_offset_0 " not in block and "tile_offset_1 " not in block
    assert code.count("cute.arch.prefetch(") == block.count("cute.arch.prefetch(") == 2
    # the block's test, and one in each operand loop (two iterations of 32
    # A rows, one of the 32 B rows: a test in front of each iteration)
    assert block.count(_PENDING) == 1 + 2
    assert (
        "                for tcgen05_l2_pf_i in cutlass.range_constexpr(2):\n"
        f"                    if {_PENDING}:\n"
    ) in block
    assert code.count(_PENDING) == block.count(_PENDING)
    # An M edge keeps 1500x384x384 off the one-shot form (no hoisted role):
    # its TMA-load warp keeps the prefetch ahead of its wait
    # (``test_a_small_one_tile_footprint_lands_in_l2_before_the_wait``).
    edge = _default_code(1500, 384, 384)
    assert "_l2_pf_tile_sched_params" not in edge
    assert "tcgen05_l2_warm_release" not in edge


def test_the_batches_of_a_prefetch_loop_stand_behind_the_release_test() -> None:
    # (``_gate_l2_prefetch_batches``.) A loop of at most
    # ``TCGEN05_SIDE_L2_PREFETCH_BATCHES`` (4) iterations tests in front of
    # each; a longer one issues its iterations in four batches (16: four of
    # four; 10: three of three and one), each behind a test. The loops
    # inside a batch stay as they were.
    names = iter(("batch_a", "batch_b"))
    gated = _gate_l2_prefetch_batches(
        statement_from_string(
            "if True:\n"
            "    lane = cute.arch.lane_idx()\n"
            "    for i in cutlass.range_constexpr(2):\n"
            "        for k in cutlass.range_constexpr(8):\n"
            "            f(i, k)\n"
            "    if True:\n"
            "        for j in cutlass.range_constexpr(16):\n"
            "            g(j)\n"
            "    for m in cutlass.range_constexpr(10):\n"
            "        h(m)"
        ),
        release="release",
        names=lambda name: next(names),
    )
    pending = "not cute.arch.mbarrier_test_wait(release, cutlass.Int32(0))"
    assert ast.unparse(gated) == (
        "if True:\n"
        "    lane = cute.arch.lane_idx()\n"
        "    for i in cutlass.range_constexpr(2):\n"
        f"        if {pending}:\n"
        "            for k in cutlass.range_constexpr(8):\n"
        "                f(i, k)\n"
        "    if True:\n"
        "        for batch_a in cutlass.range_constexpr(4):\n"
        f"            if {pending}:\n"
        "                for j in cutlass.range_constexpr(batch_a * 4, min(16, batch_a * 4 + 4)):\n"
        "                    g(j)\n"
        "    for batch_b in cutlass.range_constexpr(4):\n"
        f"        if {pending}:\n"
        "            for m in cutlass.range_constexpr(batch_b * 3, min(10, batch_b * 3 + 3)):\n"
        "                h(m)"
    )


@pytest.mark.parametrize(
    "shape",
    (
        # 128 rows of 16 lines per CTA (2048): past the budget
        (1000, 1024, 1024),
        # a K loop longer than the prefetch window (1000x512x2880)
        (1000, 512, 2880),
        # 256 tiles of 256x256 on 76 SM pairs: CTAs walk several tiles
        (4096, 4096, 256),
    ),
)
def test_a_large_footprint_or_a_looping_grid_prefetches_no_tile(shape) -> None:
    # (1000x1024x1024 warms the grid's first k-blocks from idle SMs instead:
    # _build_pdl_l2_warmup)
    code = _default_code(*shape, tcgen05_flat_role_coordinates=False)
    assert "tcgen05_l2_pf_" not in code


def test_a_padded_operand_prefetches_its_own_rows() -> None:
    # A K-major operand whose rows are padded (a[:, :384] of a 1500x512
    # tensor, b likewise) keeps its row stride: with K in its place the
    # prefetch would pull other rows and the padding.
    a = torch.randn((1500, 512), dtype=torch.bfloat16)[:, :384]
    b = torch.randn((384, 512), dtype=torch.bfloat16)[:, :384].T
    out = torch.empty((1500, 384), dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated((a, b, out))
        code = bound.to_code(bound.config_spec.default_config())
    assert "tcgen05_l2_pf_index * cutlass.Int64(a.layout.stride[0])" in code
    assert "tcgen05_l2_pf_index_1 * cutlass.Int64(b.layout.stride[1])" in code


# The 128x128 CTA pair, two AB stages: the full-effort pick of bf16
# 1000x768x128 with an M-major A.
PAIR_128x128 = {
    "block_sizes": [128, 128, 64],
    "tcgen05_cluster_m": 2,
    "tcgen05_cta_group": "two",
    "pid_type": "persistent_interleaved",
    "tcgen05_ab_stages": 2,
}


@without_product_tile_default()
def _code(
    m: int, n: int, k: int, *, lhs_k_major: bool, rhs_k_major: bool, **overrides
) -> str:
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated(
            bf16_mm_args(m, n, k, lhs_k_major=lhs_k_major, rhs_k_major=rhs_k_major)
        )
        values = {**bound.config_spec.default_config().config, **overrides}
        return bound.to_code(helion.Config(**values))


def test_a_one_cta_tile_prefetches_its_own_rows() -> None:
    # The persistent one-CTA pipeline takes the prefetch as the pair does,
    # each CTA its whole tile's rows (rank 0): bf16 1536x384x256 on 72 one-CTA
    # tiles of 128x64, whose 128 A rows and 64 B rows hold four lines each
    # (768 in all), between the TMA-load warp's first acquire and its
    # dependent-launch wait. (No cluster: the TMA-load warp keeps the
    # prefetch on the one-shot kernel too, ``tcgen05_side_l2_prefetch_warp``.)
    code = _code(
        1536,
        384,
        256,
        lhs_k_major=True,
        rhs_k_major=True,
        block_sizes=[128, 64, 64],
        tcgen05_cluster_m=1,
        tcgen05_cta_group="auto",
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
    )
    assert "CtaGroup.ONE" in code
    assert "_l2_pf_tile_sched_params" not in code
    pf = code.index("tcgen05_l2_pf_rank = cutlass.Int32(0)")
    wait = code.index("cute.arch.griddepcontrol_wait()", pf)
    assert (
        code.index(
            "tcgen05_ab_pipeline.producer_acquire(",
            code.index("tcgen05_tma_initial_full_tile = "),
        )
        < pf
    )
    block = code[pf:wait]
    assert block.count("cute.arch.prefetch(") == 2
    assert "for tcgen05_l2_pf_i in cutlass.range_constexpr(4):" in block
    assert (
        "tcgen05_l2_pf_index = tile_offset_0 + tcgen05_l2_pf_rank * cutlass.Int32(128)"
        " + tcgen05_l2_pf_row"
    ) in block
    # (a row's 4 lines in turn by the tiles reading it: A's by the 6 along N,
    # lines 0 and 1 by two of them, B's by the 12 along M)
    assert (
        "tcgen05_l2_pf_line = _helion_tc_pro.mod_nonneg("
        "_helion_tc_pro.floordiv_nonneg(tile_offset_1, 64), 4)"
    ) in block
    assert "for tcgen05_l2_pf_r in cutlass.range_constexpr(1):" in block
    assert "for tcgen05_l2_pf_i_1 in cutlass.range_constexpr(2):" in block


def test_a_swizzle_that_pads_the_schedule_takes_no_one_tile_prefetch() -> None:
    # 1500x384x384 on 72 pairs of 128x64 at swizzle 4: the scheduler rounds
    # its 6 N clusters up to 8, so its 96 slots go round the 72 clusters and
    # 12 of them run two tiles.  None prefetches (a second tile would, after
    # the dependency resolved), and the TMA-load role joins at its first tile
    # as on a multi-tile grid.  Swizzle 2 divides the 6 clusters: one tile per
    # CTA, prefetched.
    guarded_join = "if tcgen05_ab_producer_state.count == cutlass.Int32(0):"
    padded = _default_code(1500, 384, 384, tcgen05_l2_swizzle_size=4)
    assert "swizzle_size=4" in padded
    assert "tcgen05_l2_pf_" not in padded
    assert guarded_join in padded
    unpadded = _default_code(1500, 384, 384, tcgen05_l2_swizzle_size=2)
    assert "swizzle_size=2" in unpadded
    assert "tcgen05_l2_pf_" in unpadded
    assert guarded_join not in unpadded
    # A one-CTA kernel with a CTA for each tile runs no schedule that a swizzle
    # could pad: 1536x400x256 on 84 tiles of 128x64 (an N edge).
    one_shot = _code(
        1536,
        400,
        256,
        lhs_k_major=True,
        rhs_k_major=True,
        block_sizes=[128, 64, 64],
        loop_orders=[[1, 0]],
        tcgen05_cluster_m=1,
        tcgen05_cta_group="auto",
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        cute_pdl=True,
        tcgen05_l2_swizzle_size=4,
    )
    assert "swizzle_size=4" not in one_shot
    assert "is_valid_tile" not in one_shot
    assert "tcgen05_l2_pf_" in one_shot


def test_an_mn_major_footprint_is_prefetched_along_k() -> None:
    # bf16 1000x768x128, A M-major (x.T of a weight gradient) and B N-major,
    # on 48 pairs of 128x128: each CTA's 64 A rows of every K column
    # (2000-byte columns: two lines) and 64 B columns of every K row
    # (1536-byte rows: one line), 384 lines in all, between the TMA-load
    # warp's first acquire and its dependent-launch wait.
    code = _code(1000, 768, 128, lhs_k_major=False, rhs_k_major=False, **PAIR_128x128)
    pf = code.index("tcgen05_l2_pf_rank = ")
    wait = code.index("cute.arch.griddepcontrol_wait()", pf)
    assert (
        code.index(
            "tcgen05_ab_pipeline.producer_acquire(",
            code.index("tcgen05_tma_initial_full_tile = "),
        )
        < pf
    )
    block = code[pf:wait]
    assert block.count("cute.arch.prefetch(") == 3
    assert (
        "tcgen05_l2_pf_base = tile_offset_0 + tcgen05_l2_pf_rank * cutlass.Int32(64)"
    ) in block
    # The segment's last row, clamped to the last row of A.
    assert "tcgen05_l2_pf_point0 = tcgen05_l2_pf_base + cutlass.Int32(63)" in block
    assert "tcgen05_l2_pf_point0 = cutlass.Int32(999)" in block
    assert "for tcgen05_l2_pf_i in cutlass.range_constexpr(4):" in block
    # A K index steps the operand's own K stride.
    assert (
        "cute.arch.prefetch((a.iterator + tcgen05_l2_pf_k * "
        "cutlass.Int64(a.layout.stride[1]) + tcgen05_l2_pf_point0).llvm_ptr, "
        "cache_level='L2')"
    ) in block
    assert (
        "cute.arch.prefetch((b.iterator + tcgen05_l2_pf_k_1 * "
        "cutlass.Int64(b.layout.stride[0]) + tcgen05_l2_pf_base_1).llvm_ptr, "
        "cache_level='L2')"
    ) in block
    # Two A/B-load warps share the K indices (64 lanes).
    two = _code(
        1000,
        768,
        128,
        lhs_k_major=False,
        rhs_k_major=False,
        **PAIR_128x128,
        tcgen05_warp_spec_ab_load_warps=2,
    )
    assert (
        "tcgen05_l2_pf_lane = cute.arch.lane_idx() + cutlass.Int32(32) * "
        "tcgen05_ab_load_rank"
    ) in two
    assert "for tcgen05_l2_pf_i in cutlass.range_constexpr(2):" in two


CLUSTER_2X2_256x64 = {
    "block_sizes": [256, 64, 64],
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 2,
    "pid_type": "persistent_interleaved",
    "tcgen05_ab_stages": 2,
    "tcgen05_flat_role_coordinates": False,
}


def test_a_one_wave_2x2_cluster_prefetches_its_pairs_tiles() -> None:
    # bf16 1000x768x128 (A M-major, B N-major) on 256x64 tiles in 2x2
    # clusters: 24 clusters, 96 CTAs, one tile each.  Each pair prefetches its
    # own tile's rows as a pair alone does: its CTA's 128 A rows of every K
    # column (rank in the pair = cluster rank & 1) and 32 B columns.
    code = _code(
        1000, 768, 128, lhs_k_major=False, rhs_k_major=False, **CLUSTER_2X2_256x64
    )
    assert "_helion_cute_cluster_shape = (2, 2, 1)" in code
    pf = code.index("tcgen05_l2_pf_rank = ")
    block = code[pf : code.index("cute.arch.griddepcontrol_wait()", pf)]
    assert (
        "tcgen05_l2_pf_rank = cute.arch.make_warp_uniform("
        "cute.arch.block_idx_in_cluster()) & cutlass.Int32(1)"
    ) in block
    assert (
        "tcgen05_l2_pf_base = tile_offset_0 + tcgen05_l2_pf_rank * cutlass.Int32(128)"
    ) in block
    assert (
        "tcgen05_l2_pf_base_1 = tile_offset_1 + tcgen05_l2_pf_rank * cutlass.Int32(32)"
    ) in block
    # A grid of more 2x2 tiles than SMs runs its pairs over several tiles: no
    # one-tile prefetch.
    many = _code(
        8192, 4096, 128, lhs_k_major=False, rhs_k_major=False, **CLUSTER_2X2_256x64
    )
    assert "tcgen05_l2_pf_" not in many


def test_a_hoisted_2x2_cluster_leaves_the_prefetch_to_an_epilogue_warp() -> None:
    # bf16 1024x512x512 (A K-major, B N-major) on eight full 2x2 clusters of
    # 256x64 tiles: one tile per CTA and no edge, so the one-shot kernel,
    # whose last epilogue warp takes the prefetch as a pair's does
    # (``test_a_hoisted_one_shot_role_leaves_the_prefetch_to_an_epilogue_warp``).
    # Its block binds the cluster's tile and both ranks under names of its
    # own: the CTA's rank in its pair and the pair's rank in the cluster,
    # which halves the A rows a CTA prefetches.
    code = _code(
        1024, 512, 512, lhs_k_major=True, rhs_k_major=False, **CLUSTER_2X2_256x64
    )
    assert "_helion_cute_cluster_shape = (2, 2, 1)" in code
    block = _side_prefetch_block(code)
    for line in (
        "_l2_pf_tile_sched = cutlass.utils.StaticPersistentTileScheduler.create(",
        "_l2_pf_work_tile = ",
        "virtual_pid_l2_pf = ",
        "tile_offset_0_l2_pf = pid_0_l2_pf * _BLOCK_SIZE_0",
        "tile_offset_1_l2_pf = pid_1_l2_pf * _BLOCK_SIZE_1",
        (
            "tcgen05_l2_pf_rank = cute.arch.make_warp_uniform("
            "cute.arch.block_idx_in_cluster()) & cutlass.Int32(1)"
        ),
        (
            "tcgen05_l2_pf_rank_n = cute.arch.make_warp_uniform("
            "cute.arch.block_idx_in_cluster()) >> cutlass.Int32(1) & cutlass.Int32(1)"
        ),
        # A: the CTA's 64 rows of its pair's 128, at the pair's half
        (
            "tcgen05_l2_pf_index = tile_offset_0_l2_pf + tcgen05_l2_pf_rank * "
            "cutlass.Int32(128) + tcgen05_l2_pf_rank_n * cutlass.Int32(64) + "
            "tcgen05_l2_pf_row"
        ),
        # B: one line per K index at the CTA's 32 columns
        (
            "tcgen05_l2_pf_point = tile_offset_1_l2_pf + tcgen05_l2_pf_rank * "
            "cutlass.Int32(32) + cutlass.Int32(0)"
        ),
    ):
        assert line in block, line
    assert "tile_offset_0 " not in block and "tile_offset_1 " not in block
    # every prefetch of the kernel: 8 lines a row of A, one of B per K index
    assert code.count("cute.arch.prefetch(") == block.count("cute.arch.prefetch(")
    assert block.count("cute.arch.prefetch(") == 8 + 1
    # the block's test, and one in each operand loop (A's two iterations,
    # B's sixteen in four batches)
    assert block.count(_PENDING) == 1 + 2
    assert "for tcgen05_l2_pf_batch in cutlass.range_constexpr(4):" in block
    assert code.count(_PENDING) == block.count(_PENDING)
    assert code.count("cute.arch.mbarrier_arrive(tcgen05_l2_warm_release)") == 1


def test_a_one_wave_2x2_cluster_warms_like_a_pair() -> None:
    # bf16 4096x1024x1024 (K-major) on 256x256 tiles in 2x2 clusters: 64
    # tiles, 128 CTAs, leave 20 of the target's SMs idle; the grid's first
    # eight CTAs (two clusters) warm the first k-blocks of every row, as the
    # 2x1 pair grid's do.
    tile = {
        "block_sizes": [256, 256, 64],
        "tcgen05_cluster_m": 2,
        "pid_type": "persistent_interleaved",
        "tcgen05_ab_stages": 6,
        "tcgen05_flat_role_coordinates": False,
    }
    two_by_two = _code(
        4096,
        1024,
        1024,
        lhs_k_major=True,
        rhs_k_major=True,
        **tile,
        tcgen05_cluster_n=2,
    )
    pair = _code(4096, 1024, 1024, lhs_k_major=True, rhs_k_major=True, **tile)
    for code in (two_by_two, pair):
        assert "if tcgen05_l2_warm_cta < cutlass.Int32(8):" in code
        assert "for tcgen05_l2_warm_line in cutlass.range_constexpr(6):" in code
    assert "_helion_cute_cluster_shape = (2, 2, 1)" in two_by_two
    # The one-wave gate counts SMs, not co-resident clusters: 34 clusters
    # (bf16 4352x1024x1024, 136 CTAs) warm too, though a B200 co-schedules 33
    # four-CTA clusters. The surplus cluster runs as a later wave, and the
    # next call's first clusters start on the SMs it leaves idle.
    band = _code(
        4352,
        1024,
        1024,
        lhs_k_major=True,
        rhs_k_major=True,
        **tile,
        tcgen05_cluster_n=2,
    )
    assert "_helion_cute_cluster_shape = (2, 2, 1)" in band
    assert "for tcgen05_l2_warm_line in cutlass.range_constexpr(6):" in band
    # Several waves (bf16 1000x9216x2304: 144 tiles, 288 CTAs): the pair grid
    # warms from the SMs its last wave leaves idle (its M edge keeps it from
    # the TMA prefetch of whole-tile grids), the 2x2 grid, whose last wave is
    # not the pair grid's, does not.
    two_by_two = _code(
        1000,
        9216,
        2304,
        lhs_k_major=True,
        rhs_k_major=True,
        **tile,
        tcgen05_cluster_n=2,
    )
    pair = _code(1000, 9216, 2304, lhs_k_major=True, rhs_k_major=True, **tile)
    assert "tcgen05_l2_warm_line" in pair
    assert "cute.prefetch(" not in pair
    assert "_helion_cute_cluster_shape = (2, 2, 1)" in two_by_two
    assert "tcgen05_l2_warm_" not in two_by_two


def test_line_aligned_mn_major_columns_prefetch_one_line_each() -> None:
    # 1024-row A: 2048-byte columns, so each CTA's 64 rows are one line.
    code = _code(1024, 768, 128, lhs_k_major=False, rhs_k_major=False, **PAIR_128x128)
    assert code.count("cute.arch.prefetch(") == 2
    assert "tcgen05_l2_pf_point0" not in code


@pytest.mark.parametrize(
    ("shape", "majors", "overrides"),
    (
        # 64 A rows and 32 B columns per CTA over 2048 K indices: past the
        # window
        ((768, 768, 2048), (False, False), {}),
        # 1024 tiles of 256x256 on 76 SM pairs: CTAs walk several tiles
        ((4096, 4096, 128), (False, False), {}),
        # mixed majors past the window: the 128x128 pair over 2048 K indices,
        # each CTA's 64 K-major A rows of 32 lines and 64 N-major B columns of
        # one line per K index (6144 lines)
        ((1000, 768, 2048), (True, False), PAIR_128x128),
    ),
)
def test_an_mn_major_footprint_past_the_window_prefetches_nothing(
    shape, majors, overrides
) -> None:
    lhs_k_major, rhs_k_major = majors
    code = _code(*shape, lhs_k_major=lhs_k_major, rhs_k_major=rhs_k_major, **overrides)
    assert "cute.arch.prefetch(" not in code


# The 128x64 CTA pair over 128-deep k-blocks: the full-effort pick of
# helion.inductor's transposed bf16 256x1024x512 with b stored [K, N].
PAIR_128x64 = {
    "block_sizes": [128, 64, 128],
    "tcgen05_cluster_m": 2,
    "tcgen05_cta_group": "two",
    "pid_type": "persistent_blocked",
    "tcgen05_ab_stages": 4,
}


def test_a_mixed_major_pair_prefetches_its_ctas_half_of_the_tile() -> None:
    # helion.inductor's transposed bf16 256x1024x512 with b stored [K, N]
    # (out.T = b.T @ a.T: b.T an M-major A of 1024 rows, a.T a K-major B of
    # 256 rows) on 32 pairs of 128x64: each CTA prefetches its own half of
    # the pair tile, its 64 A rows of every K column (128 bytes: one line)
    # and its 32 B rows of 1024 bytes (8 lines), 768 lines in all, at its
    # rank in the pair. GB300, CUDA graphs over cold inputs, of cuBLAS:
    # 0.934 / 0.950 without, 1.111 / 1.108 with (its RC twin's K-major pair,
    # which took the prefetch already, 1.10-1.12).
    code = _code(1024, 256, 512, lhs_k_major=False, rhs_k_major=True, **PAIR_128x64)
    # (32 full pair tiles: the one-shot kernel, the prefetch on its last
    # epilogue warp)
    block = _side_prefetch_block(code)
    assert (
        "tcgen05_l2_pf_rank = cute.arch.make_warp_uniform("
        "cute.arch.block_idx_in_cluster()) & cutlass.Int32(1)"
    ) in block
    # A: one line per K index at the CTA's 64-row half of the pair's M tile
    assert (
        "tcgen05_l2_pf_point = tile_offset_0_l2_pf + tcgen05_l2_pf_rank * "
        "cutlass.Int32(64) + cutlass.Int32(0)"
    ) in block
    # (the 16 K iterations in four batches, each behind the release test)
    assert (
        "for tcgen05_l2_pf_i in cutlass.range_constexpr("
        "tcgen05_l2_pf_batch * 4, min(16, tcgen05_l2_pf_batch * 4 + 4)):"
    ) in block
    assert block.count(_PENDING) == 1 + 2
    # B: the CTA's 32 rows of the pair's 64-row N tile, eight lines each
    assert (
        "tcgen05_l2_pf_index = tile_offset_1_l2_pf + tcgen05_l2_pf_rank * "
        "cutlass.Int32(32) + tcgen05_l2_pf_row"
    ) in block
    assert block.count("cute.arch.prefetch(") == 1 + 8
    # As written (a K-major A, an N-major B: 1000x768x128 on 48 pairs of
    # 128x128), a CTA's 64 B columns are one line per K index too.
    written = _code(1000, 768, 128, lhs_k_major=True, rhs_k_major=False, **PAIR_128x128)
    assert "tcgen05_l2_pf_rank * cutlass.Int32(64)" in written
    assert written.count("cute.arch.prefetch(") == 2 + 1
    # A 64-wide pair's CTA takes up to 2048 lines on any one-tile grid (a wider
    # pair's the pair window: the next test): the transposed bf16
    # 128x4096x1000 on 64 pairs of 128x64 (128 CTAs) prefetches its 64 A
    # rows over 1000 K indices and its 32 B rows of 2000 bytes (17 lines with
    # their last element's), 0.91-0.95 -> 1.007 of cuBLAS.
    pair64 = {**PAIR_128x64, "block_sizes": [128, 64, 64], "tcgen05_ab_stages": 14}
    wide = _code(4096, 128, 1000, lhs_k_major=False, rhs_k_major=True, **pair64)
    assert "tcgen05_l2_pf_rank = " in wide
    # In a 2x2 cluster (A multicast across two pairs) each CTA prefetches half
    # of its A rows, at its pair's rank in the cluster, so the cluster
    # prefetches each A line once (as written bf16 128x4096x1000, of cuBLAS:
    # 1.020 without, 0.909 with every A row, 1.055 with the half): 32 rows of
    # 2000 bytes (16 lines and the last element's) and one B line per K index.
    cluster = _code(
        128,
        4096,
        1000,
        lhs_k_major=True,
        rhs_k_major=False,
        **pair64,
        tcgen05_cluster_n=2,
    )
    assert "cute.make_layout((2, 2, 1))" in cluster
    assert (
        "tcgen05_l2_pf_rank_n = cute.arch.make_warp_uniform("
        "cute.arch.block_idx_in_cluster()) >> cutlass.Int32(1) & cutlass.Int32(1)"
    ) in cluster
    assert (
        "tcgen05_l2_pf_index = tile_offset_0 + tcgen05_l2_pf_rank * "
        "cutlass.Int32(64) + tcgen05_l2_pf_rank_n * cutlass.Int32(32) + "
        "tcgen05_l2_pf_row"
    ) in cluster
    assert cluster.count("cute.arch.prefetch(") == 17 + 1
    # An M-major A in a 2x2 (the transposed product's operands, here over a
    # row-major output; test_cute_tcgen05_pair128_search renders the
    # column-major one) binds its pair's rank in the cluster likewise.
    transposed = _code(
        4096,
        128,
        1000,
        lhs_k_major=False,
        rhs_k_major=True,
        **pair64,
        tcgen05_cluster_n=2,
    )
    assert "cute.make_layout((2, 2, 1))" in transposed
    assert "tcgen05_l2_pf_rank_n * cutlass.Int32(32)" in transposed


def test_a_mixed_major_pair_wider_than_64_prefetches_within_the_pair_window() -> None:
    # helion.inductor's transposed bf16 512x1280x1000 with b stored [K, N] (a's
    # rows 2000 bytes apart) on 60 pairs of 128x96: each CTA's 64 A rows of
    # b.T over 1000 K indices and its 48 B rows of a.T of 17 lines, 1816 in
    # all, past the pair window that a pair wider than 64 keeps: no prefetch
    # (GB300, of cuBLAS, the same config: 0.904 without, 0.822 with). The
    # 128x80 pair's 1680 lines neither (0.910 without, 0.809 with). The
    # 64-wide pair prefetches past the window, and the as-written 128x128
    # pair's 256 lines within it (above).
    pair = {
        **PAIR_128x128,
        "pid_type": "persistent_interleaved",
        "tcgen05_ab_stages": 13,
        "tcgen05_warp_spec_ab_load_warps": 2,
    }
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(512, 1280, 1000, rhs_k_major=False)
        bound = plain_mm_into._bind_isolated((b.T, a.T, out.T))
        default = bound.config_spec.default_config().config
        for tile_n in (96, 80):
            code = bound.to_code(
                helion.Config(**{**default, **pair, "tcgen05_tile_n": tile_n})
            )
            assert f"'cta_tile_shape_mnk': (64, {tile_n}, 64)" in code
            assert "tcgen05_l2_pf_" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_lhs_mm_into(
    x: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    """``x.T @ b`` with the transpose inside the kernel: A is M-major logically
    while the argument ``x`` [K, M] keeps its source-order strides."""
    k, m = x.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, x[inner, rows].T, b[inner, cols])
        out[rows, cols] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_k_major_mm_into(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    """``x.T @ y.T`` with both transposes inside the kernel (the form
    helion.inductor emits for a transposed product): A and B are K-major
    logically while ``x`` [K, M] and ``y`` [N, K] keep their source-order
    strides."""
    k, m = x.shape
    n = y.shape[0]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, x[inner, rows].T, y[cols, inner].T)
        out[rows, cols] = acc.to(out.dtype)


def test_a_k_major_operand_transposed_inside_the_kernel_prefetches_its_rows() -> None:
    # bf16 1500x384x384 on the 128x64 pair (576 lines per CTA, as in
    # test_a_small_one_tile_footprint_lands_in_l2_before_the_wait), read as
    # x[inner, rows].T and y[cols, inner].T: A's rows are x's source dim 1
    # (stride 384) and B's rows y's source dim 0 (stride 384).  The source
    # order's stride[0] / stride[1] are 1: every row would prefetch the first
    # row's lines.
    x = torch.randn((1500, 384), dtype=torch.bfloat16).T
    y = torch.randn((384, 384), dtype=torch.bfloat16)
    out = torch.empty((1500, 384), dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = _transposed_k_major_mm_into._bind_isolated((x, y, out))
        code = bound.to_code(bound.config_spec.default_config())
    assert "tcgen05_l2_pf_index * cutlass.Int64(x.layout.stride[1])" in code
    assert "tcgen05_l2_pf_index_1 * cutlass.Int64(y.layout.stride[0])" in code


def test_an_operand_transposed_inside_the_kernel_prefetches_nothing() -> None:
    # x [128, 1000] row-major read as x[inner, rows].T: the argument's layout
    # strides are in source order (``x.layout.stride[1]`` is 1, not 1000), so
    # the MN-major addressing would step K one element at a time.
    x = torch.randn((128, 1000), dtype=torch.bfloat16)
    b = torch.randn((128, 768), dtype=torch.bfloat16)
    out = torch.empty((1000, 768), dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = _transposed_lhs_mm_into._bind_isolated((x, b, out))
        values = {**bound.config_spec.default_config().config, **PAIR_128x128}
        code = bound.to_code(helion.Config(**values))
    assert "cute.arch.prefetch(" not in code


def test_the_first_ctas_warm_every_rows_first_k_blocks() -> None:
    # bf16 1000x512x1280 on 64 pairs of 128x64 (17 stages): 128 CTAs leave
    # 20 of the target's 148 SMs idle, so the grid's first eight CTAs (in
    # launch order) sit there while the previous call runs. Their epilogue
    # warps prefetch the first 17 k-blocks of all 1000 A rows and 512 B rows
    # (one line per row and k-block; 189 rows per CTA), k-block 0 of every
    # row first, each row at its operand's own row stride.
    code = _default_code(1000, 512, 1280)
    warm = code.index(
        "    if tcgen05_epi_active:\n"
        "        tcgen05_l2_warm_cta = cutlass.Int32(cute.arch.block_idx()[0])"
    )
    # After the TMEM-allocation barrier (the MMA warp's ``wait_for_alloc``
    # never waits for the warming warps), ahead of the epilogue role and its
    # dependent-launch wait.
    assert code.index("tcgen05_tmem_allocator.wait_for_alloc()") < warm
    assert warm < code.index(
        "tcgen05_epi_acc_tmem_ptr = tcgen05_tmem_allocator.retrieve_ptr("
    )
    block = code[warm : code.index("tcgen05_exec_acc_tmem_ptr = ", warm)]
    assert "if tcgen05_l2_warm_cta < cutlass.Int32(8):" in block
    assert (
        "tcgen05_l2_warm_tid = cute.arch.lane_idx() + cutlass.Int32(32) * "
        "tcgen05_warp_idx"
    ) in block
    assert "for tcgen05_l2_warm_line in cutlass.range_constexpr(17):" in block
    # 189 rows over 128 threads: two passes, the second one partial
    assert "for tcgen05_l2_warm_j in cutlass.range_constexpr(2):" in block
    assert (
        "tcgen05_l2_warm_row = tcgen05_l2_warm_cta * cutlass.Int32(189) + "
        "tcgen05_l2_warm_local"
    ) in block
    assert (
        "if tcgen05_l2_warm_local < cutlass.Int32(189) and tcgen05_l2_warm_row "
        "< cutlass.Int32(1000):"
    ) in block
    assert (
        "cute.arch.prefetch((a.iterator + tcgen05_l2_warm_row * "
        "cutlass.Int64(a.layout.stride[0]) + cutlass.Int32(64) * "
        "cutlass.Int32(tcgen05_l2_warm_line)).llvm_ptr, cache_level='L2')"
    ) in block
    assert (
        "b.iterator + (tcgen05_l2_warm_row - cutlass.Int32(1000)) * "
        "cutlass.Int64(b.layout.stride[1])"
    ) in block
    # Each k-block only while the dependency has not released: the TMA-load
    # warp arrives on the release barrier right after its dependent-launch
    # wait (once, at its first tile), so a CTA that starts after the release
    # (no previous kernel still running) warms nothing.
    assert (
        "if not cute.arch.mbarrier_test_wait(tcgen05_l2_warm_release, "
        "cutlass.Int32(0)):"
    ) in block
    init = code.index("cute.arch.mbarrier_init(tcgen05_l2_warm_release, 1)")
    assert init < code.index("cutlass.pipeline.pipeline_init_arrive(")
    tma_wait = code.index("cute.arch.griddepcontrol_wait()")
    arrive = code.index(
        "if tcgen05_ab_producer_state.count == cutlass.Int32(0) and tcgen05_tma_warp:\n"
    )
    # (ahead of the first stage's TMA copies)
    assert (
        tma_wait
        < arrive
        < code.index("cute.arch.mbarrier_arrive(tcgen05_l2_warm_release)")
        < code.index("cute.copy(tma_atom_a")
    )
    assert code.count("cute.arch.mbarrier_arrive(tcgen05_l2_warm_release)") == 1
    # One warm-up per kernel, not per tile.
    assert code.count("tcgen05_l2_warm_cta = ") == 1
    # Two A/B-load warps share the ring producer: the TMA-load warp (one of
    # them) arrives once, right after the shared producer's wait.
    two = _default_code(1000, 512, 1280, tcgen05_warp_spec_ab_load_warps=2)
    assert "tcgen05_ab_load_rank = " in two
    assert two.count("cute.arch.mbarrier_arrive(tcgen05_l2_warm_release)") == 1
    two_wait = two.index("cute.arch.griddepcontrol_wait()")
    assert (
        two_wait
        < two.index(
            "if tcgen05_ab_producer_state.count == cutlass.Int32(0) and tcgen05_tma_warp:\n"
        )
        < two.index("cute.arch.mbarrier_arrive(tcgen05_l2_warm_release)")
    )
    assert "if not cute.arch.mbarrier_test_wait(tcgen05_l2_warm_release" in two


@pytest.mark.parametrize(
    "shape",
    (
        # 144 CTAs leave 4 of the 148 SMs idle: too few warming CTAs
        (1500, 384, 1536),
        # 20 idle SMs and rows of 45 lines over K: a long K loop on a
        # smaller grid
        (1000, 512, 2880),
        # the one-tile prefetch covers each CTA's footprint
        (1500, 384, 384),
        # 4 CTAs: fewer than the warming CTAs, whose row blocks would leave
        # B unwarmed
        (128, 128, 1024),
    ),
)
def test_a_grid_without_idle_sms_or_a_prefetching_one_takes_no_warm_up(
    shape,
) -> None:
    assert "tcgen05_l2_warm_" not in _default_code(*shape)


def test_mn_major_operands_take_no_warm_up() -> None:
    # 1024x512x1024 on 64 pairs of 128x64 (20 idle SMs) warms with K-major
    # operands; with an M-major A and an N-major B (K rows of lines) it gains
    # nothing measurable on GB300 and takes none.
    pair = {
        "block_sizes": [128, 64, 64],
        "tcgen05_cluster_m": 2,
        "tcgen05_cta_group": "two",
        "pid_type": "persistent_interleaved",
    }
    assert "tcgen05_l2_warm_" in _code(
        1024, 512, 1024, lhs_k_major=True, rhs_k_major=True, **pair
    )
    assert "tcgen05_l2_warm_" not in _code(
        1024, 512, 1024, lhs_k_major=False, rhs_k_major=False, **pair
    )
    # (a one-wave grid launches its tiles whatever ``num_sm_multiplier``)
    assert "tcgen05_l2_warm_" in _code(
        1024, 512, 1024, lhs_k_major=True, rhs_k_major=True, num_sm_multiplier=2, **pair
    )


def test_a_k_major_operand_transposed_inside_the_kernel_warms_its_source_rows() -> None:
    # 1000x512x1280 read as x[inner, rows].T and y[cols, inner].T: A's rows
    # are x's source dim 1 and B's rows y's source dim 0 (stride 1280); the
    # source order's stride[0] / stride[1] are 1.
    x = torch.randn((1000, 1280), dtype=torch.bfloat16).T
    y = torch.randn((512, 1280), dtype=torch.bfloat16)
    out = torch.empty((1000, 512), dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = _transposed_k_major_mm_into._bind_isolated((x, y, out))
        code = bound.to_code(bound.config_spec.default_config())
    assert "tcgen05_l2_warm_row * cutlass.Int64(x.layout.stride[1])" in code
    assert (
        "(tcgen05_l2_warm_row - cutlass.Int32(1000)) * cutlass.Int64(y.layout.stride[0])"
    ) in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _merged_heads_mm_into(o: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    """The heads of an attention output times the rows of ``w``, which hold one
    part per head: ``o.transpose(0, 1).flatten(1) @ w.T``."""
    h, m, d = o.shape
    n = w.shape[0]
    h = hl.specialize(h)
    parts = w.view(n, h, d)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for head in hl.grid(h):
            for inner in hl.tile(d):
                acc = torch.addmm(acc, o[head, rows, inner], parts[cols, head, inner].T)
        out[rows, cols] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _one_matrix_mm_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    _, m, k = x.shape
    n = w.shape[0]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, x[0, rows, inner], w[cols, inner].T)
        out[rows, cols] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _head_rows_mm_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    """``x @ w.flatten(0, 1).T`` per head, less the mean of each head."""
    m, k = x.shape
    h, d, _ = w.shape
    for rows, head in hl.tile((m, h), block_size=[None, 1]):
        acc = hl.zeros([rows, d], dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, x[rows, inner], w[head.begin, :, inner].T)
        out[rows, head.begin, :] = (acc - acc.mean(-1)[:, None]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_mean_mm_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.shape
    for rows in hl.tile(m):
        acc = hl.zeros([rows, w.shape[0]], dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, x[rows, inner], w[:, inner].T)
        out[rows, :] = (acc - acc.mean(-1)[:, None]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_slots_mm_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.shape
    n, _, _ = w.shape
    for rows, cols in hl.tile((m, n)):
        first = hl.zeros((rows, cols), dtype=torch.float32)
        second = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            part = x[rows, inner]
            first = torch.addmm(first, part, w[cols, 0, inner].T)
            second = torch.addmm(second, part, w[cols, 1, inner].T)
        out[rows, cols] = (first * torch.sigmoid(second)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _relu_mm_into(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    m, k = x.shape
    n = w.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, x[rows, inner], torch.relu(w[inner, cols]))
        out[rows, cols] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _relu_transposed_mm_into(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = x.shape
    n = w.shape[0]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, x[rows, inner], torch.relu(w[cols, inner]).T)
        out[rows, cols] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_grads_into(dy: torch.Tensor, x: torch.Tensor, out: torch.Tensor) -> None:
    """The rows of K are ``dy[0, 0]``, ``dy[1, 0]``, ..., ``dy[0, 1]``, ..."""
    s, b, n = dy.shape
    b = hl.specialize(b)
    for rows, cols in hl.tile((n, x.size(2))):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for batch in hl.grid(b):
            for inner in hl.tile(s):
                part = x[inner, batch, cols]
                acc = torch.addmm(acc, dy[inner, batch, rows].T, part)
        out[rows, cols] = acc.to(out.dtype)


@without_product_tile_default()
def _prefetches(
    kernel: Callable[..., object], *shapes: tuple[int, ...], seed: int | None = None
) -> str:
    """The prefetches of ``kernel``, their row indices and the turns of the tiles
    that share rows, at its default config or at a seed."""
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(
            tuple(torch.empty(shape, dtype=torch.bfloat16) for shape in shapes)
        )
        spec = bound.config_spec
        code = bound.to_code(
            spec.default_config() if seed is None else spec.compiler_seed_configs[seed]
        )
    return "\n".join(
        line
        for line in code.splitlines()
        if "arch.prefetch((" in line
        or "tcgen05_l2_pf_index" in line
        or "tcgen05_l2_tma_pf_first" in line
    )


def test_a_slice_prefetches_its_own_rows() -> None:
    """The rows of ``o[head, rows, inner]`` step stride 1. With stride 0, that of
    the heads, the prefetch addressed up to 0.5 GB past ``o`` of [12, 2048, 64].
    Times 768 rows it took 119 us on GB300 instead of 4.1."""
    # The first CTAs warm the rows. A head holds one line of each.
    code = _prefetches(_merged_heads_mm_into, (12, 2048, 64), (768, 768), (2048, 768))
    line = "cutlass.Int32(tcgen05_l2_warm_line)"
    for row, rows, heads in (
        ("o.iterator + tcgen05_l2_warm_row", 1, 0),
        ("parts.iterator + (tcgen05_l2_warm_row - cutlass.Int32(2048))", 0, 1),
    ):
        tensor = row.split(".", 1)[0]
        assert (
            f"{row} * cutlass.Int64({tensor}.layout.stride[{rows}]) + "
            f"cutlass.Int64({tensor}.layout.stride[{heads}]) * "
            f"_helion_tc_pro.floordiv_nonneg({line}, 1) + "
            f"cutlass.Int32(64) * _helion_tc_pro.mod_nonneg({line}, 1))"
        ) in code

    # Each tile prefetches its rows. A head holds two lines of each.
    code = _prefetches(_merged_heads_mm_into, (4, 1024, 128), (512, 512), (1024, 512))
    assert (
        "tcgen05_l2_pf_index * cutlass.Int64(o.layout.stride[1]) + "
        "cutlass.Int64(o.layout.stride[0]) * "
        "_helion_tc_pro.floordiv_nonneg(tcgen05_l2_pf_k, 2) + "
        "cutlass.Int32(64) * _helion_tc_pro.mod_nonneg(tcgen05_l2_pf_k, 2))"
    ) in code

    # Lines of 64 values straddle heads of 40.
    assert not _prefetches(_merged_heads_mm_into, (8, 512, 40), (256, 320), (512, 256))

    code = _prefetches(_one_matrix_mm_into, (1, 4096, 1024), (768, 1024), (4096, 768))
    assert "tcgen05_l2_warm_row * cutlass.Int64(x.layout.stride[1])" in code


def test_a_slice_of_w_prefetches_the_rows_of_its_tile() -> None:
    # Head 1 of [8, 128, 256] starts at row 128. The tile offset counts heads.
    shapes = ((512, 256), (8, 128, 256), (512, 8, 128))
    code = _prefetches(_head_rows_mm_into, *shapes, seed=2)
    assert "w.iterator + tcgen05_l2_pf_index_1 * cutlass.Int64(w.layout.stride[1])" in (
        code
    )
    assert (
        "tcgen05_l2_pf_index_1 = tile_offset_1 * cutlass.Int32(128) + "
        "tcgen05_l2_pf_rank * cutlass.Int32(128) + tcgen05_l2_pf_row_1"
    ) in code

    # The 16 tiles that share rows of ``x`` prefetch every fourth k-block each.
    # (With the head's number for the row, all 16 took the same ones.)
    shapes = ((2048, 1024), (16, 64, 1024), (2048, 16, 64))
    code = _prefetches(_head_rows_mm_into, *shapes, seed=1)
    assert (
        "tcgen05_l2_tma_pf_first = _helion_tc_pro.mod_nonneg("
        "_helion_tc_pro.floordiv_nonneg(tile_offset_1 * cutlass.Int32(64), 64), 4)"
    ) in code

    # ``w[:, inner].T`` steps its rows by stride 0, not by that of K.
    code = _prefetches(_row_mean_mm_into, (512, 256), (128, 256), (512, 128), seed=0)
    assert " * cutlass.Int64(w.layout.stride[0]) + cutlass.Int32(64)" in code
    assert "w.layout.stride[1]" not in code

    # ``w[cols, 0, inner].T`` and ``w[cols, 1, inner].T``
    shapes = ((512, 512), (256, 2, 512), (512, 256))
    code = _prefetches(_two_slots_mm_into, *shapes, seed=0)
    assert " * cutlass.Int64(w.layout.stride[0]) + cutlass.Int32(64)" in code
    assert "w.layout.stride[1]" not in code


def test_rows_of_k_in_several_batches_have_no_prefetch() -> None:
    # Row 65 of the product's K is dy[0, 1], and no one stride leads there.
    for shape in ((64, 4, 512), (80, 2, 512)):
        assert not _prefetches(_batched_grads_into, shape, shape, (512, 512), seed=0)


def test_a_computed_operand_prefetches_only_contiguous_rows() -> None:
    # The kernel writes the tile of relu(w) by rows of K, but w is stored by
    # rows of N. Its address stepped N as if it were K.
    shapes = ((512, 512), (512, 512), (512, 512))
    assert not _prefetches(_relu_mm_into, *shapes)
    assert _prefetches(plain_mm_into, *shapes)
    # The rows of w[cols, inner] step stride 0. A step of stride 1, that of K,
    # fetched the head of w for every tile.
    code = _prefetches(_relu_transposed_mm_into, *shapes)
    assert "w.layout.stride[0]" in code
    assert "w.layout.stride[1]" not in code


def _warmup_plan(
    m: int,
    n: int,
    k: int,
    *,
    stages: int,
    k_major: bool = True,
    pair_m: int = 128,
    pair_n: int = 128,
    bk: int = 64,
):
    return types.SimpleNamespace(
        tcgen05_mma_bm=pair_m,
        tcgen05_mma_bn=pair_n,
        tcgen05_mma_a_k_major=k_major,
        tcgen05_mma_b_k_major=k_major,
        input_dtype=torch.bfloat16,
        bk=bk,
        tcgen05_ab_stage_count_value=stages,
        k_total_size=k,
        m_size=m,
        n_size=n,
        analysis=None,
    )


def test_the_warm_up_depth_follows_the_ring_the_k_extent_and_the_line_budget() -> None:
    def warm(plan, idle_sms: int) -> int:
        # a one-wave grid of 152 - idle_sms CTAs on GB300's 152 SMs
        return _tcgen05_pdl_l2_warmup_kblocks(
            plan, work_ctas=152 - idle_sms, num_sm=152, one_tile_per_cta=True
        )

    # the ring the TMA warps issue right after the release
    assert warm(_warmup_plan(1000, 1024, 2048, stages=14), idle_sms=8) == 14
    # no more k-blocks than K holds (a partial last one is left out)
    assert warm(_warmup_plan(1000, 1024, 600, stages=14), idle_sms=8) == 9
    # 1277 rows for the busiest of 8 CTAs (10216 in all), at most 8192
    # lines each: 6 of the ring's 8 k-blocks (144 tiles of 256x256 over 76
    # pairs leave 16 SMs idle in the second wave)
    assert (
        _tcgen05_pdl_l2_warmup_kblocks(
            _warmup_plan(1000, 9216, 2304, stages=8, pair_m=256, pair_n=256),
            work_ctas=288,
            num_sm=152,
            one_tile_per_cta=False,
        )
        == 6
    )
    # the even grid of ``tcgen05_persistent_grid_rounds`` runs 72 pairs in
    # both waves and leaves 8 SMs idle, enough for the eight warming CTAs;
    # 146 tiles leave 12 idle SMs behind the cap grid's second wave and 6
    # behind the even grid's 73 pairs
    plan = _warmup_plan(1000, 9216, 2304, stages=8, pair_m=256, pair_n=256)

    def warm_waves(work_ctas: int, *, even_rounds: bool) -> int:
        return _tcgen05_pdl_l2_warmup_kblocks(
            plan,
            work_ctas=work_ctas,
            num_sm=152,
            one_tile_per_cta=False,
            even_rounds=even_rounds,
        )

    assert warm_waves(288, even_rounds=True) == 6
    assert warm_waves(292, even_rounds=False) == 6
    assert warm_waves(292, even_rounds=True) == 0
    # under four lines per row: none
    assert warm(_warmup_plan(8000, 9000, 2048, stages=8), idle_sms=8) == 0
    # the lines, not the k-blocks: three 128-deep k-blocks warm six lines per
    # row, as six 64-deep ones (1500x1536x384 on the 256x128 pair, 3 stages),
    # one warms two
    for stages, kblocks in ((3, 3), (1, 0)):
        plan = _warmup_plan(1500, 1536, 384, stages=stages, pair_m=256, bk=128)
        assert warm(plan, idle_sms=8) == kblocks
    # 16 idle SMs or more: a 128-row pair warms rows of at most 24 lines over
    # K, a 256-row pair any K
    assert warm(_warmup_plan(1000, 512, 1280, stages=17), idle_sms=24) == 17
    assert warm(_warmup_plan(1000, 512, 1600, stages=17), idle_sms=24) == 0
    assert warm(_warmup_plan(1000, 512, 1600, stages=17), idle_sms=8) == 17
    assert warm(_warmup_plan(1000, 512, 1600, stages=8, pair_m=256), idle_sms=24) == 8
    # fewer idle SMs than warming CTAs, or MN-major operands: none
    assert warm(_warmup_plan(1000, 1024, 2048, stages=14), idle_sms=7) == 0
    assert (
        warm(_warmup_plan(1000, 1024, 2048, stages=14, k_major=False), idle_sms=8) == 0
    )
    # fewer work CTAs than warming CTAs (each takes its own block of rows)
    assert (
        _tcgen05_pdl_l2_warmup_kblocks(
            _warmup_plan(256, 512, 2048, stages=14),
            work_ctas=6,
            num_sm=152,
            one_tile_per_cta=True,
        )
        == 0
    )
    # a one-tile CTA whose 64 + 32 rows of 6 lines (1500x384x384 on the 128x64
    # pair) the operand prefetch covers prefetches them itself
    assert warm(_warmup_plan(1500, 384, 384, stages=6, pair_n=64), idle_sms=8) == 0


def test_the_idle_sms_are_those_the_previous_calls_last_wave_leaves() -> None:
    idle = tcgen05_last_wave_idle_sms
    # one wave: the SMs the grid leaves idle
    assert idle(144, num_sm=152) == 8
    assert idle(152, num_sm=152) == 0
    # 144 tiles of the 256x256 pair (288 CTAs) over 76 pairs: 68 in the
    # second wave, 8 pairs (16 SMs) idle
    assert idle(288, num_sm=152) == 16
    # three waves, 72 pairs in the last
    assert idle(448, num_sm=152) == 8
    # no SM pair (a device whose SM count could not be read reports one SM):
    # no wave to count, where the pair grid's size used to divide by zero
    assert idle(16, num_sm=1) == 0


FLAT_64x8 = {
    "block_sizes": [64, 8, 128],
    "pid_type": "flat",
    "tcgen05_persistence_model": "non_persistent",
    "tcgen05_cluster_m": 1,
    "tcgen05_cluster_n": 1,
    "tcgen05_cta_group": "auto",
    "tcgen05_ab_stages": 8,
    "cute_pdl": True,
}


def test_a_flat_one_cta_kernel_prefetches_its_footprint_before_the_wait() -> None:
    # The transposed product of bf16 128x192x1000 with b stored [K, N] (in0 =
    # b.T [192, 1000] M-major, in1 = a.T [1000, 128] K-major) on flat
    # [64, 8, 128] one-CTA tiles: 48 CTAs, each reading one 128-byte line of
    # in0 per K index (1000) and 8 rows of in1 of 2000 bytes, 17 prefetches
    # each (every 64th element and the last: the rows start 0, 80, 32, ...
    # bytes into a line, and those more than 48 bytes in reach a 17th line):
    # 1136 lines, under the small grid's cap. Every warp of the flat kernel passes the dependent-launch
    # wait; its four epilogue warps prefetch ahead of it.
    code = _code(192, 128, 1000, lhs_k_major=False, rhs_k_major=True, **FLAT_64x8)
    pf = code.index(
        "if tcgen05_warp_idx < cutlass.Int32(4):\n        tcgen05_l2_pf_lane"
    )
    wait = code.index("cute.arch.griddepcontrol_wait()", pf)
    block = code[pf:wait]
    assert "for tcgen05_l2_pf_i in cutlass.range_constexpr(8):" in block
    assert (
        "cute.arch.prefetch((a.iterator + tcgen05_l2_pf_k * "
        "cutlass.Int64(a.layout.stride[1]) + tcgen05_l2_pf_point).llvm_ptr, "
        "cache_level='L2')"
    ) in block
    assert (
        block.count(
            "b.iterator + tcgen05_l2_pf_index * cutlass.Int64(b.layout.stride[1])"
        )
        == 17
    )
    assert "cutlass.Int32(999)).llvm_ptr" in block
    # the TMA loads follow the wait
    assert code.index("cute.copy(tma_atom_a", wait) > wait


@pytest.mark.parametrize(
    ("shape", "overrides"),
    (
        # 2000-deep K: 2000 + 8 x 32 lines, past the small grid's 2048
        ((192, 128, 2000), FLAT_64x8),
        # 128 CTAs (fewer than half of them start early) over 1136 lines:
        # past 768
        ((1024, 64, 1000), FLAT_64x8),
        # a flat split-K kernel's CTAs read a K slice each
        ((192, 128, 1000), {**FLAT_64x8, "tcgen05_split_k": 2}),
        # a 12-k-block K loop: under TCGEN05_FLAT_L2_PREFETCH_MIN_K_BLOCKS
        ((192, 128, 768), FLAT_64x8),
    ),
)
def test_a_flat_kernel_past_its_window_or_split_prefetches_nothing(
    shape, overrides
) -> None:
    code = _code(*shape, lhs_k_major=False, rhs_k_major=True, **overrides)
    assert "cute.arch.prefetch(" not in code


PERSISTENT_ONE_CTA = {
    "pid_type": "persistent_interleaved",
    "tcgen05_cluster_m": 1,
    "tcgen05_cta_group": "auto",
    "tcgen05_persistence_model": "static_persistent",
    "cute_pdl": True,
}


def test_a_one_cta_tile_of_mixed_majors_prefetches_its_footprint() -> None:
    # The transposed product of bf16 128x768x768 with b stored [K, N]: in0 =
    # b.T [768, 768] M-major, in1 = a.T [768, 128] K-major, on persistent
    # one-CTA [64, 32, 64] tiles, 48 CTAs (each one tile): 768 lines of in0
    # (one per K index) and 32 rows of in1 of 12 lines, 1152 in all, under
    # the 2048 a grid of at most two thirds of the SMs takes. The TMA-load
    # warp prefetches them ahead of its dependent-launch wait.
    code = _code(
        768,
        128,
        768,
        lhs_k_major=False,
        rhs_k_major=True,
        block_sizes=[64, 32, 64],
        tcgen05_ab_stages=12,
        **PERSISTENT_ONE_CTA,
    )
    pf = code.index("tcgen05_l2_pf_lane = cute.arch.lane_idx()")
    wait = code.index("cute.arch.griddepcontrol_wait()", pf)
    block = code[pf:wait]
    assert "for tcgen05_l2_pf_i in cutlass.range_constexpr(24):" in block
    assert "a.iterator + tcgen05_l2_pf_k * cutlass.Int64(a.layout.stride[1])" in block
    assert (
        block.count(
            "b.iterator + tcgen05_l2_pf_index * cutlass.Int64(b.layout.stride[1])"
        )
        == 12
    )


@pytest.mark.parametrize(
    ("shape", "majors", "overrides", "prefetches"),
    (
        # K-major a and b, 96 CTAs of [64, 16, 128] (two thirds of the SMs
        # start early) over 960 lines: past 768, under 2048
        ((128, 768, 768), (True, True), {"block_sizes": [64, 16, 128]}, True),
        # 128 CTAs of [64, 16, 128] over 1280 lines (the transposed 256 x 512
        # x 1024 with b stored [K, N]): past the 768 of a fuller grid
        ((512, 256, 1024), (False, True), {"block_sizes": [64, 16, 128]}, False),
    ),
)
def test_a_one_cta_tile_prefetches_up_to_its_grids_window(
    shape, majors, overrides, prefetches
) -> None:
    code = _code(
        *shape,
        lhs_k_major=majors[0],
        rhs_k_major=majors[1],
        tcgen05_ab_stages=6,
        **PERSISTENT_ONE_CTA,
        **overrides,
    )
    assert ("cute.arch.prefetch(" in code) is prefetches


def test_a_cta_alone_on_its_sm_tma_prefetches_its_first_k_blocks() -> None:
    # bf16 1024x256x1024 on 128 one-CTA tiles of [64, 32, 128] with 8 stages:
    # a 192 KB A/B ring, one CTA per SM, and most of the grid starts as the
    # previous call's CTAs exit.  Between its first acquire and its
    # dependent-launch wait the TMA-load warp bulk-prefetches the head of
    # its tile's K loop, 4 of the 8 k-blocks (96 KB of the CTA's A and B
    # boxes), one instruction per box, and no line of them one by one.  The
    # 8 tiles along N reading A's box and the 16 along M reading B's take
    # turns over the 4 k-blocks: each prefetches one k-block of each box.
    code = _code(
        1024,
        256,
        1024,
        lhs_k_major=True,
        rhs_k_major=True,
        block_sizes=[64, 32, 128],
        tcgen05_ab_stages=8,
        **PERSISTENT_ONE_CTA,
    )
    pf = code.index("tcgen05_l2_tma_pf_first = ")
    assert (
        code.index(
            "tcgen05_ab_pipeline.producer_acquire(tcgen05_ab_producer_state, True)"
        )
        < pf
        < code.index("cute.arch.griddepcontrol_wait()")
    )
    assert (
        "if tcgen05_ab_producer_state.count == cutlass.Int32(0):\n"
        "            tcgen05_l2_tma_pf_first = _helion_tc_pro.mod_nonneg("
        "_helion_tc_pro.floordiv_nonneg(tile_offset_1, 32), 4)\n"
        "            for tcgen05_l2_tma_pf_r in cutlass.range_constexpr(1):\n"
        "                tcgen05_l2_tma_pf_k = tcgen05_l2_tma_pf_first + "
        "cutlass.Int32(4) * cutlass.Int32(tcgen05_l2_tma_pf_r)\n"
        "                cute.prefetch(tma_atom_a, tma_gA[None, "
        "tcgen05_l2_tma_pf_k])\n"
        "            tcgen05_l2_tma_pf_first_1 = _helion_tc_pro.mod_nonneg("
        "_helion_tc_pro.floordiv_nonneg(tile_offset_0, 64), 4)\n"
    ) in code
    assert "cute.prefetch(tma_atom_b, tma_gB[None, tcgen05_l2_tma_pf_k_1])" in code
    assert "cute.arch.prefetch(" not in code
    # Four stages (96 KB) fit twice on an SM: no bulk prefetch (and its 1536
    # lines exceed the per-line prefetch's window).
    four = _code(
        1024,
        256,
        1024,
        lhs_k_major=True,
        rhs_k_major=True,
        block_sizes=[64, 32, 128],
        tcgen05_ab_stages=4,
        **PERSISTENT_ONE_CTA,
    )
    assert "cute.prefetch(" not in four
    # 96 CTAs of [64, 16, 128] (6 stages, 120 KB): most of the grid starts
    # early, on the SMs the previous call leaves idle, and prefetches its
    # rows line by line.
    early = _code(
        128,
        768,
        768,
        lhs_k_major=True,
        rhs_k_major=True,
        block_sizes=[64, 16, 128],
        tcgen05_ab_stages=6,
        **PERSISTENT_ONE_CTA,
    )
    assert "cute.prefetch(" not in early
    assert "tcgen05_l2_pf_line = " in early


def test_a_two_tile_pair_grid_tma_prefetches_instead_of_warming() -> None:
    # bf16 2048x3072x768 on the 256x256 pair with 6 stages (192 KB a CTA):
    # 96 tiles over the target's 74 pairs, so a CTA runs one or two of them.
    # The head of its first tile's K loop, 3 of the 12 k-blocks (32 KB each),
    # is bulk-prefetched by the TMA-load warp ahead of the dependent-launch
    # wait at that tile alone (the ring's count is 0 until its first stage
    # commits), in turns with the tiles reading the same boxes, in place of
    # the first CTAs' warm-up of every row, the second wave's included.
    code = _code(
        2048,
        3072,
        768,
        lhs_k_major=True,
        rhs_k_major=True,
        block_sizes=[256, 256, 64],
        tcgen05_tile_n=0,
        tcgen05_cluster_m=2,
        tcgen05_cta_group="two",
        pid_type="persistent_interleaved",
        tcgen05_ab_stages=6,
    )
    assert "advance_to_next_work()" in code
    pf = code.index(
        "if tcgen05_ab_producer_state.count == cutlass.Int32(0):\n"
        "                tcgen05_l2_tma_pf_first = _helion_tc_pro.mod_nonneg("
        "_helion_tc_pro.floordiv_nonneg(tile_offset_1, 256), 3)"
    )
    assert pf < code.index("cute.arch.griddepcontrol_wait()", pf)
    assert code.count("cute.prefetch(tma_atom_a") == 1
    assert "tcgen05_l2_warm_" not in code


def test_the_tma_prefetch_depth_follows_the_byte_budget_and_the_grid() -> None:
    def kblocks(**overrides: int) -> int:
        # 1024x256x1024 on 128 one-CTA [64, 32, 128] tiles with 8 stages, on
        # GB300's 152 SMs and 227 KB per CTA
        args = {
            "k_tiles": 8,
            "stage_bytes": 24576,
            "ab_ring_bytes": 8 * 24576,
            "smem_capacity": 232448,
            "work_ctas": 128,
            "num_sm": 152,
        }
        return tcgen05_tma_l2_prefetch_kblocks(**{**args, **overrides})

    # 4 k-blocks of 24 KB in the 96 KB
    assert kblocks() == 4
    assert kblocks(stage_bytes=16384) == 4
    assert kblocks(stage_bytes=49152, ab_ring_bytes=4 * 49152) == 2
    # at most half of K's k-blocks (256x512x512 on [64, 16, 128] tiles: 4
    # k-blocks of 20 KB), at least one of a single k-block or one past the
    # budget (256x256x128 on the pair: 64 KB a CTA)
    assert kblocks(k_tiles=4, stage_bytes=20480, ab_ring_bytes=6 * 20480) == 2
    assert kblocks(k_tiles=1) == 1
    assert kblocks(stage_bytes=131072, ab_ring_bytes=2 * 131072) == 1
    # a ring that fits twice on an SM
    assert kblocks(ab_ring_bytes=4 * 24576) == 0
    # an early grid (96 of 152 SMs), more than two tiles a CTA, no capacity
    # (off CUDA)
    assert kblocks(work_ctas=96) == 0
    assert kblocks(work_ctas=305) == 0
    assert kblocks(smem_capacity=0) == 0


def test_tma_prefetch_needs_32_bit_coordinates() -> None:
    # The bulk tensor prefetch takes 32-bit TMA coordinates, which the DSL
    # passes to it unconverted.  The 1024x256x1024 kernel above, with its
    # tensor layouts left to runtime values (64-bit coordinates): the host
    # finalization empties the prefetch.
    kwargs = {
        "lhs_k_major": True,
        "rhs_k_major": True,
        "block_sizes": [64, 32, 128],
        "tcgen05_ab_stages": 8,
        **PERSISTENT_ONE_CTA,
    }
    with mock.patch(
        "helion._compiler.cute.host_metadata.can_bake_tensor_shapes",
        return_value=False,
    ):
        unbaked = _code(1024, 256, 1024, **kwargs)
    assert "_helion_cute_disable_bake_tensor_shapes = True" in unbaked
    assert (
        "if tcgen05_ab_producer_state.count == cutlass.Int32(0):\n"
        "            pass\n"
        "        cute.arch.griddepcontrol_wait()"
    ) in unbaked
    assert "cute.prefetch(" not in unbaked
    # A grouped program-id count past Int32 (its 128 tiles times a group of
    # 2**24 reach 2**31) decodes 64-bit tile offsets: no prefetch.
    wide = _code(1024, 256, 1024, l2_groupings=[2**24], **kwargs)
    assert "cute.prefetch(" not in wide


def test_tma_l2_prefetch_covers_non_k_major_operands() -> None:
    # Bulk TMA prefetch uses each operand's TMA descriptor and partitioned
    # view directly, so non-K-major (mixed-major and MN-major) operands take
    # it on the same grids as K-major operands.
    # bf16 64x6144x4096 with column-major A (a_k_major=False, b_k_major=True)
    # on 192 one-CTA 64x32x128 tiles (8 AB stages, > half SM): 4 k-blocks
    # prefetched ahead of griddepcontrol_wait (A shared by 192 N tiles, B by
    # 1 M tile).
    col_a = _code(
        64,
        6144,
        4096,
        lhs_k_major=False,
        rhs_k_major=True,
        block_sizes=[64, 32, 128],
        tcgen05_tile_n=0,
        tcgen05_ab_stages=8,
        tcgen05_acc_stages=1,
        tcgen05_c_stages=4,
        tcgen05_c_store_mode="direct",
        **PERSISTENT_ONE_CTA,
    )
    pf = col_a.index("tcgen05_l2_tma_pf_first = ")
    assert pf < col_a.index("cute.arch.griddepcontrol_wait()", pf)
    assert (
        "_helion_tc_pro.mod_nonneg(_helion_tc_pro.floordiv_nonneg(tile_offset_1, 32), 4)"
        in col_a
    )
    assert "cute.prefetch(tma_atom_a, tma_gA[None, tcgen05_l2_tma_pf_k])" in col_a
    assert "cute.prefetch(tma_atom_b, tma_gB[None, tcgen05_l2_tma_pf_k_1])" in col_a
    assert "cute.arch.prefetch(" not in col_a

    # Mixed-major and MN-major orientations on both one-CTA and two-CTA grids
    # emit bulk TMA prefetch in place of per-line prefetch (or no prefetch).
    for lhs_k_major, rhs_k_major in ((False, True), (True, False), (False, False)):
        one_cta = _code(
            1024,
            256,
            1024,
            lhs_k_major=lhs_k_major,
            rhs_k_major=rhs_k_major,
            block_sizes=[64, 32, 128],
            tcgen05_ab_stages=8,
            **PERSISTENT_ONE_CTA,
        )
        assert "cute.prefetch(tma_atom_a, tma_gA[None, " in one_cta
        assert "cute.prefetch(tma_atom_b, tma_gB[None, " in one_cta
        assert "cute.arch.prefetch(" not in one_cta

        two_cta = _code(
            2048,
            3072,
            768,
            lhs_k_major=lhs_k_major,
            rhs_k_major=rhs_k_major,
            block_sizes=[256, 256, 64],
            tcgen05_tile_n=0,
            tcgen05_cluster_m=2,
            tcgen05_cta_group="two",
            pid_type="persistent_interleaved",
            tcgen05_ab_stages=6,
        )
        assert "cute.prefetch(tma_atom_a, tma_gA[None, " in two_cta
        assert "cute.prefetch(tma_atom_b, tma_gB[None, " in two_cta
        assert "tcgen05_l2_warm_" not in two_cta

    # One-wave 128x64 pair (1024x512x1024, 16 stages): K-major still keeps its
    # PDL L2 warm-up, while non-K-major orientations (which do not warm) take
    # bulk TMA prefetch instead of per-line prefetch.
    pair_1w = {
        "block_sizes": [128, 64, 64],
        "tcgen05_tile_n": 0,
        "tcgen05_cluster_m": 2,
        "tcgen05_cta_group": "two",
        "pid_type": "persistent_interleaved",
        "tcgen05_ab_stages": 16,
    }
    km = _code(1024, 512, 1024, lhs_k_major=True, rhs_k_major=True, **pair_1w)
    assert "tcgen05_l2_warm_" in km and "cute.prefetch(" not in km
    non_km = _code(1024, 512, 1024, lhs_k_major=False, rhs_k_major=True, **pair_1w)
    assert "cute.prefetch(tma_atom_a, tma_gA[None, " in non_km
    assert "cute.arch.prefetch(" not in non_km and "tcgen05_l2_warm_" not in non_km


def test_tma_clipped_n_edge_and_m_paired_tma_l2_prefetch() -> None:
    # Swapped 5120x1000x2880 shape on M-paired 512x144x64
    # ab=5: N=1000 clips the 7th 144-wide tile in TMA hardware, so the wrapper
    # plan records ``tma_clipped_edges=True`` (baking static tensor layouts and
    # 32-bit TMA coordinates), and the TMA-load warp bulk-prefetches both A
    # subtiles and B across k=0,1 (96 KiB // 41 KiB = 2 k-blocks).
    mpair_n_edge = _code(
        5120,
        1000,
        2880,
        lhs_k_major=True,
        rhs_k_major=True,
        block_sizes=[512, 256, 64],
        tcgen05_tile_n=144,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_cta_group="two",
        tcgen05_persistence_model="static_persistent",
        pid_type="persistent_interleaved",
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        l2_groupings=[1],
        cute_pdl=True,
    )
    assert "'tma_clipped_edges': True" in mpair_n_edge
    assert "_helion_cute_disable_bake_tensor_shapes" not in mpair_n_edge
    pf = mpair_n_edge.index("tcgen05_l2_tma_pf_first = ")
    wait = mpair_n_edge.index("cute.arch.griddepcontrol_wait()", pf)
    block = mpair_n_edge[pf:wait]
    assert "cute.prefetch(tma_atom_a, tma_gA[None, tcgen05_l2_tma_pf_k])" in block
    assert (
        "cute.prefetch(tma_atom_a, tcgen05_msub_tma_gA[None, tcgen05_l2_tma_pf_k])"
        in block
    )
    assert "cute.prefetch(tma_atom_b, tma_gB[None, tcgen05_l2_tma_pf_k_1])" in block
    assert "tcgen05_l2_warm_" not in mpair_n_edge
    assert "cute.arch.prefetch(" not in mpair_n_edge

    # Whole-tile M-paired 512x144x64 ab=5 (N=1008 = 7 * 144) keeps wrapper
    # plans free of ``tma_clipped_edges`` while still prefetching both A
    # subtiles and B.
    mpair_full = _code(
        5120,
        1008,
        1024,
        lhs_k_major=True,
        rhs_k_major=True,
        block_sizes=[512, 256, 64],
        tcgen05_tile_n=144,
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_cta_group="two",
        tcgen05_persistence_model="static_persistent",
        pid_type="persistent_interleaved",
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        l2_groupings=[1],
        cute_pdl=True,
    )
    assert "tma_clipped_edges" not in mpair_full
    assert "cute.prefetch(tma_atom_a, tma_gA[None, " in mpair_full
    assert "cute.prefetch(tma_atom_a, tcgen05_msub_tma_gA[None, " in mpair_full
    assert "cute.prefetch(tma_atom_b, tma_gB[None, " in mpair_full

    # Direct check of ``wrapper_plan_bakes_tensor_shapes`` for clipped edges.
    partial_plan: dict[str, object] = {
        "kind": "tcgen05_ab_tma",
        "m_size": 5120,
        "n_size": 1000,
        "k_total_size": 2880,
        "bm": 256,
        "bn": 144,
        "bk": 64,
    }
    assert not wrapper_plan_bakes_tensor_shapes(partial_plan)
    assert wrapper_plan_bakes_tensor_shapes({**partial_plan, "tma_clipped_edges": True})
    assert not wrapper_plan_bakes_tensor_shapes(
        {**partial_plan, "tma_clipped_edges": True, "n_size": 0}
    )
    assert not wrapper_plan_bakes_tensor_shapes(
        {**partial_plan, "tma_clipped_edges": True, "m_size": 1}
    )
    assert not wrapper_plan_bakes_tensor_shapes(
        {**partial_plan, "tma_clipped_edges": True, "n_size": 1}
    )

    # Under 4x1 two-CTA B-multicast (two pairs per cluster holding disjoint
    # halves of B), B sharer turns step over clusters (``bm * 2 = 1024``) so
    # both pairs' B slices are prefetched for every k-block.
    counter = iter(range(100))

    def _fresh(prefix: str) -> str:
        return f"{prefix}_{next(counter)}"

    fake_fn = types.SimpleNamespace(
        codegen=types.SimpleNamespace(
            module_statements=[], ensure_module_statements=lambda *_: None
        ),
        module_helper_name=lambda *_: "_helion_tcgen05_prologue",
    )
    fake_plan = types.SimpleNamespace(
        m_size=5120,
        n_size=1000,
        bm=512,
        bn=144,
        m_offset_var="tile_offset_0",
        n_offset_var="tile_offset_1",
        tcgen05_cluster_m=4,
        tcgen05_is_two_cta=True,
        rhs_operand=types.SimpleNamespace(rhs_fixed_n=None),
    )
    fake_args = _InitialPrefetchTmaArgs(
        tma_warp="tma_warp",
        tma_producer_state="ab_prod",
        tma_pipeline="ab_pipe",
        tma_barrier_ptr="bar_ptr",
        tma_atom_a="tma_atom_a",
        tma_gA="tma_gA",
        tma_sA="tma_sA",
        tma_atom_b="tma_atom_b",
        tma_gB="tma_gB",
        tma_sB="tma_sB",
        tma_b_mcast_mask="b_mask",
        tma_a_mcast_mask="a_mask",
        is_two_cta=True,
        use_tma_b_mcast_mask=True,
        tma_gA2="tcgen05_msub_tma_gA",
        tma_sA2="tcgen05_msub_tma_sA",
    )
    rendered = ast.unparse(
        _build_tma_l2_prefetch(
            fake_plan,  # type: ignore[arg-type]
            fake_args,
            kblocks=2,
            names=_fresh,
            fn=fake_fn,  # type: ignore[arg-type]
        )
    )
    assert "floordiv_nonneg(tile_offset_1, 144), 2)" in rendered
    assert "floordiv_nonneg(tile_offset_0, 1024), 2)" in rendered
    assert "cute.prefetch(tma_atom_a, tma_gA[None, " in rendered
    assert "cute.prefetch(tma_atom_a, tcgen05_msub_tma_gA[None, " in rendered
    assert "cute.prefetch(tma_atom_b, tma_gB[None, " in rendered


@pytest.mark.parametrize(
    ("shift", "expected_bits", "expects_async"),
    (
        (0, 128, True),
        (4, 64, False),
        (1, 16, False),
    ),
)
def test_tma_clipped_partial_rowvec_narrows_copy_bits_for_unaligned_bias(
    shift: int, expected_bits: int, expects_async: bool
) -> None:
    """Partial-output TMA rowvec staging narrows ``num_bits_per_copy`` to the
    bias base pointer's proven alignment so baked static layouts pass CuTe's
    alignment verifier, while keeping 128-bit ``cp.async`` lookahead only for
    16-byte-aligned bases."""
    m, n, k = 2048, 3000, 128
    a = torch.empty(m, k, dtype=torch.bfloat16)
    b = torch.empty(k, n, dtype=torch.bfloat16)
    buf = torch.empty(n + 8, dtype=torch.bfloat16)
    bias = buf[shift : shift + n]
    out = torch.empty(m, n, dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = bias_mm_into._bind_isolated((a, b, bias, out))
        code = bound.to_code(bound.config_spec.default_config())
    assert "'tma_clipped_edges': True" in code
    assert "_helion_cute_disable_bake_tensor_shapes" not in code
    assert f"num_bits_per_copy={expected_bits}" in code
    assert ("cute.arch.cp_async_wait_group(1)" in code) is expects_async


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shared_b_bf16_bmm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    batch, m, k = x.size()
    _, n = w.size()
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_b, tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)


def test_tma_l2_prefetch_covers_batched_one_cta_grids() -> None:
    # Rank-3 batched one-CTA persistent grids where both operands carry the
    # batch axis take bulk TMA L2 prefetch through their batch-sliced TMA
    # views, while keeping 2-D-only per-line prefetch and PDL L2 warm-up off.
    with gb300_target(), forbid_cuda_work():
        # bf16 8x64x4096x4096 on 128 one-CTA 64x256x64 tiles (ab=4, 160 KB >
        # half SM): 2 k-blocks prefetched ahead of griddepcontrol_wait (A
        # shared by 16 N tiles per batch, B by 1 M tile per batch).
        a = torch.empty((8, 64, 4096), dtype=torch.bfloat16)
        b = torch.empty((8, 4096, 4096), dtype=torch.bfloat16).transpose(1, 2)
        out = torch.empty((8, 64, 4096), dtype=torch.bfloat16)
        bound = plain_bmm_into._bind_isolated((a, b, out))
        cfg = {
            **bound.config_spec.default_config().config,
            "block_sizes": [1, 64, 256, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 4,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "cute_pdl": True,
        }
        code = bound.to_code(helion.Config(**cfg))
        pf = code.index("tcgen05_l2_tma_pf_first = ")
        assert pf < code.index("cute.arch.griddepcontrol_wait()", pf)
        assert (
            "_helion_tc_pro.mod_nonneg("
            "_helion_tc_pro.floordiv_nonneg(tile_offset_2, 256), 2)"
        ) in code
        assert "cute.prefetch(tma_atom_a, tma_gA[None, tcgen05_l2_tma_pf_k])" in code
        assert "cute.prefetch(tma_atom_b, tma_gB[None, tcgen05_l2_tma_pf_k_1])" in code
        assert "cute.arch.prefetch(" not in code
        assert "tcgen05_l2_warm_" not in code

        # Transposed bmm (8x4096x64x4096, column-major output) on 256 one-CTA
        # 128x64x64 tiles (ab=7, 168 KB > half SM): 4 k-blocks prefetched.
        bound_t = plain_bmm_into._bind_isolated(
            transposed_bmm_args(8, 64, 4096, 4096, b_k_major=True)
        )
        cfg_t = {
            **bound_t.config_spec.default_config().config,
            "block_sizes": [1, 128, 64, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 7,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 4,
            "cute_pdl": True,
        }
        code_t = bound_t.to_code(helion.Config(**cfg_t))
        pf_t = code_t.index("tcgen05_l2_tma_pf_first = ")
        assert pf_t < code_t.index("cute.arch.griddepcontrol_wait()", pf_t)
        assert "cute.prefetch(tma_atom_a, tma_gA[None, tcgen05_l2_tma_pf_k])" in code_t
        assert (
            "cute.prefetch(tma_atom_b, tma_gB[None, tcgen05_l2_tma_pf_k_1])" in code_t
        )
        assert "cute.arch.prefetch(" not in code_t
        assert "tcgen05_l2_warm_" not in code_t

        # Small 32-CTA batched grid (4 * 1 * 8 = 32 <= 2/3 * 148 SMs): stays
        # off bulk prefetch, per-line prefetch, and warm-up.
        small_a = torch.empty((4, 64, 512), dtype=torch.bfloat16)
        small_b = torch.empty((4, 512, 512), dtype=torch.bfloat16).transpose(1, 2)
        small_out = torch.empty((4, 64, 512), dtype=torch.bfloat16)
        bound_small = plain_bmm_into._bind_isolated((small_a, small_b, small_out))
        small_cfg = {
            **bound_small.config_spec.default_config().config,
            "block_sizes": [1, 64, 64, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 8,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "cute_pdl": True,
        }
        code_small = bound_small.to_code(helion.Config(**small_cfg))
        assert "cute.prefetch(" not in code_small
        assert "cute.arch.prefetch(" not in code_small
        assert "tcgen05_l2_warm_" not in code_small

        # Mixed-rank product (batched A times batch-shared 2-D B): stays off
        # bulk TMA prefetch so the shared B is not prefetched once per batch.
        b_shared = torch.empty((4096, 4096), dtype=torch.bfloat16).t()
        bound_mixed = _shared_b_bf16_bmm._bind_isolated((a, b_shared, out))
        assert "load_eviction_policies" not in {
            field[0] for field in bound_mixed.config_spec.structural_fingerprint()
        }
        mixed_cfg = {
            **bound_mixed.config_spec.default_config().config,
            "block_sizes": [1, 64, 256, 64],
            "pid_type": "persistent_blocked",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 4,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "cute_pdl": True,
        }
        code_mixed = bound_mixed.to_code(helion.Config(**mixed_cfg))
        assert "cute.prefetch(" not in code_mixed
        assert "cute.arch.prefetch(" not in code_mixed
        assert "tcgen05_l2_warm_" not in code_mixed

        # Batched two-CTA pair (cluster_m=2, where one_shot_work_ctas is None):
        # stays off bulk TMA prefetch, per-line prefetch, and warm-up.
        pair_a = torch.empty((8, 512, 512), dtype=torch.bfloat16)
        pair_b = torch.empty((8, 512, 512), dtype=torch.bfloat16).transpose(1, 2)
        pair_out = torch.empty((8, 512, 512), dtype=torch.bfloat16)
        bound_pair = plain_bmm_into._bind_isolated((pair_a, pair_b, pair_out))
        pair_cfg = {
            **bound_pair.config_spec.default_config().config,
            "block_sizes": [1, 256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
            "tcgen05_ab_stages": 6,
            "tcgen05_acc_stages": 2,
            "tcgen05_c_stages": 2,
            "cute_pdl": True,
        }
        code_pair = bound_pair.to_code(helion.Config(**pair_cfg))
        assert "cute.prefetch(" not in code_pair
        assert "cute.arch.prefetch(" not in code_pair
        assert "tcgen05_l2_warm_" not in code_pair


def test_tma_clipped_edges_excludes_size_one_extents_and_dynamic_d_extents() -> None:
    """Size-1 M or N on CtaGroup.TWO pure-TMA clipped-edge plans must not bake
    static size-1 tensor layouts, and ``emit_d_tma`` keeps size-1 ``d_extents``
    dynamic via ``cutlass.Int32(1)``."""
    with gb300_target(), forbid_cuda_work():
        # M=1 pure-TMA 2-CTA clipped-edge plan (emitted tma_clipped_edges before fix)
        a_m1 = torch.empty(1, 256, dtype=torch.bfloat16)
        b_m1 = torch.empty(256, 256, dtype=torch.bfloat16).t()
        o_m1 = torch.empty(1, 256, dtype=torch.bfloat16)
        code_m1 = plain_mm_into._bind_isolated((a_m1, b_m1, o_m1)).to_code(
            helion.Config(
                block_sizes=[128, 128, 64],
                pid_type="persistent_interleaved",
                tcgen05_cta_group="two",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=4,
                tcgen05_c_stages=2,
                tcgen05_acc_stages=2,
            )
        )
        assert "CtaGroup.TWO" in code_m1
        assert "'kind': 'tcgen05_ab_tma'" in code_m1
        assert "'kind': 'tcgen05_d_tma'" in code_m1
        assert "'m_size': 1" in code_m1
        assert "tma_clipped_edges" not in code_m1

        # N=1 col-major output pure-TMA 2-CTA clipped-edge plan
        a_n1 = torch.empty(512, 256, dtype=torch.bfloat16)
        b_n1 = torch.empty(1, 256, dtype=torch.bfloat16).t()
        o_n1 = torch.empty(1, 512, dtype=torch.bfloat16).t()
        code_n1 = plain_mm_into._bind_isolated((a_n1, b_n1, o_n1)).to_code(
            helion.Config(
                block_sizes=[256, 128, 64],
                pid_type="persistent_interleaved",
                tcgen05_cta_group="auto",
                tcgen05_cluster_m=2,
                tcgen05_cluster_n=1,
                tcgen05_ab_stages=4,
                tcgen05_c_stages=2,
                tcgen05_acc_stages=2,
            )
        )
        assert "CtaGroup.TWO" in code_n1
        assert "'kind': 'tcgen05_ab_tma'" in code_n1
        assert "'kind': 'tcgen05_d_tma'" in code_n1
        assert "'n_size': 1" in code_n1
        assert "tma_clipped_edges" not in code_n1

    # Padded destination larger than a size-1 GEMM keeps size-1 d_extents dynamic.
    for d_extents, extra, expected_layout in (
        ([1, 256], {}, "cute.make_layout((cutlass.Int32(1), 256),"),
        ([256, 1], {}, "cute.make_layout((256, cutlass.Int32(1)),"),
        (
            [1, 128],
            {"d_flat_view": {"shape": [1, 128], "stride_dims": [0, 1]}},
            "cute.make_layout((cutlass.Int32(1), 128),",
        ),
        (
            [1, 256],
            {"d_leading_passthrough": True},
            "cute.make_layout((cutlass.Int32(1), 256, arg2_shape0),",
        ),
        (
            [1, 256],
            {"d_column_major": True, "rank3_mnl_tensor": True},
            "cute.make_layout((cutlass.Int32(1), 256, 1),",
        ),
    ):
        plan: dict[str, object] = {
            "kind": "tcgen05_d_tma",
            "bm": 128,
            "bn": 128,
            "c_stage_count": 2,
            "output_dtype": "cutlass.BFloat16",
            "kernel_args": ["tcgen05_tma_store_atom", "tcgen05_tma_store_tensor"],
            "d_idx": 2,
            "d_extents": d_extents,
            **extra,
        }
        ctx = HostWrapperContext(
            body=[],
            call_args=[],
            plan=plan,
            num_sm=152,
            schema_key=None,
            device=None,
            descriptors=None,
        )
        emit_d_tma(ctx, plan)
        body = "\n".join(ctx.body)
        assert expected_layout in body
