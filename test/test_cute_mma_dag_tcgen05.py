"""Codegen, admission and search-surface pins for the ``cute_mma_dag``
tcgen05 compute mode (the TMEM-resident serial state recurrence).

CPU-only (the fake sm100 target of the module's ``cpu_render`` marker), with
the binders of ``test_cute_mma_dag.py``.  The runtime coverage (sm100 / sm103
GPU) is at the end of the module.
"""

from __future__ import annotations

import collections
import contextlib
import dataclasses
import gc
from pathlib import Path
import random
import re
import threading
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch
import weakref

import pytest
import sympy
import torch

from test.cute_population_contracts import tcgen05_mma_support
from test.test_cute_mma_dag import _KDA_INEXACT
from test.test_cute_mma_dag import _KDA_SCALED
from test.test_cute_mma_dag import _M4_ARGS
from test.test_cute_mma_dag import _bind
from test.test_cute_mma_dag import _bind_bwd
from test.test_cute_mma_dag import _bind_dk
from test.test_cute_mma_dag import _bind_dqk
from test.test_cute_mma_dag import _bind_dqkg
from test.test_cute_mma_dag import _bind_dqkw
from test.test_cute_mma_dag import _bind_dstate
from test.test_cute_mma_dag import _bind_dv
from test.test_cute_mma_dag import _bind_dwk
from test.test_cute_mma_dag import _bind_fn
from test.test_cute_mma_dag import _bind_fwd
from test.test_cute_mma_dag import _bind_fwd_h_delta
from test.test_cute_mma_dag import _bind_fwd_o
from test.test_cute_mma_dag import _bind_wy
from test.test_cute_mma_dag import _bind_wy_anchored
from test.test_cute_mma_dag import _bind_wy_dl
from test.test_cute_mma_dag import _bwd_args
from test.test_cute_mma_dag import _dqk_args
from test.test_cute_mma_dag import _dqkg_args
from test.test_cute_mma_dag import _dstate_args
from test.test_cute_mma_dag import _dv_args
from test.test_cute_mma_dag import _engine
from test.test_cute_mma_dag import _fwd_args
from test.test_cute_mma_dag import _fwd_h_delta_args
from test.test_cute_mma_dag import _fwd_h_delta_varlen_args
from test.test_cute_mma_dag import _fwd_o_args
from test.test_cute_mma_dag import _gen_epi
from test.test_cute_mma_dag import _gen_epi_stored
from test.test_cute_mma_dag import _head_sum_args
from test.test_cute_mma_dag import _head_sum_inputs
from test.test_cute_mma_dag import _head_sum_logits
from test.test_cute_mma_dag import _inputs
from test.test_cute_mma_dag import _inputs3
from test.test_cute_mma_dag import _inputs4
from test.test_cute_mma_dag import _inputs_kda
from test.test_cute_mma_dag import _inputs_m4
from test.test_cute_mma_dag import _inputs_varlen4
from test.test_cute_mma_dag import _inputs_varlen_tokens
from test.test_cute_mma_dag import _kda_args
from test.test_cute_mma_dag import _kernel_body
from test.test_cute_mma_dag import _kernel_fn
from test.test_cute_mma_dag import _program
from test.test_cute_mma_dag import _randn
from test.test_cute_mma_dag import _root_rescaled_carry
from test.test_cute_mma_dag import _run_backend
from test.test_cute_mma_dag import _single_ring
from test.test_cute_mma_dag import _single_ring_bare
from test.test_cute_mma_dag import _single_ring_noacc
from test.test_cute_mma_dag import _source
from test.test_cute_mma_dag import _tensors
from test.test_cute_mma_dag import _tensors3
from test.test_cute_tcgen05_fixed_chain import CPU_DEVICE

import helion
from helion._compiler.cute import cute_mma_dag as dag
from helion._compiler.cute import cute_mma_dag_tcgen05 as tc
from helion._compiler.cute import cute_mma_dag_tcgen05_regions as regions
from helion._compiler.cute.autotune.mma_dag_surface import enable_cute_mma_dag_search
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_mma_dag import DETERMINISM_LAUNCHES
from helion._testing.cute_mma_dag import LAUNCHES
from helion._testing.cute_mma_dag import TF32_SE_BLOCK
from helion._testing.cute_mma_dag import assert_close
from helion._testing.cute_mma_dag import bind_se_block
from helion._testing.cute_mma_dag import causal_full_slice_gemm
from helion._testing.cute_mma_dag import compiled_path_mark
from helion._testing.cute_mma_dag import run_cute
from helion._testing.cute_mma_dag import run_triton
from helion._testing.cute_mma_dag import se_block_inputs
from helion._testing.cute_mma_dag import tensors
from helion._testing.cute_mma_dag_stored import rope_pair_qk
from helion._testing.cute_mma_dag_stored import scale_qk_bmm
from helion._testing.cute_mma_dag_stored import seeded_carry_dot
from helion._testing.cute_mma_dag_views import pair_load_columns
from helion._testing.cute_mma_dag_views import transposed_grad_seed_dx
from helion._testing.cute_mma_dag_views import transposed_gram_wy
from helion._testing.cute_mma_dag_views import transposed_seed_fwd
from helion._testing.cute_mma_dag_views import transposed_u_delta
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute import cooperative_residency
from helion.runtime.cute import fast_relaunch
from helion.runtime.cute.fast_relaunch import EXCHANGE_WORKSPACE_STREAM_LIMIT
from helion.runtime.cute.fast_relaunch import FASTPATH_MISS
from helion.runtime.cute.fast_relaunch import CuteFastRelaunch
from helion.runtime.cute.fast_relaunch import ExchangeWorkspaces
from helion.runtime.cute.fast_relaunch import SharedExchangeWorkspaces
from helion.runtime.cute.fast_relaunch import shared_exchange_workspaces
import helion.runtime.cute.launcher as launcher_module
from helion.runtime.triton.launcher import PER_THREAD_STREAM
from helion.runtime.triton.launcher import stream_queue

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel

_COMPILED_PATH = compiled_path_mark()

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("codegen pins and search-surface checks need the compiled path"),
    # The B200 model with tcgen05 MMA support, CUDA hidden, the inputs traced
    # as ``cuda:0`` tensors of a 148-SM device, and the reduction SMEM budget.
    pytest.mark.cpu_render(
        mma_support=tcgen05_mma_support(),
        forbid_native=False,
        fake_device_sm_count=148,
        reduction_smem_budget_bytes=232448,
    ),
]

RT = "_helion_mma_dag_tc"
P = f"{RT}.prims"
WARP_RT = "_helion_mma_dag"


def _config(
    *block_sizes: int, warps: int = 8, stages: int = 4, **extra: object
) -> helion.Config:
    return helion.Config(
        block_sizes=list(block_sizes),
        cute_mma_dag="tcgen05",
        cute_mma_dag_warps=warps,
        cute_mma_dag_stages=stages,
        **extra,
    )


def _loop(body: str) -> str:
    return body[body.index("for md_i in cutlass.range(") :]


def _assert_in_order(text: str, items: list[str]) -> None:
    """Every item occurs after the previous one (repeated items are the
    next occurrence)."""
    position = 0
    for item in items:
        position = text.index(item, position) + 1


# --------------------------------------------------------------------------
# Admission and the search surface
# --------------------------------------------------------------------------


def test_state_kernels_admit_the_mode_and_seed_it_first() -> None:
    for bound in (_bind_fwd(), _bind_bwd("scalar"), _bind_fwd("diag", has_h0=True)):
        spec = bound.config_spec
        assert spec.cute_mma_dag is not None
        assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
        facts = spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        # Two loop operand tiles, no epilogue tiles and no fragment operands.
        assert [t.region for t in facts.tcgen05.tiles] == ["loop", "loop"]
        assert facts.tcgen05.exchanges == ()
        seeds = spec.compiler_seed_configs
        first = seeds[0].config
        assert first["cute_mma_dag"] == "tcgen05"
        assert first["cute_mma_dag_warps"] == 4 and first["cute_mma_dag_stages"] == 8
        assert first["block_sizes"] == [64, 64]
        second = seeds[1].config
        assert second["cute_mma_dag"] == "tcgen05"
        assert second["cute_mma_dag_warps"] == 8 and second["block_sizes"] == [64, 64]
        modes = [c.config.get("cute_mma_dag") for c in seeds]
        assert modes.index("warp") > modes.count("tcgen05") - 1
        assert {
            c.config["cute_mma_dag_stages"]
            for c in seeds
            if c.config.get("cute_mma_dag") == "tcgen05"
        } == {8, 4}
        assert spec.default_config().config["cute_mma_dag"] == "tcgen05"


def test_other_targets_and_k_loop_programs_do_not_admit_the_mode() -> None:
    bound = _bind_fwd()
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    with bound.env, bound.host_function:
        program = dag.match_mma_dag(bound.host_function.device_ir.graphs)
        assert program is not None
        assert tc.tcgen05_facts(program) is not None
        spec.target_device_capability = (9, 0)
        assert tc.tcgen05_facts(program) is None
        spec.target_device_capability = (12, 0)
        assert tc.tcgen05_facts(program) is None
        spec.target_device_capability = (10, 3)
        assert tc.tcgen05_facts(program) is not None
    # Without the facts the knob never offers the mode.
    enable_cute_mma_dag_search(spec, dataclasses.replace(facts, tcgen05=None))
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp")
    with bound.env, pytest.raises(InvalidConfig, match="cute_mma_dag must be one of"):
        spec.normalize(_config(64, 64).config)


def test_k_loop_kernels_admit_the_mode_with_their_tiles() -> None:
    # fwd_o: three loop tiles (q shared by both dots, h, k), the epilogue v
    # tile and the masked attention fragment read as the epilogue A operand.
    facts = _bind_fwd_o().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    tc_facts = facts.tcgen05
    assert [t.region for t in tc_facts.tiles] == ["loop", "loop", "loop", "epilogue"]
    assert [(x.slot, x.elem_bytes) for x in tc_facts.exchanges] == [(1, 2)]
    assert tc_facts.loop_stores == () and tc_facts.epilogue_stores == ((0, 2),)
    # dqk: the dh tile is converted from fp32, dA feeds both epilogue dots
    # from one exchange tile, two epilogue stores.
    facts = _bind_dqk().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    tc_facts = facts.tcgen05
    assert [t.source_bytes for t in tc_facts.tiles if t.region == "loop"] == [
        2,
        2,
        2,
        4,
    ]
    # dA read straight and transposed shares one exchange tile (the
    # transpose is a property of the read).
    assert [x.slot for x in tc_facts.exchanges] == [0]
    assert tc_facts.epilogue_stores == ((1, 2), (2, 2))
    for bound in (_bind_fwd_o(), _bind_dqk(), _bind_dv("scalar")):
        spec = bound.config_spec
        assert spec.cute_mma_dag is not None
        assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
        first = spec.compiler_seed_configs[0].config
        assert first["cute_mma_dag"] == "tcgen05"
        assert spec.default_config().config["cute_mma_dag"] == "tcgen05"


def test_k_loop_config_reasons() -> None:
    facts = _bind_dqk().config_spec.cute_mma_dag_facts
    assert facts is not None
    # Block ids: lead 0, root D 1, loop DV 2; the rdim C is fixed at 64.
    assert (
        dag.mma_dag_config_reason(facts, {0: 1, 1: 64, 2: 64}, 4, 2, "tcgen05") is None
    )
    # Three accumulators of 128 columns fit TMEM; the stage ring does not
    # at eight stages of 128-wide converted tiles.
    reason = dag.mma_dag_config_reason(facts, {0: 1, 1: 128, 2: 128}, 4, 8, "tcgen05")
    assert reason is not None and "shared memory" in reason
    assert tc.tcgen05_slot_columns(facts, [128, 1, 128, 64]) == 64 + 128 + 128
    # Wider than 256 columns per accumulator or more than 512 in total.
    reason = tc.tcgen05_config_reason(facts, [64, 1, 512, 64], 4, 1)
    assert reason is not None and "multiples of 8 up to 256" in reason
    reason = tc.tcgen05_config_reason(facts, [64, 1, 256, 64], 4, 1)
    assert reason is not None and "TMEM columns" in reason
    # A fragment operand needs a swizzled row: the [C, C] exchange always has
    # one; a 24-column operand tile has none.
    reason = tc.tcgen05_config_reason(facts, [24, 1, 64, 64], 4, 1)
    assert reason is not None and "no swizzled UMMA layout" in reason


def test_chained_loop_accumulators_split_the_iteration_into_batches() -> None:
    # ``x = dot(acc=h); x_all[...] = x; h = dot(acc=h * 0.5)``: x copies the
    # carry into its own slot before the first batch, its store and the
    # rescale of the carry wait for that batch's commit, the second batch
    # commits to acc_ready.
    from test.test_cute_mma_dag import _loop_chain
    from test.test_cute_mma_dag import _two_dots_same_carry

    t = _tensors()
    bound = _bind_fn(_two_dots_same_carry, (t["k"], t["v"]))
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
    body = _kernel_body(_source(bound, _config(64, 64, warps=4, stages=2)))
    loop = _loop(body)
    assert loop.count(f"{P}.tcgen05_commit(md_stepb") == 1
    assert loop.count(f"{P}.tcgen05_commit(md_accb") == 1
    _assert_in_order(
        loop,
        [
            f"{P}.tcgen05_ld(",
            f"{P}.tcgen05_st(",
            "cute.arch.barrier()",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_stepb",
            f"{RT}.mbar_wait(md_stepb, md_i * 1 + 0 & 1)",
            f"{P}.tcgen05_ld(",
            f"{WARP_RT}.sts_v4_b32(md_srow",
            f"{P}.tcgen05_st(",
            "cute.arch.barrier()",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_accb",
            f"{WARP_RT}.stg_v4_b32(",
        ],
    )
    # Without the store (``h = dot(acc=dot(acc=h) * 0.5)``, x in the carry's
    # slot) the rescale still sits between the two batches: the simple loop
    # would rescale the carry before both dots.
    bound = _bind_fn(_loop_chain, (t["k"], t["v"]))
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.general_loop
    body = _kernel_body(_source(bound, _config(64, 64, warps=4, stages=2)))
    loop = _loop(body)
    assert f"{P}.mbarrier_init(md_stepb, 1)" in body
    assert loop.count(f"{P}.tcgen05_commit(md_stepb") == 1
    assert loop.count(f"{P}.tcgen05_commit(md_accb") == 1
    assert loop.count(f"{P}.tcgen05_st(") == 1 and "md_tmem + 0" in loop
    _assert_in_order(
        loop,
        [
            f"{RT}.mbar_wait(md_accb, md_parity ^ 1)",
            "cute.arch.barrier()",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_stepb",
            f"{RT}.mbar_wait(md_stepb, md_i * 1 + 0 & 1)",
            f"{P}.tcgen05_ld(",
            f"{P}.tcgen05_st(",
            "cute.arch.barrier()",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_accb",
        ],
    )
    assert loop.count(f"{P}.tcgen05_mma(") == 4 + 4


def _facts() -> dag.CuteMmaDagFacts:
    facts = _bind_fwd(d=128, dv=128).config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    return facts


def _sizes(bm: int, bn: int) -> dict[int, object]:
    return {0: 1, 1: bm, 2: bn}


# Block ids of the fwd kernel: lead 0, root M 1, root N 2, rdim K 4.
def _resolved(bm: int, bn: int) -> dict[int, int]:
    return {0: 1, 1: bm, 2: bn, 4: 64}


@pytest.mark.parametrize(
    ("bm", "bn", "warps", "stages", "reason"),
    (
        (64, 64, 2, 4, "must be one of \\(4, 8\\) for tcgen05"),
        (32, 64, 8, 4, "needs \\(64, 128\\) rows"),
        (64, 8, 8, 4, "has no swizzled UMMA layout"),
        (64, 128, 8, 7, "cute_mma_dag_stages 7 must be one of"),
        (128, 128, 8, 8, "need .* B of shared memory"),
        (64, 64, 8, 4, None),
        (64, 16, 4, 2, None),
        (128, 128, 8, 4, None),
    ),
)
def test_config_reasons(
    bm: int, bn: int, warps: int, stages: int, reason: str | None
) -> None:
    result = dag.mma_dag_config_reason(
        _facts(), _sizes(bm, bn), warps, stages, "tcgen05"
    )
    if reason is None:
        assert result is None
    else:
        assert result is not None and re.search(reason, result), result


def test_geometry_helpers() -> None:
    assert tc.tcgen05_atom_bytes(32) == 32 and tc.tcgen05_atom_bytes(64) == 64
    assert tc.tcgen05_atom_bytes(128) == 128 and tc.tcgen05_atom_bytes(256) == 128
    assert tc.tcgen05_atom_bytes(48) is None and tc.tcgen05_atom_bytes(16) is None
    assert [tc.tcgen05_tmem_cols(n) for n in (8, 32, 64, 96, 128, 256)] == [
        32,
        32,
        64,
        128,
        128,
        256,
    ]
    facts = _facts()
    assert facts.tcgen05 is not None and not facts.tcgen05.general_loop
    # 64 x 64 bf16 operand tiles: two 8 KB slabs per stage.
    assert tc.tcgen05_stage_bytes(facts.tcgen05, [1, 64, 64, 64]) == 16384
    assert tc.tcgen05_stage_bytes(facts.tcgen05, [1, 128, 128, 64]) == 32768
    assert tc.tcgen05_smem_bytes(facts, [1, 64, 64, 64], 8, True) == (
        8 * 16384 + 2 * 64 * 64 * 2 + 8 * 11 + 16
    )
    assert tc.tcgen05_slot_columns(facts, [1, 64, 8, 64]) == 32
    assert tc.tcgen05_slot_columns(facts, [1, 64, 96, 64]) == 96


def test_repair_keeps_the_mode_where_a_geometry_exists() -> None:
    facts = _facts()
    assert dag.mma_dag_repair(facts, _sizes(64, 64), 2, 4, "tcgen05") == (
        _resolved(64, 64),
        4,
        4,
    )
    # Too much shared memory: fewer stages before other tiles.
    assert dag.mma_dag_repair(facts, _sizes(128, 128), 8, 8, "tcgen05") == (
        _resolved(128, 128),
        8,
        4,
    )
    repaired = dag.mma_dag_repair(facts, _sizes(32, 24), 8, 4, "tcgen05")
    assert repaired is not None and repaired[0][1] in (64, 128)
    assert repaired[0][2] in (64, 128, 32, 16)


def test_normalize_repairs_or_refuses_tcgen05_configs() -> None:
    bound = _bind_fwd()
    spec = bound.config_spec
    with bound.env:
        with pytest.raises(InvalidConfig, match="cute_mma_dag='tcgen05'"):
            spec.normalize(_config(64, 64, warps=2).config)
        repaired = _config(64, 64, warps=2).config
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired["cute_mma_dag"] == "tcgen05"
        assert repaired["cute_mma_dag_warps"] == 4
        repaired = _config(32, 64, warps=8).config
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired["cute_mma_dag"] == "tcgen05"
        assert repaired["block_sizes"][0] == 64
        assert repaired["cute_mma_dag_warps"] == 8


def test_viability_prescreen_follows_the_mode() -> None:
    bound = _bind_fwd()
    backend = bound.env.backend
    spec = bound.config_spec
    assert backend.autotune_config_is_viable(spec, _config(64, 64, warps=8))
    assert not backend.autotune_config_is_viable(spec, _config(64, 64, warps=2))
    assert not backend.autotune_config_is_viable(spec, _config(32, 64, warps=8))
    assert backend.autotune_config_is_viable(
        spec,
        helion.Config(
            block_sizes=[32, 64],
            cute_mma_dag="warp",
            cute_mma_dag_warps=2,
            cute_mma_dag_stages=2,
        ),
    )


def test_an_illegal_tcgen05_config_fails_closed() -> None:
    bound = _bind_fwd()
    with pytest.raises((InvalidConfig, BackendUnsupported), match="cute_mma_dag"):
        bound.to_code(_config(64, 64, warps=2))
    # The planner refuses what normalize cannot see: a config that names
    # the mode on a program whose facts do not admit it.
    bound.config_spec.target_device_capability = (9, 0)
    with pytest.raises(BackendUnsupported, match="cute_mma_dag"):
        bound.to_code(_config(64, 64))


# --------------------------------------------------------------------------
# Generated code
# --------------------------------------------------------------------------


def test_renders_the_vanilla_forward_recurrence() -> None:
    source = _source(_bind_fwd(), _config(64, 64, warps=8, stages=4))
    body = _kernel_body(source)
    assert "block=(256, 1, 1)" in source
    assert WARP_RT + ".mma_bf16(" not in body and "ldmatrix" not in body
    # Two tensor maps (k, v) built by the host wrapper: [BH, N, C, D] in TMA
    # order (D, C, N, BH), a box of one 64-row swizzle atom per chunk row.
    assert "'kind': 'helion_mma_dag_tma'" in source and "'tma_count': 2" in source
    assert (
        "'tma0_dims': [3, 2, 1, 0], 'tma0_box': [64, 64, 1, 1], 'tma0_swizzle': 's128b'"
        in source
    )
    assert f"md_tma0: cutlass.GridConstant[{RT}.cuda.TensorMap]" in body
    # TMEM: 64 columns, allocated and freed by warp 0 once.
    assert body.count(f"{P}.tcgen05_alloc(md_tslot, 64,") == 1
    assert body.count(f"{P}.tcgen05_dealloc(md_acc0, 64,") == 1
    assert body.count(f"{P}.mbarrier_init(md_full") == 4
    assert body.count(f"{P}.mbarrier_init(md_accb") == 1
    # No epilogue: no epilogue tiles, no exchange, no epilogue commit.
    assert f"{P}.tcgen05_commit(md_eacc" not in body
    assert f"{RT}.mbar_wait(md_efull" not in body and "md_row64" in body
    # Four K steps per iteration, one commit; the prologue issues three
    # iterations' tiles and the loop refills one per iteration.
    loop = _loop(body)
    assert loop.count(f"{P}.tcgen05_mma(") == 4
    assert loop.count(f"{P}.tcgen05_commit(md_accb") == 1
    assert body.count(f"{P}.cp_async_bulk_tensor_shared_cta_global(") == 8
    assert body.count(f"{P}.mbarrier_arrive_expect_tx(") == 4
    assert "if md_i + 3 < 8:" in loop
    assert "md_stage = md_i % 4" in loop and "md_round = md_i // 4 & 1" in loop
    # MN-major descriptors: slab stride 8 KB, eight rows of 128 B per atom.
    assert "leading_byte_offset=8192, stride_byte_offset=1024" in loop
    assert f"layout={P}.Tcgen05SmemSwizzle.SWIZZLE_128B" in loop
    assert (
        "advance_start_address(2048)" in loop and "advance_start_address(6144)" in loop
    )
    assert "a_major=1, b_major=1" in body
    # Ordering: the epilogue warps' branch -- acc wait, tcgen05.ld, fence,
    # barrier, full wait, MMAs, commit, then the snapshot pack into the
    # staging tile (under the MMA) and the hand-off barrier; the store
    # warps' branch -- barrier, the ring refill (warp 4, off the MMA warp),
    # hand-off barrier, drain.  Both branches run two barriers.
    order = [
        f"{RT}.mbar_wait(md_accb, md_parity ^ 1)",
        "if md_epi:",
        f"{P}.tcgen05_ld(",
        f"{P}.tcgen05_wait(kind={P}.Tcgen05Wait.LOAD)",
        f"{P}.tcgen05_fence({P}.Tcgen05Fence.BEFORE_THREAD_SYNC)",
        "cute.arch.barrier()",
        f"{RT}.mbar_wait(md_full + md_stage, md_round)",
        f"{P}.tcgen05_mma(",
        f"{P}.tcgen05_commit(md_accb",
        f"{WARP_RT}.sts_v4_b32(",
        "cute.arch.barrier()",
        "else:",
        "cute.arch.barrier()",
        "if md_warp == 4:",
        f"{P}.cp_async_bulk_tensor_shared_cta_global(",
        "cute.arch.barrier()",
        f"{WARP_RT}.lds_v4_b32(",
        f"{WARP_RT}.stg_v4_b32(",
    ]
    _assert_in_order(loop, order)
    iteration = loop.split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)[0]
    assert iteration.count("cute.arch.barrier()") == 4
    assert "if md_warp >= 4:" not in loop
    # The pack is not ahead of the barrier that gates the MMA issue.
    assert loop.index(f"{WARP_RT}.sts_v4_b32(") > loop.index(f"{P}.tcgen05_mma(")
    # The MMA warp issues no refill.
    warp0 = loop[loop.index("if md_warp == 0:") : loop.index("else:")]
    assert f"{P}.cp_async_bulk_tensor_shared_cta_global(" not in warp0
    # No rescale round trip without a decay.
    assert f"{P}.tcgen05_st(" not in loop
    # The staging tile follows the ring (4 x 16 KB) and is double buffered.
    assert "md_s0 + 65536 + md_parity * 8192" in loop
    assert "alloc_smem(cutlass.Uint8, 81920, alignment=1024)" in body


def test_four_warps_store_the_snapshot_by_tma() -> None:
    # Without store warps the epilogue warps drained the staging tile
    # themselves, on the chain (59 of 259 us on fwd_h_delta at s2): thread 0
    # now stores it by TMA (the staging swizzle is TMA's).  Every warp is
    # an epilogue warp, so the loop body needs no ``md_epi`` branch: the
    # TMEM load alone precedes the barrier that gates the MMA issue; the
    # pack, the staging writes and their proxy fence run under the MMA,
    # and a second barrier hands the tile to the store thread, which waits
    # for the previous iteration's group before the next barrier (the
    # stage-in reusing that buffer follows it).  The ring refill stays with
    # the MMA warp after its commit, under the MMA (130 -> 122 us on the s2
    # vanilla forward, 177 -> 162 us on the gated one).
    source = _source(_bind_fwd(), _config(64, 64, warps=4, stages=2))
    body = _kernel_body(source)
    assert "'tma_count': 3" in source
    assert (
        "'tma2_dims': [3, 2, 1, 0], 'tma2_box': [64, 64, 1, 1], 'tma2_swizzle': 's128b'"
        in source
    )
    loop = _loop(body)
    assert "if md_warp >= 4:" not in loop and "if md_epi:" not in loop
    assert f"{WARP_RT}.stg_v4_b32(" not in loop and f"{WARP_RT}.lds_v4_b32(" not in loop
    _assert_in_order(
        loop,
        [
            f"{RT}.mbar_wait(md_accb, md_parity ^ 1)",
            f"{P}.tcgen05_ld(",
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.BEFORE_THREAD_SYNC)",
            "cute.arch.barrier()",
            "if md_warp == 0:",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_accb",
            "if md_i + 1 < 8:",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(",
            f"{WARP_RT}.sts_v4_b32(",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            "if md_tidx == 0:",
            (
                f"{P}.cp_async_bulk_tensor_global_shared_cta(md_tma2.get_ptr(), "
                "md_smem + (32768 + md_parity * 8192), ["
            ),
            f"{P}.cp_async_bulk_commit_group()",
            f"{P}.cp_async_bulk_wait_group(1, read=True)",
        ],
    )
    iteration = loop.split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)[0]
    assert iteration.count("cute.arch.barrier()") == 2
    assert "if md_warp == 1:" not in iteration
    assert loop.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 1
    # The issue with its group wait, and the final drain after the loop.
    assert loop.count("if md_tidx == 0:") == 2
    assert f"{P}.cp_async_bulk_wait_group(0)" in loop
    assert "alloc_smem(cutlass.Uint8, 49152, alignment=1024)" in body
    assert "md_s0 + 32768 + md_parity * 8192" in loop


def test_renders_the_seeded_row_rescaled_forward() -> None:
    body = _kernel_body(
        _source(_bind_fwd("diag", has_h0=True), _config(64, 64, warps=8, stages=2))
    )
    seed, loop = body.split("for md_i in cutlass.range(", 1)
    # The seed tile is read in pairs and stored to TMEM once.
    assert f"{WARP_RT}.ldg_b32(" in seed and seed.count(f"{P}.tcgen05_st(") == 1
    # The row decay is one exp per thread per iteration, applied to every
    # column and written back before the MMA.
    assert loop.count(f"{P}.tcgen05_st(") == 1
    assert loop.count("cute.math.exp") == 1
    st = loop.index(f"{P}.tcgen05_st(")
    assert st < loop.index("cute.arch.barrier()") < loop.index(f"{P}.tcgen05_mma(")
    assert loop.index(f"{P}.tcgen05_wait(kind={P}.Tcgen05Wait.STORE)") < loop.index(
        "cute.arch.barrier()"
    )
    # The snapshot is packed from the pre-rescale registers after the MMA
    # issue (the rescale wrote its own arrays to tensor memory).
    assert loop.index(f"{WARP_RT}.sts_v4_b32(") > loop.index(f"{P}.tcgen05_mma(")
    assert loop.index(f"{WARP_RT}.sts_v4_b32(md_srow") > st
    assert (
        "md_rs"
        not in loop[loop.index(f"{WARP_RT}.sts_v4_b32(") :].split(
            "cute.arch.barrier()"
        )[0]
    )


def _assert_pairs_step_a_column(
    code: str, count: int, *, readonly: bool = True, stride_bytes: int = 128
) -> None:
    """``count`` pairs, prefetched (``readonly``) or loaded on demand, each
    loading its second element a column (``stride_bytes``) past its first,
    not the next element (the next row's)."""
    pairs = pair_load_columns(code, readonly=readonly)
    assert len(pairs) == count, pairs
    assert all(hi == lo + 1 and stride == stride_bytes for lo, hi, stride in pairs), (
        pairs
    )


def test_a_seed_over_transposed_storage_loads_each_pair_by_column() -> None:
    # The h0 seed's pairs (``transposed_seed_fwd``), before their store to
    # tensor memory.
    body = _kernel_body(
        _source(transposed_seed_fwd(), _config(64, 64, warps=8, stages=2))
    )
    seed = body.split("for md_i in cutlass.range(", 1)[0]
    _assert_pairs_step_a_column(seed, 16)
    assert f"{WARP_RT}.ldg_b32(" not in seed


def test_a_gram_seed_over_transposed_storage_loads_each_pair_by_column() -> None:
    # The anchored WY transform's carries seeded from a transposed gram
    # (``transposed_gram_wy``) on the regions emitter, before the first
    # accumulator read.
    body = _kernel_body(
        _source(transposed_gram_wy(), _config(32, 64, warps=4, stages=1))
    )
    seed = body[: body.index(f"{P}.tcgen05_ld(")]
    _assert_pairs_step_a_column(seed, 32)
    assert f"{WARP_RT}.ldg_b32(" not in seed


def test_a_derived_value_over_transposed_storage_loads_each_pair_by_column() -> None:
    # The delta pass's ``u - w @ h`` over a transposed u
    # (``transposed_u_delta``): the iteration's prefetch loads u's pairs
    # singly.
    body = _kernel_body(_source(transposed_u_delta(), _config(32, warps=4, stages=4)))
    loop = body.split("for md_i in cutlass.range(", 1)[1]
    _assert_pairs_step_a_column(loop, 8)


def test_a_root_derived_value_over_transposed_storage_loads_each_pair_by_column() -> (
    None
):
    # The seed ``acc += 2.0 * grad_out * s`` is derived at the root, outside
    # any iteration's prefetch: over a transposed grad_out
    # (``transposed_grad_seed_dx``, columns 512 bytes apart) its pairs load
    # on demand.
    body = _kernel_body(
        _source(transposed_grad_seed_dx(), _config(64, 64, 64, warps=4, stages=2))
    )
    seed = body.split("for md_i in cutlass.range(", 1)[0]
    _assert_pairs_step_a_column(seed, 16, readonly=False, stride_bytes=512)


def test_renders_the_scalar_decay_forward_with_an_in_place_pass() -> None:
    body = _kernel_body(
        _source(_bind_fwd("scalar"), _config(64, 64, warps=8, stages=4))
    )
    prologue, loop = body.split("for md_i in cutlass.range(", 1)
    # Both tiles arrive by TMA; the v tile is rewritten in place (exp2 of
    # the K-vector decay, one load and exp2 per packet row) by every thread
    # after the slot's full barrier and before this iteration's acc wait
    # (its previous reader, MMA(i - 4), completed one iteration ago), then
    # published to the async proxy.
    assert "'tma_count': 2" in body
    assert f"{WARP_RT}.lds_v4_b32(" not in prologue
    wait = loop.index(f"{RT}.mbar_wait(md_full + md_stage, md_round)")
    lds = loop.index(f"{WARP_RT}.lds_v4_b32(")
    fence = loop.index("cute.arch.fence_proxy(kind='async.shared', space='cta')")
    acc = loop.index(f"{RT}.mbar_wait(md_accb, md_parity ^ 1)")
    assert acc < wait < lds < fence < loop.index("cute.arch.barrier()")
    # The two packets of a thread read their row's decay from the lane that
    # evaluated it (one exp2 per lane, one shuffle per packet).
    assert loop[wait:fence].count("exp2(") == 1
    assert loop[wait:fence].count("cute.arch.shuffle_sync(") == 2
    # The decay scalar and the two K-vector rows of this thread come from
    # registers loaded one iteration ahead (after the MMA issue, guarded by
    # the trip count); the pass itself issues no global loads.
    assert loop[wait:fence].count(f"{WARP_RT}.ldg_f32(") == 0
    assert prologue.count("= cutlass.Float32(0.0)") >= 3
    refill = loop.index("md_ax0 = ")
    assert loop.index(f"{P}.tcgen05_commit(") < refill
    assert "if md_i + 1 < 8:" in loop[:refill]
    # Once per branch of the split iteration (the epilogue warps' after the
    # MMA issue, the store warps' after the barrier): the decay scalar and
    # the lane's K-vector row, two per thread.
    epi, store = loop.split("else:", 1)
    assert epi.count(f"{WARP_RT}.ldg_f32(") == 2
    assert store.count(f"{WARP_RT}.ldg_f32(") == 2
    # 512 packets over 256 threads, plus the staging packets.
    assert loop.count(f"{WARP_RT}.sts_v4_b32(") == 2 + 4
    # The leaves stay fp32 and the pack rounds once: no per-element casts
    # (the per-row decay keeps its own rounding, once per packet).
    assert loop[wait:fence].count("cutlass.BFloat16(") <= 2
    # The scalar decay rescales the carry.
    assert loop.count(f"{P}.tcgen05_st(") == 1
    # Warp 0 does not wait the full barrier twice.
    assert loop.count(f"{RT}.mbar_wait(md_full") == 1
    # The passes do not change the vanilla program.
    vanilla = _loop(
        _kernel_body(_source(_bind_fwd(), _config(64, 64, warps=4, stages=2)))
    )
    assert (
        f"{P}.prefetch_l1(" not in vanilla
        and f"{WARP_RT}.lds_v4_b32("
        not in vanilla[: vanilla.index("cute.arch.barrier()")]
    )


def test_renders_the_reversed_scaled_backward_with_fp32_stores() -> None:
    body = _kernel_body(_source(_bind_bwd(), _config(64, 64, warps=8, stages=4)))
    loop = _loop(body)
    # Reversed index in the TMA coordinates (the refill runs three
    # iterations ahead) and the store base.
    assert "cutlass.Int32(7 + -1 * (md_i + 3))" in loop
    assert "cutlass.Int64(7 + -1 * md_i)" in loop
    # fp32 snapshots: 16 packets per row into a 16 KB staging buffer.
    assert loop.count(f"{RT}.sts_v4_f32(") == 8
    assert "md_s0 + 65536 + md_parity * 16384" in loop
    assert loop.count(f"{WARP_RT}.stg_v4_b32(") == 8
    # q * scale is an in-place rewrite of the landed tile (two packets per
    # thread) with the rounding folded into the pack.
    assert "* scale" in loop and loop.count(f"{WARP_RT}.sts_v4_b32(") == 2
    assert "cutlass.BFloat16(" not in loop
    # The scaled operand is read transposed: the K-vector decay of the
    # scalar mode indexes the packet row, not its columns.
    scalar = _loop(
        _kernel_body(_source(_bind_bwd("scalar"), _config(64, 64, warps=4, stages=4)))
    )
    pass_body = scalar[: scalar.index("cute.arch.fence_proxy(")]
    # Four packets per thread over 128 threads: each lane evaluates one row's
    # exp2 of a row value loaded one iteration ahead, the packets shuffle it.
    assert pass_body.count("exp2(") == 1 and "md_pch * 8" not in pass_body
    assert pass_body.count("cute.arch.shuffle_sync(") == 4
    assert pass_body.count(f"{WARP_RT}.ldg_f32(") == 0
    # One prefetched row per lane plus the decay scalar.
    assert scalar.count("md_ax1 = ") == 1 and "md_ax2" not in scalar


def test_narrow_tiles_use_the_narrow_swizzles() -> None:
    body = _kernel_body(_source(_bind_fwd(), _config(64, 32, warps=4, stages=2)))
    assert "'tma1_box': [32, 64, 1, 1], 'tma1_swizzle': 's64b'" in body
    assert f"layout={P}.Tcgen05SmemSwizzle.SWIZZLE_64B" in body
    assert "n_dim=32, m_dim=64" in body
    assert f"{P}.tcgen05_alloc(md_tslot, 32," in body
    wide = _kernel_body(
        _source(_bind_fwd(d=128, dv=128), _config(128, 128, warps=8, stages=2))
    )
    # 128-wide tiles are two swizzle atoms side by side: two boxes per
    # operand per stage, the MN-major slab stride of one box.
    assert wide.count(f"{P}.cp_async_bulk_tensor_shared_cta_global(") == 8
    assert "cutlass.Int32(md_a1 + 64)" in wide
    assert "leading_byte_offset=8192, stride_byte_offset=1024" in wide
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in wide
    assert "md_rowok" not in wide and "md_row128 = md_warp % 4 * 32 + md_lane" in wide


def test_renders_the_k_loop_epilogue_through_an_exchange_tile() -> None:
    body = _kernel_body(_source(_bind_fwd_o(), _config(1, 128, 64, warps=4, stages=4)))
    prologue, rest = body.split("for md_i in cutlass.range(", 1)
    loop, epilogue = rest.split(f"{RT}.mbar_wait(md_accb, 2 - 0 - 1 & 1)", 1)
    # Three loop tiles (q shared by both dots, h, k) and the epilogue v tile
    # arrive by TMA; the epilogue tile has its own barrier.
    assert "'tma_count': 4" in body
    assert f"{P}.mbarrier_arrive_expect_tx(md_efull, 16384)" in prologue
    assert f"{P}.mbarrier_init(md_efull, 1)" in prologue
    # Two fragments: o_cross [64, 128] at column 0, attn [64, 64] at 128.
    assert f"{P}.tcgen05_alloc(md_tslot, 256," in prologue
    assert f"md_acc1 = cutlass.inttoptr(md_tmem + 128, {RT}.TMEM_SPACE" in prologue
    # Loop: q K-major A for both dots, h MN-major B, k^T K-major B.
    assert "n_dim=128, m_dim=64, a_major=0, b_major=1" in prologue
    assert "n_dim=64, m_dim=64, a_major=0, b_major=0" in prologue
    assert loop.count(f"{P}.tcgen05_mma(") == 8
    assert loop.count(f"{P}.tcgen05_commit(md_accb") == 1
    # No epilogue-warp work in the loop: no TMEM round trip, no snapshot.
    assert loop.count(f"{P}.tcgen05_ld(") == 0 and "if md_epi" not in loop
    assert loop.count("cute.arch.barrier()") == 1
    # Epilogue: the masked attention row (lanes 0-15 of each quadrant own a
    # row of the 64-row fragment) is packed into the UMMA exchange tile
    # (eight 16-byte packets per row), published to the async proxy and
    # read as the K-major A operand of the tensor-core dot accumulating onto
    # o_cross; one commit, then the store through the staging tile.
    order = [
        f"{RT}.mbar_wait(md_efull, 0)",
        "if md_epi:",
        f"{P}.tcgen05_ld(",
        f"{WARP_RT}.sts_v4_b32(md_s0 + 131072 + md_row64 * 128",
        "cute.arch.fence_proxy(kind='async.shared', space='cta')",
        f"{P}.tcgen05_fence({P}.Tcgen05Fence.BEFORE_THREAD_SYNC)",
        "cute.arch.barrier()",
        "if md_warp == 0:",
        f"{P}.Tcgen05SmemDesc.build(md_s0 + 131072, leading_byte_offset=16",
        f"{P}.Tcgen05SmemDesc.build(md_s0 + 139264, leading_byte_offset=8192",
        f"{P}.tcgen05_mma(",
        f"{P}.tcgen05_commit(md_eacc",
        f"{RT}.mbar_wait(md_eacc, 0)",
        f"{P}.tcgen05_ld(",
        "md_srow = md_s0 + 0 + md_row64 * 128",
        f"{WARP_RT}.stg_v4_b32(",
        f"{P}.tcgen05_dealloc(md_acc0, 256,",
    ]
    _assert_in_order(epilogue, order)
    # Every lane holds half a row (16x32bx2): four packets per thread.
    exchange = epilogue[: epilogue.index("cute.arch.fence_proxy(")]
    assert exchange.count(f"{WARP_RT}.sts_v4_b32(") == 4
    assert epilogue.count(f"{P}.tcgen05_mma(") == 4
    assert "md_idesc2, True)" in epilogue
    assert epilogue.count(f"{P}.tcgen05_commit(md_eacc") == 1
    # The store evaluates ``(o * scale)`` per element with the rounding in
    # the pack: 1024 packets over 128 threads.
    assert epilogue.count(f"{WARP_RT}.stg_v4_b32(") == 8
    assert "cutlass.BFloat16(" not in epilogue
    assert f"{P}.tcgen05_st(" not in epilogue


def test_gated_epilogue_side_loads_go_out_under_the_last_mmas() -> None:
    # fwd_o with decay: the exchange's ``exp2((gc_i - gc_j) * RCP_LN2)`` and
    # the o_cross rescale's ``exp2(gc_i * RCP_LN2)`` read the chunk's decay
    # row per element.  The thread's row value and its 32 half-row column
    # values take one register each, defined ahead of the loop and loaded
    # in the last iteration between the MMA issue and the accumulator wait
    # (the drain after a one-trip loop is immediate: loads issued there
    # stall the epilogue's first subtraction for a memory round trip); the
    # epilogue issues no global load of its own and the exchange and the
    # rescale share the row register.
    body = _kernel_body(
        _source(_bind_fwd_o(True), _config(1, 128, 128, warps=4, stages=1))
    )
    prologue, rest = body.split("for md_i in cutlass.range(0, 1):", 1)
    loop, epilogue = rest.split(f"{RT}.mbar_wait(md_accb, 1 - 0 - 1 & 1)", 1)
    assert [line.strip() for line in prologue.splitlines() if "md_ex" in line] == [
        f"md_ex{i} = cutlass.Float32(0.0)" for i in range(33)
    ]
    issue, wait = loop.split(f"{RT}.mbar_wait(md_accb, md_parity)", 1)
    assert f"{P}.tcgen05_commit(md_accb" in issue and "md_ex" not in wait
    guarded = issue.split("if md_i + 1 == 1:", 1)[1]
    loads = [line.strip() for line in guarded.splitlines() if line.strip()]
    assert len(loads) == 33
    assert re.fullmatch(
        rf"md_ex0 = {WARP_RT}\.ldg_f32\(md_base_\d+ \+ cutlass\.Int64\(md_row64\) \* 4(?:, nc=True)?\)",
        loads[0],
    )
    assert re.fullmatch(
        rf"md_ex1 = {WARP_RT}\.ldg_f32\(md_base_\d+ \+ cutlass\.Int64\(md_cb1 \+ 0\) \* 4(?:, nc=True)?\)",
        loads[1],
    )
    assert loads[32].startswith("md_ex32 = ") and "(md_cb1 + 31) * 4" in loads[32]
    assert "ldg_" not in epilogue
    reads = collections.Counter(re.findall(r"= (md_ex\d+)$", epilogue, re.MULTILINE))
    assert reads["md_ex0"] == 2
    assert all(reads[f"md_ex{i}"] == 1 for i in range(1, 33))
    # Without decay the epilogue reads no vector: nothing is hoisted.
    plain = _kernel_body(
        _source(_bind_fwd_o(), _config(1, 128, 128, warps=4, stages=1))
    )
    assert "md_ex" not in plain and "ldg_" not in plain


def test_renders_the_transposed_and_shared_exchange_tiles() -> None:
    # dv: attn^T is the MN-major A operand of the epilogue dot read from the
    # exchange tile written at the fragment's own coordinates; dh arrives as
    # a raw fp32 tile converted in place by every thread.
    body = _kernel_body(_source(_bind_dv(), _config(1, 128, 64, warps=4, stages=2)))
    prologue, rest = body.split("for md_i in cutlass.range(", 1)
    loop, epilogue = rest.split(f"{RT}.mbar_wait(md_accb, 2 - 0 - 1 & 1)", 1)
    assert "n_dim=128, m_dim=64, a_major=1, b_major=1" in prologue
    assert loop.index(f"{RT}.mbar_wait(md_full + md_stage, md_round)") < loop.index(
        f"{RT}.lds_v4_f32("
    )
    assert loop.count(f"{WARP_RT}.sts_v2_b32(") == 16
    assert loop.count(f"{RT}.mbar_wait(md_full") == 1
    a_desc = epilogue.index(
        f"{P}.Tcgen05SmemDesc.build(md_s0 + 147456, leading_byte_offset=8192"
    )
    assert (
        epilogue.index(f"{WARP_RT}.sts_v4_b32(md_s0 + 147456 + md_row64 * 128") < a_desc
    )
    # dqk: one dA exchange tile read K-major (dq) and MN-major (dk) by the
    # two epilogue dots, issued back to back under one commit; the two
    # stores drain the one staging tile in turn.
    body = _kernel_body(
        _source(_bind_dqk(gated=True), _config(1, 64, 64, warps=4, stages=2))
    )
    prologue, rest = body.split("for md_i in cutlass.range(", 1)
    loop, epilogue = rest.split(f"{RT}.mbar_wait(md_accb, 2 - 0 - 1 & 1)", 1)
    assert f"{P}.tcgen05_alloc(md_tslot, 256," in prologue
    assert "md_acc2 = cutlass.inttoptr(md_tmem + 128," in prologue
    assert loop.count(f"{P}.tcgen05_mma(") == 12
    descs = [
        line for line in epilogue.splitlines() if f"{P}.Tcgen05SmemDesc.build(" in line
    ]
    assert len(descs) == 4
    bases = [desc.split("build(")[1].split(",")[0] for desc in descs]
    assert bases[0] == bases[2] and len(set(bases)) == 3
    assert "leading_byte_offset=16" in descs[0]
    assert "leading_byte_offset=8192" in descs[2]
    # The exchange tile is written once (eight packets per row) before the
    # first dot; the two stores stage eight packets each.
    first_mma = epilogue.index(f"{P}.tcgen05_mma(")
    assert epilogue[:first_mma].count(f"{WARP_RT}.sts_v4_b32(") == 4
    second_dot = epilogue.index("md_idesc4")
    assert epilogue[first_mma:second_dot].count(f"{WARP_RT}.sts_v4_b32(") == 0
    assert epilogue.count(f"{WARP_RT}.sts_v4_b32(") == 4 + 2 * 4
    assert epilogue.count(f"{P}.tcgen05_mma(") == 8
    assert epilogue.count(f"{P}.tcgen05_commit(md_eacc") == 1
    # The gated accumulators are rescaled in TMEM before the issue (one
    # tcgen05.st per 64 columns each) and the mask / decay are evaluated per
    # exchange element with exp through the backend's lowering.
    assert epilogue.count(f"{P}.tcgen05_st(") == 2
    assert epilogue.index(f"{P}.tcgen05_st(") < epilogue.index(f"{P}.tcgen05_mma(")
    assert epilogue.count("= md_s0 + 0 + md_row64 * 128") == 2
    assert epilogue.count(f"{WARP_RT}.stg_v4_b32(") == 2 * 4


def test_delta_state_kernels_admit_the_mode_with_loop_exchanges() -> None:
    # fwd_h_delta: the carry feeds the first dot and the derived value the
    # second, both through exchange tiles rewritten every iteration; the
    # derived value holds one row of its input (the dot) and its own.
    facts = _bind_fwd_h_delta().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    tc_facts = facts.tcgen05
    assert [(x.slot, x.region) for x in tc_facts.exchanges] == [
        (0, "loop"),
        (1, "loop"),
    ]
    assert [t.region for t in tc_facts.tiles] == ["loop", "loop"]
    assert tc_facts.derived_cols == ((1, 1),)
    assert tc_facts.loop_stores == ((0, 2), (1, 2))
    assert tc_facts.general_loop
    # dstate: attn, the carry and dvni as loop operands; two derived values
    # (the dvni sum in the gated form, the carry update).
    facts = _bind_dstate(gated=True).config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert [x.slot for x in facts.tcgen05.exchanges] == [1, 0, 2]
    assert len(facts.tcgen05.derived_cols) == 2
    # Both admit the mode and seed it first (its snapshots staged), then
    # the warp ladder.
    for bind in (
        _bind_fwd_h_delta,
        lambda: _bind_fwd_h_delta(gated=True),
        _bind_dstate,
        lambda: _bind_dstate(gated=True),
    ):
        spec = bind().config_spec
        assert spec.cute_mma_dag is not None
        assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
        first = spec.compiler_seed_configs[0].config
        assert first["cute_mma_dag"] == "tcgen05"
        assert first["cute_mma_dag_store"] == "staged"
        assert spec.default_config().config["cute_mma_dag"] == "tcgen05"
        modes = [c.config["cute_mma_dag"] for c in spec.compiler_seed_configs]
        assert "tcgen05" in modes and "warp" in modes
    # A derived value over wide rows is refused: fwd_h_delta at bdv 128
    # holds two 128-column rows per thread.
    facts = _bind_fwd_h_delta().config_spec.cute_mma_dag_facts
    assert facts is not None
    reason = tc.tcgen05_config_reason(facts, [1, 128, 128, 64], 4, 1)
    assert reason is not None and "derived value holds" in reason


def test_renders_the_delta_loop_in_program_order() -> None:
    body = _kernel_body(_source(_bind_fwd_h_delta(), _config(32, warps=4, stages=4)))
    prologue, rest = body.split("for md_i in cutlass.range(", 1)
    loop, epilogue = rest.split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)
    # One intermediate commit per iteration (dot1 -> vnew -> dot2).
    assert f"{P}.mbarrier_init(md_stepb, 1)" in prologue
    assert loop.count(f"{P}.tcgen05_commit(md_stepb") == 1
    assert loop.count(f"{P}.tcgen05_commit(md_accb") == 1
    assert f"{RT}.mbar_wait(md_stepb, md_i * 1 + 0 & 1)" in loop
    assert loop.count("cute.arch.barrier()") == 2
    # Block 0: the carry snapshot and the carry's exchange tile (bf16 pack
    # of the 128-row carry into the fixed region, MN-major B of dot1);
    # block 1: the derived value from the dot result and the u pairs, its
    # body store, the exchange of its cast for dot2, and the TMEM write.
    _assert_in_order(
        loop,
        [
            f"{RT}.mbar_wait(md_accb, md_parity ^ 1)",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(",
            "if md_epi:",
            f"{P}.tcgen05_ld(",
            f"{WARP_RT}.sts_v4_b32(md_srow",
            f"{WARP_RT}.sts_v4_b32(md_s0 + 131072 + md_row128 * 64",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            "if md_warp == 0:",
            f"{RT}.mbar_wait(md_full + md_stage, md_round)",
            f"{P}.Tcgen05SmemDesc.build(md_s0 + 131072, leading_byte_offset=8192",
            f"{P}.tcgen05_mma(",
            "if md_tidx == 0:",
            f"{P}.cp_async_bulk_tensor_global_shared_cta(",
            f"{P}.cp_async_bulk_commit_group()",
            f"{P}.cp_async_bulk_wait_group(2, read=True)",
            f"{P}.tcgen05_commit(md_stepb",
            f"{RT}.mbar_wait(md_stepb, md_i * 1 + 0 & 1)",
            "if md_epi:",
            f"{P}.tcgen05_ld(",
            "md_dr_0 = cutlass.Array(cutlass.Float32, 16, alignment=16)",
            f"{WARP_RT}.unpack_bf16x2(md_u",
            f"{WARP_RT}.sts_v4_b32(md_srow_1",
            f"{WARP_RT}.sts_v4_b32(md_s0 + 139264 + md_row64 * 64",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            f"{P}.Tcgen05SmemDesc.build(md_s0 + 139264, leading_byte_offset=4096",
            f"{P}.tcgen05_mma(",
            "if md_tidx == 0:",
            f"{P}.cp_async_bulk_tensor_global_shared_cta(",
            f"{P}.cp_async_bulk_commit_group()",
            f"{P}.cp_async_bulk_wait_group(2, read=True)",
            f"{P}.tcgen05_commit(md_accb",
        ],
    )
    # The snapshot and the v_new rows go out by TMA from their staging
    # tiles: two bulk groups per iteration, each issue waiting until at most
    # two are pending (the previous iteration's are read out before the
    # commit that gates the stage-ins reusing their buffers).
    assert loop.count(f"{WARP_RT}.stg_b32(") == 0
    assert loop.count(f"{WARP_RT}.stg_v4_b32(") == 0
    assert loop.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 2
    assert loop.count(f"{P}.cp_async_bulk_commit_group()") == 2
    assert loop.count(f"{P}.cp_async_bulk_wait_group(2, read=True)") == 2
    # dot1: w K-major A, the carry MN-major B into slot 1 from zero; dot2:
    # k^T MN-major A, vnew MN-major B accumulating into the carry.
    assert "n_dim=32, m_dim=64, a_major=0, b_major=1" in prologue
    assert "n_dim=32, m_dim=128, a_major=1, b_major=1" in prologue
    assert "md_idesc0, False)" in loop and "md_idesc1, True)" in loop
    # The derived value is read only in its block: no tensor-memory write;
    # the exchange packs the derived arrays; the u pairs are loaded at the
    # iteration top, before the acc wait.
    assert loop.count(f"{P}.tcgen05_st(") == 0 and loop.count(f"{P}.tcgen05_ld(") == 2
    assert "= md_dr_0[0]" in loop and "= md_dr_0[15]" in loop
    assert loop.index(f"{WARP_RT}.ldg_b32(") < loop.index(
        f"{RT}.mbar_wait(md_accb, md_parity ^ 1)"
    )
    assert loop.count(f"{WARP_RT}.ldg_b32(") == 8
    # dstate: four blocks (attn | dv_i + dv_i_1 | dS + dot_4 | dS - dot_4),
    # two step commits, the trailing derived value after the acc wait.
    body = _kernel_body(_source(_bind_dstate(), _config(32, warps=4, stages=2)))
    loop = body.split("for md_i in cutlass.range(", 1)[1].split(
        f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1
    )[0]
    assert loop.count(f"{P}.tcgen05_commit(md_stepb") == 2
    assert loop.count("cute.arch.barrier()") == 3
    assert f"{RT}.mbar_wait(md_stepb, md_i * 2 + 0 & 1)" in loop
    assert f"{RT}.mbar_wait(md_stepb, md_i * 2 + 1 & 1)" in loop
    assert loop.count(f"{RT}.mbar_wait(md_accb, md_parity)") == 1
    assert loop.index(f"{RT}.mbar_wait(md_accb, md_parity)") > loop.rindex(
        f"{P}.tcgen05_commit(md_accb"
    )
    # attn: q and k K-major; the transposed attn (k rows, q rows) is read
    # straight as the K-major A of dv_i with do_i MN-major; dv_i_1
    # accumulates onto it in the same batch.
    assert re.search(r"md_idesc0 = .*n_dim=64, m_dim=64, a_major=0, b_major=0", body)
    assert re.search(r"md_idesc1 = .*n_dim=32, m_dim=64, a_major=0, b_major=1", body)
    # attn K = 128, dv_i K = 64, dv_i_1 K = 128, dS K = 64, dot_4 K = 64.
    assert loop.count(f"{P}.tcgen05_mma(") == 8 + 4 + 8 + 4 + 4


def _store_first(
    k: torch.Tensor, v: torch.Tensor, u: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A body store in the first block of a single-batch iteration."""
    BH, N, D, DV = k.size(0), k.size(1), k.size(3), v.size(3)
    d_all = torch.empty([BH, N, D, DV], dtype=k.dtype, device=k.device)
    h_all = torch.empty([BH, D, DV], dtype=k.dtype, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([BH, D, DV], block_size=[1, None, None]):
        idx = tile_bh.id
        h_acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
        for i_t in hl.grid(N):
            k_i = k[idx, i_t, :, tile_d]
            v_i = v[idx, i_t, :, tile_dv]
            d = h_acc - u[idx, i_t, tile_d, tile_dv].float()
            d_all[idx, i_t, tile_d, tile_dv] = d.to(d_all.dtype)
            h_acc = hl.dot(k_i.transpose(-2, -1), v_i, acc=h_acc)
        h_all[idx, tile_d, tile_dv] = h_acc.to(h_all.dtype)
    return d_all, h_all


def test_body_stores_of_the_first_block_are_double_buffered() -> None:
    # The body store's staging buffer is written before the iteration's only
    # barrier and drained after the batch issue; only the acc wait separates
    # that drain from the next iteration's stage-in, so the buffer alternates
    # by parity like the snapshots (two 8 KB buffers after the 32 KB ring).
    t = _tensors()
    u = torch.empty((2, 8, 64, 64), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind_fn(_store_first, (t["k"], t["v"], u))
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.general_loop
    # The derived value (slot 1) is the stored one.
    assert facts.tcgen05.loop_stores == ((1, 2),)
    # Ring, two staging buffers (the epilogue staging tile folds into the
    # drained ring, as the plan lays it out), the barriers with the step
    # barrier, the TMEM slot.
    assert tc.tcgen05_smem_bytes(facts, [1, 64, 64, 64, 64], 2, True) == (
        2 * 16384 + 2 * 64 * 64 * 2 + 8 * (2 + 3 + 1) + 16
    )
    body = _kernel_body(_source(bound, _config(64, 64, warps=4, stages=2)))
    assert "alloc_smem(cutlass.Uint8, 49152, alignment=1024)" in body
    assert f"{P}.mbarrier_init(md_stepb, 1)" in body
    prologue, rest = body.split("for md_i in cutlass.range(", 1)
    loop, epilogue = rest.split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)
    assert loop.count("cute.arch.barrier()") == 1
    assert loop.count(f"{P}.tcgen05_commit(") == 1
    assert "md_srow = md_s0 + 32768 + md_parity * 8192 + md_row64 * 128" in loop
    # The body store goes out by TMA from its parity buffer, issued with the
    # batch (one bulk group per iteration).
    assert f"{WARP_RT}.lds_v4_b32(" not in loop
    assert f"{WARP_RT}.stg_v4_b32(" not in loop and f"{WARP_RT}.stg_b32(" not in loop
    _assert_in_order(
        loop,
        [
            f"{RT}.mbar_wait(md_accb, md_parity ^ 1)",
            "if md_epi:",
            f"{P}.tcgen05_ld(",
            f"{WARP_RT}.sts_v4_b32(md_srow + ",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            "if md_warp == 0:",
            f"{P}.tcgen05_mma(",
            "if md_tidx == 0:",
            f"{P}.cp_async_bulk_tensor_global_shared_cta(",
            "md_smem + (32768 + md_parity * 8192), [",
            f"{P}.cp_async_bulk_commit_group()",
            f"{P}.cp_async_bulk_wait_group(1, read=True)",
            f"{P}.tcgen05_commit(md_accb",
        ],
    )
    # The epilogue store reuses the ring.
    assert "md_srow_1 = md_s0 + 0 + md_row64 * 128" in epilogue


def test_direct_stores_skip_the_staging_tile() -> None:
    body = _kernel_body(
        _source(
            _bind_fwd(), _config(64, 64, warps=8, stages=2, cute_mma_dag_store="direct")
        )
    )
    loop = _loop(body)
    assert f"{WARP_RT}.stg_v4_b32(" not in loop and f"{WARP_RT}.lds_v4_b32(" not in loop
    assert loop.count(f"{WARP_RT}.stg_b32(") == 16
    assert "alloc_smem(cutlass.Uint8, 32768, alignment=1024)" in body


def test_unaligned_sources_take_the_synchronous_pass() -> None:
    bf16 = torch.bfloat16
    k_wide = torch.empty((2, 8, 64, 80), dtype=bf16, device=CPU_DEVICE)
    k = k_wide[..., 4:68]
    v = torch.empty((2, 8, 64, 64), dtype=bf16, device=CPU_DEVICE)
    from test.test_cute_mma_dag import _bind

    bound = _bind(
        "chunk_fwd_h_diag_fused", (k, v, None, None, None, False, False, False, False)
    )
    spec = bound.config_spec
    assert spec.cute_mma_dag_facts is not None
    assert spec.cute_mma_dag_facts.tcgen05 is not None
    body = _kernel_body(_source(bound, _config(64, 64, warps=8, stages=2)))
    assert "'tma_count': 1" in body
    loop = _loop(body)
    # 2048 pairs over 256 threads, before the acc wait and the barrier.
    assert f"{WARP_RT}.ldg_b32(" in loop and loop.count(f"{WARP_RT}.sts_b32(") == 8
    assert loop.index(f"{WARP_RT}.sts_b32(") < loop.index(
        "cute.arch.fence_proxy(kind='async.shared', space='cta')"
    )
    assert loop.index("cute.arch.fence_proxy(") < loop.index("cute.arch.barrier()")
    # Only warp 0 waits the (one) TMA operand's full barrier.
    assert loop.count(f"{RT}.mbar_wait(md_full") == 1


# --------------------------------------------------------------------------
# Loop outputs in another slot, the epilogue prefetch's bounds
# --------------------------------------------------------------------------


def _ring_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    bf16 = torch.bfloat16
    return (
        torch.empty((16, 4, 64, 64), dtype=bf16, device=CPU_DEVICE),
        torch.empty((16, 64, 64), dtype=bf16, device=CPU_DEVICE),
    )


@pytest.mark.parametrize("fn", (_single_ring, _single_ring_noacc))
def test_a_loop_output_in_another_slot_declines_the_mode(fn: object) -> None:
    # ``T = dot(a_i, T, acc=T * 0.5)`` (the fresh slot of the rescaled-acc
    # fix) and ``T = dot(a_i, T)``: the loop output lives in slot 1 while
    # the carry is slot 0.  The warp emitter copies it back at the
    # iteration end; TMEM has no such copy, so the next iteration's
    # exchange and the epilogue store would read the initial T.  The mode
    # declines the program (the knob never offers it); the bare acc
    # accumulates in place and keeps it.
    args = _ring_inputs()
    bound = _bind_fn(fn, args)
    program = _program(bound)
    (carry,) = program.carries
    assert program.frag_slots[program.resolve(carry.output)] == 1 != carry.slot
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is None
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp")
    with bound.env, bound.host_function:
        assert tc.tcgen05_facts(program) is None
    with bound.env, pytest.raises(InvalidConfig, match="cute_mma_dag must be one of"):
        spec.normalize(_config(warps=4, stages=2).config)
    bare = _bind_fn(_single_ring_bare, args).config_spec
    assert bare.cute_mma_dag is not None
    assert bare.cute_mma_dag.choices == ("off", "warp", "tcgen05")


def test_a_root_dot_rescaling_its_loops_carry_takes_a_fresh_tmem_slot() -> None:
    # ``dot(kk, kk, acc=kk * 0.5)`` after the K loop: the exchange tiles
    # read the carry (column 0), the rescaled acc is stored into slot 1
    # (column 64), the MMAs accumulate there and the store reads it back.
    bound = _bind_fn(_root_rescaled_carry, (_tensors3()["q"],))
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    body = _kernel_body(_source(bound, _config(64, warps=4, stages=2)))
    assert "md_acc1 = cutlass.inttoptr(md_tmem + 64, " in body
    epilogue = body.rsplit(f"{RT}.mbar_wait(md_accb, ", 1)[1]
    tmem = r"cutlass\.inttoptr\(md_warp % 4 \* 32 << 16 \| md_tmem \+ (\d+), "
    assert re.findall(rf"tcgen05_ld\('16x32bx2', {tmem}", epilogue) == ["0", "64"]
    assert re.findall(rf"tcgen05_st\('16x32bx2', {tmem}", epilogue) == ["64"]
    mmas = re.findall(
        rf"{re.escape(P)}\.tcgen05_mma\({re.escape(P)}\.Tcgen05MMAKind\.F16, "
        rf"{re.escape(P)}\.CTAGroup\.CTA_1, (md_acc\d), ",
        epilogue,
    )
    assert mmas == ["md_acc1"] * 4
    assert epilogue.count(f"{WARP_RT}.sts_v4_b32(") == 8


def test_epilogue_prefetch_keeps_the_rows_and_a_half_row_of_columns() -> None:
    # Gated fwd_o at c = 128 (tcgen05 takes blocks 32 / 64): the attention
    # exchange is a 128-row fragment whose thread holds all 128 columns of
    # its row, so the column sites would carry 128 registers through the
    # loop (defined ahead of it, assigned in its last iteration).  Only the
    # row site goes out ahead of the drain; the 128 column loads stay in
    # the epilogue.  At c = 64 the half-row's 32 columns ride along (33
    # registers, ``test_gated_epilogue_side_loads_go_out_under_the_last_mmas``).
    assert tc.TCGEN05_EPILOGUE_PREFETCH_COLS == 32
    body = _kernel_body(
        _source(_bind_fwd_o(True, c=128), _config(1, 64, 64, warps=4, stages=2))
    )
    prologue, rest = body.split("for md_i in cutlass.range(0, 2):", 1)
    assert [line.strip() for line in prologue.splitlines() if "md_ex" in line] == [
        "md_ex0 = cutlass.Float32(0.0)"
    ]
    loop, epilogue = rest.rsplit(f"{RT}.mbar_wait(md_accb, ", 1)
    guarded = loop.split("if md_i + 1 == 2:", 1)[1]
    loads = [line.strip() for line in guarded.splitlines() if line.strip()]
    assert len(loads) == 1 and "md_ex1" not in body
    assert re.fullmatch(
        rf"md_ex0 = {WARP_RT}\.ldg_f32\(md_base_\d+ \+ cutlass\.Int64\(md_row128\) \* 4(?:, nc=True)?\)",
        loads[0],
    )
    assert epilogue.count(f"{WARP_RT}.ldg_f32(") == 128
    columns = re.findall(
        rf"{WARP_RT}\.ldg_f32\(md_base_\d+ \+ cutlass\.Int64\((\d+)\) \* 4(?:, nc=True)?\)",
        epilogue,
    )
    assert columns == [str(j) for j in range(1, 128)]
    reads = collections.Counter(re.findall(r"= (md_ex\d+)$", epilogue, re.MULTILINE))
    assert reads == {"md_ex0": 2}


def _epi_inputs(stored: bool) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    a, t = _ring_inputs()
    shape = (16, 64, 64) if stored else (16, 64)
    return a, t, torch.empty(shape, dtype=torch.float32, device=CPU_DEVICE)


def test_the_program_order_loop_prefetches_the_epilogue_row_after_the_loop() -> None:
    # ``_gen_epi``: the carry is the B operand, so the loop body is emitted
    # in program order and has no last-iteration slot between the MMA issue
    # and the acc wait; the decay row goes out after the loop, ahead of the
    # drain (its register still defined before the loop), and the epilogue
    # issues no global load.
    bound = _bind_fn(_gen_epi, _epi_inputs(stored=False))
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.general_loop
    body = _kernel_body(_source(bound, _config(warps=4, stages=2)))
    prologue, rest = body.split("for md_i in cutlass.range(0, 4):", 1)
    assert [line.strip() for line in prologue.splitlines() if "md_ex" in line] == [
        "md_ex0 = cutlass.Float32(0.0)"
    ]
    loop, epilogue = rest.split(f"{RT}.mbar_wait(md_accb, 4 - 0 - 1 & 1)", 1)
    assert "md_ex" not in loop.rstrip().rsplit("\n", 1)[0]
    assert re.fullmatch(
        rf"    md_ex0 = {WARP_RT}\.ldg_f32\(md_base_\d+ \+ cutlass\.Int64\(md_row64\) \* 4(?:, nc=True)?\)",
        loop.rstrip().rsplit("\n", 1)[1],
    )
    assert "ldg_" not in epilogue
    assert re.findall(r"= (md_ex\d+)$", epilogue, re.MULTILINE) == ["md_ex0"]


def test_a_program_that_loads_a_tensor_it_stores_is_not_mine_either() -> None:
    # ``g[b] = T; out[b] = T * exp2(g[b, 0, :])``: the decay row is a row of
    # a tensor the epilogue stores first.  The lowering used to keep the
    # load in the epilogue behind the store's drain; now the matcher
    # declines any program whose load shares storage with a store (both
    # modes, one rule), so no dag knob is offered at all.
    bound = _bind_fn(_gen_epi_stored, _epi_inputs(stored=True))
    assert bound.config_spec.cute_mma_dag is None
    assert bound.config_spec.cute_mma_dag_facts is None


def _chunk_state_inputs(seqlen: int = 512) -> tuple[torch.Tensor, ...]:
    # examples/mamba2_chunk_state.py: batch 2, 8 heads in 2 groups, chunk
    # 128, headdim 64, dstate 64.
    bf16 = torch.bfloat16
    nchunks = (seqlen + 127) // 128
    return (
        torch.empty((2, seqlen, 2, 64), dtype=bf16, device=CPU_DEVICE),
        torch.empty((2, seqlen, 8, 64), dtype=bf16, device=CPU_DEVICE),
        torch.empty((2, 8, nchunks, 128), dtype=bf16, device=CPU_DEVICE),
        torch.empty((2, 8, nchunks, 128), dtype=bf16, device=CPU_DEVICE),
    )


def test_tiles_at_an_offset_keep_the_choice_of_their_loads() -> None:
    # Both ring tiles walk a chunk of a longer dim.  A tensor map can fetch them, so a
    # saved config that names the packets keeps them.
    helion_mamba2_chunk_state_kernel = import_example(
        "mamba2_chunk_state"
    ).helion_mamba2_chunk_state_kernel
    bound = _bind_fn(helion_mamba2_chunk_state_kernel.fn, _chunk_state_inputs())
    config = helion.Config(
        block_sizes=[64, 64, 64],
        cute_mma_dag="warp",
        cute_mma_dag_warps=4,
        cute_mma_dag_stages=2,
        cute_mma_dag_loads="lane",
    )
    with bound.env:
        assert bound.config_spec.cute_mma_dag_facts.tma_ring
        kept = bound.config_spec.normalized_config(config)
    assert kept["cute_mma_dag_loads"] == "lane"


def test_chunk_offset_tiles_and_lead_tile_begins_are_admitted() -> None:
    # ``x[tile_b.begin, tile_k.index + tile_c.begin * chunk, tile_h.begin,
    # tile_m]``: the leading tiles' begins are scalar coordinates and the
    # chunk offset rides the loop tile, in the TMA coordinates and in the
    # byte bases of the side loads.
    helion_mamba2_chunk_state_kernel = import_example(
        "mamba2_chunk_state"
    ).helion_mamba2_chunk_state_kernel

    bound = _bind_fn(helion_mamba2_chunk_state_kernel.fn, _chunk_state_inputs())
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    assert spec.default_config().config["cute_mma_dag"] == "tcgen05"
    body = _kernel_body(_source(bound, _config(64, 64, 128, warps=4, stages=2)))
    # The x box at (m, h, k + 128 * c, b) and the B box at (n, k + 128 * c, b).
    assert re.search(
        r"\[cutlass\.Int32\(md_a\d\), cutlass\.Int32\(tile_offset_\d\), "
        r"cutlass\.Int32\(0 \* 128 \+ 128 \* tile_offset_\d\)",
        body,
    ), body
    assert body.count("128 * tile_offset_") >= 4, body
    warp = _kernel_body(
        _source(
            bound,
            helion.Config(
                block_sizes=[64, 64, 64],
                cute_mma_dag="warp",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=2,
            ),
        )
    )
    assert re.search(r"md_base = x\.iterator\.toint\(\) .*128 \* tile_offset_", warp)


def test_loop_invariant_scalar_side_loads_go_out_ahead_of_the_loop() -> None:
    # dA_cumsum[b, h, c, chunk - 1] feeds every iteration's in-place pass:
    # one load ahead of the K loop, not one behind each iteration's TMA wait.
    helion_mamba2_chunk_state_kernel = import_example(
        "mamba2_chunk_state"
    ).helion_mamba2_chunk_state_kernel

    bound = _bind_fn(helion_mamba2_chunk_state_kernel.fn, _chunk_state_inputs())
    body = _kernel_body(_source(bound, _config(64, 64, 128, warps=4, stages=1)))
    loop = body.index("for md_i in cutlass.range(")
    scalar = re.findall(
        rf"md_sl\w* = {WARP_RT}\.ldg_bf16_as_f32\(md_base_\d+(?:, nc=True)?\)", body
    )
    assert len(scalar) == 1, body
    assert body.index(scalar[0]) < loop
    assert f"{WARP_RT}.ldg_bf16_as_f32(md_base_" not in body[loop:]


def test_the_persistent_launch_loops_over_tiles_around_one_setup() -> None:
    # cute_mma_dag_persistent=k: the generic persistent_interleaved program
    # ids at k CTAs per SM; the barriers and tensor memory are set up once
    # ahead of the tile loop, re-armed at the end of every tile, and the
    # tensor memory is freed once after it.
    helion_mamba2_chunk_state_kernel = import_example(
        "mamba2_chunk_state"
    ).helion_mamba2_chunk_state_kernel

    bound = _bind_fn(helion_mamba2_chunk_state_kernel.fn, _chunk_state_inputs())
    spec = bound.config_spec
    assert spec.cute_mma_dag_persistent is not None
    config = _config(64, 64, 128, warps=4, stages=1, cute_mma_dag_persistent=4)
    with bound.env:
        normalized = spec.normalized_config(config).config
    assert normalized["pid_type"] == "persistent_interleaved"
    assert normalized["num_sm_multiplier"] == 4
    body = _kernel_body(bound.to_code(helion.Config(**normalized)))
    loop = body.index("for virtual_pid in range(")
    assert body.index(f"{P}.tcgen05_alloc(") < loop
    assert body.index(f"{P}.tcgen05_relinquish_alloc_permit(") < loop
    assert body.count(f"{P}.tcgen05_alloc(") == 1
    tile = body[loop : body.index(f"{P}.tcgen05_dealloc(")]
    assert "pid_0 = virtual_pid %" in tile
    # Cross-tile prefetch: the ring's phases run on from the CTA's
    # iteration count, only its first tile issues its own ring prologue, and
    # each tile issues the next tile's whole slot right after its drain
    # (one K step per tile here): the epilogue staging tile lives beside the
    # ring (``tcgen05_persistent_staging``: 32 KB ring + 8 KB staging fit
    # the capacity), so no box waits for the staging reads and nothing is
    # left for a late issue.
    assert body.index("md_ib = cutlass.Int32(0)") < loop
    assert "md_stage = (md_ib + md_i) % 1" in tile
    assert "md_smem = cute.arch.alloc_smem(cutlass.Uint8, 40960," in body
    first = tile.index("if md_ib == 0:")
    assert first < tile.index(f"{P}.cp_async_bulk_tensor_shared_cta_global(")
    drain = tile.index(f"{RT}.mbar_wait(md_accb, 1 - 0 - 1 & 1)")
    staging = tile.index("md_srow = md_s0 + 32768 + ")
    early = tile[drain:staging]
    assert "md_npid = virtual_pid + _NUM_SM * 4" in early
    assert early.count(f"{P}.mbarrier_arrive_expect_tx(md_full + (") == 1
    assert early.count(f"{P}.cp_async_bulk_tensor_shared_cta_global(") == 2
    assert "* 32768 + 0), md_tma0" in early
    assert "* 32768 + 16384), md_tma1" in early
    late = tile[tile.rindex("_helion_mma_dag.stg_v4_b32(") :]
    assert late.count(f"{P}.cp_async_bulk_tensor_shared_cta_global(") == 0
    # The other barriers are re-armed per tile, the ring's are not.
    assert f"{P}.mbarrier_init(md_accb, 1)" in late
    assert f"{P}.mbarrier_init(md_full" not in tile
    assert "md_ib = md_ib + (1 - 0)" in late
    # The dealloc follows the loop, once.
    assert body.count(f"{P}.tcgen05_dealloc(") == 1
    # The warp mode has no persistent launch: the knob is repaired to 0.
    warp = helion.Config(
        block_sizes=[64, 64, 64],
        cute_mma_dag="warp",
        cute_mma_dag_warps=4,
        cute_mma_dag_stages=2,
        cute_mma_dag_persistent=4,
    )
    with bound.env:
        with pytest.raises(InvalidConfig, match="cute_mma_dag_persistent"):
            spec.normalize(dict(warp.config))
        fixed = dict(warp.config)
        spec.normalize(fixed, _fix_invalid=True)
    assert fixed["cute_mma_dag_persistent"] == 0
    assert fixed.get("pid_type", "flat") == "flat" and "num_sm_multiplier" not in fixed


def test_an_offset_tile_that_can_leave_the_tensor_is_loaded_by_rows() -> None:
    # seqlen 500: the last chunk's tile reads rows 384..511 of a 500-row x.  No
    # tensor-map box holds such a tile: each row is a load of its own, zeros past the
    # end as in the ordinary lowering, which only the warp mode has here.
    helion_mamba2_chunk_state_kernel = import_example(
        "mamba2_chunk_state"
    ).helion_mamba2_chunk_state_kernel

    bound = _bind_fn(
        helion_mamba2_chunk_state_kernel.fn, _chunk_state_inputs(seqlen=500)
    )
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    config = helion.Config(
        block_sizes=[64, 64, 64], cute_mma_dag="warp", cute_mma_dag_warps=4
    )
    code = bound.to_code(spec.normalized_config(config))
    assert re.search(r"cutlass\.Int32\(16\) if md_gi\w* < 500 else", code)
    assert "cp_async_16_zfill(" in code


# --------------------------------------------------------------------------
# Region programs
# --------------------------------------------------------------------------


def _split_loop(body: str, var: str) -> tuple[str, str]:
    """``(before, loop and after)`` at the first ``for var in`` line."""
    index = body.index(f"for {var} in cutlass.range(")
    return body[:index], body[index:]


def test_region_programs_admit_the_mode_and_lay_out_their_items() -> None:
    # dk, dqkw and wy_dL (both decay modes) admit the tensor-memory mode
    # through the region renderer and lead with a tensor-memory seed (the
    # promoted default: streaming programs, dqkw's loop fragment dattn
    # being a hoisted root exchange); the warp seeds follow.
    for bind, first in (
        (_bind_dk, "tcgen05"),
        (_bind_dqkw, "tcgen05"),
        (lambda: _bind_dqkw(gated=True), "tcgen05"),
        (_bind_wy_dl, "tcgen05"),
        (lambda: _bind_wy_dl(gated=True), "tcgen05"),
    ):
        spec = bind().config_spec
        assert spec.cute_mma_dag is not None
        assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
        facts = spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        assert facts.tcgen05.regions
        assert spec.default_config().config["cute_mma_dag"] == first
        modes = [c.config["cute_mma_dag"] for c in spec.compiler_seed_configs]
        assert modes[0] == first and {"warp", "tcgen05"} <= set(modes)
    # dk: both orientations of dL (plain casts of one load) share a hoisted
    # tile (fp32 source -> a raw tile beside it), k rides loop 0's ring with
    # the seed's two tile inputs (dk_as, d_ba: aux tiles), the store stages
    # through two buffers in loop 0's frame; one slot lives in TMEM.
    facts = _bind_dk().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    items = facts.tcgen05.items
    assert [(i.kind, i.frame, i.copies) for i in items] == [
        ("tile", -1, 1),
        ("raw", -1, 1),
        ("tile", 0, 0),
        ("aux", 0, 0),
        ("aux", 0, 0),
        ("staging", 0, 2),
    ]
    assert facts.tcgen05.tmem_slots == (0,)
    assert facts.tcgen05.ring_loops == 1 and facts.tcgen05.staged_regions == 1
    assert facts.tcgen05.aux_items == 2
    # Block ids of dk: loop bd 2, lead 0, rdim C 1 -> axis indices 0..2.
    resolved = [64, 1, 64]
    layout = regions.region_layout(items, facts.loops, resolved, 2)
    assert layout.ring_base == {0: 0} and layout.ring_bytes == {0: 40960}
    # Loop 0's frame first (the ring: k's tile and the two fp32 aux tiles
    # per slot, then the two staging buffers), then the root's hoisted
    # tile; its raw tile (converted in the prologue) overlays the top of
    # the frame.
    assert [i.segment for i in items] == [-1, 0, -1, -1, -1, -1]
    assert layout.offsets == (98304, 81920, 0, 8192, 24576, 81920)
    assert layout.total == 106496
    assert tc.tcgen05_smem_bytes(facts, resolved, 2, True) == 106496 + 8 * 4 + 16
    # Under the ``lane`` loads mode the aux items take no space.
    assert regions.region_smem_bytes(facts, resolved, 2, "lane") == 40960 + 8 * 4 + 16
    lane = regions.region_layout(items, facts.loops, resolved, 2, frozenset({3, 4}))
    assert lane.offsets == (32768, 16384, 0, -1, -1, 16384) and lane.total == 40960
    assert tc.tcgen05_slot_columns(facts, resolved) == 64
    # wy_dL: the vector scratch (four warps of 128 entries) sits in the
    # root frame; a derived value over the dot result cannot hold two
    # 128-column rows; dqkw's five slots exceed the TMEM at bd = 128.
    facts = _bind_wy_dl(gated=True).config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    scratch = [i for i in facts.tcgen05.items if i.kind == "scratch"]
    assert scratch == [tc.Tcgen05SmemItem("scratch", -1, -1, -1, 4, 4)]
    facts = _bind_wy_dl().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    reason = dag.mma_dag_config_reason(
        facts, {0: 1, 2: 128, 3: 64, 4: 64}, 4, 2, "tcgen05"
    )
    assert reason is not None and "derived value holds 256" in reason
    facts = _bind_dqkw().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    # dW (slot 1) is a register carry (``register_carries``) at every
    # config (no other derived value shares its loop), so it holds no
    # columns in the layout though the facts list its slot.
    assert facts.tcgen05.tmem_slots == (0, 1, 2, 3, 4)
    assert [c.slot for c in facts.tcgen05.register_carries] == [1]
    assert facts.tcgen05.register_carries[0].live == ()
    # At bd = 128 the three tensor-memory slots of the tile_dv loop take
    # 384 columns (dattn's exchange is hoisted ahead of the tile_d loop, so
    # its columns are shared) and the dW derived value (dW, the dot result
    # and its own row) overruns the register budget.
    assert facts.tcgen05.live_groups is not None
    resolved = _resolved_axes(_match(_bind_dqkw()), _bind_dqkw(), [64, 128, 64])
    assert regions.region_tmem_columns(facts, resolved) == 384
    reason = dag.mma_dag_config_reason(
        facts, {0: 1, 1: 64, 3: 128, 4: 64}, 4, 2, "tcgen05"
    )
    assert reason is not None and "derived value holds 384" in reason
    assert (
        dag.mma_dag_config_reason(facts, {0: 1, 1: 64, 3: 64, 4: 64}, 4, 2, "tcgen05")
        is None
    )


def test_renders_dk_with_hoisted_tiles_and_a_seeded_accumulator() -> None:
    body = _kernel_body(_source(_bind_dk(), _config(64, warps=4, stages=2)))
    prologue, loop = _split_loop(body, "md_i")
    # One commit barrier, loop 0's ring (two slots), the root's staged
    # tiles' barrier; the running counters.
    assert "md_cb = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)" in prologue
    assert "md_full0 = cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)" in prologue
    assert "md_sfr = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)" in prologue
    assert (
        "md_cn = cutlass.Int32(0)" in prologue
        and "md_rk0 = cutlass.Int32(0)" in prologue
    )
    # The hoisted dL tile lands by TMA (raw fp32) while the ring prologue
    # issues the first iteration's k tile and the seed's two fp32 tiles (two
    # 128-byte slabs each), converts into the bf16 UMMA tile (eight packets
    # per thread) behind one wait, then a barrier.
    _assert_in_order(
        prologue,
        [
            f"{P}.mbarrier_arrive_expect_tx(md_sfr, 16384)",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(md_smem + (0 + 81920)",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + md_rk0 % 2, 40960)",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(md_smem + (0 + md_rk0 % 2 * 40960 + 0)",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(md_smem + (0 + md_rk0 % 2 * 40960 + 8192)",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(md_smem + (0 + md_rk0 % 2 * 40960 + 16384)",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(md_smem + (0 + md_rk0 % 2 * 40960 + 24576)",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(md_smem + (0 + md_rk0 % 2 * 40960 + 32768)",
            f"{RT}.mbar_wait(md_sfr, 0)",
            f"{RT}.lds_v4_f32(md_s0 + 81920",
            f"{WARP_RT}.sts_v2_b32(md_s0 + 98304",
            "cute.arch.barrier()",
        ],
    )
    assert prologue.count(f"{RT}.lds_v4_f32(") == 8
    assert prologue.count(f"{P}.cp_async_bulk_tensor_shared_cta_global(") == 6
    # Two loads, two aux tiles, the store's map.
    assert "'tma_count': 5" in body
    # Per iteration: the slot / phase / parity from the counter, every
    # thread's wait for the slot, this thread's row of the two seed tiles
    # (eight 16-byte chunks each, swizzled), the refill one iteration ahead,
    # the seed stored to TMEM, both dots in one batch (warp 0 waited the
    # ring already), one commit, the wait, the staged store, the counter.
    _assert_in_order(
        loop,
        [
            "md_st0 = md_rk0 % 2",
            "md_rd0 = md_rk0 // 2 & 1",
            "md_pt0 = md_rk0 % 2",
            f"{RT}.mbar_wait(md_full0 + md_st0, md_rd0)",
            (
                f"{RT}.lds_v4_f32(md_s0 + 0 + md_st0 * 40960 + 8192 + md_row64 * 128 + "
                "((md_cb0 // 4 + 0) % 8 ^ md_row64 % 8) * 16 + (md_cb0 // 4 + 0) // 8 * 8192)"
            ),
            f"{RT}.lds_v4_f32(md_s0 + 0 + md_st0 * 40960 + 24576 + md_row64 * 128",
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 1) % 2, 40960)",
            "if md_epi:",
            "md_dr_0 = cutlass.Array(cutlass.Float32, 32, alignment=16)",
            f"{P}.tcgen05_st(",
            "cute.arch.barrier()",
            "if md_warp == 0:",
            f"{P}.tcgen05_mma(",
            f"{P}.cp_async_bulk_wait_group(0, read=True)",
            f"{P}.tcgen05_commit(md_cb",
            "md_cn = md_cn + 1",
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
            f"{P}.tcgen05_ld(",
            "md_srow = md_s0 + 81920 + md_pt0 * 8192 + md_row64 * 128",
            f"{WARP_RT}.sts_v4_b32(",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            f"if md_tidx == {tc.TMA_STORE_THREAD}:",
            (
                f"{P}.cp_async_bulk_tensor_global_shared_cta(md_tma4.get_ptr(), "
                "md_smem + (81920 + md_pt0 * 8192), [cutlass.Int32(md_i * 64), "
                "cutlass.Int32(0), cutlass.Int32(md_a1)])"
            ),
            f"{P}.cp_async_bulk_commit_group()",
            "md_rk0 = md_rk0 + 1",
        ],
    )
    assert f"{WARP_RT}.stg_v4_b32(" not in loop
    assert loop.count(f"{RT}.mbar_wait(md_full0") == 1
    assert loop.count(f"{RT}.lds_v4_f32(") == 16
    assert f"{WARP_RT}.ldg_v2_f32(" not in loop and f"{P}.prefetch_l2(" not in loop
    assert loop.count(f"{P}.tcgen05_mma(") == 8
    assert loop.count(f"{P}.tcgen05_commit(") == 1
    assert loop.count(f"{P}.tcgen05_st(") == 1 and loop.count(f"{P}.tcgen05_ld(") == 1
    # dL as A: K-major straight, MN-major transposed; k is MN-major B.
    assert "n_dim=64, m_dim=64, a_major=0, b_major=1" in prologue
    assert "n_dim=64, m_dim=64, a_major=1, b_major=1" in prologue
    assert "alloc_smem(cutlass.Uint8, 106496, alignment=1024)" in body


def test_renders_wy_dl_sequential_loops_and_vector_carries() -> None:
    body = _kernel_body(_source(_bind_wy_dl(), _config(64, 64, 64, warps=4, stages=2)))
    # Three rings, no staged region (A_inv's tile is hoisted by the
    # synchronous pass... through TMA: the root barrier), four vector
    # registers; kk's loop (a plain K loop) streams, so its slots get their
    # ``md_empty`` barriers beside the ``md_full`` ones.
    assert body.count("cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)") == 4
    assert body.count("= cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)") == 4
    assert "md_empty2 = cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)" in body
    assert "md_empty0" not in body and "md_empty1" not in body
    for slot in range(4):
        assert f"md_vv{slot} = cutlass.Float32(0.0)" in body
    first, rest = _split_loop(body, "md_i")
    loop0, rest = _split_loop(rest, "md_i1")
    loop1, rest = _split_loop(rest, "md_i2")
    # Loop 1 continues dAinv in place (no seed), its vector carry copies
    # nothing (same slot); kk's loop seeds zeros.
    assert loop0.count(f"{P}.tcgen05_st(") == 0
    assert "md_seed" in first and "md_seed" not in loop0
    assert loop1.count("md_seed") > 0
    # Row sums: the thread's local columns, then the other half.
    assert loop0.count("cute.arch.shuffle_sync_bfly(") == 1
    assert loop1.count("cute.arch.shuffle_sync_bfly(") == 1
    assert rest.count("cute.arch.shuffle_sync_bfly(") == 1
    assert "barrier_id=1" not in body
    # The root chain after loop 1: dAinv's exchange tile feeds dot
    # (MN-major B), dot's exchange tile feeds dot_1 (K-major A) after its
    # own commit wait, kk's loop seeds zeros; after that loop the dL store,
    # the row sums (one half-row shuffle) and the vector store (the lanes
    # owning a row), then the staged store drains.
    root = loop1[loop1.index("md_rk1 = md_rk1 + 1") :]
    _assert_in_order(
        root,
        [
            f"{P}.tcgen05_ld(",
            f"{WARP_RT}.sts_v4_b32(",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_cb",
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
            f"{P}.tcgen05_ld(",
            f"{WARP_RT}.sts_v4_b32(",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_cb",
            "md_seed",
        ],
    )
    after = rest[rest.index("md_rk2 = md_rk2 + 1") :]
    _assert_in_order(
        after,
        [
            f"{P}.tcgen05_ld(",
            "cute.arch.shuffle_sync_bfly(",
            "if md_lane < 16:",
            f"{WARP_RT}.stg_f32(",
            "cute.arch.barrier()",
            f"{P}.cp_async_bulk_tensor_global_shared_cta(",
        ],
    )


def test_renders_gated_wy_dl_column_sums_through_the_scratch() -> None:
    body = _kernel_body(
        _source(_bind_wy_dl(gated=True), _config(64, 64, 64, warps=4, stages=2))
    )
    _first, rest = _split_loop(body, "md_i2")
    # dLL.sum(-2): the 16 rows of each warp by shuffles per local column,
    # the four epilogue warps through the scratch (their own barrier),
    # read back at the thread's row.
    assert rest.count(f"{WARP_RT}.lane_group_sum(") == 32
    assert rest.count("cute.arch.barrier(barrier_id=1, number_of_threads=128)") == 2
    assert rest.count(f"{WARP_RT}.sts_f32(") == 32
    assert rest.count(f"{WARP_RT}.lds_f32(") == 4
    assert "if md_lane % 16 == 0:" in rest
    # 149504 B of operand, exchange, staging and scratch tiles less the 40
    # KB of root items overlaying the loop frames (A_inv's raw tile, the two
    # exchange tiles of the root chain, dL's staging); the reductions read
    # v and k from the operand tiles (no aux tiles).
    assert "alloc_smem(cutlass.Uint8, 108544, alignment=1024)" in body


def test_renders_dqkw_nested_loops_with_staged_tiles() -> None:
    body = _kernel_body(_source(_bind_dqkw(), _config(64, 64, 64, warps=4, stages=2)))
    # Rings for loop 0 and the nested loop 2, a staged region for loop 1
    # (k_d and q_d once per outer iteration).
    assert "md_full0 = cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)" in body
    assert "md_full2 = cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)" in body
    assert "md_sf1 = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)" in body
    assert "md_full1" not in body
    _first, rest = _split_loop(body, "md_i1")
    outer, inner = _split_loop(rest, "md_i2")
    # The outer iteration: its parity, the staged tiles' TMA, the three
    # zero seeds of the inner carries, the inner ring prologue.
    _assert_in_order(
        outer,
        [
            "md_pt1 = md_rk1 % 2",
            f"{P}.mbarrier_arrive_expect_tx(md_sf1,",
            "md_seed",
            f"{P}.mbarrier_arrive_expect_tx(md_full2 + md_rk2 % 2,",
        ],
    )
    # dq_cross and dk_state are stored to tensor memory; dW is a register
    # carry (``register_carries``): its zero seed lands in its scalars.
    assert outer.count(f"{P}.tcgen05_st(") == 2
    assert "md_rc1_0_0 = md_seed" in outer
    # The inner iteration: the no-acc dot and the two accumulating dots in
    # one batch (the subtraction reads the first's result, so it follows
    # the commit: ld the result, the difference into dW's scalars; no
    # tensor-memory store, no store wait).
    inner_body = inner[: inner.index("md_rk2 = md_rk2 + 1")]
    # The next iteration's ring refill goes out ahead of this iteration's
    # operand pass (do * scale, in place) -- behind the previous batch's wait,
    # before the pass's own wait, pass, fence and batch barrier -- so the TMA
    # has the whole pass and batch to land in.
    _assert_in_order(
        inner_body,
        [
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
            f"{P}.mbarrier_arrive_expect_tx(md_full2 + (md_rk2 + 1) % 2,",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(",
            f"{RT}.mbar_wait(md_full2 + md_st2, md_rd2)",
            f"{WARP_RT}.lds_v4_b32(",
            f"{WARP_RT}.sts_v4_b32(",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            f"{P}.tcgen05_mma(",
        ],
    )
    assert inner_body.index(f"{P}.mbarrier_arrive_expect_tx(") < inner_body.index(
        f"{WARP_RT}.lds_v4_b32("
    )
    assert inner_body.count(f"{P}.tcgen05_commit(md_cb") == 1
    assert inner_body.count(f"{P}.tcgen05_mma(") == 12
    assert inner_body.count(f"{P}.tcgen05_st(") == 0
    assert inner_body.count(f"{P}.tcgen05_ld(") == 1
    assert inner_body.index(f"{P}.tcgen05_ld(") > inner_body.index(
        f"{P}.tcgen05_commit(md_cb"
    )
    assert re.search(r"md_rc1_0_0 = md_dr\w*_0\[0\]", inner_body)
    assert f"{P}.Tcgen05Wait.STORE" not in inner_body
    # After the inner loop: the staged tiles are waited, dW is stored, dq
    # and dk_as accumulate onto the carries in one batch with dattn's
    # exchange tile (both orientations from one tile), then their stores.
    after = inner[inner.index("md_rk2 = md_rk2 + 1") :]
    assert f"{RT}.mbar_wait(md_sf1, md_rk1 & 1)" in after
    assert after.count(f"{P}.tcgen05_commit(md_cb") == 1
    # dW_out fp32 (eight packets per thread), dq_out bf16 (four), dk_as_out
    # fp32 (eight).
    # dW_out and dk_as_out (fp32, 256-byte rows) drain as packets, eight
    # per thread each; dq_out (bf16, one 128-byte atom per row) by TMA.
    assert after.count(f"{WARP_RT}.stg_v4_b32(") == 8 + 8
    assert after.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 1
    assert "md_rk1 = md_rk1 + 1" in after
    assert "md_idesc3 = " in body
    assert "n_dim=64, m_dim=64, a_major=0, b_major=1" in body
    assert "n_dim=64, m_dim=64, a_major=1, b_major=1" in body


def _bind_fwd_o_anch_f32(bhn: int = 16, d: int = 128, dv: int = 128) -> BoundKernel:
    """chunk_fwd_o_diag_anchored over fp32 inputs (the GLA example)."""
    f32 = torch.float32
    return _bind(
        "chunk_fwd_o_diag_anchored_helion",
        (
            _cpu(bhn, 64, d, dtype=f32),
            _cpu(bhn, 64, dv, dtype=f32),
            _cpu(bhn, 64, d, dtype=f32),
            _cpu(bhn, d, dv, dtype=f32),
            _cpu(bhn, 64, 64, dtype=f32),
            0.125,
        ),
    )


def test_mn_major_tf32_tiles_are_read_on_either_side() -> None:
    # The GLA example's ``h[bhn, tile_d, tile_dv]`` B operand is an fp32
    # source read with K along its rows: an MN-major tf32 tile, read under
    # the 32-byte-unit swizzle straight from TMA (box of 32 columns per
    # slab, ``s128b_atom_32b``), so the kernel admits the tcgen05 mode.
    bound = _bind_fwd_o_anch_f32()
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
    with bound.env, bound.host_function:
        program = dag.match_mma_dag(bound.host_function.device_ir.graphs)
        assert program is not None
        assert regions.region_program_reason(program) is None
    source = _source(bound, _config(1, 64, 64, warps=4, stages=2))
    body = _kernel_body(source)
    assert "'tma0_box': [32, 64, 1], 'tma0_swizzle': 's128b_atom_32b'" in source
    assert (
        "leading_byte_offset=8192, stride_byte_offset=512, "
        f"layout={P}.Tcgen05SmemSwizzle.SWIZZLE_128B_ATOM_32B"
    ) in body
    assert "a_major=0, b_major=1" in body
    # An A operand with K along its rows takes the same layout (``a_major=1``;
    # se_block dw's widened transposed half tile, bit-equal to Triton on the
    # GPU): the state recurrence over fp32 chunks reads ``k_i^T`` as A.
    f32 = torch.float32
    bound = _bind_fn(
        _store_after, (_cpu(2, 8, 64, 64, dtype=f32), _cpu(2, 8, 64, 64, dtype=f32))
    )
    with bound.env, bound.host_function:
        program = dag.match_mma_dag(bound.host_function.device_ir.graphs)
        assert program is not None
        # (The region renderer admits it; this single-loop program's tf32
        # dot stays with the warp mode, the single-loop emitter's rule.)
        assert regions.region_program_reason(program) is None
    dw = bind_se_block("se_block_bwd_dw")
    assert dw.config_spec.cute_mma_dag is not None
    assert dw.config_spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
    body = _kernel_body(_source(dw, _config(64, 64, 64, warps=4, stages=2)))
    assert "a_major=1, b_major=1" in body
    assert f"{P}.Tcgen05MMAKind.TF32" in body
    assert body.count(f"{P}.Tcgen05SmemSwizzle.SWIZZLE_128B_ATOM_32B") == 2


def test_wy_admits_the_tf32_chain_and_seeds_it_first() -> None:
    # chunk_fwd_wy_delta: a bf16 dot (kk), the five-step tf32 Neumann chain
    # with carries seeded from a pointwise value over kk (Apow in a fresh
    # slot each step, copied back) and the tf32 w / u dots over widened
    # bf16 tiles.  fp32 operands are admitted (tf32 kind) and, unlike the
    # 16-bit region programs, the tensor-memory seed comes first.
    for gated in (False, True):
        spec = _bind_wy(gated=gated).config_spec
        assert spec.cute_mma_dag is not None
        assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
        facts = spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        assert facts.tcgen05.regions and facts.tcgen05.tf32
        assert spec.default_config().config["cute_mma_dag"] == "tcgen05"
        modes = [c.config["cute_mma_dag"] for c in spec.compiler_seed_configs]
        assert modes[0] == "tcgen05" and "warp" in modes
    facts = _bind_wy().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    tc_facts = facts.tcgen05
    # The chain loop's frame holds Apow straight (K-major) and transposed
    # (its own tile), the squared Apow straight and T transposed; T's
    # natural tile feeds the w and u loops from the root frame; the kt / vt
    # operands widen bf16 raw tiles into transposed fp32 tiles in their
    # rings -- the raw tiles land on the fp32 tiles' own bytes, so they
    # take no item.
    exchanges = [
        (i.frame, i.elem_bytes) for i in tc_facts.items if i.kind == "exchange"
    ]
    assert exchanges == [(1, 4), (1, 4), (1, 4), (1, 4), (-1, 4)]
    assert [i for i in tc_facts.items if i.kind == "raw"] == []
    assert all(regions.raw_overlays_tile(dot.b) for dot in _match(_bind_wy()).dots[-2:])
    # TMEM: Apow's carry shares kk's columns (its seed, read before the
    # carries are written), the squared Apow takes the carry's own columns
    # (the copy vanishes) and the w / u results reuse them: 128 of the 384
    # a flat layout would take.
    resolved = [64, 64, 64, 1, 64]
    columns, total = regions.region_tmem_layout(facts, resolved)
    assert columns == {0: 0, 1: 0, 2: 64, 3: 0, 4: 0, 5: 0} and total == 128


def test_renders_the_wy_chain_with_tf32_mmas() -> None:
    # The exchange-tile schedule (``cute_mma_dag_exchange='smem'``: every
    # fragment operand through its own shared tile; ``auto`` reads the fp32
    # A operands from tensor memory, pinned by the next test).
    body = _kernel_body(
        _source(
            _bind_wy(),
            _config(64, 64, 64, warps=4, stages=2, cute_mma_dag_exchange="smem"),
        )
    )
    # Loop 1's two exchange phases (32 KB) under the w / u frames (two
    # 16 KB fp32 slots carrying their own raw tiles, 16 KB of staging),
    # T's root tile on top; A_inv's staging overlays the frames.
    assert "alloc_smem(cutlass.Uint8, 65536, alignment=1024)" in body
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
    for slot in (1, 3, 4, 5):
        assert f"md_acc{slot} = cutlass.inttoptr(md_tmem + 0," in body
    assert body.count(f"{P}.Tcgen05MMAKind.F16") == 4
    assert body.count(f"{P}.Tcgen05MMAKind.TF32") == 4 * 8
    assert body.count("a_dtype=cutlass.Float32, b_dtype=cutlass.Float32") == 4
    assert "a_dtype=cutlass.BFloat16, b_dtype=cutlass.BFloat16" in body
    first, rest = _split_loop(body, "md_i")
    kk_loop, rest = _split_loop(rest, "md_i1")
    chain, rest = _split_loop(rest, "md_i2")
    w_loop, u_loop = _split_loop(rest, "md_i3")
    assert "for md_i1 in cutlass.range(0, 5):" in chain
    # The chain's carries are seeded from kk's row: both arrays evaluate the
    # pointwise seed before the loop; each step runs two tf32 batches
    # (Apow = Apow @ Apow, then T += Apow @ T), the B tiles written as
    # natural four-wide packets under the 32-byte-unit swizzle (the A tiles
    # under SW128); the squared Apow lands on the carry's own columns, so
    # nothing copies it back (no tcgen05.st in the chain).
    init = kk_loop[kk_loop.index("md_rk0 = md_rk0 + 1") :]
    assert init.count(f"{P}.tcgen05_st(") == 2 and "md_seed" in init
    assert chain.count(f"{P}.tcgen05_commit(md_cb") == 2
    assert chain.count(f"{WARP_RT}.sts_f32(") == 0
    # 32 exchange packets per chain iteration plus the 16 of T's exchange
    # tiles for loops 2 / 3, written once in the root segment ahead of
    # loop 2 (``_split_loop`` keeps that segment with ``chain``).
    assert chain.count(f"{RT}.sts_v4_f32(") == 48
    assert chain.count("% 8 ^ md_row64 % 8) * 16") == 32
    assert chain.count("% 8 ^ md_row64 % 4 * 2) * 16") == 16
    assert chain.count(f"{P}.tcgen05_st(") == 0
    # Three tensor-memory reads per step (Apow for its squaring, the
    # squared Apow and T for the accumulate); the root segment behind the
    # loop reads T twice more (A_inv's store, the hoisted exchange).
    loop1 = body[body.index("for md_i1 in") : body.index(_after_loop(body, "md_i1"))]
    assert loop1.count(f"{P}.tcgen05_ld(") == 3
    assert chain.count(f"{P}.tcgen05_ld(") == 5
    _assert_in_order(
        chain,
        [
            f"{P}.tcgen05_ld(",
            f"{RT}.sts_v4_f32(",
            "cute.arch.barrier()",
            f"{P}.Tcgen05MMAKind.TF32",
            f"{P}.tcgen05_commit(md_cb",
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
            f"{P}.tcgen05_ld(",
            f"{RT}.sts_v4_f32(",
            "cute.arch.barrier()",
            f"{P}.Tcgen05MMAKind.TF32",
            f"{P}.tcgen05_commit(md_cb",
        ],
    )
    # Descriptors: A K-major SW128 (LBO 16, SBO 1024), B MN-major under the
    # ATOM_32B swizzle (LBO = the 32-column slab stride K * 128, SBO = the
    # four-row swizzle period 512); the start advances 1024 B per K step.
    assert body.count("leading_byte_offset=16, stride_byte_offset=1024") == 6
    assert (
        body.count(
            "leading_byte_offset=8192, stride_byte_offset=512, "
            f"layout={P}.Tcgen05SmemSwizzle.SWIZZLE_128B_ATOM_32B"
        )
        == 4
    )
    assert body.count("a_major=0, b_major=1") == 4
    assert body.count("advance_start_address(1024)") == 4
    # w: the bf16 k tile lands raw by TMA, the widen pass writes beta * k
    # as natural fp32 packets into the MN-major B tile (four raw packets
    # per thread, two fp32 packets each), T's natural tile is the K-major A,
    # eight tf32 MMAs, the bf16 result stages out.
    # (The four raw packets per thread; the bf16 result's drain is a TMA
    # store, no packet reads.)
    assert w_loop.count(f"{WARP_RT}.lds_v4_b32(") == 4
    assert w_loop.count(f"{WARP_RT}.unpack_bf16x2(") == 16
    assert w_loop.count(f"{WARP_RT}.sts_f32(") == 0
    # (T's exchange tile is written ahead of the loop: the eight packets are
    # the widen pass alone.)
    assert w_loop.count(f"{RT}.sts_v4_f32(") == 8
    assert len(re.findall(r"\^ md_pr_t\d+_\d+ % 4 \* 2\) \* 16", w_loop)) == 8
    assert w_loop.count(f"{P}.Tcgen05MMAKind.TF32") == 8
    assert w_loop.count(f"{WARP_RT}.stg_v4_b32(") == 0
    assert w_loop.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 1
    assert u_loop.count(f"{P}.Tcgen05MMAKind.TF32") == 8


@pytest.mark.parametrize(("stages", "smem"), ((2, 49152), (1, 32768)))
def test_wy_reads_fp32_a_operands_from_tensor_memory(stages: int, smem: int) -> None:
    # ``cute_mma_dag_exchange='auto'`` (the default): the tensor core reads
    # the chain's accumulate A (the squared Apow, slot 3 at column 0) and
    # the w / u dots' A (T, slot 2 at column 64) straight from tensor
    # memory, eight fp32 columns a K step, and the squaring dot exchanges
    # one tile -- Apow's MN-major tile under the 32-byte-unit swizzle, read
    # K-major through a descriptor of the same layout type (LBO the slab
    # stride, SBO the four-row period).  Per chain step: two exchange tiles
    # (Apow, T) of 8 packets instead of four, two tensor-memory reads
    # instead of three; no hoisted T tile ahead of loop 2 (loop 1's frame
    # is one 16 KB phase, the w / u rings 16 KB a slot): 48 / 32 KB at two
    # / one stage against 64 / 48.  Same MMAs, same instruction
    # descriptors: bit-equal to the exchange schedule (the GPU tests).
    bound = _bind_wy()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    # Four A operands may read tensor memory (the squaring's Apow, the
    # accumulate's squared Apow, T twice) and one dot is ``X @ X``.
    assert facts.tcgen05.tmem_operands == 5
    body = _kernel_body(_source(bound, _config(64, 64, 64, warps=4, stages=stages)))
    assert f"alloc_smem(cutlass.Uint8, {smem}, alignment=1024)" in body
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
    assert body.count(f"{P}.Tcgen05MMAKind.TF32") == 4 * 8
    assert body.count("a_major=0, b_major=1") == 4
    tmem_a = re.findall(
        rf"tcgen05_mma\([^\n]*md_acc(\d), cutlass\.inttoptr\(md_tmem \+ (\d+), "
        rf"{RT}\.TMEM_SPACE, cutlass\.Float32\), md_db\d\.advance_start_address\((\d+)\)",
        body,
    )
    assert [(acc, int(col)) for acc, col, _b in tmem_a] == [
        ("2", 8 * step) for step in range(8)
    ] + [(acc, 64 + 8 * step) for acc in ("4", "5") for step in range(8)]
    assert [int(b) for _a, _c, b in tmem_a] == [1024 * step for step in range(8)] * 3
    assert (
        "md_da2 = " not in body and "md_da3 = " not in body and "md_da4 = " not in body
    )
    # The squaring's A and B descriptors name the same bytes.
    shared = (
        f"md_s0 + 0, leading_byte_offset=8192, stride_byte_offset=512, "
        f"layout={P}.Tcgen05SmemSwizzle.SWIZZLE_128B_ATOM_32B)"
    )
    assert f"md_da1 = {P}.Tcgen05SmemDesc.build({shared}" in body
    assert f"md_db1 = {P}.Tcgen05SmemDesc.build({shared}" in body
    # kk's bf16 descriptors are the only SW128 K-major ones left.
    assert body.count("leading_byte_offset=16, stride_byte_offset=1024") == 2
    loop1 = body[body.index("for md_i1 in") : body.index(_after_loop(body, "md_i1"))]
    assert loop1.count(f"{P}.tcgen05_commit(md_cb") == 2
    assert loop1.count(f"{P}.tcgen05_ld(") == 2
    assert loop1.count(f"{RT}.sts_v4_f32(md_s0 + 0 + md_row64") == 16
    assert loop1.count(f"{RT}.sts_v4_f32(") == 16
    assert "% 8 ^ md_row64 % 8) * 16" not in loop1
    assert loop1.count("% 8 ^ md_row64 % 4 * 2) * 16") == 16
    _first, rest = _split_loop(body, "md_i2")
    # No exchange store (row-indexed) ahead of or inside loops 2 / 3: T is
    # read in place.
    assert not re.search(rf"{RT}\.sts_v4_f32\([^\n]*md_row64", rest)
    assert rest.count(f"cutlass.inttoptr(md_tmem + 64, {RT}.TMEM_SPACE") == 2


def test_the_exchange_knob_keeps_its_tensor_memory_subject() -> None:
    # wy's candidates (``tmem_a_candidates``: config-free) are the four fp32
    # A operands over plain fragments; ``shared_operand_dots`` names the
    # squaring.  At a config the squaring's Apow is refused (its slot
    # aliases the dot's own columns) and T's reads add the (T, u) conflict
    # the planner's linear liveness lacked (u's result would otherwise be
    # free to take T's columns while the MMA still reads them); the layout
    # does not grow, so every other candidate is routed.  The knob stays
    # searchable on such a program and pins to ``auto`` where no operand
    # qualifies (the 16-bit state kernels).
    bound = _bind_wy()
    program = _match(bound)
    names = [
        (dot.node.name, program.frag_slots[program.resolve(operand.frag)])
        for dot, operand in regions.tmem_a_candidates(program)
    ]
    assert [slot for _name, slot in names] == [1, 3, 2, 2]
    (square,) = regions.shared_operand_dots(program)
    assert square.loop == 1 and square.a.frag is square.b.frag
    routed = [
        (dot, program.frag_slots[program.resolve(dot.a.frag)])
        for dot in program.dots[2:]
    ]
    assert {slot for _d, slot in routed} == {3, 2}
    conflicts = regions.tmem_route_conflicts(program, routed)
    assert (2, 5) in conflicts and (2, 3) in conflicts
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None
    resolved = [64, 64, 64, 1, 64]
    plain = regions.region_tmem_layout(facts, resolved)
    routed_layout = regions.region_tmem_layout(
        facts, resolved, extra_conflicts=conflicts
    )
    assert plain == routed_layout == ({0: 0, 1: 0, 2: 64, 3: 0, 4: 0, 5: 0}, 128)
    spec = bound.config_spec
    with bound.env:
        for mode in ("smem", "auto"):
            config = spec.normalized_config(
                _config(64, 64, 64, warps=4, stages=2, cute_mma_dag_exchange=mode)
            )
            assert config.config["cute_mma_dag_exchange"] == mode
    state = _bind_fwd()
    assert state.config_spec.cute_mma_dag_facts.tcgen05.tmem_operands == 0  # type: ignore[union-attr]
    with state.env:
        config = state.config_spec.normalized_config(
            _config(64, 64, warps=8, stages=4, cute_mma_dag_exchange="smem")
        )
    assert config.config["cute_mma_dag_exchange"] == "auto"


_TMEM_A_READ = re.compile(
    rf"tcgen05_mma\([^\n]*cutlass\.inttoptr\(md_tmem \+ \d+, {RT}\.TMEM_SPACE"
)
_EXCHANGE_STORE = re.compile(rf"{RT}\.sts_v4_f32\(md_s0 \+ \d+ \+ md_row64")


@pytest.mark.parametrize("probe", ("rewrite", "rescale"))
def test_a_slot_a_later_dot_of_the_region_rewrites_keeps_its_exchange_tile(
    probe: str,
) -> None:
    # ``o = dot(s, w); s = dot(q, k^T, acc=s)`` (plain, and ``acc=s * 0.5``):
    # the body's two dots are independent, so they issue in one MMA batch
    # -- and the second rewrites ``s`` (its MMA accumulates in place; the
    # rescale's epilogue store lands ahead of the batch) while the first
    # would still be reading it from tensor memory.  The exchange schedule
    # read the tile ahead of the batch, so ``tmem_a_slot_rewriters`` names
    # the writer and ``tmem_a_candidates`` refuses the operand: no
    # tensor-memory A read, the knob has no tensor-memory subject (the
    # warp mode's identity exchange keeps it searchable) and the ``auto``
    # render is the ``smem`` one byte for byte.  With the update ahead of
    # the read (``probe_update_first``) the writer is the producer, the
    # dots take separate batches, and the state is read from tensor memory.
    bound = _REGION_BINDERS[f"probe_batch_{probe}"]()
    program = _match(bound)
    read, update = [dot for dot in program.dots if dot.loop == 1]
    slot = program.frag_slots[program.resolve(read.a.frag)]
    assert read.a.kind == "frag" and read.a.dtype == torch.float32
    assert update.slot == update.acc_slot == slot
    assert regions.dot_prepares(update) == (probe == "rescale")
    (_work, batch), *_rest = regions.region_block_steps(program, program.loops[1].steps)
    assert batch == [read, update]
    assert regions.tmem_a_slot_rewriters(program, read, slot) == [update]
    assert regions.tmem_a_candidates(program) == ()
    assert regions.shared_operand_dots(program) == ()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.regions and facts.tcgen05.tmem_operands == 0
    assert facts.identity_candidates
    source = _source(bound, _config(64, 64, warps=4, stages=2))
    assert source == _source(
        bound, _config(64, 64, warps=4, stages=2, cute_mma_dag_exchange="smem")
    )
    body = _kernel_body(source)
    assert not _TMEM_A_READ.search(body)
    loop1 = body[body.index("for md_i1 in") : body.index(_after_loop(body, "md_i1"))]
    # One batch (one commit) a step: the read's A tile is exchanged in the
    # work phase ahead of it (a tensor-memory load, eight row-indexed
    # packets of 8 fp32 columns), the rescale (``md_rs``, a tensor-memory
    # store) behind the exchange, then the read's eight tf32 steps and the
    # update's four bf16 steps; the second load is the ``o`` store's.
    assert loop1.count(f"{P}.tcgen05_commit(md_cb") == 1
    assert loop1.count(f"{P}.tcgen05_ld(") == 2
    assert len(_EXCHANGE_STORE.findall(loop1)) == 8
    assert loop1.count(f"{P}.Tcgen05MMAKind.TF32") == 8
    assert loop1.count(f"{P}.Tcgen05MMAKind.F16") == 4
    assert ("md_rs" in loop1) == (probe == "rescale")
    if probe == "rescale":
        _assert_in_order(
            loop1,
            [
                f"{P}.tcgen05_ld(",
                f"{RT}.sts_v4_f32(md_s0 + ",
                "md_rs",
                f"{P}.tcgen05_st(",
                f"{P}.tcgen05_mma(",
            ],
        )

    control = _REGION_BINDERS["probe_update_first"]()
    program = _match(control)
    update, read = [dot for dot in program.dots if dot.loop == 1]
    slot = program.frag_slots[program.resolve(read.a.frag)]
    assert update.slot == update.acc_slot == slot
    assert regions.tmem_a_slot_rewriters(program, read, slot) == []
    assert [
        (dot, program.frag_slots[program.resolve(operand.frag)])
        for dot, operand in regions.tmem_a_candidates(program)
    ] == [(read, slot)]
    blocks = regions.region_block_steps(program, program.loops[1].steps)
    assert [dots for _work, dots in blocks][:2] == [[update], [read]]
    facts = control.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.tmem_operands == 1
    spec = control.config_spec
    with control.env:
        for mode in ("smem", "auto"):
            config = spec.normalized_config(
                _config(64, 64, warps=4, stages=2, cute_mma_dag_exchange=mode)
            )
            assert config.config["cute_mma_dag_exchange"] == mode
    auto = _kernel_body(_source(control, _config(64, 64, warps=4, stages=2)))
    smem = _kernel_body(
        _source(
            control, _config(64, 64, warps=4, stages=2, cute_mma_dag_exchange="smem")
        )
    )
    assert len(_TMEM_A_READ.findall(auto)) == 8
    assert not _TMEM_A_READ.search(smem)
    loop1 = auto[auto.index("for md_i1 in") : auto.index(_after_loop(auto, "md_i1"))]
    # Two batches a step (the update, then the read) and no exchange: the
    # one tensor-memory load is the ``o`` store's.
    assert loop1.count(f"{P}.tcgen05_commit(md_cb") == 2
    assert loop1.count(f"{P}.tcgen05_ld(") == 1
    assert not _EXCHANGE_STORE.search(loop1)
    assert loop1.count(f"{P}.Tcgen05MMAKind.TF32") == 8


# --------------------------------------------------------------------------
# Region programs: the kda / anchored kernels
# --------------------------------------------------------------------------


def _cpu(*shape: int, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    return torch.empty(shape, dtype=dtype, device=CPU_DEVICE)


def _bind_bwd_o_kda(bhn: int = 16, d: int = 64, dv: int = 64) -> BoundKernel:
    c, f32 = 64, torch.float32
    return _bind(
        "chunk_bwd_o_kda_helion",
        (
            _cpu(bhn, c, d),
            _cpu(bhn, c, dv),
            _cpu(bhn, d, dv),
            _cpu(bhn, c, c),
            _cpu(bhn, c, d, dtype=f32),
            _cpu(bhn, c, dv),
            0.125,
        ),
    )


def _bind_state_du_kda(
    bh: int = 2, n: int = 8, d: int = 64, dv: int = 64
) -> BoundKernel:
    c, f32 = 64, torch.float32
    return _bind(
        "chunk_bwd_state_du_kda_helion",
        (
            _cpu(bh, n, c, d),
            _cpu(bh, n, c, d),
            _cpu(bh, n, c, d, dtype=f32),
            _cpu(bh, n, c, dv, dtype=f32),
            _cpu(bh, n, d, dv, dtype=f32),
            _cpu(bh, d, dv, dtype=f32),
        ),
    )


def _bind_fwd_o_anch(bhn: int = 16, d: int = 64, dv: int = 64) -> BoundKernel:
    c, f32 = 64, torch.float32
    return _bind(
        "chunk_fwd_o_diag_anchored_helion",
        (
            _cpu(bhn, c, d),
            _cpu(bhn, c, dv),
            _cpu(bhn, c, d, dtype=f32),
            _cpu(bhn, d, dv),
            _cpu(bhn, c, c),
            0.125,
        ),
    )


def _bind_wu_kda(bhn: int = 16, d: int = 64, dv: int = 64) -> BoundKernel:
    c, f32 = 64, torch.float32
    return _bind(
        "chunk_bwd_wu_kda_helion",
        (
            _cpu(bhn, c, c, dtype=f32),
            _cpu(bhn, c, d),
            _cpu(bhn, c, dv),
            _cpu(bhn, c),
            _cpu(bhn, c, d, dtype=f32),
            _cpu(bhn, c, c),
            _cpu(bhn, c, d, dtype=f32),
            _cpu(bhn, c, dv, dtype=f32),
        ),
    )


_REGION_BINDERS: dict[str, Callable[[], BoundKernel]] = {
    "dk": _bind_dk,
    "dqkw": _bind_dqkw,
    "dqkw_gated": lambda: _bind_dqkw(gated=True),
    "wy_dL": _bind_wy_dl,
    "wy_dL_gated": lambda: _bind_wy_dl(gated=True),
    "wy": _bind_wy,
    "wy_gated": lambda: _bind_wy(gated=True),
    "bwd_o_kda": _bind_bwd_o_kda,
    "state_du_kda": _bind_state_du_kda,
    "fwd_o_anch": _bind_fwd_o_anch,
    "probe_h1": lambda: _bind_h1(),
    "probe_h3": lambda: _bind_h3(),
    "probe_h4": lambda: _bind_h4(),
    "probe_hoist": lambda: _bind_probe_hoist(),
    "probe_hoist_loop": lambda: _bind_probe_hoist_loop(),
    "probe_rawlate": lambda: _bind_probe_rawlate(),
    "probe_carry2": lambda: _bind_probe_carry2(),
    "probe_kk": lambda: _bind_probe_kk(),
    "probe_recompute": lambda: _bind_probe_recompute(),
    "probe_drainrace": lambda: _bind_probe_drainrace(),
    "probe_dotless_store": lambda: _bind_probe_dotless_store(),
    "probe_register_carry": lambda: _bind_probe_register_carry(),
    "probe_register_carry_budget": lambda: _bind_probe_register_carry_budget(),
    "probe_batch_rewrite": lambda: _bind_probe_state_read(_probe_batch_rewrite),
    "probe_batch_rescale": lambda: _bind_probe_state_read(_probe_batch_rescale),
    "probe_update_first": lambda: _bind_probe_state_read(_probe_update_first),
}


def _match(bound: BoundKernel) -> dag.MmaDagProgram:
    with bound.env, bound.host_function:
        program = dag.match_mma_dag(bound.host_function.device_ir.graphs)
    assert program is not None
    return program


def _commits_while_one_is_outstanding(body: str) -> list[int]:
    """Abstract interpretation of the kernel body's commit / wait order
    (loops run 0..n times, branches are taken): the line numbers of
    ``tcgen05_commit(md_cb`` issued while a commit is still outstanding
    -- the single barrier's parity tells one phase apart -- and of
    ``mbar_wait(md_cb`` with more than one outstanding (the parity would
    alias).  A streamed ring loop (its batches also commit to the slots'
    ``md_empty`` barriers) commits freely: the slot barriers order its
    passes and refills, and the ``md_empty`` wait at its exit drains every
    batch before ``md_cb`` is waited again."""
    root: list[object] = []
    stack: list[tuple[int, list[object]]] = [(-1, root)]
    for number, line in enumerate(body.split("\n")):
        text = line.strip()
        if not text:
            continue
        indent = len(line) - len(line.lstrip())
        while stack and indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]
        if text.startswith("for ") and text.endswith(":"):
            children: list[object] = []
            current.append(("loop", number, children))
            stack.append((indent, children))
        elif "tcgen05_commit(md_cb" in text:
            current.append(("commit", number))
        elif "tcgen05_commit(md_empty" in text:
            current.append(("ecommit", number))
        elif "mbar_wait(md_cb" in text:
            current.append(("wait", number))
        elif "mbar_wait(md_empty" in text:
            current.append(("ewait", number))
        elif text.startswith(("if ", "elif ", "else", "with ")) and text.endswith(":"):
            stack.append((indent, current))
    errors: set[int] = set()

    def streamed(nodes: list[object]) -> bool:
        return any(
            node[0] == "ecommit" or (node[0] == "loop" and streamed(node[2]))  # type: ignore[index]
            for node in nodes
        )

    def run(nodes: list[object], outstanding: int, inside: bool) -> int:
        drained = False
        for node in nodes:
            kind = node[0]  # type: ignore[index]
            if kind == "commit":
                if outstanding and not inside:
                    errors.add(node[1])  # type: ignore[index]
                outstanding = min(outstanding + 1, 2)
            elif kind == "wait":
                if outstanding >= 2:
                    errors.add(node[1])  # type: ignore[index]
                outstanding = 0
            elif kind == "ewait":
                # The exit wait of a streamed loop (after it, at its level).
                if drained and not inside:
                    outstanding = 0
            elif kind == "ecommit":
                continue
            else:
                body_streamed = inside or streamed(node[2])  # type: ignore[index]
                worst = state = outstanding
                for _trip in range(4):
                    state = run(node[2], state, body_streamed)  # type: ignore[index]
                    worst = max(worst, state)
                    state = max(state, outstanding)
                outstanding = worst
                drained = body_streamed
        return outstanding

    run(root, 0, False)
    return sorted(errors)


def _after_loop(body: str, var: str) -> str:
    """The body from the first line after the ``for var in`` loop (the
    next line at the loop's indentation or less)."""
    lines = body.split("\n")
    start = next(
        i for i, line in enumerate(lines) if f"for {var} in cutlass.range(" in line
    )
    indent = len(lines[start]) - len(lines[start].lstrip())
    end = next(
        i
        for i, line in enumerate(lines[start + 1 :], start + 1)
        if line.strip() and len(line) - len(line.lstrip()) <= indent
    )
    return "\n".join(lines[end:])


def _tmem_columns(body: str) -> dict[int, int]:
    return {
        int(slot): int(column)
        for slot, column in re.findall(
            r"md_acc(\d+) = cutlass\.inttoptr\(md_tmem \+ (\d+),", body
        )
    }


def _resolved_axes(
    program: dag.MmaDagProgram, bound: BoundKernel, block_sizes: list[int]
) -> list[int]:
    by_block = {
        spec.block_id: size
        for spec, size in zip(bound.config_spec.block_sizes, block_sizes, strict=True)
    }
    return [
        by_block.get(axis.block_id, axis.extent if isinstance(axis.extent, int) else 0)
        for axis in program.axes
    ]


@pytest.mark.parametrize("kernel", sorted(_REGION_BINDERS))
def test_region_programs_pass_the_tensor_memory_checks_at_their_seeds(
    kernel: str,
) -> None:
    # Four rules over every region program the examples admit (the kda and
    # anchored kernels included; one case per program, so a failure names
    # it), at its first two tensor-memory seeds, each rendered once under
    # both checkers: a tile-only derived value that a dot reads, a loop
    # carries or another region reads holds its own tensor-memory columns
    # (``derived_crosses``; the rest stay in registers, so the renderer
    # never loads or stores them -- it asserts); the hardware-order check
    # finds no tensor-memory hazard in the render; no batch commits while
    # the previous commit is outstanding (a dots-only batch behind a loop
    # used to); and the value-version check is clean (every read finds the
    # value it expects, every carry slot holds its output at the iteration's
    # end and every body read of an outer value survives the iteration).
    bound = _REGION_BINDERS[kernel]()
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    tc_facts = facts.tcgen05
    assert tc_facts.regions
    program = _match(bound)
    dot_slots = {dot.slot for dot in program.dots}
    dot_slots |= {dot.acc_slot for dot in program.dots if dot.acc_slot is not None}
    dot_slots |= {
        program.frag_slots[operand.frag]
        for dot in program.dots
        for operand in (dot.a, dot.b)
        if operand.frag is not None
    }
    # A register carry (``register_carries``): no dot touches its slot; at
    # a config whose register budget admits it (``resident_slots``) it holds
    # no tensor-memory columns and the render never loads or stores it.
    candidates = set(regions.register_carries(program))
    assert candidates.isdisjoint(dot_slots)
    assert candidates <= set(tc_facts.tmem_slots)
    assert [carry.slot for carry in tc_facts.register_carries] == sorted(candidates)
    owned = dot_slots | {carry.slot for loop in program.loops for carry in loop.carries}
    for derived in program.derived:
        if derived.slot in owned:
            assert derived.slot in tc_facts.tmem_slots
        else:
            assert (derived.slot in tc_facts.tmem_slots) == regions.derived_crosses(
                program, derived
            )
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.frag is not None:
                assert program.frag_slots[operand.frag] in tc_facts.tmem_slots
    seeds = [
        config
        for config in spec.compiler_seed_configs
        if config.config["cute_mma_dag"] == "tcgen05"
    ]
    assert seeds
    for seed in seeds[:2]:
        with bound.env:
            normalized = spec.normalized_config(seed)
        body, versions = _checked_body(bound, normalized)
        assert versions == [], (kernel, normalized.config["block_sizes"], versions[:3])
        assert _commits_while_one_is_outstanding(body) == []
        _assert_tmem_hardware_order(
            bound, program, body, normalized.config["block_sizes"]
        )
        columns = _tmem_columns(body)
        resolved = _resolved_axes(program, bound, normalized.config["block_sizes"])
        resident = set(tc.resident_slots(tc_facts, resolved))
        assert resident <= candidates
        for slot in resident:
            assert not re.search(rf"{_TMEM_MARK} = .(ld|st) {slot} ", body), kernel
        # The region live groups: a hoisted exchange reads its fragment
        # ahead of the loop (the planner's groups keep the dot's position).
        live_groups = tc_facts.live_groups or facts.live_groups
        groups = [*live_groups, *tc_facts.tmem_conflicts]
        for group in groups:
            for a in group:
                for b in group:
                    if (
                        a < b
                        and a in tc_facts.tmem_slots
                        and b in tc_facts.tmem_slots
                        and a not in resident
                        and b not in resident
                    ):
                        wa = tc._align(
                            resolved[facts.frags[a][1]], tc.TCGEN05_SLOT_ALIGN
                        )
                        wb = tc._align(
                            resolved[facts.frags[b][1]], tc.TCGEN05_SLOT_ALIGN
                        )
                        assert (
                            columns[a] + wa <= columns[b]
                            or columns[b] + wb <= columns[a]
                        ), (kernel, a, b, columns)


def _probe_h1(
    q: torch.Tensor, k: torch.Tensor, v_new: torch.Tensor, do: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A root carry (dattn) read only by an inner loop's dot, and a fresh
    dot (z) of the enclosing loop after it."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    DV = hl.specialize(do.size(2))
    out_a = torch.empty([BHN, C, DV], dtype=torch.float32, device=q.device)
    out_b = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        dattn = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_dv in hl.tile(DV):
            dattn = hl.dot(
                do[tile_bhn, :, tile_dv],
                v_new[tile_bhn, :, tile_dv].transpose(-2, -1),
                acc=dattn,
            )
        dattn = dattn.to(torch.bfloat16)
        for tile_d in hl.tile(D):
            for tile_dv in hl.tile(DV):
                y = hl.dot(dattn, v_new[tile_bhn, :, tile_dv])
                out_a[tile_bhn, :, tile_dv] = y
            z = hl.dot(q[tile_bhn, :, tile_d], k[tile_bhn, :, tile_d].transpose(-2, -1))
            out_b[tile_bhn, :, :] = z
    return out_a, out_b


def _probe_h3(
    do: torch.Tensor, h: torch.Tensor, g: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A tile-only derived value computed before a nested dot loop and
    reduced after it, in the same loop."""
    BHN = do.size(0)
    C = hl.specialize(do.size(1))
    DV = hl.specialize(do.size(2))
    D = h.size(1)
    dq_out = torch.empty([BHN, C, D], dtype=torch.float32, device=do.device)
    hd_out = torch.empty([BHN], dtype=torch.float32, device=do.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        hd = hl.zeros([tile_bhn], dtype=torch.float32)
        for tile_d in hl.tile(D):
            ht2 = h[tile_bhn, tile_d, :].to(torch.float32) * g[tile_bhn, tile_d, :]
            dq = hl.zeros([tile_bhn, C, tile_d], dtype=torch.float32)
            for tile_dv in hl.tile(DV):
                dq = hl.dot(
                    do[tile_bhn, :, tile_dv],
                    h[tile_bhn, tile_d, tile_dv].transpose(-2, -1),
                    acc=dq,
                )
            dq_out[tile_bhn, :, tile_d] = dq
            hd = hd + ht2.sum(-1).sum(-1)
        hd_out[tile_bhn] = hd
    return dq_out, hd_out


def _probe_h4(
    a32: torch.Tensor, b32: torch.Tensor, q: torch.Tensor, k: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A tf32 dot ahead of a bf16 dot whose operand is rewritten in
    place."""
    BHN = a32.size(0)
    C = hl.specialize(a32.size(1))
    DV = a32.size(2)
    D = q.size(2)
    out_x = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_y = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        x = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_dv in hl.tile(DV):
            x = hl.dot(
                a32[tile_bhn, :, tile_dv],
                b32[tile_bhn, :, tile_dv].transpose(-2, -1),
                acc=x,
            )
        out_x[tile_bhn, :, :] = x
        y = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            qs = (q[tile_bhn, :, tile_d].to(torch.float32) * 2.0).to(torch.bfloat16)
            y = hl.dot(qs, k[tile_bhn, :, tile_d].transpose(-2, -1), acc=y)
        out_y[tile_bhn, :, :] = y
    return out_x, out_y


def _bind_probe(
    fn: object, *shapes: tuple[tuple[int, ...], torch.dtype]
) -> BoundKernel:
    return _bind_fn(fn, tuple(_cpu(*shape, dtype=dtype) for shape, dtype in shapes))


def _bind_h1(bhn: int = 16, d: int = 128, dv: int = 64) -> BoundKernel:
    bf16, c = torch.bfloat16, 64
    return _bind_probe(
        _probe_h1,
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, dv), bf16),
        ((bhn, c, dv), bf16),
    )


def _bind_h3(bhn: int = 16, d: int = 128, dv: int = 64) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_h3, ((bhn, c, dv), bf16), ((bhn, d, dv), bf16), ((bhn, d, dv), f32)
    )


def _bind_h4(bhn: int = 16, d: int = 128, dv: int = 64) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_h4,
        ((bhn, c, dv), f32),
        ((bhn, c, dv), f32),
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
    )


def _probe_hoist(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """A carry (s0) dying at the batch dot ``a``; the derived value ``w``,
    independent of ``a``, is hoisted ahead of a's operand exchange and
    needs tensor memory."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    DV = hl.specialize(v.size(2))
    out_a = torch.empty([BHN, C, DV], dtype=torch.float32, device=q.device)
    out_c = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_m = torch.empty([BHN, C, DV], dtype=torch.float32, device=q.device)
    out_k = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s0 = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            s0 = hl.dot(
                q[tile_bhn, :, tile_d], k[tile_bhn, :, tile_d].transpose(-2, -1), acc=s0
            )
        m1 = hl.dot(s0.to(torch.bfloat16), v[tile_bhn, :, :])
        a = hl.dot((s0 * 2.0).to(torch.bfloat16), m1.to(torch.bfloat16))
        w = m1 * x[tile_bhn, :, :]
        c = hl.dot(w.to(torch.bfloat16), v[tile_bhn, :, :].transpose(-2, -1))
        out_a[tile_bhn, :, :] = a
        out_c[tile_bhn, :, :] = c
        out_m[tile_bhn, :, :] = m1
        kk = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            kk = hl.dot(
                q[tile_bhn, :, tile_d], q[tile_bhn, :, tile_d].transpose(-2, -1), acc=kk
            )
        out_k[tile_bhn, :, :] = kk
    return out_a, out_c, out_m, out_k


def _probe_hoist_loop(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_probe_hoist`` inside a loop body: ``s`` dies at the batch dot
    ``acc_a``, the derived ``w`` (independent of it) is hoisted ahead of
    its exchange."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    E = k.size(1)
    DV = hl.specialize(v.size(2))
    out_a = torch.empty([BHN, C, DV], dtype=torch.float32, device=q.device)
    out_c = torch.empty([BHN, C, DV], dtype=torch.float32, device=q.device)
    out_k = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_m = torch.empty([BHN, C, E], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        acc_a = hl.zeros([tile_bhn, C, DV], dtype=torch.float32)
        acc_c = hl.zeros([tile_bhn, C, DV], dtype=torch.float32)
        for tile_e in hl.tile(E):
            s = hl.dot(q[tile_bhn, :, :], k[tile_bhn, tile_e, :].transpose(-2, -1))
            m = hl.dot(
                q[tile_bhn, :, :] * 1.0,
                k[tile_bhn, tile_e, :].transpose(-2, -1) * 1.0,
            )
            acc_a = hl.dot(
                (s * 2.0).to(torch.bfloat16), v[tile_bhn, tile_e, :], acc=acc_a
            )
            w = m * x[tile_bhn, :, tile_e]
            acc_c = hl.dot(w.to(torch.bfloat16), v[tile_bhn, tile_e, :], acc=acc_c)
            out_m[tile_bhn, :, tile_e] = m
        out_a[tile_bhn, :, :] = acc_a
        out_c[tile_bhn, :, :] = acc_c
        kk = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(q.size(2)):
            kk = hl.dot(
                q[tile_bhn, :, tile_d], q[tile_bhn, :, tile_d].transpose(-2, -1), acc=kk
            )
        out_k[tile_bhn, :, :] = kk
    return out_a, out_c, out_k, out_m


def _bind_probe_hoist(bhn: int = 4, d: int = 128, dv: int = 64) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_hoist,
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, dv), bf16),
        ((bhn, c, dv), f32),
    )


def _bind_probe_hoist_loop(bhn: int = 4, d: int = 64, e: int = 128) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_hoist_loop,
        ((bhn, c, d), bf16),
        ((bhn, e, d), bf16),
        ((bhn, e, d), bf16),
        ((bhn, c, e), f32),
    )


def _probe_rawlate(
    q: torch.Tensor, k: torch.Tensor, A: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A root fp32 tile converted to bf16 (a raw tile and its pass) read
    only by a root dot behind the first loop."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    DV = v.size(2)
    out_r = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_k = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s0 = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            s0 = hl.dot(
                q[tile_bhn, :, tile_d], k[tile_bhn, :, tile_d].transpose(-2, -1), acc=s0
            )
        T = A[tile_bhn, :, :].to(torch.bfloat16)
        r = hl.dot(T, s0.to(torch.bfloat16))
        out_r[tile_bhn, :, :] = r
        kk = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_e in hl.tile(DV):
            kk = hl.dot(
                v[tile_bhn, :, tile_e], v[tile_bhn, :, tile_e].transpose(-2, -1), acc=kk
            )
        out_k[tile_bhn, :, :] = kk
    return out_r, out_k


def _probe_carry2(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """An accumulator carried from loop 0 into loop 1 past two independent
    root dots and a derived value; loop 1 adds a fresh dot."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    E = v.size(2)
    out = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_z = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_y = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_f = torch.empty([BHN, C, E], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        acc = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            acc = hl.dot(
                q[tile_bhn, :, tile_d],
                k[tile_bhn, :, tile_d].transpose(-2, -1),
                acc=acc,
            )
        z = hl.dot(v[tile_bhn, :, :], v[tile_bhn, :, :].transpose(-2, -1))
        y = hl.dot(k[tile_bhn, :, :], k[tile_bhn, :, :].transpose(-2, -1))
        zz = z * x[tile_bhn, :, :]
        out_z[tile_bhn, :, :] = zz
        out_y[tile_bhn, :, :] = y
        for tile_e in hl.tile(E):
            acc = hl.dot(
                v[tile_bhn, :, tile_e],
                v[tile_bhn, :, tile_e].transpose(-2, -1),
                acc=acc,
            )
            f = hl.dot(y.to(torch.bfloat16), v[tile_bhn, :, tile_e])
            out_f[tile_bhn, :, tile_e] = f
        out[tile_bhn, :, :] = acc
    return out, out_z, out_y, out_f


def _probe_register_carry(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A carry read by epilogue work only -- acc = acc - p * 2 over loop
    0's fresh dot, its store behind loop 1 and the seed of loop 1's carry
    (``register_carries``); a second derived value in loop 0, p * x, the
    operand of a second dot (the register budget counts the carry's row);
    loop 1 accumulates onto its carry seeded from acc (a dot's
    accumulator: tensor memory)."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    E = v.size(2)
    out = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_u = torch.empty([BHN, C, D], dtype=torch.float32, device=q.device)
    out_t = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        acc = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            p = hl.dot(q[tile_bhn, :, tile_d], k[tile_bhn, :, tile_d].transpose(-2, -1))
            acc = acc - p * 2.0
            px = (p * x[tile_bhn, :, :]).to(q.dtype)
            out_u[tile_bhn, :, tile_d] = hl.dot(px, q[tile_bhn, :, tile_d])
        t = acc
        for tile_e in hl.tile(E):
            t = hl.dot(
                v[tile_bhn, :, tile_e], v[tile_bhn, :, tile_e].transpose(-2, -1), acc=t
            )
        out_t[tile_bhn, :, :] = t
        out[tile_bhn, :, :] = acc
    return out, out_u, out_t


def _bind_probe_register_carry(bhn: int = 4, d: int = 128, e: int = 64) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_register_carry,
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, e), bf16),
        ((bhn, c, c), f32),
    )


def _probe_register_carry_budget(k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """T = T + Apow * An over a three-step squaring chain -- T is a
    register-carry candidate whose loop holds a derived value (Apow * An)
    over two other rows."""
    BHN = k.size(0)
    C = hl.specialize(k.size(1))
    D = k.size(2)
    out_t = torch.empty([BHN, C, C], dtype=torch.float32, device=k.device)
    out_a = torch.empty([BHN, C, C], dtype=torch.float32, device=k.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        kk = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_kk in hl.tile(D):
            kt = k[tile_bhn, :, tile_kk]
            kk = hl.dot(kt, kt.transpose(-2, -1), acc=kk)
        idx = hl.arange(C)
        strict_lower = idx[:, None] > idx[None, :]
        A = torch.where(strict_lower, -(kk * 0.05), 0.0)
        T = A * 0.0
        Apow = A
        for _ in range(3):
            An = hl.dot(Apow, Apow)
            T = T + Apow * An
            Apow = An
        out_t[tile_bhn, :, :] = T
        out_a[tile_bhn, :, :] = Apow
    return out_t, out_a


def _bind_probe_register_carry_budget(bhn: int = 4, d: int = 128) -> BoundKernel:
    return _bind_probe(_probe_register_carry_budget, ((bhn, 64, d), torch.bfloat16))


def _probe_batch_rewrite(
    q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, p: torch.Tensor, r: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A loop body reading the fp32 state ``s`` as an A operand and then
    accumulating into it in place: the two dots are independent, so they
    issue in one MMA batch (``region_block_steps``)."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    E = p.size(2)
    out_o = torch.empty([BHN, C, D], dtype=torch.float32, device=q.device)
    out_s = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_e in hl.tile(E):
            s = hl.dot(
                p[tile_bhn, :, tile_e], r[tile_bhn, :, tile_e].transpose(-2, -1), acc=s
            )
        for tile_d in hl.tile(D):
            o = hl.dot(s, w[tile_bhn, :, tile_d])
            out_o[tile_bhn, :, tile_d] = o
            s = hl.dot(
                q[tile_bhn, :, tile_d], k[tile_bhn, :, tile_d].transpose(-2, -1), acc=s
            )
        out_s[tile_bhn, :, :] = s
    return out_o, out_s


def _probe_batch_rescale(
    q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, p: torch.Tensor, r: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_probe_batch_rewrite`` with the state rescaled as it is
    accumulated: the epilogue warps rewrite ``s`` ahead of the batch."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    E = p.size(2)
    out_o = torch.empty([BHN, C, D], dtype=torch.float32, device=q.device)
    out_s = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_e in hl.tile(E):
            s = hl.dot(
                p[tile_bhn, :, tile_e], r[tile_bhn, :, tile_e].transpose(-2, -1), acc=s
            )
        for tile_d in hl.tile(D):
            o = hl.dot(s, w[tile_bhn, :, tile_d])
            out_o[tile_bhn, :, tile_d] = o
            s = hl.dot(
                q[tile_bhn, :, tile_d],
                k[tile_bhn, :, tile_d].transpose(-2, -1),
                acc=s * 0.5,
            )
        out_s[tile_bhn, :, :] = s
    return out_o, out_s


def _probe_update_first(
    q: torch.Tensor, k: torch.Tensor, w: torch.Tensor, p: torch.Tensor, r: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_probe_batch_rewrite`` with the state updated ahead of the read:
    the reading dot depends on the update, so the two issue in separate
    batches and the state may be read from tensor memory."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    E = p.size(2)
    out_o = torch.empty([BHN, C, D], dtype=torch.float32, device=q.device)
    out_s = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_e in hl.tile(E):
            s = hl.dot(
                p[tile_bhn, :, tile_e], r[tile_bhn, :, tile_e].transpose(-2, -1), acc=s
            )
        for tile_d in hl.tile(D):
            s = hl.dot(
                q[tile_bhn, :, tile_d], k[tile_bhn, :, tile_d].transpose(-2, -1), acc=s
            )
            o = hl.dot(s, w[tile_bhn, :, tile_d])
            out_o[tile_bhn, :, tile_d] = o
        out_s[tile_bhn, :, :] = s
    return out_o, out_s


def _bind_probe_state_read(
    fn: object, bhn: int = 4, d: int = 256, e: int = 128
) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        fn,
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, d), f32),
        ((bhn, c, e), bf16),
        ((bhn, c, e), bf16),
    )


def _probe_kk(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two sequential loops; the second reads one q tile as both operands
    (a 128-column tile sharing the 64-column tiles' tensor map)."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    out_s = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_k = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s0 = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            s0 = hl.dot(
                q[tile_bhn, :, tile_d], k[tile_bhn, :, tile_d].transpose(-2, -1), acc=s0
            )
        out_s[tile_bhn, :, :] = s0
        kk = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            kk = hl.dot(
                q[tile_bhn, :, tile_d], q[tile_bhn, :, tile_d].transpose(-2, -1), acc=kk
            )
        out_k[tile_bhn, :, :] = kk
    return out_s, out_k


def _bind_probe_rawlate(bhn: int = 4, d: int = 128, dv: int = 128) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_rawlate,
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, c), f32),
        ((bhn, c, dv), bf16),
    )


def _probe_root_pass(
    q: torch.Tensor, k: torch.Tensor, A: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """A streamed K loop whose operand is a pass chain over two loaded
    tiles (the MMA warp's subject under the pass route) beside a root
    fp32 tile converted to bf16 by a pass (rawlate's T) for a root dot
    behind the loop."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    D = q.size(2)
    out_r = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s0 = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            qg = (
                q[tile_bhn, :, tile_d].to(torch.float32)
                * g[tile_bhn, :, tile_d].to(torch.float32)
            ).to(torch.bfloat16)
            s0 = hl.dot(qg, k[tile_bhn, :, tile_d].transpose(-2, -1), acc=s0)
        T = A[tile_bhn, :, :].to(torch.bfloat16)
        out_r[tile_bhn, :, :] = hl.dot(T, s0.to(torch.bfloat16))
    return out_r


def _bind_probe_root_pass(bhn: int = 4, d: int = 128) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_root_pass,
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, c), f32),
        ((bhn, c, d), bf16),
    )


def _bind_probe_carry2(bhn: int = 4, d: int = 64, e: int = 128) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_carry2,
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, e), bf16),
        ((bhn, c, c), f32),
    )


def _bind_probe_kk(bhn: int = 4, d: int = 128) -> BoundKernel:
    bf16, c = torch.bfloat16, 64
    return _bind_probe(_probe_kk, ((bhn, c, d), bf16), ((bhn, c, d), bf16))


def _probe_recompute(
    q: torch.Tensor,
    k: torch.Tensor,
    q2: torch.Tensor,
    k2: torch.Tensor,
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    v: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """d = s0 * x has no dot behind it before its store, yet xa = a * y
    defers the store behind the dot a's batch and sv = s0 * z takes s0's
    slot in between."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    E = q.size(2)
    out_d = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_c = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_c2 = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_k = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s0 = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_e in hl.tile(E):
            s0 = hl.dot(
                q[tile_bhn, :, tile_e], k[tile_bhn, :, tile_e].transpose(-2, -1), acc=s0
            )
        a = hl.dot(q2[tile_bhn, :, :], k2[tile_bhn, :, :].transpose(-2, -1))
        d = s0 * x[tile_bhn, :, :]
        xa = a * y[tile_bhn, :, :]
        sv = s0 * z[tile_bhn, :, :]
        out_d[tile_bhn, :, :] = d
        c = hl.dot(sv.to(torch.bfloat16), v[tile_bhn, :, :])
        c2 = hl.dot(xa.to(torch.bfloat16), v[tile_bhn, :, :])
        out_c[tile_bhn, :, :] = c
        out_c2[tile_bhn, :, :] = c2
        kk = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(E):
            kk = hl.dot(
                q[tile_bhn, :, tile_d], q[tile_bhn, :, tile_d].transpose(-2, -1), acc=kk
            )
        out_k[tile_bhn, :, :] = kk
    return out_d, out_c, out_c2, out_k


def _probe_drainrace(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A root store drained by TMA in a block that ends with a dot batch,
    right before a loop whose frame overlays the root staging."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    E = k.size(2)
    D = q.size(2)
    DV = hl.specialize(v.size(2))
    out1 = torch.empty([BHN, C, DV], dtype=torch.bfloat16, device=q.device)
    out2 = torch.empty([BHN, C, DV], dtype=torch.float32, device=q.device)
    out_k = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s0 = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_e in hl.tile(E):
            s0 = hl.dot(
                q[tile_bhn, :, tile_e], k[tile_bhn, :, tile_e].transpose(-2, -1), acc=s0
            )
        d1 = hl.dot(s0.to(torch.bfloat16), v[tile_bhn, :, :])
        out1[tile_bhn, :, :] = d1.to(torch.bfloat16)
        d2 = hl.dot(d1.to(torch.bfloat16), w[tile_bhn, :, :])
        kk = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_d in hl.tile(D):
            kk = hl.dot(
                q[tile_bhn, :, tile_d], q[tile_bhn, :, tile_d].transpose(-2, -1), acc=kk
            )
        out_k[tile_bhn, :, :] = kk
        out2[tile_bhn, :, :] = d2
    return out1, out2, out_k


def _probe_dotless_store(
    q: torch.Tensor, k: torch.Tensor, x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A dot-less loop whose body stores a derived tile through a staged,
    TMA-drained buffer: no commit in the loop."""
    BHN = q.size(0)
    C = hl.specialize(q.size(1))
    E = q.size(2)
    D = x.size(2)
    out_s = torch.empty([BHN, C, C], dtype=torch.float32, device=q.device)
    out_z = torch.empty([BHN, C, D], dtype=torch.bfloat16, device=q.device)
    for tile_bhn in hl.tile(BHN, block_size=1):
        s0 = hl.zeros([tile_bhn, C, C], dtype=torch.float32)
        for tile_e in hl.tile(E):
            s0 = hl.dot(
                q[tile_bhn, :, tile_e], k[tile_bhn, :, tile_e].transpose(-2, -1), acc=s0
            )
        out_s[tile_bhn, :, :] = s0
        for tile_d in hl.tile(D):
            z = x[tile_bhn, :, tile_d] * y[tile_bhn, :, tile_d]
            out_z[tile_bhn, :, tile_d] = z.to(torch.bfloat16)
    return out_s, out_z


def _bind_probe_drainrace(bhn: int = 4, d: int = 128, dv: int = 64) -> BoundKernel:
    bf16, c = torch.bfloat16, 64
    return _bind_probe(
        _probe_drainrace,
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, dv), bf16),
        ((bhn, c, dv), bf16),
    )


def _bind_probe_dotless_store(bhn: int = 4, e: int = 128, d: int = 512) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_dotless_store,
        ((bhn, c, e), bf16),
        ((bhn, c, e), bf16),
        ((bhn, c, d), f32),
        ((bhn, c, d), f32),
    )


def _bind_probe_recompute(bhn: int = 4, d: int = 64, e: int = 128) -> BoundKernel:
    bf16, f32, c = torch.bfloat16, torch.float32, 64
    return _bind_probe(
        _probe_recompute,
        ((bhn, c, e), bf16),
        ((bhn, c, e), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, d), bf16),
        ((bhn, c, c), f32),
        ((bhn, c, c), f32),
        ((bhn, c, c), f32),
        ((bhn, c, d), bf16),
    )


# --------------------------------------------------------------------------
# The hardware-order tensor-memory checker.  The region renderer is
# instrumented to mark every tcgen05.ld / tcgen05.st / MMA it emits; the
# rendered body is executed abstractly -- loops unrolled, every branch taken,
# MMAs in flight from their issue to the next commit wait -- and a
# tensor-memory read of columns last written by another slot, or a read / store
# / issue on columns an in-flight MMA of another slot writes, is a hazard.  It
# is independent of the liveness rules it guards (the live groups and
# ``tmem_conflicts``): it only sees the render.
# --------------------------------------------------------------------------

_TMEM_MARK = "md_tm_mark"


def _value_ids(program: dag.MmaDagProgram) -> Callable[[object], int]:
    """A small integer per distinct fragment value: nodes through
    ``program.resolve``, with a loop carry's placeholder, its phi, its body
    output and (when the carry starts as the seed itself) its seed in one
    class -- the values the emitter may legitimately find in one slot."""
    from helion._compiler.cute.matmul_utils import strip_new_vars

    parent: dict[object, object] = {}

    def find(node: object) -> object:
        while parent.setdefault(node, node) is not node:
            node = parent[node]
        return node

    def union(a: object, b: object) -> None:
        parent[find(a)] = find(b)

    for loop in program.loops:
        for carry in loop.carries:
            union(carry.phi, carry.placeholder)
            union(program.resolve(carry.output), carry.placeholder)
            if carry.init_frag is not None and carry.init_value is None:
                union(program.resolve(carry.init_frag), carry.placeholder)
    ids: dict[object, int] = {}

    def value_id(node: object) -> int:
        assert node is not None
        canonical = find(program.resolve(strip_new_vars(node)))  # type: ignore[arg-type]
        return ids.setdefault(canonical, len(ids))

    return value_id


@contextlib.contextmanager
def _instrumented_renderer() -> Iterator[None]:
    """The region renderer marks its tensor-memory accesses (statements
    ``md_tm_mark = "<op> <slot> ..."`` the render carries; the kernel is
    never compiled here): ``ld`` / ``st`` / ``mma`` at the access, and the
    values the accesses mean -- ``use <slot> <value>`` where a step consumes
    a slot (an exchange, a store, a reduction, a derived value's input, a
    seed, a copy), ``def <slot> <value>`` where a step wrote one (a derived
    value, a carry init, a copy, a rescale), the MMA's result value and
    the value its accumulate expects -- so a slot holding another value
    than the reader's (two values sharing one logical slot) is a hazard the
    column owners alone cannot see."""
    emitter = regions.Tcgen05RegionMmaDagEmitter
    names = (
        "emit_ld",
        "emit_st_array",
        "emit_dot_mmas",
        "emit_exchange",
        "emit_store_step",
        "emit_reduce",
        "emit_derived",
        "emit_loop_carry_init",
        "emit_carry_copies",
        "emit_hoisted_exchanges",
        "emit_rescale",
    )
    orig = {name: getattr(emitter, name) for name in names}

    def value_id(self: regions.Tcgen05RegionMmaDagEmitter, node: object) -> int:
        ids = getattr(self, "_tm_value_ids", None)
        if ids is None:
            ids = _value_ids(self.program)
            self._tm_value_ids = ids  # type: ignore[attr-defined]
        return ids(node)

    def mark(self: regions.Tcgen05RegionMmaDagEmitter, text: str) -> None:
        self.emit(f'{_TMEM_MARK} = "{text}"')

    def in_registers(self: regions.Tcgen05RegionMmaDagEmitter, frag: object) -> bool:
        # A register-only derived value (no tensor-memory columns): its
        # readers take the block's registers, not the slot.
        from helion._compiler.cute.matmul_utils import strip_new_vars

        node = self.program.resolve(strip_new_vars(frag))  # type: ignore[arg-type]
        for step in self.program.derived:
            if step.node is node:
                return not self.derived_needs_tmem(step)
        return False

    def use(self: regions.Tcgen05RegionMmaDagEmitter, frag: object) -> None:
        if not in_registers(self, frag):
            slot = self.program.frag_slots[frag]  # type: ignore[index]
            mark(self, f"use {slot} {value_id(self, frag)}")

    def emit_ld(self: regions.Tcgen05RegionMmaDagEmitter, slot: int) -> None:
        mark(self, f"ld {slot} 0")
        orig["emit_ld"](self, slot)

    def emit_st_array(
        self: regions.Tcgen05RegionMmaDagEmitter, name: str, slot: int, chunk: int
    ) -> None:
        mark(self, f"st {slot} {chunk}")
        orig["emit_st_array"](self, name, slot, chunk)

    def emit_dot_mmas(
        self: regions.Tcgen05RegionMmaDagEmitter,
        dot: dag.Dot,
        stage: str,
        accumulate: bool,
    ) -> None:
        expect = value_id(self, dot.acc) if accumulate and dot.acc is not None else -1
        mark(
            self,
            f"mma {dot.slot} {int(bool(accumulate))} {value_id(self, dot.node)} {expect}",
        )
        orig["emit_dot_mmas"](self, dot, stage, accumulate)

    def emit_exchange(
        self: regions.Tcgen05RegionMmaDagEmitter, tile: tc.Tcgen05Tile
    ) -> None:
        assert tile.source_slot is not None and tile.operand.frag is not None
        # (A derived value its own block's batch exchanges is read from the
        # block's registers: ``derived_needs_tmem``.)
        if not in_registers(self, tile.operand.frag):
            mark(self, f"use {tile.source_slot} {value_id(self, tile.operand.frag)}")
        orig["emit_exchange"](self, tile)

    def emit_store_step(
        self: regions.Tcgen05RegionMmaDagEmitter,
        store: dag.Store,
        loaded: set[int],
        parity: str,
    ) -> None:
        use(self, store.frag)
        orig["emit_store_step"](self, store, loaded, parity)

    def emit_reduce(
        self: regions.Tcgen05RegionMmaDagEmitter, step: dag.Reduce, loaded: set[int]
    ) -> None:
        if step.frag is not None:
            use(self, step.frag)
        orig["emit_reduce"](self, step, loaded)

    def emit_derived(
        self: regions.Tcgen05RegionMmaDagEmitter, step: dag.Derived, loaded: set[int]
    ) -> None:
        for frag in step.frags:
            use(self, frag)
        orig["emit_derived"](self, step, loaded)
        if self.derived_needs_tmem(step):
            mark(self, f"def {step.slot} {value_id(self, step.node)}")

    def emit_loop_carry_init(
        self: regions.Tcgen05RegionMmaDagEmitter, loop: dag.Loop
    ) -> bool:
        for carry in loop.carries:
            if carry.init_frag is not None:
                slot = self.program.frag_slots[self.program.resolve(carry.init_frag)]
                mark(self, f"use {slot} {value_id(self, carry.init_frag)}")
        stored = orig["emit_loop_carry_init"](self, loop)
        for carry in loop.carries:
            mark(self, f"def {carry.slot} {value_id(self, carry.placeholder)}")
        return stored

    def emit_carry_copies(
        self: regions.Tcgen05RegionMmaDagEmitter, loop: dag.Loop
    ) -> None:
        copies = [
            (carry, source)
            for other, carry, source in regions.copied_carries(self.program)
            if other.index == loop.index
        ]
        for carry, source in copies:
            mark(self, f"use {source} {value_id(self, carry.output)}")
        orig["emit_carry_copies"](self, loop)
        for carry, _slot in copies:
            mark(self, f"def {carry.slot} {value_id(self, carry.placeholder)}")

    def emit_hoisted_exchanges(
        self: regions.Tcgen05RegionMmaDagEmitter, loop: dag.Loop
    ) -> None:
        program = self.program
        for dot in program.dots:
            if loop.index not in program.enclosing_loops(dot.loop):
                continue
            for operand in (dot.a, dot.b):
                if regions.hoisted_exchange_loop(program, dot, operand) == loop.index:
                    assert operand.frag is not None
                    slot = program.frag_slots[operand.frag]
                    mark(self, f"use {slot} {value_id(self, operand.frag)}")
        orig["emit_hoisted_exchanges"](self, loop)

    def emit_rescale(
        self: regions.Tcgen05RegionMmaDagEmitter,
        dot: dag.Dot,
        loaded: set[int],
        prefix: str | None = None,
    ) -> None:
        assert dot.acc_frag is not None and dot.acc is not None
        slot = self.program.frag_slots[dot.acc_frag]
        mark(self, f"use {slot} {value_id(self, dot.acc_frag)}")
        orig["emit_rescale"](self, dot, loaded, prefix)
        # The prepared accumulator lands in the dot's own slot (the MMA
        # accumulates onto its result columns).
        mark(self, f"def {dot.slot} {value_id(self, dot.acc)}")

    def emit_carry_alias(
        self: regions.Tcgen05RegionMmaDagEmitter, source: int, target: int
    ) -> None:
        # The elided copy: the output's columns hold the carry from here.
        mark(self, f"alias {source} {target}")

    hooks = {
        "emit_ld": emit_ld,
        "emit_st_array": emit_st_array,
        "emit_dot_mmas": emit_dot_mmas,
        "emit_exchange": emit_exchange,
        "emit_store_step": emit_store_step,
        "emit_reduce": emit_reduce,
        "emit_derived": emit_derived,
        "emit_loop_carry_init": emit_loop_carry_init,
        "emit_carry_copies": emit_carry_copies,
        "emit_hoisted_exchanges": emit_hoisted_exchanges,
        "emit_rescale": emit_rescale,
        "emit_carry_alias": emit_carry_alias,
    }
    with contextlib.ExitStack() as stack:
        for name, hook in hooks.items():
            stack.enter_context(patch.object(emitter, name, hook))
        yield


# --------------------------------------------------------------------------
# The value-version checker.  At emission time it tracks which value (FX node)
# every fragment slot holds -- in tensor memory and in the current block's
# registers -- updated on every MMA, derived value, rescale, tensor-memory
# store, carry copy and alias, and checks every read against the value the step
# expects (derived inputs, stores, reductions, exchanges, rescale sources, MMA
# accumulators).  At an iteration's end every carry slot must hold the carry's
# output, and every value read in the body but defined before it must still sit
# in its slot (the next iteration reads it again).  It catches same-slot
# clobbers that the column checker cannot see (a register-only derived value
# recomputed after its input slot was reused).
# --------------------------------------------------------------------------


class _VersionState:
    def __init__(self) -> None:
        self.tmem: dict[int, object] = {}
        self.regs: dict[int, object] = {}
        self.writers: list[object] = []
        self.frames: list[dict[str, object]] = []
        self.last_ld: object = None


def _version_name(value: object) -> str:
    if isinstance(value, tuple):
        return f"{value[0]}({_version_name(value[1])})"
    return getattr(value, "name", str(value))


@contextlib.contextmanager
def _version_checked() -> Iterator[list[str]]:
    """Render under the value-version checker; yields its error list."""
    emitter = regions.Tcgen05RegionMmaDagEmitter
    names = (
        "emit_ld",
        "emit_st_array",
        "emit_dot_mmas",
        "emit_derived",
        "emit_store_step",
        "emit_reduce",
        "emit_exchange",
        "emit_rescale",
        "emit_loop_carry_init",
        "emit_carry_copies",
        "emit_carry_alias",
        "emit_ring_iteration",
        "emit_outer_iteration",
        "emit_ws_loop",
        "emit_region_loop",
    )
    orig = {name: getattr(emitter, name) for name in names}
    errors: list[str] = []

    def state(self: regions.Tcgen05RegionMmaDagEmitter) -> _VersionState:
        if "_vc" not in self.__dict__:
            self.__dict__["_vc"] = _VersionState()
        return cast("_VersionState", self.__dict__["_vc"])

    def resolve(self: regions.Tcgen05RegionMmaDagEmitter, node: object) -> object:
        return self.program.resolve(node) if node is not None else None  # type: ignore[arg-type]

    def current(self: regions.Tcgen05RegionMmaDagEmitter, slot: int) -> object:
        s = state(self)
        if slot in self.resident:
            # A register carry: its scalars are the slot.
            return s.regs.get(slot, "unset")
        if slot in getattr(self, "slot_regs", {}) and slot in s.regs:
            return s.regs[slot]
        return s.tmem.get(slot, "unset")

    def held(self: regions.Tcgen05RegionMmaDagEmitter, slot: int) -> object:
        """The value the slot keeps across blocks: its registers for a
        register carry, its tensor-memory columns otherwise."""
        s = state(self)
        if slot in self.resident:
            return s.regs.get(slot, "unset")
        return s.tmem.get(slot, "unset")

    def set_held(
        self: regions.Tcgen05RegionMmaDagEmitter, slot: int, value: object
    ) -> None:
        s = state(self)
        if slot in self.resident:
            s.regs[slot] = value
        else:
            s.tmem[slot] = value
            s.regs.pop(slot, None)

    def write_tmem(
        self: regions.Tcgen05RegionMmaDagEmitter, slot: int, value: object
    ) -> None:
        s = state(self)
        s.tmem[slot] = value
        s.regs.pop(slot, None)
        for frame in s.frames:
            cast("set[int]", frame["written"]).add(slot)

    def check(
        self: regions.Tcgen05RegionMmaDagEmitter,
        slot: int,
        expected: object,
        what: str,
        tmem_only: bool = False,
    ) -> None:
        s = state(self)
        got = s.tmem.get(slot, "unset") if tmem_only else current(self, slot)
        if got != expected:
            errors.append(
                f"{what}: slot {slot} holds {_version_name(got)}, expected "
                f"{_version_name(expected)}"
            )
        for frame in s.frames:
            if slot not in cast("set[int]", frame["written"]) and slot not in cast(
                "set[int]", frame["carries"]
            ):
                cast("list[object]", frame["reads"]).append((slot, got, what))

    def emit_ld(self: regions.Tcgen05RegionMmaDagEmitter, slot: int) -> None:
        if slot in self.resident:
            errors.append(f"tcgen05.ld of register carry slot {slot}")
        orig["emit_ld"](self, slot)
        s = state(self)
        s.regs[slot] = s.tmem.get(slot, "unset")
        s.last_ld = s.regs[slot]

    def emit_st_array(
        self: regions.Tcgen05RegionMmaDagEmitter, name: str, slot: int, chunk: int
    ) -> None:
        if slot in self.resident:
            errors.append(f"tcgen05.st of register carry slot {slot}")
        orig["emit_st_array"](self, name, slot, chunk)
        s = state(self)
        writer = s.writers[-1] if s.writers else "unknown"
        if writer == "copy":
            writer = s.last_ld
        write_tmem(self, slot, writer)

    def emit_dot_mmas(
        self: regions.Tcgen05RegionMmaDagEmitter,
        dot: dag.Dot,
        stage: str,
        accumulate: bool,
    ) -> None:
        if accumulate and dot.acc_frag is not None:
            expected = (
                ("acc", dot.node) if self.prepares(dot) else resolve(self, dot.acc_frag)
            )
            check(self, dot.slot, expected, f"MMA {dot.node.name} accumulate", True)
        orig["emit_dot_mmas"](self, dot, stage, accumulate)
        write_tmem(self, dot.slot, resolve(self, dot.node))

    def emit_derived(
        self: regions.Tcgen05RegionMmaDagEmitter, step: dag.Derived, loaded: set[int]
    ) -> None:
        for frag in step.frags:
            check(
                self,
                self.program.frag_slots[frag],
                resolve(self, frag),
                f"derived {step.node.name} input",
            )
        s = state(self)
        s.writers.append(resolve(self, step.node))
        try:
            orig["emit_derived"](self, step, loaded)
        finally:
            s.writers.pop()
        s.regs[step.slot] = resolve(self, step.node)
        for frame in s.frames:
            cast("set[int]", frame["written"]).add(step.slot)

    def emit_store_step(
        self: regions.Tcgen05RegionMmaDagEmitter,
        store: dag.Store,
        loaded: set[int],
        parity: str,
    ) -> None:
        check(
            self,
            self.program.frag_slots[store.frag],
            resolve(self, store.frag),
            f"store {store.access.node.name}",
        )
        orig["emit_store_step"](self, store, loaded, parity)

    def emit_reduce(
        self: regions.Tcgen05RegionMmaDagEmitter, step: dag.Reduce, loaded: set[int]
    ) -> None:
        if step.frag is not None:
            check(
                self,
                self.program.frag_slots[step.frag],
                resolve(self, step.frag),
                "reduce",
            )
        orig["emit_reduce"](self, step, loaded)

    def emit_exchange(
        self: regions.Tcgen05RegionMmaDagEmitter, tile: tc.Tcgen05Tile
    ) -> None:
        operand = tile.operand
        if operand.frag is not None and tile.source_slot is not None:
            check(
                self,
                tile.source_slot,
                resolve(self, operand.frag),
                f"exchange {tile.tag}",
            )
        orig["emit_exchange"](self, tile)

    def emit_rescale(
        self: regions.Tcgen05RegionMmaDagEmitter,
        dot: dag.Dot,
        loaded: set[int],
        prefix: str | None = None,
    ) -> None:
        assert dot.acc_slot is not None
        check(
            self, dot.acc_slot, resolve(self, dot.acc_frag), f"rescale {dot.node.name}"
        )
        s = state(self)
        s.writers.append(("acc", dot.node))
        try:
            orig["emit_rescale"](self, dot, loaded, prefix)
        finally:
            s.writers.pop()
        if prefix is not None:
            s.regs[dot.slot] = ("acc", dot.node)
            for frame in s.frames:
                cast("set[int]", frame["written"]).add(dot.slot)

    def emit_loop_carry_init(
        self: regions.Tcgen05RegionMmaDagEmitter, loop: dag.Loop
    ) -> bool:
        s = state(self)
        for carry in loop.carries:
            if carry.init_frag is not None:
                check(
                    self,
                    self.program.frag_slots[self.program.resolve(carry.init_frag)],
                    resolve(self, carry.init_frag),
                    f"carry seed of loop {loop.index}",
                )
        s.writers.append(("init", loop.index))
        try:
            stored = orig["emit_loop_carry_init"](self, loop)
        finally:
            s.writers.pop()
        for carry in loop.carries:
            if carry.slot in self.resident:
                # The seed went into the carry's scalars.
                s.regs[carry.slot] = ("init", loop.index)
                for frame in s.frames:
                    cast("set[int]", frame["written"]).add(carry.slot)
        return stored

    def emit_carry_copies(
        self: regions.Tcgen05RegionMmaDagEmitter, loop: dag.Loop
    ) -> None:
        s = state(self)
        s.writers.append("copy")
        try:
            orig["emit_carry_copies"](self, loop)
        finally:
            s.writers.pop()

    def emit_carry_alias(
        self: regions.Tcgen05RegionMmaDagEmitter, source: int, target: int
    ) -> None:
        orig["emit_carry_alias"](self, source, target)
        s = state(self)
        write_tmem(self, target, s.tmem.get(source, "unset"))

    def iteration(name: str) -> Callable[..., None]:
        def wrapper(
            self: regions.Tcgen05RegionMmaDagEmitter, loop: dag.Loop, *args: object
        ) -> None:
            s = state(self)
            for carry in loop.carries:
                set_held(self, carry.slot, resolve(self, carry.placeholder))
            frame: dict[str, object] = {
                "loop": loop,
                "written": set(),
                "carries": {carry.slot for carry in loop.carries},
                "reads": [],
            }
            s.frames.append(frame)
            try:
                orig[name](self, loop, *args)
            finally:
                s.frames.pop()
            for carry in loop.carries:
                expected = resolve(self, carry.output)
                got = held(self, carry.slot)
                if got != expected:
                    errors.append(
                        f"loop {loop.index} carry slot {carry.slot} ends the iteration "
                        f"holding {_version_name(got)}, expected {_version_name(expected)}"
                    )
            for slot, value, what in cast(
                "list[tuple[int, object, str]]", frame["reads"]
            ):
                if held(self, slot) != value:
                    errors.append(
                        f"loop {loop.index}: {what} reads slot {slot} = "
                        f"{_version_name(value)} defined before the body, but the body "
                        f"leaves {_version_name(held(self, slot))} for the next "
                        "iteration"
                    )

        return wrapper

    def emit_region_loop(
        self: regions.Tcgen05RegionMmaDagEmitter, loop: dag.Loop, region: int
    ) -> None:
        orig["emit_region_loop"](self, loop, region)
        for carry in loop.carries:
            set_held(self, carry.slot, resolve(self, carry.phi))

    hooks: dict[str, object] = {
        "emit_ld": emit_ld,
        "emit_st_array": emit_st_array,
        "emit_dot_mmas": emit_dot_mmas,
        "emit_derived": emit_derived,
        "emit_store_step": emit_store_step,
        "emit_reduce": emit_reduce,
        "emit_exchange": emit_exchange,
        "emit_rescale": emit_rescale,
        "emit_loop_carry_init": emit_loop_carry_init,
        "emit_carry_copies": emit_carry_copies,
        "emit_carry_alias": emit_carry_alias,
        "emit_ring_iteration": iteration("emit_ring_iteration"),
        "emit_outer_iteration": iteration("emit_outer_iteration"),
        # (The warp-specialized streamed loop renders one iteration as the
        # pass warps' and the MMA warp's loops: one frame for the pair.)
        "emit_ws_loop": iteration("emit_ws_loop"),
        "emit_region_loop": emit_region_loop,
    }
    with contextlib.ExitStack() as stack:
        for name, hook in hooks.items():
            stack.enter_context(patch.object(emitter, name, hook))
        yield errors


def _version_errors(bound: BoundKernel, config: helion.Config) -> list[str]:
    with _version_checked() as errors:
        _source(bound, config)
    return list(errors)


def _random_tcgen05_configs(
    bound: BoundKernel, seed: str, count: int
) -> list[helion.Config]:
    """``count`` random legal tensor-memory configs (power-of-two block
    sizes, 4 / 8 warps, 1-4 stages, both loads modes), normalized."""
    spec = bound.config_spec
    rng = random.Random(seed)
    found: list[helion.Config] = []
    for _attempt in range(6 * count):
        if len(found) == count:
            break
        sizes = []
        for block in spec.block_sizes:
            low, high = max(block.min_size, 16), block.max_size
            choices = [
                1 << i for i in range(4, high.bit_length()) if low <= 1 << i <= high
            ]
            sizes.append(rng.choice(choices or [low]))
        config = helion.Config(
            block_sizes=sizes,
            cute_mma_dag="tcgen05",
            cute_mma_dag_warps=rng.choice([4, 8]),
            cute_mma_dag_stages=rng.choice([1, 2, 3, 4]),
            cute_mma_dag_loads=rng.choice(["tma", "lane"]),
        )
        try:
            with bound.env:
                normalized = spec.normalized_config(config)
        except (InvalidConfig, BackendUnsupported):
            continue
        if normalized.config["cute_mma_dag"] == "tcgen05":
            found.append(normalized)
    return found


def _instrumented_body(bound: BoundKernel, config: helion.Config) -> str:
    with _instrumented_renderer():
        return _kernel_body(_source(bound, config))


def _checked_body(bound: BoundKernel, config: helion.Config) -> tuple[str, list[str]]:
    """One render of ``config`` under both checkers: the kernel body with the
    tensor-memory marks (for ``_assert_tmem_hardware_order``) and the
    value-version checker's errors.  The marking hooks are entered first,
    so the version hooks wrap them: every emission reaches both, the marks
    land in the body, and the body and the errors are those of the
    separate renders."""
    with _instrumented_renderer(), _version_checked() as errors:
        body = _kernel_body(_source(bound, config))
    return body, list(errors)


def test_the_checked_renders_are_the_plain_renders_with_marks() -> None:
    # The checkers wrap the emitter's methods, and ``emit_loop_carry_init``
    # says whether the seeds went to tensor memory: a wrapper that dropped
    # its answer rendered the kernel without the barrier between the seeds
    # and the first batch, so the hardware-order checks read another kernel
    # than the one that runs.  Without its marks a checked body is the
    # plain render's, on one CTA and under the pair.
    causal = _bind_fn(causal_full_slice_gemm, (_cpu(256, 256), _cpu(256, 1024)))
    fixup = _config(128, 64, warps=4, stages=2, cute_mma_dag_cluster=4)
    fixup = helion.Config(**{**fixup.config, "cute_mma_dag_split": "fixup"})
    mln = _bind_mln(512, 512, 1024)
    pair = _config(128, 64, warps=4, stages=3, cute_mma_dag_cluster=4)
    pair = helion.Config(**{**pair.config, "cute_mma_dag_split": "pair"})
    for bound, config, barrier in (
        (causal, fixup, "cute.arch.barrier()"),
        (mln, pair, "cute.arch.cluster_arrive()"),
    ):
        with bound.env:
            normalized = bound.config_spec.normalized_config(config)
        assert (
            normalized.config["cute_mma_dag_split"]
            == config.config["cute_mma_dag_split"]
        )
        plain = _kernel_body(_source(bound, normalized)).splitlines()
        checked, errors = _checked_body(bound, normalized)
        assert errors == []
        marked = checked.splitlines()
        assert any(_TMEM_MARK in line for line in marked)
        assert [line for line in marked if _TMEM_MARK not in line] == plain
        first_mma = next(
            i for i, line in enumerate(plain) if f"{P}.tcgen05_mma(" in line
        )
        last_seed = max(
            i for i, line in enumerate(plain[:first_mma]) if f"{P}.tcgen05_st(" in line
        )
        assert barrier in [line.strip() for line in plain[last_seed:first_mma]]


def _tmem_trace(body: str) -> list[tuple[object, ...]]:
    """The body's tensor-memory operations as a tree: ``("loop", line,
    trips, children)`` nodes (literal trip counts, at least one and at most
    three) and ``(op, line, slot, *fields)`` leaves for the marks (``ld``,
    ``st``, ``mma``, ``use``, ``def``; ``alias``: an elided carry copy, the
    output slot's columns hold the carry from there) and the commit waits
    (``mbar_wait(md_cb``); branches are transparent."""
    root: list[tuple[object, ...]] = []
    stack: list[tuple[int, list[tuple[object, ...]]]] = [(-1, root)]
    for number, line in enumerate(body.split("\n")):
        text = line.strip()
        if not text or text.startswith("#"):
            continue
        indent = len(line) - len(line.lstrip())
        while indent <= stack[-1][0]:
            stack.pop()
        current = stack[-1][1]
        mark = re.match(rf"{_TMEM_MARK} = ['\"](\w+) (\d+)((?: -?\d+)+)['\"]", text)
        if text.startswith("for ") and text.endswith(":"):
            trips = 2
            bounds = re.match(r"for \w+ in cutlass\.range\((\d+), (\d+)\):", text)
            if bounds:
                trips = int(bounds.group(2)) - int(bounds.group(1))
            children: list[tuple[object, ...]] = []
            current.append(("loop", number, max(min(trips, 3), 1), children))
            stack.append((indent, children))
        elif mark:
            fields = [int(field) for field in mark.group(3).split()]
            current.append((mark.group(1), number, int(mark.group(2)), *fields))
        elif "mbar_wait(md_cb" in text:
            current.append(("wait", number, 0, 0))
        elif text.endswith(":") and text.startswith(("if ", "elif ", "else", "with ")):
            stack.append((indent, current))
    return root


def _tmem_hazards(body: str, spans: dict[int, tuple[int, int]]) -> list[str]:
    """The hazards of the body's abstract execution over the slots' column
    spans (``slot -> (first column, width)``): a read of columns last
    written by another slot; a read / store / MMA issue on columns an
    in-flight MMA writes (a tcgen05.ld or tcgen05.st under the slot's own
    MMA included; an accumulate chains onto its own); and a value read
    (``use``, an accumulate) that is not the value last defined there
    (``def``, an MMA's result) -- two values sharing one logical slot."""
    owner: dict[int, int] = {}
    value: dict[int, int | None] = {}
    inflight: list[tuple[int, int]] = []
    hazards: set[str] = set()

    def columns(slot: int) -> set[int]:
        start, width = spans[slot]
        return set(range(start, start + width))

    def under_mma(slot: int, line: int, what: str, own: bool = True) -> None:
        for other, issued in inflight:
            if (own or other != slot) and columns(other) & columns(slot):
                hazards.add(
                    f"line {line}: {what} of slot {slot} under the MMA into slot "
                    f"{other} (line {issued})"
                )

    def read(slot: int, line: int, what: str) -> None:
        others = sorted({owner.get(c) for c in columns(slot)} - {slot, None})  # type: ignore[arg-type]
        if others:
            hazards.add(
                f"line {line}: {what} of slot {slot} reads columns last written by "
                f"slot(s) {others}"
            )
        under_mma(slot, line, what, own=what != "the MMA accumulate")

    def expect(slot: int, line: int, what: str, wanted: int) -> None:
        found = {value.get(c) for c in columns(slot)} - {None}
        if found - {wanted}:
            hazards.add(
                f"line {line}: {what} of slot {slot} wants value {wanted} but the "
                f"columns hold value(s) {sorted(found - {wanted})}"  # type: ignore[type-var]
            )

    def define(slot: int, held: int | None) -> None:
        for c in columns(slot):
            value[c] = held

    def write(slot: int) -> None:
        for c in columns(slot):
            owner[c] = slot

    def run(nodes: list[tuple[object, ...]]) -> None:
        for node in nodes:
            kind, line = node[0], node[1]
            if kind == "loop":
                for _trip in range(node[2]):  # type: ignore[arg-type]
                    run(node[3])  # type: ignore[arg-type]
                continue
            slot = node[2]
            assert isinstance(slot, int) and isinstance(line, int)
            if kind == "wait":
                inflight.clear()
                continue
            if slot not in spans:
                # A register-only slot (no tensor-memory columns): its
                # values never meet another slot's.
                continue
            if kind == "ld":
                read(slot, line, "tcgen05.ld")
            elif kind == "st":
                under_mma(slot, line, "tcgen05.st")
                write(slot)
                define(slot, None)
            elif kind == "mma":
                if node[3]:
                    read(slot, line, "the MMA accumulate")
                    if len(node) > 5 and node[5] != -1:
                        expect(slot, line, "the MMA accumulate", node[5])  # type: ignore[arg-type]
                else:
                    under_mma(slot, line, "the MMA", own=False)
                write(slot)
                if len(node) > 4:
                    define(slot, node[4])  # type: ignore[arg-type]
                inflight.append((slot, line))
            elif kind == "use":
                expect(slot, line, "the read", node[3])  # type: ignore[arg-type]
            elif kind == "def":
                define(slot, node[3])  # type: ignore[arg-type]
            elif kind == "alias":
                # The elided copy renames the output's columns to the
                # carry's: a read of the carry before this point in the
                # iteration still sees the output's write (a hazard).
                target = node[3]
                assert isinstance(target, int)
                for c in columns(slot):
                    if owner.get(c) == slot:
                        owner[c] = target

    run(_tmem_trace(body))
    return sorted(hazards)


def _slot_spans(
    body: str,
    bound: BoundKernel,
    program: dag.MmaDagProgram,
    block_sizes: list[int],
    split: bool = False,
) -> dict[int, tuple[int, int]]:
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    resolved = _resolved_axes(program, bound, block_sizes)
    # A register carry resident at this config holds no columns (the split
    # epilogue's budget admits more of them).
    resident = tc.resident_slots(facts.tcgen05, resolved, split)
    return {
        slot: (
            column,
            tc._align(resolved[facts.frags[slot][1]], tc.TCGEN05_SLOT_ALIGN),
        )
        for slot, column in _tmem_columns(body).items()
        if slot in facts.tcgen05.tmem_slots and slot not in resident
    }


def _assert_tmem_hardware_order(
    bound: BoundKernel,
    program: dag.MmaDagProgram,
    body: str,
    block_sizes: list[int],
    split: bool = False,
) -> None:
    """``body`` (rendered under ``_instrumented_renderer``) has no
    tensor-memory hazard."""
    assert _TMEM_MARK in body, "render the body under _instrumented_renderer"
    hazards = _tmem_hazards(body, _slot_spans(body, bound, program, block_sizes, split))
    assert not hazards, hazards


def test_a_root_fragment_read_in_a_nested_loop_is_exchanged_once_ahead_of_it() -> None:
    # dattn (the root carry, cast for the inner loop's dot) was re-read from
    # tensor memory and re-exchanged by every iteration of the tile_d loop, so
    # it had to stay live throughout that loop, apart from z (a fresh dot of
    # the tile_d loop after the inner loop; from the second tile_d iteration
    # on, the inner loop once read z as dattn).  A root fragment's operand has
    # one value for every iteration (the matcher keeps the chain's aux loads
    # invariant below the fragment's frame), so its exchange tile is written
    # once ahead of the tile_d loop (``hoisted_exchange_loop``) and its columns
    # are free during it: z shares them, the region live groups say so, and the
    # hardware-order checker agrees.
    bound = _bind_h1()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    (dattn,) = [
        carry.slot
        for loop in program.loops
        if loop.parent < 0
        for carry in loop.carries
    ]
    (y,) = [dot for dot in program.dots if program.loops[dot.loop].parent >= 0]
    (z,) = [
        dot.slot
        for dot in program.dots
        if dot.loop >= 0
        and program.loops[dot.loop].parent < 0
        and dot.a.kind == "load"
        and dot.acc_slot is None
        and dot.loop != 0
    ]
    tile_d = program.loops[y.loop].parent
    assert y.a.frag is not None
    assert regions.hoisted_exchange_loop(program, y, y.a) == tile_d
    assert regions.hoisted_exchange_loop(program, y, y.b) is None
    assert (min(dattn, z), max(dattn, z)) not in facts.tcgen05.tmem_conflicts
    assert facts.tcgen05.live_groups is not None
    assert not any(dattn in group and z in group for group in facts.tcgen05.live_groups)
    body = _instrumented_body(bound, _config(64, 64, 64, warps=4, stages=2))
    columns = _tmem_columns(body)
    assert columns[dattn] == columns[z] == 0
    assert f"{P}.tcgen05_alloc(md_tslot, 64," in body
    _assert_tmem_hardware_order(bound, program, body, [64, 64, 64])
    # The exchange (four packets of the [64, 64] bf16 tile per thread, the
    # tensor-memory read ahead of it) sits between loop 0's exit and the
    # tile_d loop; the loops read no tensor memory but y's and z's results.
    before, rest = _split_loop(body, "md_i1")
    between = before[before.rindex("md_rk0 = md_rk0 + 1") :]
    read = f"{P}.tcgen05_ld('16x32bx2', cutlass.inttoptr(md_warp % 4 * 32 << 16 | md_tmem + 0,"
    assert between.count(read) == 1 and between.count(f"{WARP_RT}.sts_v4_b32(") == 4
    _assert_in_order(
        between,
        [
            read,
            f"{WARP_RT}.sts_v4_b32(",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.BEFORE_THREAD_SYNC)",
            "cute.arch.barrier()",
        ],
    )
    assert rest.count(f"{WARP_RT}.sts_v4_b32(") == 0
    assert rest.count(f"{P}.tcgen05_ld(") == 2


def test_mixed_dtype_passes_use_each_tiles_dtype() -> None:
    # With a tf32 dot first, the program-wide kind picked unpack_f16x2 for the
    # bf16 tile rewritten in place, and the exchange packs defaulted to the
    # program dtype.  The passes now use the tile's own dtype.
    bound = _bind_h4()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and facts.tcgen05.tf32
    body = _kernel_body(_source(bound, _config(64, 64, warps=4, stages=2)))
    assert f"{WARP_RT}.unpack_bf16x2(" in body
    assert f"{WARP_RT}.unpack_f16x2(" not in body
    assert f"{WARP_RT}.pack_bf16x2(" in body and f"{WARP_RT}.pack_f16x2(" not in body
    assert f"{P}.Tcgen05MMAKind.TF32" in body and f"{P}.Tcgen05MMAKind.F16" in body


def test_a_derived_value_read_behind_a_nested_loop_crosses_segments() -> None:
    # ht2 is computed before the inner dot loop and reduced after it, in the
    # same tile_d loop; the blocks are built per segment, so its registers do
    # not reach the reduction -- the value takes tensor-memory columns (the
    # render used to hit the emit_ld assertion).
    bound = _bind_h3()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    (ht2,) = [step for step in program.derived if not step.frags]
    assert regions.derived_crosses(program, ht2)
    assert ht2.slot in facts.tcgen05.tmem_slots
    body = _instrumented_body(bound, _config(64, 64, warps=4, stages=2))
    assert body.count(f"{P}.tcgen05_st(") >= 1
    _assert_tmem_hardware_order(bound, program, body, [64, 64])


def test_region_programs_own_the_carry_slot_rule() -> None:
    # The single-loop emitter declines a loop output computed in another
    # slot (no TMEM carry copy); the region renderer
    # copies the output into the carry's slot (wy's Apow), so region
    # programs dispatch before that rule.
    spec = _bind_wy().config_spec
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
    program = _match(_bind_wy())
    assert any(
        program.frag_slots[program.resolve(carry.output)] != carry.slot
        for loop in program.loops
        for carry in loop.carries
    )


def test_a_root_converted_operand_read_by_loop_dots_rounds_once() -> None:
    # wu_kda's ``Tinv[tile].transpose(-2, -1).to(bf16)`` is converted at the
    # root and read by the dots of both loops through loop placeholders
    # (``program.aliases``).  Its convert pass folds the cast into the pack
    # like a loop-local operand's: ``fold_root`` keys the fold on the node
    # the evaluator lowers (the alias resolved), so the fp32 tile's elements
    # go to ``pack_bf16x2`` as they are -- one rounding -- instead of a
    # scalar ``cutlass.BFloat16`` cast per element widened back and rounded
    # again by the pack (the bits are the same; the XU-pipe conversions
    # are not).
    bound = _bind_wu_kda()
    body = _kernel_body(_source(bound, _config(32, 64, warps=4, stages=1)))
    prologue = body.split("for md_i in cutlass.range(", 1)[0]
    # The root group's convert pass: the fp32 Tinv tile read in 16-byte
    # chunks, every element packed straight from its fp32 value.
    assert f"{RT}.lds_v4_f32(" in prologue
    assert "cutlass.BFloat16(md_f" not in body
    assert re.search(
        rf"{WARP_RT}\.pack_bf16x2\(cutlass\.Float32\(md_f(_\d+)?\), cutlass\.Float32\(md_f(_\d+)?\)\)",
        prologue,
    )
    # The 16-bit leaves the chain re-types (the beta row, a scalar per
    # row) keep their typed reads; nothing else casts to bf16 in the pass.
    pass_text = prologue[prologue.index(f"{RT}.lds_v4_f32(") :]
    pass_text = pass_text[: pass_text.index(f"{WARP_RT}.sts_v2_b32(")]
    assert "cutlass.BFloat16(" not in pass_text


def test_a_tile_whose_ring_fits_no_seed_depth_seeds_one_stage() -> None:
    # state_du_kda at (4, 16, 2048, 128, 128): a slot stages k, w, the fp32
    # gc tile and the fp32 dv_new / dh tiles -- two stages of the [32] tile
    # need 235 KB -- so no seed depth (8, 4, 2) fits the [64] / [32] tiles
    # and the ladder seeded only the two-stage [16] tile (218 us) beside the
    # tensor-memory seeds.  Such a tile seeds at one stage, the depth that
    # fits (150 / 127 us at [64] / [32]), with the default warps beside the
    # budget warps where a one-stage ring overlaps nothing ([32] at four
    # warps 127 us against 205 at eight).
    from helion._compiler.cute.autotune.heuristics.cute_mma_dag import (
        CuteMmaDagHeuristic,
    )

    bound = _bind_state_du_kda(bh=64, n=32, d=128, dv=128)
    with bound.env:
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds is not None
    warp = [
        (
            s.config["block_sizes"],
            s.config["cute_mma_dag_warps"],
            s.config["cute_mma_dag_stages"],
        )
        for s in seeds
        if s.config["cute_mma_dag"] == "warp"
    ]
    # The seeded two-stage [16] tile keeps the lead (the promoted default and
    # its route twins are unchanged); the one-stage [64] / [32] tiles join
    # behind every seed of a ladder depth, [32] at eight and four warps.
    assert warp[0] == ([16], 8, 2)
    assert warp[-3:] == [([64], 8, 1), ([32], 8, 1), ([32], 4, 1)]
    assert all(stages == 2 for sizes, _w, stages in warp[:-3])
    # Every warp seed is a legal config (the fallback asks the admission):
    # the one-stage seeds keep their tile, warps and depth through strict
    # normalization.
    with bound.env:
        for seed in seeds:
            if seed.config["cute_mma_dag"] != "warp":
                continue
            launch = bound.config_spec.normalized_config(seed).config
            for key in ("block_sizes", "cute_mma_dag_warps", "cute_mma_dag_stages"):
                assert launch[key] == seed.config[key], (key, seed.config)
    # Where a seed depth fits, nothing changes: the s3 shape keeps its
    # multi-stage warp seeds and gains no one-stage seed.
    small = _bind_state_du_kda(bh=64, n=16, d=64, dv=64)
    with small.env:
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            small.env, small.host_function.device_ir
        )
    assert seeds is not None
    assert all(
        s.config["cute_mma_dag_stages"] > 1
        for s in seeds
        if s.config["cute_mma_dag"] == "warp"
    )


def test_tile_only_derived_operands_take_tensor_memory_slots() -> None:
    # bwd_o_kda's ``qg = (q * exp2(gc)).to(bf16)`` is a derived value over
    # tiles alone that the inner loop's dot reads as an operand (through the
    # exchange tile) -- it needs its own columns: at the first seed it took
    # dqg's, and the inner loop read dqg as qg.  Its columns are now shared
    # only with dA (the first loop's carry, dead by then).
    bound = _bind_bwd_o_kda()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    (dh_dot,) = [dot for dot in program.dots if dot.a.frag is not None]
    assert dh_dot.a.frag is not None
    qg = program.frag_slots[dh_dot.a.frag]
    (derived,) = [step for step in program.derived if step.slot == qg]
    assert not derived.frags and regions.derived_crosses(program, derived)
    assert qg in facts.tcgen05.tmem_slots
    (dqg,) = [
        carry.slot
        for loop in program.loops
        if loop.parent >= 0
        for carry in loop.carries
    ]
    (da,) = [
        carry.slot
        for loop in program.loops
        if loop.parent < 0
        for carry in loop.carries
    ]
    body = _kernel_body(_source(bound, _config(64, 64, 16, warps=4, stages=4)))
    columns = _tmem_columns(body)
    assert columns[qg] == columns[da] == 0
    assert columns[dqg] == 64 and columns[dh_dot.slot] == 128
    assert f"{P}.tcgen05_alloc(md_tslot, 256," in body
    # state_du_kda's ``k_scaled`` and the anchored output's ``qg`` likewise.
    for bind in (_bind_state_du_kda, _bind_fwd_o_anch):
        bound = bind()
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        program = _match(bound)
        operands = {
            program.frag_slots[operand.frag]
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if operand.frag is not None
        }
        tile_only = {step.slot for step in program.derived if not step.frags}
        assert operands & tile_only
        assert (operands & tile_only) <= set(facts.tcgen05.tmem_slots)


def test_a_dots_only_batch_waits_for_the_previous_commit() -> None:
    # The anchored output's ``o_intra = dot(A, v)`` follows the ``o_cross``
    # loop as a batch without epilogue work ahead of it; it used to commit
    # while the loop's last commit was outstanding, and the parity wait passed
    # on the stale phase.
    bound = _bind_fwd_o_anch()
    body = _kernel_body(_source(bound, _config(1, 16, 16, warps=4, stages=4)))
    assert _commits_while_one_is_outstanding(body) == []
    epilogue = _after_loop(body, "md_i")
    assert epilogue.count(f"{P}.tcgen05_commit(md_cb") == 1
    _assert_in_order(
        epilogue,
        [
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
            "cute.arch.barrier()",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_cb",
            "md_cn = md_cn + 1",
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
        ],
    )


def test_the_outer_loop_staging_waits_for_the_sibling_loop() -> None:
    # dqkw's tile_d loop stages k / q tiles into a frame that overlaps the
    # dattn loop's ring; the first iteration's TMA used to be issued while the
    # dattn loop's last batch could still be reading it.
    bound = _bind_dqkw()
    body = _kernel_body(_source(bound, _config(64, 64, 16, warps=4, stages=2)))
    assert _commits_while_one_is_outstanding(body) == []
    _before, outer = _split_loop(body, "md_i1")
    head = outer[: outer.index(f"{P}.mbarrier_arrive_expect_tx(md_sf1, ")]
    assert head.startswith("for md_i1 in cutlass.range(0, 2):")
    assert f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)" in head
    assert f"{P}.tcgen05_commit(" not in head
    assert "cp_async_bulk_tensor" not in head


def test_gated_dstate_computes_its_decay_tables_one_iteration_ahead() -> None:
    # The [C, C] ``exp2((gc[:, None] - gc[None, :]) * RCP_LN2)`` of the attn
    # exchange (dv_i's A operand) and the dv_kh row factor depend on the
    # iteration's gc row alone: the entries this thread evaluates (32 at
    # its row, swapped, plus the row factor) are registers computed for the
    # next iteration under this iteration's MMAs, in the windows after the
    # batch whose block consumed them (the exchange sits in block 1: after
    # the second and third commits, before their waits), from gc elements
    # loaded two iterations ahead.
    body = _kernel_body(
        _source(_bind_dstate(gated=True), _config(32, warps=4, stages=2))
    )
    prologue, loop = body.split("for md_i in cutlass.range(", 1)
    loop = loop.split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)[0]
    table = re.compile(r"md_tb0_\d+ = cutlass\.Float32\(md_v")
    row_factor = re.compile(r"md_tb1_\d+ = cutlass\.Float32\(md_v")
    load = re.compile(r"md_tl\d+ = _helion_mma_dag\.ldg_f32\(")
    # Prologue: the first iteration's tables from its loads, then the
    # second iteration's loads (dl, the row's gc, 32 column gc values).
    assert len(table.findall(prologue)) == 32
    assert len(row_factor.findall(prologue)) == 1
    assert len(load.findall(prologue)) == 2 * 34
    assert prologue.rindex("md_tl0 = ") > prologue.rindex("md_tb0_31 = ")
    segments = loop.split(f"{P}.tcgen05_commit(")
    assert len(segments) == 4
    assert [len(table.findall(s)) for s in segments] == [0, 0, 16, 16]
    assert [len(row_factor.findall(s)) for s in segments] == [0, 0, 0, 1]
    assert [len(load.findall(s)) for s in segments] == [0, 0, 0, 34]
    # Under the MMAs: before the wait that follows each commit.
    assert segments[2].index("md_tb0_") < segments[2].index(
        f"{RT}.mbar_wait(md_stepb, md_i * 2 + 1 & 1)"
    )
    assert segments[3].rindex("md_tl33 = ") < segments[3].index(
        f"{RT}.mbar_wait(md_accb, md_parity)"
    )
    assert "if md_i + 2 < 8:" in segments[3]
    assert segments[3].index("if md_i + 2 < 8:") > segments[3].rindex("md_tb1_")
    # The exchange multiplies by the registers and evaluates no exp2 (the
    # one in its segment is the dog pass's row factor, one row per lane,
    # run there since the pass moved under the first batch).
    assert re.search(r"\* md_tb0_0\b", segments[1])
    assert re.search(r"\* md_tb0_31\b", segments[1])
    assert segments[1].count("exp2(") == 1
    assert segments[1].index("exp2(") < segments[1].index(f"{RT}.mbar_wait(md_stepb")
    # 33 entries, plus the dS rescale's scalar in block 2.
    assert sum(s.count("exp2(") for s in segments[2:]) == 33 + 1
    # Nothing else in the loop reads the vectors the tables hold.
    for other in (_bind_dstate(), _bind_fwd_h_delta(gated=True)):
        assert "md_tb" not in _source(other, _config(32, warps=4, stages=2))


def _store_after(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """A body store after the iteration's only dot: the trailing block."""
    BH, N, D, DV = k.size(0), k.size(1), k.size(3), v.size(3)
    h_all = torch.empty([BH, N, D, DV], dtype=k.dtype, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([BH, D, DV], block_size=[1, None, None]):
        idx = tile_bh.id
        h_acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
        for i_t in hl.grid(N):
            k_i = k[idx, i_t, :, tile_d]
            v_i = v[idx, i_t, :, tile_dv]
            h_acc = hl.dot(k_i.transpose(-2, -1), v_i, acc=h_acc)
            h_all[idx, i_t, tile_d, tile_dv] = h_acc.to(h_all.dtype)
    return h_all


def _snap_reread(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Snapshots per iteration; the epilogue re-reads row 0 of the last one
    (written by the last iteration's store) as a side vector."""
    BH, N, D, DV = k.size(0), k.size(1), k.size(3), v.size(3)
    h_all = torch.empty([BH, N, D, DV], dtype=torch.float32, device=k.device)
    out = torch.empty([BH, D, DV], dtype=torch.float32, device=k.device)
    ht = torch.empty([BH, D, DV], dtype=torch.float32, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([BH, D, DV], block_size=[1, None, None]):
        idx = tile_bh.id
        h_acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
        for i_t in hl.grid(N):
            h_all[idx, i_t, tile_d, tile_dv] = h_acc
            k_i = k[idx, i_t, :, tile_d]
            v_i = v[idx, i_t, :, tile_dv]
            h_acc = hl.dot(k_i.transpose(-2, -1), v_i, acc=h_acc)
        ht[idx, tile_d, tile_dv] = h_acc
        row = h_all[idx, N - 1, 0, tile_dv]
        out[idx, tile_d, tile_dv] = h_acc + row[None, :]
    return h_all, out, ht


def _snap_same_dst(k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """A loop-invariant snapshot (the same tile every iteration), then the
    epilogue overwrites that tile with the final state: its write must be
    the last."""
    BH, N, D, DV = k.size(0), k.size(1), k.size(3), v.size(3)
    ht = torch.empty([BH, D, DV], dtype=k.dtype, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([BH, D, DV], block_size=[1, None, None]):
        idx = tile_bh.id
        h_acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
        for i_t in hl.grid(N):
            ht[idx, tile_d, tile_dv] = h_acc.to(ht.dtype)
            k_i = k[idx, i_t, :, tile_d]
            v_i = v[idx, i_t, :, tile_dv]
            h_acc = hl.dot(k_i.transpose(-2, -1), v_i, acc=h_acc)
        ht[idx, tile_d, tile_dv] = h_acc.to(ht.dtype)
    return ht


def test_tma_stores_decline_tensors_the_program_stores_elsewhere() -> None:
    # A bulk store completes at the kernel's end only (the in-loop waits order
    # its staging reads, not the global writes).  A program that also LOADS the
    # snapshot tensor is not the lowering's at all (``_snap_reread``); a second
    # store to the tensor -- the epilogue storing the same tile
    # (``_snap_same_dst``) -- is admitted and keeps the packet drain.
    t = _tensors()
    assert _bind_fn(_snap_reread, (t["k"], t["v"])).config_spec.cute_mma_dag is None
    bound = _bind_fn(_snap_same_dst, (t["k"], t["v"]))
    source = _source(bound, _config(64, 16, warps=4, stages=2))
    body = _kernel_body(source)
    assert f"{P}.cp_async_bulk_tensor_global_shared_cta(" not in body
    assert f"{P}.cp_async_bulk_wait_group(" not in body
    assert f"{WARP_RT}.stg_v4_b32(" in _loop(body)
    assert "'tma_count': 2" in source
    # The snapshot of a tensor nothing else touches still goes by TMA.
    body = _kernel_body(_source(_bind_fwd(), _config(64, 16, warps=4, stages=2)))
    assert body.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 1


def test_trailing_tma_stores_wait_in_the_loop() -> None:
    # A body store behind the iteration's last dot issues its group behind the
    # trailing barrier; when no batch of the loop issues a group there was no
    # wait before the stage-in two iterations later rewrote the buffer.  Thread
    # 0 now waits for the previous iteration's group right after its commit
    # (ahead of the next iteration's accb commit that the stage-in waits on).
    t = _tensors()
    bound = _bind_fn(_store_after, (t["k"], t["v"]))
    for cols in (16, 32, 64):
        body = _kernel_body(_source(bound, _config(64, cols, warps=4, stages=2)))
        loop = _loop(body)
        assert loop.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 1
        _assert_in_order(
            loop,
            [
                f"{P}.tcgen05_commit(md_accb",
                "cute.arch.barrier()",
                "if md_tidx == 0:",
                f"{P}.cp_async_bulk_tensor_global_shared_cta(",
                f"{P}.cp_async_bulk_commit_group()",
                f"{P}.cp_async_bulk_wait_group(1, read=True)",
                f"{P}.cp_async_bulk_wait_group(0)",
            ],
        )
        assert loop.count(f"{P}.cp_async_bulk_wait_group(1, read=True)") == 1


def test_passes_no_first_batch_dot_reads_run_under_the_first_batch() -> None:
    # The gated fwd_h_delta k pass feeds dot2 only: it runs after the first
    # batch's issue (under those MMAs), before its wait, published by the
    # next block's proxy fence; warp 0 then waits the ring slot itself
    # before the first batch (the pass no longer did).  The ungated kernel
    # has no pass and is unchanged; dstate's do_i and dog passes (dv_i's B,
    # dS's B: batches 1 and 2) run together after the first batch.
    body = _kernel_body(
        _source(_bind_fwd_h_delta(gated=True), _config(32, warps=4, stages=4))
    )
    loop = _loop(body).split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)[0]
    segments = loop.split(f"{P}.tcgen05_commit(")
    assert len(segments) == 3
    assert [s.count(f"{WARP_RT}.lds_v4_b32(") for s in segments] == [0, 8, 0]
    assert [s.count(f"{WARP_RT}.sts_v4_b32(md_pa") for s in segments] == [0, 8, 0]
    assert [
        s.count(f"{RT}.mbar_wait(md_full + md_stage, md_round)") for s in segments
    ] == [1, 1, 0]
    _assert_in_order(
        segments[0],
        [
            "if md_warp == 0:",
            f"{RT}.mbar_wait(md_full + md_stage, md_round)",
            f"{P}.tcgen05_mma(",
        ],
    )
    _assert_in_order(
        segments[1],
        [
            f"{RT}.mbar_wait(md_full + md_stage, md_round)",
            f"{WARP_RT}.lds_v4_b32(",
            f"{WARP_RT}.sts_v4_b32(md_pa",
            f"{RT}.mbar_wait(md_stepb, md_i * 1 + 0 & 1)",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            f"{P}.tcgen05_mma(",
        ],
    )
    # One proxy fence per block (the exchange tiles' and the pass's are the
    # same fence): none between the pass and the step wait.
    pass_part = segments[1].split(f"{RT}.mbar_wait(md_stepb", 1)[0]
    assert "fence_proxy" not in pass_part
    body = _kernel_body(
        _source(_bind_dstate(gated=True), _config(32, warps=4, stages=2))
    )
    loop = _loop(body).split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)[0]
    segments = loop.split(f"{P}.tcgen05_commit(")
    assert [s.count(f"{WARP_RT}.lds_v4_b32(") for s in segments] == [0, 4, 0, 0]
    assert [
        s.count(f"{RT}.mbar_wait(md_full + md_stage, md_round)") for s in segments
    ] == [1, 1, 0, 0]


def _snap_reread_view(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """snap_reread through a host-side view of the snapshot tensor (another
    argument, the same storage)."""
    BH, N, D, DV = k.size(0), k.size(1), k.size(3), v.size(3)
    h_all = torch.empty([BH, N, D, DV], dtype=torch.float32, device=k.device)
    h_last = h_all[:, N - 1]
    out = torch.empty([BH, D, DV], dtype=torch.float32, device=k.device)
    ht = torch.empty([BH, D, DV], dtype=torch.float32, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([BH, D, DV], block_size=[1, None, None]):
        idx = tile_bh.id
        h_acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
        for i_t in hl.grid(N):
            h_all[idx, i_t, tile_d, tile_dv] = h_acc
            k_i = k[idx, i_t, :, tile_d]
            v_i = v[idx, i_t, :, tile_dv]
            h_acc = hl.dot(k_i.transpose(-2, -1), v_i, acc=h_acc)
        ht[idx, tile_d, tile_dv] = h_acc
        row = h_last[idx, 0, tile_dv]
        out[idx, tile_d, tile_dv] = h_acc + row[None, :]
    return h_all, out, ht


def _snap_reread2(
    k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The epilogue adds the whole last snapshot tile (a 2-D tile input of
    an epilogue derived value) to the final state."""
    BH, N, D, DV = k.size(0), k.size(1), k.size(3), v.size(3)
    h_all = torch.empty([BH, N, D, DV], dtype=torch.float32, device=k.device)
    out = torch.empty([BH, D, DV], dtype=torch.float32, device=k.device)
    ht = torch.empty([BH, D, DV], dtype=torch.float32, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([BH, D, DV], block_size=[1, None, None]):
        idx = tile_bh.id
        h_acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
        for i_t in hl.grid(N):
            h_all[idx, i_t, tile_d, tile_dv] = h_acc
            k_i = k[idx, i_t, :, tile_d]
            v_i = v[idx, i_t, :, tile_dv]
            h_acc = hl.dot(k_i.transpose(-2, -1), v_i, acc=h_acc)
        ht[idx, tile_d, tile_dv] = h_acc
        out[idx, tile_d, tile_dv] = h_acc + h_all[idx, N - 1, tile_d, tile_dv]
    return h_all, out, ht


def test_alias_checks_see_through_host_views_and_epilogue_derived_values_decline() -> (
    None
):
    # A host-side view of the snapshot tensor (``h_last = h_all[:, N - 1]``)
    # slipped through the name-keyed alias checks, and an epilogue derived
    # value's tile input was prefetched ahead of the last snapshot store.  Both
    # probes load a tensor the loop stores, so the matcher declines them
    # outright (the storage-keyed checks and the epilogue-derived decline stay
    # for the programs it admits).  The loop's derived values keep their top
    # prefetch.
    t = _tensors()
    for fn in (_snap_reread_view, _snap_reread2):
        assert _bind_fn(fn, (t["k"], t["v"])).config_spec.cute_mma_dag is None
    body = _kernel_body(_source(_bind_fwd_h_delta(), _config(32, warps=4, stages=4)))
    loop, epilogue = _loop(body).split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)
    assert "md_u = " in loop and f"{WARP_RT}.ldg_b32(" in loop


def test_pass_warps_rewrite_the_next_tile_off_the_chain() -> None:
    # ``cute_mma_dag_pass_warps='on'`` (eight warps, stages >= 2, loop
    # operand passes): warps 4-7 run their own loop over the tiles, each
    # rewritten in its ring slot once the slot's previous MMAs completed
    # (the slot's free barrier, committed by those MMAs and arrived once per
    # slot in the prologue) and its TMA landed (a suspended wait), published
    # to the async proxy and signalled on the slot's pass barrier (128
    # arrivals); the epilogue warps run the chain on a named barrier,
    # without passes, and warp 0 waits the pass barrier ahead of the first
    # batch reading a passed tile.  The stores take the four-warp path (TMA
    # for the admitted snapshots).
    bound = _bind_fwd_h_delta(gated=True)
    source = _source(
        bound, _config(32, warps=8, stages=4, cute_mma_dag_pass_warps="on")
    )
    body = _kernel_body(source)
    assert body.count(f"{P}.mbarrier_init(md_pass + ") == 4
    assert f"{P}.mbarrier_init(md_pass + 3, 128)" in body
    assert body.count(f"{P}.mbarrier_init(md_free + ") == 4
    assert f"{P}.mbarrier_init(md_free + 3, 1)" in body
    prologue, rest = body.split("if md_warp >= 4:", 1)
    assert prologue.count(f"{P}.mbarrier_arrive(md_free + ") == 4
    assert prologue.index("fence_mbarrier_init()") < prologue.index(
        "mbarrier_arrive(md_free + 0)"
    )
    pass_loop, epilogue_loop = rest.split("\n    else:\n", 1)
    assert pass_loop.count("for md_j in cutlass.range(0, 8):") == 1
    _assert_in_order(
        pass_loop,
        [
            "md_stage = md_j % 4",
            f"{RT}.mbar_wait_sleep(md_free + md_stage, md_round)",
            f"{RT}.mbar_wait_sleep(md_full + md_stage, md_round)",
            f"{WARP_RT}.lds_v4_b32(",
            f"{WARP_RT}.sts_v4_b32(md_pa",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            f"{P}.mbarrier_arrive(md_pass + md_stage)",
        ],
    )
    assert pass_loop.count(f"{WARP_RT}.lds_v4_b32(") == 8
    assert "md_pr_t" in pass_loop and "(md_tidx - 128)" in pass_loop
    assert "cute.arch.barrier" not in pass_loop
    loop = epilogue_loop.split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)[0]
    assert loop.count("for md_i in cutlass.range(0, 8):") == 1
    assert f"{WARP_RT}.lds_v4_b32(" not in loop and "md_pr_t" not in loop
    assert loop.count("cute.arch.barrier(barrier_id=1, number_of_threads=128)") == 2
    assert "cute.arch.barrier()" not in loop
    # The k pass feeds dot2: warp 0 waits the pass before the second batch,
    # the ring slot itself before the first (no pass waited it); the
    # iteration's last commit (acc_ready) is followed by the slot's free
    # commit under the same elect.
    segments = loop.split(f"{P}.tcgen05_commit(")
    assert len(segments) == 4
    assert segments[2].startswith("md_accb") and segments[3].startswith(
        "md_free + md_stage"
    )
    assert [
        s.count(f"{RT}.mbar_wait(md_pass + md_stage, md_round)") for s in segments
    ] == [0, 1, 0, 0]
    assert [
        s.count(f"{RT}.mbar_wait(md_full + md_stage, md_round)") for s in segments
    ] == [1, 0, 0, 0]
    assert loop.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 2
    assert "if md_warp >= 4:" not in loop
    # After the loop every warp meets at the CTA barriers again.
    epilogue = epilogue_loop.split(f"{RT}.mbar_wait(md_accb, 8 - 0 - 1 & 1)", 1)[1]
    assert "cute.arch.barrier()" in epilogue
    # Without the knob the eight-warp render keeps the store-warp drains and
    # the passes on the chain.
    body = _kernel_body(_source(bound, _config(32, warps=8, stages=4)))
    assert "md_pass" not in body and "md_free" not in body
    assert "barrier_id=1" not in body
    assert "for md_j in" not in body and "if md_warp >= 4:" in body


def test_pass_warps_need_a_subject() -> None:
    # Pinned off when there is no loop pass (delta fwd_h_delta), fewer than
    # eight warps, one ring slot, the warp mode or a region program.
    cases = (
        (lambda: _bind_fwd_h_delta(), _config(32, warps=8, stages=4)),
        (lambda: _bind_fwd_h_delta(gated=True), _config(32, warps=4, stages=4)),
        (lambda: _bind_fwd_h_delta(gated=True), _config(32, warps=8, stages=1)),
        (lambda: _bind_wy(gated=True), _config(64, 64, 64, warps=8, stages=2)),
    )
    for bind, config in cases:
        bound = bind()
        config = dict(config.config, cute_mma_dag_pass_warps="on")
        with bound.env:
            bound.config_spec.normalize(config)
        assert config["cute_mma_dag_pass_warps"] == "off", config
    bound = _bind_fwd_h_delta(gated=True)
    config = dict(
        _config(32, warps=8, stages=4).config,
        cute_mma_dag="warp",
        cute_mma_dag_pass_warps="on",
    )
    with bound.env:
        bound.config_spec.normalize(config)
    assert config["cute_mma_dag_pass_warps"] == "off"
    config = dict(_config(32, warps=8, stages=2).config, cute_mma_dag_pass_warps="on")
    with bound.env:
        bound.config_spec.normalize(config)
    assert config["cute_mma_dag_pass_warps"] == "on"
    # dstate's do_i / dog passes and the scalar bwd's q pass qualify too.
    for bind, config in (
        (lambda: _bind_dstate(gated=True), _config(32, warps=8, stages=2)),
        (lambda: _bind_bwd("scalar"), _config(64, 64, warps=8, stages=2)),
    ):
        bound = bind()
        config = dict(config.config, cute_mma_dag_pass_warps="on")
        with bound.env:
            bound.config_spec.normalize(config)
        assert config["cute_mma_dag_pass_warps"] == "on", config
        body = _kernel_body(_source(bound, helion.Config(**config)))
        assert body.count("for md_j in") == 1 and "mbarrier_arrive(md_pass" in body


def test_the_pass_warp_seed_leads_where_its_passes_pay() -> None:
    # Programs with loop operand passes get the first tensor-memory seed
    # again with warps 4-7 as pass warps and a ring of at least three
    # slots.  It leads -- the promoted default -- for a one-wave grid whose
    # passes are worth MMA_DAG_PASS_WARP_PACKETS per thread and iteration
    # (gated fwd_h_delta's k pass: 8 packets); the small passes of gated
    # dstate (2 + 2) and the scalar bwd (4), and the CTA-rich dqk / dv,
    # keep the four-warp default with the pass-warp seed second.  Programs
    # without passes (delta fwd_h_delta) and region programs (wy) seed none.
    spec = _bind_fwd_h_delta(gated=True).config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None
    default = spec.default_config().config
    sizes = {
        axis.block_id: default["block_sizes"][
            spec.block_sizes.block_id_to_index(axis.block_id)
        ]
        for axis in facts.axes
        if axis.block_id in spec.block_sizes.valid_block_ids()
    }
    resolved = [facts.block_size(i, sizes) for i in range(len(facts.axes))]
    assert dag.mma_dag_pass_packets(facts, resolved) == 8
    assert dag.mma_dag_pass_warps_lead(facts, resolved)
    seeds = [c.config for c in spec.compiler_seed_configs]
    assert default["cute_mma_dag"] == "tcgen05"
    assert default["cute_mma_dag_pass_warps"] == "on"
    assert default["cute_mma_dag_warps"] == 8 and default["cute_mma_dag_stages"] >= 3
    assert {key: default[key] for key in seeds[0]} == seeds[0]
    assert seeds[1]["cute_mma_dag_pass_warps"] == "off"
    assert seeds[1]["block_sizes"] == default["block_sizes"]
    assert sum(c["cute_mma_dag_pass_warps"] == "on" for c in seeds) == 1
    # The one-wave condition counts the root tiles' CTAs too: the same
    # kernel over BH = 64 heads x DV / 64 = 2 tiles (128 CTAs) leads, over
    # BH = 128 (256 CTAs, two waves on 148 SMs) it does not.
    for bh, leads in ((64, True), (128, False)):
        spec = _bind_fwd_h_delta(gated=True, bh=bh, dv=128).config_spec
        facts = spec.cute_mma_dag_facts
        assert facts is not None and facts.grid_blocks == bh
        default = spec.default_config().config
        sizes = {
            axis.block_id: default["block_sizes"][
                spec.block_sizes.block_id_to_index(axis.block_id)
            ]
            for axis in facts.axes
            if axis.block_id in spec.block_sizes.valid_block_ids()
        }
        resolved = [facts.block_size(i, sizes) for i in range(len(facts.axes))]
        assert default["block_sizes"] == [64]
        assert dag.mma_dag_cta_count(facts, resolved) == bh * 2
        assert dag.mma_dag_pass_packets(facts, resolved) == 8
        assert dag.mma_dag_pass_warps_lead(facts, resolved) is leads
        assert (default["cute_mma_dag_pass_warps"] == "on") is leads
    spec = _bind_fwd_h_delta().config_spec
    assert all(
        c.config["cute_mma_dag_pass_warps"] == "off" for c in spec.compiler_seed_configs
    )
    for bind, packets in (
        (lambda: _bind_dstate(gated=True), 2),
        (lambda: _bind_bwd("scalar"), 4),
        (_bind_dqk, 4),
        (_bind_dv, 4),
    ):
        bound = bind()
        spec = bound.config_spec
        facts = spec.cute_mma_dag_facts
        assert facts is not None
        default = spec.default_config().config
        sizes = {
            axis.block_id: default["block_sizes"][
                spec.block_sizes.block_id_to_index(axis.block_id)
            ]
            for axis in facts.axes
            if axis.block_id in spec.block_sizes.valid_block_ids()
        }
        resolved = [facts.block_size(i, sizes) for i in range(len(facts.axes))]
        assert dag.mma_dag_pass_packets(facts, resolved) == packets
        assert not dag.mma_dag_pass_warps_lead(facts, resolved)
        assert default["cute_mma_dag_pass_warps"] == "off"
        seeds = [c.config for c in spec.compiler_seed_configs]
        assert seeds[1]["cute_mma_dag_pass_warps"] == "on", seeds[1]
        assert seeds[1]["cute_mma_dag_warps"] == 8
        # The seed renders (its ring fits the shared memory).
        assert "for md_j in" in _kernel_body(_source(bound, helion.Config(**seeds[1])))
    # Region programs (wy's tf32 chain) seed none.
    assert all(
        c.config["cute_mma_dag_pass_warps"] == "off"
        for c in _bind_wy().config_spec.compiler_seed_configs
    )


def test_atom_32b_exchange_writes_rotate_the_packet_order() -> None:
    # Under the 32-byte-unit swizzle a packet column of a warp's 16 rows
    # lands on four of the eight bank groups (the XOR runs over the row mod
    # 4): the lanes of rows 4-7 of each eight write the next packet instead
    # (adjacent packets differ in parity, hence in bank-group half), chosen
    # by selects over the row's values -- same bytes at the same addresses,
    # every store instruction over all eight groups.  The SW128 A tiles are
    # conflict-free as they are and keep the plain order.  (The exchange
    # schedule: under ``auto`` the A tiles are not written.)
    body = _kernel_body(
        _source(
            _bind_wy(),
            _config(64, 64, 64, warps=4, stages=2, cute_mma_dag_exchange="smem"),
        )
    )
    first, rest = _split_loop(body, "md_i")
    kk_loop, rest = _split_loop(rest, "md_i1")
    chain, rest = _split_loop(rest, "md_i2")
    assert chain.count("md_rot") > 0
    assert re.search(r"md_rot(_\d+)? = md_lane // 4 % 2", chain)
    # Per chain step: two B tiles (Apow, T) of 8 packets, 4 selects each.
    assert len(re.findall(r"if md_rot(_\d+)? else", chain)) == 2 * 8 * 4
    rotated = re.findall(
        r"md_cb\d // 4 \+ \((\d) \+ md_rot(?:_\d+)?\) % 8\) % 8 \^ md_row64 % 4 \* 2",
        chain,
    )
    assert sorted(rotated) == sorted([str(j) for j in range(8)] * 2)
    # The A tiles (SW128) keep the plain packet order.
    # 16 rotated packets per chain iteration and the 16 of T's hoisted
    # exchange tiles ahead of loop 2.
    assert len(re.findall(r"md_cb\d // 4 \+ \d\) % 8 \^ md_row64 % 8\)", chain)) == 32
    assert not re.search(r"md_rot(_\d+)?\) % 8\) % 8 \^ md_row64 % 8", chain)


def _rmw_scalar_first(
    scale: float,
    k: torch.Tensor,
    v: torch.Tensor,
    s_in: torch.Tensor,
    s_out: torch.Tensor,
) -> torch.Tensor:
    """A vector store with its reduction and side load inside the
    recurrence."""
    BH, N, D, DV = k.size(0), k.size(1), k.size(3), v.size(3)
    h_out = torch.empty([BH, D, DV], dtype=torch.float32, device=k.device)
    for tile_bh, tile_d, tile_dv in hl.tile([BH, D, DV], block_size=[1, None, None]):
        idx = tile_bh.id
        h_acc = hl.zeros([tile_d, tile_dv], dtype=torch.float32)
        for i_t in hl.grid(N):
            k_i = k[idx, i_t, :, tile_d]
            v_i = v[idx, i_t, :, tile_dv]
            h_acc = hl.dot(k_i.transpose(-2, -1), v_i, acc=h_acc)
            s_out[idx, tile_d] = s_in[idx, tile_d] + h_acc.sum(-1) * scale
        h_out[idx, tile_d, tile_dv] = h_acc
    return h_out


def test_vector_values_in_the_loop_decline_the_single_loop_emitter() -> None:
    # The single-loop emitter rendered ``s_out[idx, tile_d] = s_in[...] +
    # h_acc.sum(-1) * scale`` inside the recurrence without the reduction, the
    # load or the store (s_out stayed zero while h_out was right) and tcgen05
    # was the kernel's default.  Vector values are the region renderer's: such
    # programs decline the mode (the warp mode renders them).
    t = _tensors()
    s_in = torch.empty((2, 64), dtype=torch.float32, device=CPU_DEVICE)
    s_out = torch.empty((2, 64), dtype=torch.float32, device=CPU_DEVICE)
    bound = _bind_fn(_rmw_scalar_first, (0.5, t["k"], t["v"], s_in, s_out))
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is None
    with bound.env, bound.host_function:
        program = dag.match_mma_dag(bound.host_function.device_ir.graphs)
    assert program is not None and program.simple and program.vec_stores
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp")
    assert spec.default_config().config["cute_mma_dag"] == "warp"
    body = _kernel_body(
        _source(bound, helion.Config(block_sizes=[64, 64], cute_mma_dag="warp"))
    )
    assert "s_out" in body and "stg_f32" in body or "s_out" in body


def test_mn_major_tf32_tiles_need_32_columns_at_config_time() -> None:
    # The 128-byte-row rule for MN-major tf32 tiles lived in the planner only,
    # so the fp32 GLA kernel's default and every tcgen05 seed ([1, 16, 16])
    # raised in to_code.  ``region_config_reason`` carries it now:
    # normalization refuses or repairs such tiles, the seeds and the default
    # keep 32 fp32 columns at least, and they render.
    bound = _bind_fwd_o_anch_f32()
    spec = bound.config_spec
    with bound.env, pytest.raises(InvalidConfig, match="128-byte rows .32 columns."):
        spec.normalize(_config(1, 16, 16, warps=4, stages=2).config)
    with bound.env:
        spec.normalize(_config(1, 32, 32, warps=4, stages=2).config)
    # block_sizes = [bhn, dv (the B tile's N), d (the K loop tile)].  (At
    # sixteen heads the grid is below 128 CTAs, so the default is the warp
    # mode's; the first tensor-memory seed is the rule's subject.)
    default = spec.default_config().config
    assert default["cute_mma_dag"] != "tcgen05" or default["block_sizes"][1] >= 32
    seeds = [
        c.config
        for c in spec.compiler_seed_configs
        if c.config["cute_mma_dag"] == "tcgen05"
    ]
    assert seeds and all(c["block_sizes"][1] >= 32 for c in seeds)
    assert "tcgen05_mma(" in _source(bound, helion.Config(**seeds[0]))
    config = _config(1, 16, 16, warps=4, stages=2).config
    with bound.env:
        spec.normalize(config, _fix_invalid=True)
    assert config["cute_mma_dag"] != "tcgen05" or config["block_sizes"][1] >= 32


_SIMPLE_BINDERS: dict[str, Callable[[], BoundKernel]] = {
    "fwd": _bind_fwd,
    "fwd_scalar": lambda: _bind_fwd("scalar"),
    "fwd_diag_h0": lambda: _bind_fwd("diag", has_h0=True),
    "bwd": _bind_bwd,
    "bwd_scalar": lambda: _bind_bwd("scalar"),
    "fwd_o": _bind_fwd_o,
    "fwd_o_gated": lambda: _bind_fwd_o(gated=True),
    "dqk": _bind_dqk,
    "dqk_gated": lambda: _bind_dqk(gated=True),
    "dv": _bind_dv,
    "dv_scalar": lambda: _bind_dv("scalar"),
    "fwd_h_delta": _bind_fwd_h_delta,
    "fwd_h_delta_gated": lambda: _bind_fwd_h_delta(gated=True),
    "dstate": _bind_dstate,
    "dstate_gated": lambda: _bind_dstate(gated=True),
    "fwd_o_anch_f32": _bind_fwd_o_anch_f32,
}


_RENDER_BINDERS: dict[str, Callable[[], BoundKernel]] = {
    **_SIMPLE_BINDERS,
    **_REGION_BINDERS,
}


def _seeded_default(spec: ConfigSpec, seed: helion.Config) -> helion.Config:
    """``seed`` as ``default_config`` promotes a seed: the sparse seed (the
    dag knobs it names) over the base defaults, normalized, so it compares
    with the default config over one field set."""
    merged = dict(spec.autotune_reference_config().config)
    merged.update(seed.config)
    config = helion.Config.from_dict(merged)
    spec.normalize(config)
    return config


@pytest.mark.parametrize("name", sorted(_RENDER_BINDERS))
def test_every_admitted_default_and_first_seed_renders(name: str) -> None:
    # A config normalization admits must compile: the default config and
    # the first tcgen05 seed of every binder that admits the mode render
    # (the fp32 GLA default did not); one case per binder, so a failure
    # names it.  The seed is sparse, so the two are compared promoted and
    # rendered once if they agree (today the default is the warp mode, so
    # both render).  A region
    # binder's first two tensor-memory seeds are rendered under the checkers
    # by test_region_programs_pass_the_tensor_memory_checks_at_their_seeds,
    # so here it renders only a default outside them (the warp mode's).
    bound = _RENDER_BINDERS[name]()
    spec = bound.config_spec
    if spec.cute_mma_dag is None or "tcgen05" not in spec.cute_mma_dag.choices:
        pytest.skip(f"{name} does not admit tcgen05")
    seeds = [
        c for c in spec.compiler_seed_configs if c.config["cute_mma_dag"] == "tcgen05"
    ]
    with bound.env:
        configs = {"default": spec.default_config()}
        if seeds:
            configs["first_seed"] = _seeded_default(spec, seeds[0])
        rendered_by_the_region_checks = [
            _seeded_default(spec, seed).config
            for seed in (seeds[:2] if name in _REGION_BINDERS else [])
        ]
    if "first_seed" in configs and (
        configs["first_seed"].config == configs["default"].config
    ):
        del configs["first_seed"]
    for which, config in configs.items():
        if config.config in rendered_by_the_region_checks:
            continue
        assert "@cute.kernel" in _source(bound, config), (name, which)


def _bind_fwd_scalar_unaligned() -> BoundKernel:
    """The scalar-decay forward with k and v sliced [..., 4:68] out of
    80-wide rows: their passes copy from global memory (the sync route)."""
    t = _tensors()
    k = torch.empty((2, 8, 64, 80), dtype=torch.bfloat16, device=CPU_DEVICE)[..., 4:68]
    v = torch.empty((2, 8, 64, 80), dtype=torch.bfloat16, device=CPU_DEVICE)[..., 4:68]
    return _bind(
        "chunk_fwd_h_diag_fused",
        (k, v, t["g_last_s"], t["h0"], t["gc"], True, True, False, True),
    )


def test_pass_warps_pace_sync_route_pass_tiles_on_the_free_barrier() -> None:
    # The pass warps paced themselves on the ring's full barrier alone; a pass
    # tile copied from global memory (an unaligned source) never arms it, so
    # they overran the slot and the pass barrier's phases (0/10 launches
    # right).  Every slot now has a free barrier the slot's MMAs commit to
    # (pre-arrived once per slot in the prologue): the pass warps wait it
    # before every tile, whatever fills the slot, and the full barrier only
    # when a TMA tile does.
    bound = _bind_fwd_scalar_unaligned()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and facts.loop_passes > 0
    config = dict(
        _config(64, 64, warps=8, stages=3).config, cute_mma_dag_pass_warps="on"
    )
    with bound.env:
        bound.config_spec.normalize(config)
    assert config["cute_mma_dag_pass_warps"] == "on"
    body = _kernel_body(_source(bound, helion.Config(**config)))
    pass_loop = body.split("if md_warp >= 4:", 1)[1].split("\n    else:\n", 1)[0]
    assert pass_loop.count("for md_j in cutlass.range(0, 8):") == 1
    assert f"{RT}.mbar_wait_sleep(md_free + md_stage, md_round)" in pass_loop
    assert "md_full" not in pass_loop
    assert pass_loop.count(f"{WARP_RT}.ldg_") > 0 and "md_tma" not in pass_loop
    assert pass_loop.index("mbar_wait_sleep(md_free") < pass_loop.index(
        f"{WARP_RT}.ldg_"
    )
    assert pass_loop.count(f"{P}.mbarrier_arrive(md_pass + md_stage)") == 1
    # The ring barriers are never armed: warp 0 waits the pass barrier only.
    loop = body.split("\n    else:\n", 1)[1]
    assert f"{RT}.mbar_wait(md_pass + md_stage, md_round)" in loop
    assert "mbar_wait(md_full" not in loop
    assert loop.count(f"{P}.tcgen05_commit(md_free + md_stage") == 1


# --------------------------------------------------------------------------
# dag-regions: the derived values' tile inputs ride the loop ring
# --------------------------------------------------------------------------


def test_the_loads_knob_routes_derived_tile_inputs_through_the_ring() -> None:
    # ``cute_mma_dag_loads``: ``tma`` (first choice, the default) fetches
    # dk's seed tiles into the ring; ``lane`` keeps the per-lane global pair
    # loads (and the shared memory).  The warp mode has its own subject for
    # the knob (its ring tiles by TMA, dk's qualify), so ``lane`` stays.
    bound = _bind_dk()
    spec = bound.config_spec
    assert spec.cute_mma_dag_loads is not None
    assert spec.cute_mma_dag_loads.choices == ("tma", "lane")
    assert spec.default_config().config["cute_mma_dag_loads"] == "tma"
    with bound.env:
        lane = spec.normalized_config(
            _config(64, warps=4, stages=2, cute_mma_dag_loads="lane")
        )
        warp = spec.normalized_config(
            helion.Config(
                block_sizes=[64],
                cute_mma_dag="warp",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=2,
                cute_mma_dag_loads="lane",
            )
        )
    assert lane.config["cute_mma_dag_loads"] == "lane"
    assert warp.config["cute_mma_dag_loads"] == "lane"
    body = _kernel_body(bound.to_code(lane))
    loop = _loop(body)
    assert loop.count(f"{WARP_RT}.ldg_v2_f32(") == 32
    assert f"{RT}.lds_v4_f32(" not in loop and f"{P}.prefetch_l2(" in loop
    assert "'tma_count': 3" in body
    assert "alloc_smem(cutlass.Uint8, 40960, alignment=1024)" in body
    # The simple (single-loop) tensor-memory programs have no aux tiles.
    fwd = _bind_fwd()
    with fwd.env:
        pinned = fwd.config_spec.normalized_config(
            _config(64, 64, warps=4, stages=2, cute_mma_dag_loads="lane")
        )
    assert pinned.config["cute_mma_dag"] == "tcgen05"
    assert pinned.config["cute_mma_dag_loads"] == "tma"


def test_aux_tiles_that_do_not_fit_stay_lane_loads() -> None:
    # state_du_kda's serial loop reads four tiles per iteration through
    # derived values (k and gc for k_scaled, dv_new_out, dh_all); under
    # ``tma`` the largest ring footprints are left out until the layout
    # fits the capacity, so a config is legal under either loads mode.
    facts = _bind_state_du_kda().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    items = facts.tcgen05.items
    assert [i.kind for i in items].count("aux") == 4
    assert facts.tcgen05.aux_items == 4
    resolved = [1, 64, 64]
    capacity = facts.smem_capacity
    assert capacity == 232448
    skip = regions.region_aux_skip(items, facts.loops, resolved, 2, capacity)
    assert skip == frozenset()
    assert regions.region_smem_bytes(facts, resolved, 2) == 213032
    skip = regions.region_aux_skip(items, facts.loops, resolved, 4, capacity)
    assert skip == frozenset({6, 7})
    assert items[6].kind == items[7].kind == "aux"
    assert regions.region_smem_bytes(facts, resolved, 4) == 213048 <= capacity
    assert regions.region_smem_bytes(facts, resolved, 4, "lane") == 114744
    assert regions.region_aux_skip(
        items, facts.loops, resolved, 4, capacity, "lane"
    ) == frozenset({4, 5, 6, 7})
    for stages in (1, 2, 4):
        assert (
            dag.mma_dag_config_reason(facts, {1: 64, 0: 1}, 4, stages, "tcgen05")
            is None
        )


def test_a_load_only_ring_loop_syncs_before_its_refill() -> None:
    # Gated dqkw's ``hd`` loop reads two tiles per iteration through a
    # derived value and runs no dot: its iterations have no batch barrier,
    # so a CTA barrier orders every thread's chunk reads of the previous
    # iteration ahead of the refill of that slot.  dk's loop (a dot batch
    # per iteration) needs none between its reads and the refill.
    body = _kernel_body(
        _source(_bind_dqkw(gated=True), _config(64, 32, 16, 64, 16, warps=4, stages=2))
    )
    _before, hd = _split_loop(body, "md_i3")
    hd = hd[: hd.index("md_rk3 = md_rk3 + 1")]
    _assert_in_order(
        hd,
        [
            f"{RT}.mbar_wait(md_full3 + md_st3, md_rd3)",
            f"{WARP_RT}.lds_v4_b32(md_s0 + 0 + md_st3 * 4096 + 0 + md_row64 * 32",
            f"{WARP_RT}.lds_v4_b32(md_s0 + 0 + md_st3 * 4096 + 2048 + md_row64 * 32",
            "cute.arch.barrier()",
            f"{P}.mbarrier_arrive_expect_tx(md_full3 + (md_rk3 + 1) % 2, 4096)",
        ],
    )
    assert f"{P}.tcgen05_mma(" not in hd
    assert hd.index("cute.arch.barrier()") < hd.index(
        f"{P}.mbarrier_arrive_expect_tx(md_full3"
    )
    assert "'tma_count': 14" in body
    loop = _loop(_kernel_body(_source(_bind_dk(), _config(64, warps=4, stages=2))))
    assert loop.index(f"{P}.mbarrier_arrive_expect_tx(md_full0") < loop.index(
        "cute.arch.barrier()"
    )


def test_an_unaligned_derived_source_keeps_the_lane_loads() -> None:
    # dk_as with a 520-byte row stride cannot be a TMA box: its aux item
    # keeps its place in the layout but the lanes load their pairs from
    # global memory; d_ba still rides the ring.
    t = _tensors3()
    bhn, c, d = t["q"].shape
    f32 = torch.float32
    dk_as = torch.empty((bhn, c, d + 2), dtype=f32, device=CPU_DEVICE)[..., :d]
    bound = _bind(
        "chunk_bwd_dk_delta_helion",
        (
            t["q"],
            torch.empty((bhn, c, c), dtype=f32, device=CPU_DEVICE),
            torch.empty((bhn, c, d), dtype=f32, device=CPU_DEVICE),
            torch.empty((bhn, c), dtype=f32, device=CPU_DEVICE),
            dk_as,
        ),
    )
    body = _kernel_body(_source(bound, _config(64, warps=4, stages=2)))
    loop = _loop(body)
    assert loop.count(f"{WARP_RT}.ldg_v2_f32(") == 16
    assert loop.count(f"{RT}.lds_v4_f32(") == 8
    assert loop.count(f"{P}.prefetch_l2(") == 2
    assert "'tma_count': 4" in body
    assert "alloc_smem(cutlass.Uint8, 106496, alignment=1024)" in body


def _first_tcgen05_seeds(
    bound: BoundKernel, count: int = 4
) -> list[tuple[list[int], int, int]]:
    # (The MMA-warp twin of a seed, ``cute_mma_dag_pass_warps='mma'``, is
    # the same tile / warps / stages again: not a rank entry.)
    seeds = [
        c.config
        for c in bound.config_spec.compiler_seed_configs
        if c.config["cute_mma_dag"] == "tcgen05"
        and c.config["cute_mma_dag_pass_warps"] != "mma"
    ]
    return [
        (c["block_sizes"], c["cute_mma_dag_warps"], c["cute_mma_dag_stages"])
        for c in seeds[:count]
    ]


def test_region_seeds_rank_two_per_sm_a_two_slot_ring_then_iterations_per_resident_cta() -> (
    None
):
    # The region programs' tensor-memory seeds: two CTAs per SM (shared
    # memory with the aux tiles, TMEM) first, a two-slot ring, then the
    # fewest innermost-loop iterations per resident CTA (every iteration a
    # commit round trip, overlapped by up to three CTAs sharing the SM),
    # the stage depth, four warps before eight.  The stage ladder is capped
    # by the deepest loop, not the last one ([32, 32, 128] has a one-trip
    # third loop beside two four-trip ones).
    # dk: [64] s2 (104 KB) fits two CTAs per SM with two iterations (1 per
    # resident CTA) ahead of [32] s2 (56 KB with its two 8 KB aux tiles per
    # slot) at three with four (1.33); [64] s1 ranks behind every two-slot
    # ring.
    assert _first_tcgen05_seeds(_bind_dk()) == [
        ([64], 4, 2),
        ([64], 8, 2),
        ([32], 4, 2),
        ([32], 8, 2),
    ]
    # wy_dL (the CPU binder's fp32 dvni adds a raw ring tile, so [64, 32,
    # 128] s3 fits two CTAs per SM here, three on the engine's bf16 dvni):
    # 2 + 2 + 1 iterations at two per SM (2.5) before 4 + 4 + 1 at three
    # (3), in both decay modes (gated wy_dL's TMEM is 128 columns too once
    # dLL stays in registers).
    for gated in (False, True):
        assert _first_tcgen05_seeds(_bind_wy_dl(gated=gated)) == [
            ([64, 64, 128], 4, 2),
            ([64, 64, 128], 8, 2),
            ([32, 32, 128], 4, 3),
            ([32, 32, 128], 8, 3),
        ]
    # dqkw: with the tile_d loop's three stores single-buffered (one copy
    # each: a nested loop runs between consecutive stage-ins), [128, 64, 32]
    # s2 fits two CTAs per SM (106560 B) with 1 + 2 * 4 iterations (4.5 per
    # resident CTA) ahead of [128, 32, 32] s3 with 1 + 4 * 4 (8.5); the
    # tile_dv-wide twin [128, 32, 64] s2 ranks next at the same count.
    # (B200, device us at s2 / s1: [128, 64, 32] s2 452 / 129 against the
    # previous first seed [128, 32, 32] s3 585 / 155; gated 590 / 158
    # against 703 / 189.)
    assert _first_tcgen05_seeds(_bind_dqkw(), 3) == [
        ([128, 64, 32], 4, 2),
        ([128, 32, 64], 4, 2),
        ([128, 64, 32], 8, 2),
    ]
    # wy has a chain loop (the Neumann doubling: no tile axis, no ring), so
    # its rank puts the CTAs per SM up to four ahead of the ring depth:
    # [128, 32, 32] s2 (48 KB, 128 TMEM columns: four per SM, 1 + 1 + 4 + 4
    # iterations) before [64, 32, 32] (five more iterations) and far before
    # [128, 64, 64] s2 (64 KB: three per SM), in both decay modes.  (B200
    # at s2: 332 us against 407.)
    for gated in (False, True):
        assert _first_tcgen05_seeds(_bind_wy(gated=gated), 3) == [
            ([128, 32, 32], 4, 2),
            ([128, 32, 32], 8, 2),
            ([64, 32, 32], 4, 3),
        ]
    facts = _bind_wy().config_spec.cute_mma_dag_facts
    assert facts is not None
    loop_axes = {axis.loop for axis in facts.axes if axis.kind == dag.AXIS_LOOP}
    assert [index in loop_axes for index in range(len(facts.loops))] == [
        True,
        False,
        True,
        True,
    ]
    for binder in (_bind_dk, _bind_wy_dl, _bind_dqkw):
        facts = binder().config_spec.cute_mma_dag_facts
        assert facts is not None
        loop_axes = {axis.loop for axis in facts.axes if axis.kind == dag.AXIS_LOOP}
        assert all(index in loop_axes for index in range(len(facts.loops)))
    # The iteration count: dqkw's dattn loop (bdv) beside the tile_d loop
    # nesting the tile_dv loop.
    facts = _bind_dqkw().config_spec.cute_mma_dag_facts
    assert facts is not None
    tunable = [
        (index, axis)
        for index, axis in enumerate(facts.axes)
        if axis.kind in (dag.AXIS_ROOT, dag.AXIS_LOOP)
    ]
    assert [axis.loop for _index, axis in tunable] == [0, 1, 2]
    assert [(loop.parent, loop.innermost) for loop in facts.loops] == [
        (-1, True),
        (-1, False),
        (1, True),
    ]
    assert tc.region_iterations(facts, tunable, (128, 32, 32)) == 1 + 4 * 4
    assert tc.region_iterations(facts, tunable, (32, 32, 32)) == 4 + 4 * 4
    assert tc.region_iterations(facts, tunable, (64, 16, 16)) == 2 + 8 * 8
    # Every two-per-SM seed precedes every one-per-SM seed; within a tier
    # and ring depth class the iteration counts do not decrease.
    with _bind_wy_dl().env:
        seeds = tc.tcgen05_seed_configs(facts)
    assert len(seeds) > 100
    facts_wy = _bind_wy_dl().config_spec.cute_mma_dag_facts
    assert facts_wy is not None
    with _bind_wy_dl().env:
        seeds = tc.tcgen05_seed_configs(facts_wy)
    tunable = [
        (index, axis)
        for index, axis in enumerate(facts_wy.axes)
        if axis.kind in (dag.AXIS_ROOT, dag.AXIS_LOOP)
    ]
    keys = []
    for sizes, _warps, stages in seeds:
        resolved = [facts_wy.block_size(i, sizes) for i in range(len(facts_wy.axes))]
        smem = tc.tcgen05_smem_bytes(facts_wy, resolved, stages, True)
        per_sm = min(
            (facts_wy.smem_capacity + 1024) // (smem + 1024),
            512 // tc.tcgen05_tmem_cols(tc.tcgen05_slot_columns(facts_wy, resolved)),
        )
        choice = tuple(sizes[axis.block_id] for _index, axis in tunable)
        resident = max(min(per_sm, tc.TCGEN05_REGION_SEED_CTAS), 1)
        keys.append(
            (
                int(per_sm >= 2),
                int(stages >= 2),
                -(tc.region_iterations(facts_wy, tunable, choice) * 6) // resident,
            )
        )
    assert keys == sorted(keys, reverse=True)
    assert keys[0][0] == 1 and keys[-1][0] == 0


@helion.kernel(backend="cute", static_shapes=True)
def _two_loops_store_between(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    bhn, rows, k = a.shape
    n = b.shape[2]
    out1 = torch.empty([bhn, rows, n], dtype=a.dtype, device=a.device)
    out2 = torch.empty([bhn, rows, n], dtype=a.dtype, device=a.device)
    for tile in hl.tile(bhn, block_size=1):
        acc = hl.zeros([tile, rows, n], dtype=torch.float32)
        for i in hl.tile(k):
            acc = hl.dot(a[tile, :, i], b[tile, i, :], acc=acc)
        out1[tile, :, :] = acc.to(a.dtype)
        acc2 = hl.zeros([tile, rows, n], dtype=torch.float32)
        for j in hl.tile(k):
            acc2 = hl.dot(c[tile, :, j], d[tile, j, :], acc=acc2)
        out2[tile, :, :] = acc2.to(a.dtype)
    return out1, out2


@helion.kernel(backend="cute", static_shapes=True)
def _hoisted_raw_over_a_narrow_ring(a32: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    bhn, rows, _k = a32.shape
    n = b.shape[2]
    out = torch.empty([bhn, rows, n], dtype=b.dtype, device=b.device)
    for tile in hl.tile(bhn, block_size=1):
        a16 = a32[tile, :, :].to(b.dtype)
        for i in hl.tile(n):
            out[tile, :, i] = hl.dot(a16, b[tile, :, i]).to(b.dtype)
    return out


def test_root_items_within_one_segment_overlay_the_loop_frames() -> None:
    # Root items whose lifetime is one root segment overlay the loop frames
    # from the top of their extent: wy_dL's raw A_inv tile (converted in
    # the prologue: segment 0), the two exchange tiles of the chain between
    # loops 1 and 2 (segment 2) and dL's staging tile after loop 2 (segment
    # 3); the hoisted bf16 tile and the scratch stay live across the loops.
    bound = _bind_wy_dl()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    items = facts.tcgen05.items
    assert [(i.kind, i.frame, i.segment) for i in items if i.segment >= 0] == [
        ("raw", -1, 0),
        ("exchange", -1, 2),
        ("exchange", -1, 2),
        ("staging", -1, 3),
    ]
    assert regions.root_segments(_program(bound)) is not None
    # Block ids: loops 2, 3, 4 -> axes 0..2, lead 3, rdim 4.
    resolved = [32, 32, 128, 1, 64]
    layout = regions.region_layout(items, facts.loops, resolved, 2)
    assert layout.ring_bytes == {0: 16384, 1: 16384, 2: 16384}
    # Loop 1's frame (two 16 KB slots + 16 KB of staging) sets the 48 KB
    # extent; the raw tile sits at 32 KB, the exchange pair at 40 / 32 KB,
    # dL's staging at 40 KB; then the bf16 tile and the scratch.
    assert layout.offsets[4] == 32768
    assert (layout.offsets[8], layout.offsets[9]) == (40960, 32768)
    assert layout.offsets[13] == 40960
    assert layout.offsets[3] == 49152 and layout.total == 59392
    body = _kernel_body(_source(bound, _config(32, 32, 128, warps=4, stages=2)))
    assert "alloc_smem(cutlass.Uint8, 59392, alignment=1024)" in body
    prologue = body[: body.index("for md_i in")]
    # The raw tile lies above loop 0's ring (slots at 0 .. 32 KB), so the
    # ring prologue still goes out ahead of the conversion.
    assert prologue.index(f"{P}.mbarrier_arrive_expect_tx(md_full0") < prologue.index(
        f"{RT}.mbar_wait(md_sfr, 0)"
    )
    assert (
        f"{P}.cp_async_bulk_tensor_shared_cta_global(md_smem + (0 + 32768)" in prologue
    )
    assert sorted(set(re.findall(r"sts_v4_b32\(md_s0 \+ (\d+)", body))) == [
        "32768",
        "40960",
    ]


def test_a_root_drain_syncs_before_the_next_loops_prologue() -> None:
    # A root store between two loops stages through a buffer overlaying
    # the frames: its drain (every thread's lds / stg) completes behind a
    # CTA barrier before the next loop's prologue TMA lands on the frame.
    bf16 = torch.bfloat16
    a = torch.empty((16, 64, 128), dtype=bf16, device=CPU_DEVICE)
    b = torch.empty((16, 128, 64), dtype=bf16, device=CPU_DEVICE)
    bound = _two_loops_store_between.bind((a, b, a, b))
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert [(i.kind, i.frame, i.copies, i.segment) for i in facts.tcgen05.items] == [
        ("tile", 0, 0, -1),
        ("tile", 0, 0, -1),
        ("tile", 1, 0, -1),
        ("tile", 1, 0, -1),
        ("staging", -1, 1, 1),
        ("staging", -1, 1, 2),
    ]
    body = _kernel_body(_source(bound, _config(64, 64, warps=4, stages=2)))
    # Two 16 KB ring slots per loop (sibling frames overlap); both 8 KB
    # staging buffers overlay them.
    assert "alloc_smem(cutlass.Uint8, 32768, alignment=1024)" in body
    between = body[body.index("md_rk0 = md_rk0 + 1") : body.index("for md_i1 in")]
    _assert_in_order(
        between,
        [
            f"{P}.cp_async_bulk_tensor_global_shared_cta(",
            f"{P}.cp_async_bulk_commit_group()",
            f"{P}.cp_async_bulk_wait_group(0, read=True)",
            "cute.arch.barrier()",
            f"{P}.mbarrier_arrive_expect_tx(md_full1 + md_rk1 % 2",
        ],
    )
    assert between.index(
        f"{P}.cp_async_bulk_wait_group(0, read=True)"
    ) < between.rindex("cute.arch.barrier()")


def test_a_raw_tile_over_the_ring_settles_before_the_prologue() -> None:
    # A hoisted fp32 operand whose raw tile (16 KB) is larger than the loop
    # frame (a 2 KB ring slot and 2 KB of staging per copy): the raw tile
    # overlays the ring, so its conversion (wait, pass, barrier) precedes
    # the ring prologue issue.
    a32 = torch.empty((16, 64, 64), dtype=torch.float32, device=CPU_DEVICE)
    b = torch.empty((16, 64, 128), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _hoisted_raw_over_a_narrow_ring.bind((a32, b))
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    items = facts.tcgen05.items
    assert [(i.kind, i.frame, i.copies, i.segment) for i in items] == [
        ("tile", -1, 1, -1),
        ("raw", -1, 1, 0),
        ("tile", 0, 0, -1),
        ("staging", 0, 2, -1),
    ]
    resolved = [16, 1, 64]
    layout = regions.region_layout(items, facts.loops, resolved, 2)
    assert layout.ring_bytes == {0: 2048}
    assert layout.offsets == (16384, 0, 0, 4096) and layout.total == 24576
    body = _kernel_body(_source(bound, _config(16, warps=4, stages=2)))
    prologue = body[: body.index("for md_i in")]
    _assert_in_order(
        prologue,
        [
            f"{P}.mbarrier_arrive_expect_tx(md_sfr, 16384)",
            f"{RT}.mbar_wait(md_sfr, 0)",
            f"{RT}.lds_v4_f32(md_s0 + 0",
            f"{WARP_RT}.sts_v2_b32(md_s0 + 16384",
            "cute.arch.barrier()",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + md_rk0 % 2",
        ],
    )
    assert prologue.count(f"{P}.mbarrier_arrive_expect_tx(md_full0") == 1


def test_tmem_conflicts_follow_the_batches_not_the_segments() -> None:
    # Beyond the live groups, a slot conflicts only with the result of a
    # dot that may join an earlier dot's batch (independent of it) over
    # everything live between the two: wy_dL's root chain dot(T, dAinv) ->
    # dA depends step by step, so dAinv, the chain's results and kk share
    # columns -- 128 columns instead of 256 (four CTAs per SM by TMEM);
    # gated wy_dL 128 as well (dLL and the loop-1 product stay in
    # registers).  bwd_o_kda's dA (slot 0, read by the
    # work between its dots) and dv_new (slot 2, independent of dot 1)
    # still conflict: that batch reorder was the 50 %-wrong hazard.
    bound = _bind_wy_dl()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.tmem_conflicts == ((0, 1), (0, 2))
    body = _kernel_body(_source(bound, _config(64, 32, 128, warps=4, stages=2)))
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
    assert _tmem_columns(body) == {0: 0, 1: 64, 2: 64, 3: 0, 4: 0, 5: 64}
    body = _kernel_body(
        _source(_bind_wy_dl(gated=True), _config(64, 32, 128, warps=4, stages=2))
    )
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
    # ((0, 1) and (3, 4) come from the cross-loop rule: dA is read in the
    # inner loop that does not define it.)
    facts = _bind_bwd_o_kda().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.tmem_conflicts == (
        (0, 1),
        (0, 2),
        (1, 2),
        (3, 4),
        (3, 5),
        (4, 5),
    )
    program = _match(_bind_bwd_o_kda())
    dots = [dot for dot in program.dots if dot.loop == 0]
    assert [dot.slot for dot in dots] == [1, 2]
    assert [step.slot for step in program.derived if step.loop == 0] == [0]


def test_flat_streaming_region_programs_lead_with_tensor_memory() -> None:
    # The promoted class: loops, no root tile axis, and every fragment
    # operand inside a loop a hoisted root exchange (a root fragment whose
    # tile is written once ahead of the loop).  dk, wy_dL (both decay
    # modes) and dqkw (both: dattn is hoisted ahead of the tile_d loop) are
    # in it; bwd_o_kda's dA is exchanged every iteration, state_du_kda
    # reads its carry as an operand, fwd_o_anch has a root tile.  Measured
    # (B200, warp default vs first tensor-memory seed): gated dqkw s1 199.8
    # vs 186.7 us, s2 729.5 vs 695.3; plain dqkw 147.3 vs 152.7, 558.2 vs
    # 572.3 (the warp seeds stay in the search).
    from helion._compiler.cute.autotune.heuristics.cute_mma_dag import (
        CuteMmaDagHeuristic,
    )

    # The predicate is exactly the three clauses: probe_carry2's loop-1 dot
    # reads the root fragment y, exchanged once ahead of the loop (a
    # hoisted edge) -- streaming; probe_hoist_loop's loop dots read the
    # loop's own fragments (per-iteration edges) -- not; a program without
    # loops is not streaming either (no matched program is loop-free
    # today).
    expected = {
        "dk": True,
        "wy_dL": True,
        "wy_dL_gated": True,
        "dqkw": True,
        "dqkw_gated": True,
        "bwd_o_kda": False,
        "state_du_kda": False,
        "fwd_o_anch": False,
        "probe_hoist": True,
        "probe_kk": True,
        "probe_rawlate": True,
        "probe_h4": True,
        "probe_carry2": True,
        "probe_h1": True,
        "probe_h3": True,
        "probe_hoist_loop": False,
    }
    for name, streaming in expected.items():
        spec = _REGION_BINDERS[name]().config_spec
        facts = spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        assert CuteMmaDagHeuristic.streaming_regions(facts) == streaming, name
        first = "tcgen05" if streaming else "warp"
        assert spec.default_config().config["cute_mma_dag"] == first, name
        modes = [c.config["cute_mma_dag"] for c in spec.compiler_seed_configs]
        assert modes[0] == first and "tcgen05" in modes, name
    facts = _REGION_BINDERS["probe_carry2"]().config_spec.cute_mma_dag_facts
    assert facts is not None
    assert [(edge.region, edge.in_loop, edge.hoisted) for edge in facts.edges] == [
        ("epilogue", True, True)
    ]
    facts = _REGION_BINDERS["dqkw_gated"]().config_spec.cute_mma_dag_facts
    assert facts is not None
    assert [(edge.in_loop, edge.hoisted) for edge in facts.edges] == [(True, True)] * 2
    assert any(loop.parent >= 0 for loop in facts.loops)
    facts = _REGION_BINDERS["bwd_o_kda"]().config_spec.cute_mma_dag_facts
    assert facts is not None
    assert [(edge.region, edge.in_loop, edge.hoisted) for edge in facts.edges] == [
        ("loop", True, False)
    ]
    facts = _REGION_BINDERS["state_du_kda"]().config_spec.cute_mma_dag_facts
    assert facts is not None
    assert facts.edges and not any(edge.hoisted for edge in facts.edges)
    facts = _REGION_BINDERS["dk"]().config_spec.cute_mma_dag_facts
    assert facts is not None
    assert not CuteMmaDagHeuristic.streaming_regions(
        dataclasses.replace(facts, loops=())
    )
    facts = _REGION_BINDERS["fwd_o_anch"]().config_spec.cute_mma_dag_facts
    assert facts is not None
    assert any(axis.kind == dag.AXIS_ROOT for axis in facts.axes)
    facts = _REGION_BINDERS["state_du_kda"]().config_spec.cute_mma_dag_facts
    assert facts is not None
    assert all(loop.parent < 0 for loop in facts.loops)
    assert any(edge.region == "loop" for edge in facts.edges)


def test_the_hardware_order_checker_catches_shared_columns() -> None:
    # The checker is independent of the rules it guards, so a wrong rule
    # shows up as a hazard in the render.  (a) bwd_o_kda without the (1, 2)
    # batch conflict: dv_new (slot 2) joins the dA dot's batch and takes
    # slot 1's columns, which the deferred work then reads -- the 50 %-wrong
    # hazard.  (b) probe_hoist with w placed on s0's column: the hoisted
    # tcgen05.st lands before a's tcgen05.ld of s0, which the previous
    # live-pairs checker (dot results at the batch heads, derived results at
    # their steps) missed.
    # (c) wy_dL with d_bv (slot 1) on dAinv's (slot 0) columns: loop 0's
    # accumulate reads d_bv's writes.  Each program is clean unmutated.
    original_conflicts = regions.tmem_conflicts

    def dropped(program: dag.MmaDagProgram) -> tuple[tuple[int, int], ...]:
        return tuple(pair for pair in original_conflicts(program) if pair != (1, 2))

    bound = _bind_bwd_o_kda()
    program = _match(bound)
    sizes = [64, 64, 32]
    body = _instrumented_body(bound, _config(*sizes, warps=4, stages=2))
    assert _tmem_hazards(body, _slot_spans(body, bound, program, sizes)) == []
    with patch.object(regions, "tmem_conflicts", dropped):
        bound = _bind_bwd_o_kda()
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        assert (1, 2) not in facts.tcgen05.tmem_conflicts
        body = _instrumented_body(bound, _config(*sizes, warps=4, stages=2))
    hazards = _tmem_hazards(body, _slot_spans(body, bound, program, sizes))
    assert any(
        "tcgen05.ld of slot 1 reads columns last written by slot(s) [2]" in hazard
        for hazard in hazards
    ), hazards
    original_layout = regions.region_tmem_layout
    for binder, sizes, moved, onto, expected in (
        (_bind_probe_hoist, [64, 128], 3, 0, "tcgen05.ld of slot 0 reads"),
        (_bind_wy_dl, [64, 32, 128], 1, 0, "the MMA accumulate of slot 0 reads"),
    ):
        bound = binder()
        program = _match(bound)
        body = _instrumented_body(bound, _config(*sizes, warps=4, stages=2))
        assert _tmem_hazards(body, _slot_spans(body, bound, program, sizes)) == []

        def collapsed(
            facts: dag.CuteMmaDagFacts,
            resolved: Sequence[int],
            *,
            moved: int = moved,
            onto: int = onto,
            **layout: bool,
        ) -> tuple[dict[int, int], int]:
            columns, total = original_layout(facts, resolved, **layout)
            columns = dict(columns)
            columns[moved] = columns[onto]
            return columns, total

        with patch.object(regions, "region_tmem_layout", collapsed):
            body = _instrumented_body(bound, _config(*sizes, warps=4, stages=2))
        columns = _tmem_columns(body)
        assert columns[moved] == columns[onto]
        hazards = _tmem_hazards(body, _slot_spans(body, bound, program, sizes))
        assert any(expected in hazard for hazard in hazards), hazards
    # The trace: loops unroll at least once and at most three times, marks
    # and commit waits are leaves, branches are transparent.
    trace = _tmem_trace(
        "x = 1\n"
        "for md_i in cutlass.range(0, 8):\n"
        "    if md_epi:\n"
        "        md_tm_mark = 'ld 2 0'\n"
        "    md_tm_mark = 'mma 1 1'\n"
        "    _rt.mbar_wait(md_cb, md_cn + 1 & 1)\n"
        "for md_j in cutlass.range(0, md_n):\n"
        "    md_tm_mark = 'st 0 1'\n"
    )
    assert trace == [
        ("loop", 1, 3, [("ld", 3, 2, 0), ("mma", 4, 1, 1), ("wait", 5, 0, 0)]),
        ("loop", 6, 2, [("st", 7, 0, 1)]),
    ]
    spans = {0: (0, 64), 1: (0, 64), 2: (64, 64)}
    assert _tmem_hazards("md_tm_mark = 'mma 1 0'\nmd_tm_mark = 'ld 2 0'\n", spans) == []
    # Values: a read wanting the value a later definition replaced (one
    # logical slot, two values: a derived value recomputed from columns
    # another value took) and an accumulate onto another value are
    # hazards; a read of the slot's own in-flight MMA is one too (an
    # accumulate chains).
    assert _tmem_hazards(
        "md_tm_mark = 'def 1 7'\nmd_tm_mark = 'use 1 7'\nmd_tm_mark = 'def 1 8'\n"
        "md_tm_mark = 'use 1 7'\nmd_tm_mark = 'mma 1 1 9 7'\n",
        spans,
    ) == [
        "line 3: the read of slot 1 wants value 7 but the columns hold value(s) [8]",
        (
            "line 4: the MMA accumulate of slot 1 wants value 7 but the columns hold "
            "value(s) [8]"
        ),
    ]
    assert _tmem_hazards(
        "md_tm_mark = 'mma 1 0 5 -1'\nmd_tm_mark = 'mma 1 1 5 5'\nmd_tm_mark = 'ld 1 0'\n",
        spans,
    ) == [
        "line 2: tcgen05.ld of slot 1 under the MMA into slot 1 (line 0)",
        "line 2: tcgen05.ld of slot 1 under the MMA into slot 1 (line 1)",
    ]
    assert _tmem_hazards(
        "md_tm_mark = 'mma 1 0'\nmd_tm_mark = 'st 0 0'\n"
        "_rt.mbar_wait(md_cb, 0)\nmd_tm_mark = 'ld 1 0'\n",
        spans,
    ) == [
        "line 1: tcgen05.st of slot 0 under the MMA into slot 1 (line 0)",
        "line 3: tcgen05.ld of slot 1 reads columns last written by slot(s) [0]",
    ]


@pytest.mark.parametrize("kernel", sorted(_REGION_BINDERS))
def test_region_programs_pass_the_tensor_memory_checks_at_random_configs(
    kernel: str,
) -> None:
    # Beyond the seeds (checked with the commit order): four random legal
    # tensor-memory configs per region program (power-of-two block sizes,
    # 4 / 8 warps, 1-4 stages, both loads modes), each rendered once under
    # both checkers, pass the hardware-order check and the value-version
    # check (every read finds the value it expects, every carry slot holds
    # its output at the iteration's end and every body read of an outer
    # value survives the iteration).  One case per program the examples
    # admit, so a failure names it.
    bound = _REGION_BINDERS[kernel]()
    spec = bound.config_spec
    program = _match(bound)
    rng = random.Random(kernel)
    rendered = 0
    for _attempt in range(24):
        if rendered == 4:
            break
        sizes = []
        for block in spec.block_sizes:
            low, high = max(block.min_size, 16), block.max_size
            choices = [
                1 << i for i in range(4, high.bit_length()) if low <= 1 << i <= high
            ]
            sizes.append(rng.choice(choices or [low]))
        config = helion.Config(
            block_sizes=sizes,
            cute_mma_dag="tcgen05",
            cute_mma_dag_warps=rng.choice([4, 8]),
            cute_mma_dag_stages=rng.choice([1, 2, 3, 4]),
            cute_mma_dag_loads=rng.choice(["tma", "lane"]),
        )
        try:
            with bound.env:
                normalized = spec.normalized_config(config)
            if normalized.config["cute_mma_dag"] != "tcgen05":
                continue
            body, versions = _checked_body(bound, normalized)
        except (InvalidConfig, BackendUnsupported):
            continue
        rendered += 1
        assert versions == [], (kernel, normalized.config["block_sizes"], versions[:3])
        _assert_tmem_hardware_order(
            bound, program, body, normalized.config["block_sizes"]
        )
    assert rendered >= 1, kernel


def test_ctas_per_sm_follows_shared_and_tensor_memory() -> None:
    capacity = 232448
    assert dag.mma_dag_ctas_per_sm(75856, capacity) == 3
    assert dag.mma_dag_ctas_per_sm(76800, capacity) == 3
    assert dag.mma_dag_ctas_per_sm(76801, capacity) == 2
    assert dag.mma_dag_ctas_per_sm(106544, capacity) == 2
    assert dag.mma_dag_ctas_per_sm(57344, capacity) == 4
    assert dag.mma_dag_ctas_per_sm(57344, capacity, tmem_cols=256) == 2
    assert dag.mma_dag_ctas_per_sm(232448, capacity, tmem_cols=128) == 1
    assert dag.mma_dag_ctas_per_sm(200000, 0, tmem_cols=64) == 8
    assert dag.mma_dag_ctas_per_sm(8192, 0) == 32


def test_block_local_derived_values_over_fragments_stay_in_registers() -> None:
    # A derived value over fragments read only within its block keeps no
    # TMEM columns: gated wy_dL's dLL (read by its two reductions after
    # loop 2) and the loop-1 product (read by its reduction in the same
    # block); its peak live set is dA + kk -> 128 columns.  A reader behind
    # a dot of the segment (deferred into a later block) or in another
    # region keeps the value in tensor memory.
    bound = _bind_wy_dl(gated=True)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    local = [
        step.node.name
        for step in program.derived
        if step.slot not in facts.tcgen05.tmem_slots
    ]
    assert len(local) == 2 and all(
        step.frags for step in program.derived if step.node.name in local
    )
    assert facts.tcgen05.tmem_slots == (0, 1, 2, 4, 5, 6)
    body = _kernel_body(_source(bound, _config(64, 32, 128, warps=4, stages=2)))
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
    # The reductions read the register rows: the unplaced slots' pointers
    # are defined (every slot gets one) but never loaded or stored.
    assert body.count("md_acc7") == 1 and body.count("md_acc3") == 1
    # dqkw's gated row sums over dq * q read dq (a dot result) through a
    # register-only product as well; wy's A = where(...) over kk seeds a
    # carry and stays in tensor memory.
    facts = _bind_dqkw(gated=True).config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.tmem_slots == (0, 1, 2, 3, 4, 5)
    facts = _bind_wy().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(_bind_wy())
    assert all(step.slot in facts.tcgen05.tmem_slots for step in program.derived)


def test_aux_reads_share_a_ring_operands_tile() -> None:
    # wy_dL's reductions read v (loop 0) and k (loop 1), the very tiles the
    # beta-scaled B operands of dAinv land by TMA and rewrite in place: the
    # reads take the operand tile (no aux item, no extra TMA, 8 KB less per
    # ring slot) and a CTA barrier parts them from the rewrite.  dk's seed
    # tiles are nobody's operands and keep their aux items.
    bound = _bind_wy_dl()
    program = _match(bound)
    shared = [
        (step.node.name, access.name)
        for step in program.derived
        for access in step.loads
        if regions.aux_shared_operand(program, step, access) is not None
    ]
    assert shared == [("mul_2", "v"), ("mul_1", "k")]
    assert regions.aux_tile_loads(program) == []
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.aux_items == 0
    assert "aux" not in {item.kind for item in facts.tcgen05.items}
    body = _kernel_body(_source(bound, _config(32, 32, 128, warps=4, stages=2)))
    assert "'tma_count': 9" in body
    loop0 = body[body.index("for md_i in") : body.index("for md_i1 in")]
    # v's operand tile sits 12 KB into loop 0's 16 KB slot; the reads
    # precede a barrier that precedes the in-place pass's first store.
    _assert_in_order(
        loop0,
        [
            f"{RT}.mbar_wait(md_full0 + md_st0, md_rd0)",
            f"{WARP_RT}.lds_v4_b32(md_s0 + 0 + md_st0 * 16384 + 12288 + md_row64 * 64",
            "cute.arch.barrier()",
            f"{WARP_RT}.sts_v4_b32(",
        ],
    )
    assert f"{WARP_RT}.ldg_b32(" not in loop0
    facts = _bind_dk().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.aux_items == 2


def test_staged_stores_drain_by_tma() -> None:
    # A staging tile whose rows are one swizzle atom holds TMA's layout: the
    # writers fence their packets to the async proxy, and behind the CTA
    # barrier one thread stores the tile by TMA as one bulk group instead
    # of every thread draining 16-byte packets.  The store thread waits for
    # its groups' reads ahead of every commit (the stage-in reusing a
    # buffer two iterations later waits for a later commit), ahead of a
    # loop's exit barrier (the root segment's overlaid items) and, fully,
    # before the kernel ends.  Rows wider than an atom keep the packet drain.
    body = _kernel_body(_source(_bind_dk(), _config(64, warps=4, stages=2)))
    loop = _loop(body)
    iteration = loop[: loop.index("md_rk0 = md_rk0 + 1")]
    assert iteration.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 1
    assert iteration.count(f"{P}.cp_async_bulk_wait_group(0, read=True)") == 1
    assert f"{WARP_RT}.stg_v4_b32(" not in body
    tail = body[body.rindex("md_rk0 = md_rk0 + 1") :]
    _assert_in_order(
        tail,
        [
            "cute.arch.barrier()",
            f"if md_tidx == {tc.TMA_STORE_THREAD}:",
            f"{P}.cp_async_bulk_wait_group(0)",
            f"{P}.tcgen05_dealloc(",
        ],
    )
    # wy_dL at [64, 64, 64]: dv_out (bf16, 128-byte rows) and dL_out by TMA,
    # d_ba_out (fp32, 256-byte rows) as packets; the loop-exit wait.
    body = _kernel_body(_source(_bind_wy_dl(), _config(64, 64, 64, warps=4, stages=2)))
    loop0, rest = _split_loop(_split_loop(body, "md_i")[1], "md_i1")
    loop1, rest = _split_loop(rest, "md_i2")
    assert loop0.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 1
    assert f"{WARP_RT}.stg_v4_b32(" not in loop0
    assert loop1.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 0
    assert loop1.count(f"{WARP_RT}.stg_v4_b32(") == 8
    exit0 = loop0[loop0.rindex("md_rk0 = md_rk0 + 1") :]
    _assert_in_order(
        exit0,
        [f"{P}.cp_async_bulk_wait_group(0, read=True)", "cute.arch.barrier()"],
    )
    assert rest.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 1


def test_root_only_tma_stores_skip_the_in_loop_waits() -> None:
    # A program whose TMA stores are all root stores (mqa_logits: the fp32
    # out tile goes out slab by slab after the head loop) has no bulk group
    # in flight inside the loop, so the store thread's read waits ahead of
    # the loop, ahead of every commit and at the loop's exit are dead --
    # yet each blocked the MMA-issuing thread (32 per CTA at [128, 128]:
    # 31.6 -> 27.1 us on the campaign's prefill shape).  Only the drain
    # before the kernel ends remains.  A loop store by TMA keeps its waits
    # (``test_staged_stores_drain_by_tma``); a root store issued ahead of a
    # later loop keeps the pre-loop wait
    # (``test_tma_store_groups_finish_reading_before_a_loop_and_a_buffers_reuse``).
    bound = _bind_head_sum()
    for extra in ({}, {"cute_mma_dag_lookahead": "on", "cute_mma_dag_loads": "tma"}):
        body = _kernel_body(
            _source(
                bound,
                _config(
                    128, 128, warps=8, stages=2, cute_mma_dag_epilogue="split", **extra
                ),
            )
        )
        loop = _loop(body)
        assert body.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 4
        assert loop.count(f"{P}.tcgen05_commit(") >= 1
        assert f"{P}.cp_async_bulk_wait_group(0, read=True)" not in body
        assert body.count(f"{P}.cp_async_bulk_wait_group(") == 1
        tail = body[body.rindex(f"{P}.cp_async_bulk_commit_group()") :]
        _assert_in_order(
            tail,
            [
                f"if md_tidx == {tc.TMA_STORE_THREAD}:",
                f"{P}.cp_async_bulk_wait_group(0)",
                "cute.arch.barrier()",
                f"{P}.tcgen05_dealloc(",
            ],
        )
    # The loop store of dk (bf16 [64, 64]: one swizzle atom per row) turns
    # its buffer over per iteration: the wait ahead of the iteration's
    # commit and the one at the loop's exit stay.
    body = _kernel_body(_source(_bind_dk(), _config(64, warps=4, stages=2)))
    loop = _loop(body)
    iteration = loop[: loop.index("md_rk0 = md_rk0 + 1")]
    _assert_in_order(
        iteration,
        [f"{P}.cp_async_bulk_wait_group(0, read=True)", f"{P}.tcgen05_commit("],
    )
    exit_ = loop[loop.index("md_rk0 = md_rk0 + 1") :]
    _assert_in_order(
        exit_, [f"{P}.cp_async_bulk_wait_group(0, read=True)", "cute.arch.barrier()"]
    )


def test_aux_reads_share_a_staged_operands_tile() -> None:
    # Gated dqkw's row sums over dq * q and dk_as * k (the tile_d loop's
    # tail, behind the nested loop) read q_d and k_d, the staged B operands
    # of that tail's dq and dk_as dots: the reads take the staged tile (no
    # per-lane global loads of the tile, no aux item) once the frame's
    # barrier has landed it, which the dots' settle waited for already;
    # the end-of-iteration barrier keeps the next stage-in behind the
    # reads.  The ``hd`` loop's two tiles are no operand's and keep their
    # aux items; plain dqkw and dk share nothing.
    bound = _bind_dqkw(gated=True)
    program = _match(bound)
    shared = [
        (step.node.name, access.name, found[1].load.node.name)  # type: ignore[union-attr]
        for step in program.derived
        for access in step.loads
        if (found := regions.aux_shared_operand(program, step, access)) is not None
    ]
    assert shared == [
        ("mul_2", "q", "q_d"),
        ("mul_3", "k", "k_d"),
        ("mul_4", "k", "k_d"),
    ]
    assert [(d.node.name, a.name) for d, a in regions.aux_tile_loads(program)] == [
        ("mul", "h"),
        ("mul", "dS_future"),
    ]
    for bind in (_bind_dqkw, _bind_dk):
        other = _match(bind())
        assert not any(
            regions.aux_shared_operand(other, step, access) is not None
            for step in other.derived
            for access in step.loads
        )
    body = _kernel_body(_source(bound, _config(64, 32, 16, 64, 16, warps=4, stages=2)))
    # No bf16 tile is loaded per lane anywhere; the tail reads q_d (two
    # chunks) and k_d (four) at the staged tiles' offsets, behind the
    # frame's wait and the dots' commit wait, ahead of the exit barrier.
    assert f"{WARP_RT}.ldg_b32(" not in body
    tail = body[body.index("md_rk2 = md_rk2 + 1") : body.index("for md_i3 in")]
    staged = re.findall(
        rf"{re.escape(WARP_RT)}\.lds_v4_b32\(md_s0 \+ (\d+) \+ md_row64", tail
    )
    assert staged == ["28672", "28672", "24576", "24576", "24576", "24576"]
    for offset in ("24576", "28672"):
        assert (
            f"{P}.cp_async_bulk_tensor_shared_cta_global(md_smem + (0 + {offset}), "
            in body
        )
    assert tail.count(f"{RT}.mbar_wait(md_sf1, md_rk1 & 1)") == 1
    _assert_in_order(
        tail,
        [
            f"{RT}.mbar_wait(md_sf1, md_rk1 & 1)",
            f"{P}.tcgen05_commit(md_cb",
            f"{RT}.mbar_wait(md_cb,",
            f"{WARP_RT}.lds_v4_b32(md_s0 + 28672 + md_row64",
            f"{WARP_RT}.lds_v4_b32(md_s0 + 24576 + md_row64",
            "cute.arch.barrier()",
            "md_rk1 = md_rk1 + 1",
        ],
    )


def test_root_fragment_exchanges_are_hoisted_ahead_of_the_loop() -> None:
    # dqkw's dq and dk_as (the tile_d loop's tail) read where(causal, dattn,
    # 0).to(bf16) -- gated: * L, L = exp2 of the pairwise g_cs differences
    # -- a root value; the exchange tile is written once between loop 0 and
    # the tile_d loop (``emit_hoisted_exchanges``: the tensor-memory read,
    # L's 32 exp2 per thread, four packets, fence, barrier), never inside
    # it, so dattn's columns are free for the tile_d loop's slots (TMEM 128
    # instead of 256 columns at bd = 32).  wy's T (tf32) feeds the dots of
    # loops 2 and 3 through one fp32 tile written ahead of loop 2.
    for gated, exp2s in ((False, 0), (True, 32)):
        bound = _bind_dqkw(gated=gated)
        program = _match(bound)
        hoisted = [
            (
                dot.node.name,
                operand.role,
                regions.hoisted_exchange_loop(program, dot, operand),
            )
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if operand.frag is not None
        ]
        assert hoisted == [("dq", "a", 1), ("dk_as", "a", 1)]
        sizes = [64, 32, 16, 64, 16] if gated else [64, 32, 16]
        body = _instrumented_body(bound, _config(*sizes, warps=4, stages=2))
        assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
        before, rest = _split_loop(body, "md_i1")
        between = before[before.rindex("md_rk0 = md_rk0 + 1") :]
        assert between.count("cute.math.exp2(") == exp2s
        assert between.count(f"{P}.tcgen05_ld(") == 1
        assert between.count(f"{WARP_RT}.sts_v4_b32(") == 4
        loop1 = rest[: rest.index("for md_i3 in")] if gated else rest
        assert "cute.math.exp2(" not in loop1.split("for md_i2 in")[0]
        assert f"{P}.tcgen05_ld(" not in loop1.split("for md_i2 in")[0]
        _assert_tmem_hardware_order(bound, program, body, sizes)
    bound = _bind_wy()
    program = _match(bound)
    (t_slot,) = {
        program.frag_slots[operand.frag]
        for dot in program.dots
        for operand in (dot.a, dot.b)
        if operand.frag is not None
        and regions.hoisted_exchange_loop(program, dot, operand) is not None
    }
    # (The exchange schedule; under ``auto`` the w / u dots read T from
    # tensor memory inside their loops and nothing is hoisted.)
    body = _kernel_body(
        _source(
            bound, _config(64, 64, 64, warps=4, stages=2, cute_mma_dag_exchange="smem")
        )
    )
    columns = _tmem_columns(body)
    before, rest = _split_loop(body, "md_i2")
    read = f"md_tmem + {columns[t_slot]},"
    assert before.count(read) >= 1 and read not in rest
    # No exchange store (row-indexed) in loops 2 / 3: their fp32 packet
    # stores are the widen pass's (pass-indexed) alone.
    assert not re.search(rf"{RT}\.sts_v4_f32\([^\n]*md_row64", rest)
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in body and max(columns.values()) == 64
    body = _kernel_body(_source(bound, _config(64, 64, 64, warps=4, stages=2)))
    before, rest = _split_loop(body, "md_i2")
    between = before[before.rindex("md_cn = md_cn + 1") :]
    # The root segment behind the chain stages A_inv (eight row-indexed
    # packets) and writes no T tile; loops 2 / 3 read T's columns in place.
    assert len(re.findall(rf"{RT}\.sts_v4_f32\([^\n]*md_row64", between)) == 8
    assert rest.count(f"cutlass.inttoptr({read} {RT}.TMEM_SPACE") == 2


def _tmem_ptr(column: int) -> str:
    return f"cutlass.inttoptr(md_warp % 4 * 32 << 16 | md_tmem + {column},"


def test_a_hoisted_derived_value_keeps_off_the_batch_dots_dying_operands() -> None:
    # The block builder sinks a batch to the end of its block and hoists
    # the independent work after its first dot ahead of it, so a derived
    # value written there lands in tensor memory before the batch's
    # exchanges and rescales read their sources.  probe_hoist:
    # s0 (the loop-0 carry) dies at a = dot((s0 * 2).bf16, m1.bf16); w = m1
    # * x is independent of a, so its tcgen05.st precedes a's tcgen05.ld of
    # s0 in one block.  The batch rule now moves derived values like later
    # dots: w conflicts with s0 (the pair once shared column 0 and a was
    # fully wrong on the GPU).  The same inside a loop body
    # (probe_hoist_loop: s dies at acc_a's exchange, w = m * x is hoisted).
    bound = _bind_probe_hoist()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    (w,) = program.derived
    (s0,) = [carry.slot for carry in program.loops[0].carries]
    (a,) = [
        dot for dot in program.dots if dot.a.frag is not None and dot.b.frag is not None
    ]
    assert w.slot not in (s0, a.slot)
    assert (s0, w.slot) in facts.tcgen05.tmem_conflicts
    assert (min(w.slot, a.slot), max(w.slot, a.slot)) in facts.tcgen05.tmem_conflicts
    body = _kernel_body(_source(bound, _config(64, 128, warps=4, stages=2)))
    columns = _tmem_columns(body)
    assert columns[w.slot] not in (columns[s0], columns[a.slot])
    assert f"{P}.tcgen05_alloc(md_tslot, 256," in body
    before, _rest = _split_loop(body, "md_i1")
    between = before[before.rindex("md_rk0 = md_rk0 + 1") :]
    # The hazard's shape in the render: w's store ahead of a's read of s0,
    # inside one epilogue block (no commit wait between them).
    store = f"{P}.tcgen05_st('16x32bx2', {_tmem_ptr(columns[w.slot])}"
    read = f"{P}.tcgen05_ld('16x32bx2', {_tmem_ptr(columns[s0])}"
    assert between.count(store) == 1
    block = between[between.index(store) :]
    block = block[: block.index(f"{RT}.mbar_wait(md_cb")]
    assert read in block
    bound = _bind_probe_hoist_loop()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    (w,) = program.derived
    (s,) = [
        dot.slot
        for dot in program.dots
        if dot.loop == 0
        and dot.acc_slot is None
        and dot.a.kind == "load"
        and not dot.a.pointwise
    ]
    assert (min(s, w.slot), max(s, w.slot)) in facts.tcgen05.tmem_conflicts
    body = _kernel_body(_source(bound, _config(32, 64, warps=4, stages=2)))
    columns = _tmem_columns(body)
    assert columns[w.slot] != columns[s]


def test_every_root_raw_tile_converts_before_the_first_loop_body() -> None:
    # The layout overlays a root raw tile on the loop frames (segment 0:
    # "converted in the prologue"), but the tile settled lazily at its first
    # consumer, and the loop guard converted only the tiles the loop's own dots
    # read. probe_rawlate: A's fp32 raw tile (16 KB at 16 KB) is read by a root
    # dot behind loop 0 only, whose ring slot 1 (16 KB slots at 0 / 16 KB)
    # refilled its bytes before the conversion (r fully wrong on the GPU).
    # Every pending root raw tile now converts ahead of the first top-level
    # loop's body: before the prologue issue when it overlays that ring, else
    # behind the issue (the prologue in flight) and ahead of the ``for``.
    bound = _bind_probe_rawlate()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    (r,) = [dot for dot in program.dots if dot.loop < 0]
    assert r.a.load is not None and r.a.load.dtype == torch.float32
    items = facts.tcgen05.items
    assert [(i.kind, i.frame, i.segment) for i in items if i.kind == "raw"] == [
        ("raw", -1, 0)
    ]
    convert = f"{RT}.lds_v4_f32(md_s0 + 16384"
    for sizes, overlays in (([64, 64], True), ([16, 128], False)):
        resolved = _resolved_axes(program, bound, sizes)
        layout = regions.region_layout(items, facts.loops, resolved, 2)
        raw = next(i for i, item in enumerate(items) if item.kind == "raw")
        assert layout.offsets[raw] == 16384
        assert (layout.ring_bytes[0] * 2 > 16384) == overlays
        body = _kernel_body(_source(bound, _config(*sizes, warps=4, stages=2)))
        prologue, _rest = _split_loop(body, "md_i")
        assert convert in prologue
        issue = f"{P}.mbarrier_arrive_expect_tx(md_full0"
        assert prologue.count(issue) == 1
        order = [convert, "cute.arch.barrier()", issue]
        _assert_in_order(prologue, order if overlays else [issue, *order[:2]])
        # No conversion in a loop body or behind loop 0.
        assert body.count(convert) == prologue.count(convert)


def test_a_shared_tensor_map_keeps_each_tiles_slab_count() -> None:
    # A TMA box is one swizzle atom wide, so a 64- and a 128-column tile of one
    # tensor share a tensor map and the shared spec copied the first tile's
    # slab count: the 128-column tile loaded one 64-column slab (wy_dL at [..,
    # 64, 128] failed its own repeat-launch check; a cold autotune rejected
    # twelve configs).  Each tile's spec now carries its own slabs: loop 2's
    # ring issue of the 128-column tile expects both slabs' bytes and issues
    # two boxes through the map loop 1's 64-column tile shares.
    bound = _bind_wy_dl()
    body = _kernel_body(_source(bound, _config(32, 64, 128, warps=4, stages=2)))
    loop2 = body[body.index("for md_i2 in") :]
    assert f"{P}.mbarrier_arrive_expect_tx(md_full2 + (md_rk2 + 1) % 2, 16384)" in loop2
    shared = re.findall(
        r"cp_async_bulk_tensor_shared_cta_global\(md_smem \+ \(0 \+ \(md_rk2 \+ 1\) % 2 "
        r"\* 16384 \+ (\d+)\), (md_tma\d+)\.get_ptr\(\), \[cutlass\.Int32\(\(md_i2 \+ 1\) "
        r"\* 128( \+ 64)?\)",
        loop2,
    )
    assert shared == [("0", "md_tma4", ""), ("8192", "md_tma4", " + 64")]
    loop1 = body[body.index("for md_i1 in") : body.index("for md_i2 in")]
    assert "md_tma4.get_ptr(), [cutlass.Int32((md_i1 + 1) * 64)" in loop1
    # probe_kk's second loop reads one [64, 128] q tile as both operands
    # through the first loop's 64-column map.
    body = _kernel_body(_source(_bind_probe_kk(), _config(64, 128, warps=4, stages=2)))
    loop1 = body[body.index("for md_i1 in") :]
    assert f"{P}.mbarrier_arrive_expect_tx(md_full1 + (md_rk1 + 1) % 2, 16384)" in loop1
    assert loop1.count("cp_async_bulk_tensor_shared_cta_global(") == 2


def test_a_loop_output_in_another_slot_takes_the_carrys_columns() -> None:
    # The TMEM lever of wy's occupancy: Apow = dot(Apow, Apow) lands in a
    # fresh slot that the emitter copied into the carry's slot at every
    # iteration's end, and the carry held its columns throughout the loop.
    # The region liveness (``region_live_slots``) ends such a carry at its
    # last read in the body (the exchange ahead of the squaring MMA) and
    # starts it again at the exit, where the copy would run, so the output
    # takes the carry's columns (``region_tmem_layout`` prefers them) and
    # the copy vanishes; the carries' seed kk is read before either carry is
    # written and shares Apow's columns.  wy: 128 columns instead of 192
    # (256 allocated), both decay modes; the hardware-order checker models
    # the elided copy as a renaming at its point and agrees.
    for gated in (False, True):
        bound = _bind_wy(gated=gated)
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        program = _match(bound)
        [(loop, carry, output)] = regions.copied_carries(program)
        assert facts.tcgen05.tmem_aliases == ((output, carry.slot),)
        assert (min(output, carry.slot), max(output, carry.slot)) not in (
            facts.tcgen05.tmem_conflicts
        )
        (kk,) = [c.slot for c in program.loops[0].carries]
        assert (kk, carry.slot) not in facts.tcgen05.tmem_conflicts
        sizes = [64, 64, 64]
        body = _instrumented_body(bound, _config(*sizes, warps=4, stages=2))
        columns = _tmem_columns(body)
        assert columns[output] == columns[carry.slot] == columns[kk] == 0
        assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
        chain = _split_loop(_split_loop(body, "md_i1")[1], "md_i2")[0]
        assert f"{P}.tcgen05_st(" not in chain
        marks = re.findall(rf"{_TMEM_MARK} = ['\"]alias (\d+) (\d+)['\"]", chain)
        assert marks == [(str(output), str(carry.slot))]
        _assert_tmem_hardware_order(bound, program, body, sizes)
        # The seeds are loaded before any carry is written.
        init = _split_loop(body, "md_i1")[0]
        init = init[init.rindex("md_rk0 = md_rk0 + 1") :]
        assert init.index(f"{P}.tcgen05_ld(") < init.index(f"{P}.tcgen05_st(")
        assert init.count(f"{P}.tcgen05_ld(") == 1
    # A carry whose output is in another slot but which is read after that
    # output's definition keeps its own columns: the checker would flag the
    # alias (the carry's read would see the output's write).
    assert _tmem_hazards(
        "md_tm_mark = 'st 1 0'\n"
        "for md_i in cutlass.range(0, 2):\n"
        "    md_tm_mark = 'ld 1 0'\n"
        "    md_tm_mark = 'mma 3 0'\n"
        "    _rt.mbar_wait(md_cb, 0)\n"
        "    md_tm_mark = 'ld 1 0'\n"
        "    md_tm_mark = 'alias 3 1'\n",
        {1: (0, 64), 3: (0, 64)},
    ) == ["line 5: tcgen05.ld of slot 1 reads columns last written by slot(s) [3]"]


def test_exchange_tiles_of_dependent_batches_share_their_bytes() -> None:
    # The shared-memory lever of wy's occupancy: the chain's four fp32
    # exchange tiles (64 KB) were laid out side by side although the
    # squared Apow's and T's tiles (the accumulate MMA's operands) are
    # written behind the commit wait for the squaring MMA, the last reader
    # of Apow's two tiles.  ``exchange_phases`` groups a loop's exchange
    # tiles by batch phase -- a tile whose every consumer depends on every
    # consumer of the earlier tiles opens the next phase -- and the layout
    # packs every phase from the same offset: loop 1's frame is 32 KB; with
    # the w / u rings at 16 KB per slot (the raw tiles on their fp32 tiles)
    # and 16 KB of staging the kernel takes 64 KB at two stages (three CTAs
    # per SM) and 48 KB at one (four).  Tiles read by several loops (wy's
    # T) or exchanged
    # once ahead of the loop (dqkw's dattn) take no phase; state_du_kda's
    # dv_new exchange (behind its own dot) is a second phase too.
    bound = _bind_wy()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    items = facts.tcgen05.items
    exchanges = [(i.frame, i.segment) for i in items if i.kind == "exchange"]
    assert exchanges == [(1, 0), (1, 0), (1, 1), (1, 1), (-1, -1)]
    phases = regions.exchange_phases(program)
    (apow, t) = [dot for dot in program.dots if dot.loop == 1]
    assert {phases[regions.tile_key(program, o)] for o in (apow.a, apow.b)} == {0}
    assert {phases[regions.tile_key(program, o)] for o in (t.a, t.b)} == {1}
    assert len(phases) == 4
    resolved = _resolved_axes(program, bound, [64, 64, 64])
    layout = regions.region_layout(items, facts.loops, resolved, 2)
    assert layout.offsets[1:5] == (0, 16384, 0, 16384)
    assert layout.total == 65536
    assert regions.region_layout(items, facts.loops, resolved, 1).total == 49152
    # (The exchange schedule; ``auto`` leaves the A tiles out of the layout:
    # ``test_wy_reads_fp32_a_operands_from_tensor_memory``.)
    body = _kernel_body(
        _source(
            bound, _config(64, 64, 64, warps=4, stages=1, cute_mma_dag_exchange="smem")
        )
    )
    assert "alloc_smem(cutlass.Uint8, 49152, alignment=1024)" in body
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
    # Both phases' straight tiles are written at offset 0 in one iteration
    # (Apow for the squaring, then the squared Apow for the accumulate);
    # the MN-major B tiles (natural four-wide packets under the 32-byte-unit
    # swizzle) share offset 16384 the same way.
    loop1 = body[body.index("for md_i1 in") : body.index(_after_loop(body, "md_i1"))]
    assert loop1.count(f"{RT}.sts_v4_f32(md_s0 + 0 + md_row64") == 16
    assert loop1.count(f"{RT}.sts_v4_f32(md_s0 + 16384 + md_row64") == 16
    assert f"{RT}.sts_v4_f32(md_s0 + 32768" not in loop1
    # The w loop's widening pass: the four raw loads of a thread, the
    # barrier, then the packet stores (the raw tile lands on the fp32 tile).
    w_loop = _split_loop(_split_loop(body, "md_i2")[1], "md_i3")[0]
    loads = [m.start() for m in re.finditer(rf"{WARP_RT}\.lds_v4_b32\(", w_loop)]
    stores = [m.start() for m in re.finditer(rf"{RT}\.sts_v4_f32\(", w_loop)]
    barrier = w_loop.index("cute.arch.barrier()", loads[0])
    assert len(loads) == 4 and len(stores) == 8
    assert max(loads) < barrier < min(stores)
    assert f"{WARP_RT}.lds_v4_b32(md_s0 + 0 + md_st2 * 16384 + 0 +" in w_loop
    assert regions.exchange_phases(_match(_bind_dqkw(gated=True))) == {}
    bound = _bind_state_du_kda()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert [
        (i.frame, i.segment) for i in facts.tcgen05.items if i.kind == "exchange"
    ] == [
        (0, 0),
        (0, 0),
        (0, 1),
    ]


def test_a_derived_value_whose_reader_is_deferred_crosses_the_block() -> None:
    # d = s0 * x has no dot between it and its store, so it stayed in the
    # registers of its block and was recomputed where read; but xa = a * y
    # reads the pending batch's result a, so the block builder defers xa and,
    # in program order, every step behind it -- sv = s0 * z and the store of d
    # -- into the next block, where sv (which takes s0's slot: s0 dies there)
    # is written before d is recomputed from that slot (d came out as (s0 * z)
    # * x on the GPU).  A reader behind a step reading a result of the
    # segment's dots (or writing a slot the batch reads or produces)
    # crosses the block: d takes tensor-memory columns and is stored in
    # its own block.
    bound = _bind_probe_recompute()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    by_name = {step.node.name: step for step in program.derived}
    d, xa, sv = by_name["d"], by_name["xa"], by_name["sv"]
    assert regions.derived_crosses(program, d)
    assert regions.derived_crosses(program, sv) and regions.derived_crosses(program, xa)
    assert d.slot in facts.tcgen05.tmem_slots
    assert d.slot != sv.slot
    s0 = program.loops[0].carries[0].slot
    assert sv.slot == s0 and d.slot != s0
    sizes = [64, 128]
    body = _instrumented_body(bound, _config(*sizes, warps=4, stages=2))
    columns = _tmem_columns(body)
    assert columns[d.slot] != columns[sv.slot]
    _assert_tmem_hardware_order(bound, program, body, sizes)
    # d is stored to its columns before sv is (no recomputation).
    between = _split_loop(body, "md_i1")[0]
    between = between[between.rindex("md_rk0 = md_rk0 + 1") :]
    store_d = f"{P}.tcgen05_st('16x32bx2', {_tmem_ptr(columns[d.slot])}"
    store_sv = f"{P}.tcgen05_st('16x32bx2', {_tmem_ptr(columns[sv.slot])}"
    assert between.index(store_d) < between.index(store_sv)


def test_a_carry_read_by_epilogue_work_only_lives_in_registers() -> None:
    # dqkw's dW = dW - dot(dvni, S) (both decay modes) and bwd_o_kda's dA = dA
    # + dot(dob, vb) are carries no dot reads or writes (their readers are the
    # derived value, a store and -- for dA -- the where behind the loop), so
    # the round trip through tensor memory per iteration (tcgen05.ld, the
    # subtraction, tcgen05.st, two waits) buys nothing: the carry lives in the
    # epilogue warps' registers (``register_carries``;
    # ``md_rc{slot}_{chunk}_{j}`` scalars defined at the kernel's start, seeded
    # in the carry init, rewritten by the derived value, read by the store),
    # its slot takes no tensor-memory columns and the render never loads or
    # stores it.  A carry a dot accumulates (wy's kk, state_du_kda's dS) or
    # reads as an operand, or one carried by two loops, stays in tensor memory.
    # The carry's row is live throughout its loop, so a config where another
    # derived value of the loop would overrun the register budget with it keeps
    # the carry in tensor memory (``resident_slots``): the earlier render.
    for binder, slots in (
        (_bind_dqkw, (1,)),
        (lambda: _bind_dqkw(gated=True), (1,)),
        (_bind_bwd_o_kda, (0,)),
        (_bind_wy, ()),
        (_bind_wy_dl, ()),
        (_bind_dk, ()),
        (_bind_state_du_kda, ()),
    ):
        bound = binder()
        program = _match(bound)
        assert regions.register_carries(program) == slots
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        assert [c.slot for c in facts.tcgen05.register_carries] == list(slots)
        assert all(slot in facts.tcgen05.tmem_slots for slot in slots)
    facts = _bind_dqkw().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    resolved = _resolved_axes(_match(_bind_dqkw()), _bind_dqkw(), [64, 64, 64])
    assert tc.resident_slots(facts.tcgen05, resolved) == (1,)
    body = _kernel_body(_source(_bind_dqkw(), _config(64, 64, 64, warps=4, stages=2)))
    # dW's 32 scalars (a 64-row fragment: 16x32bx2, half the 64 columns per
    # thread), defined ahead of the loops; slot 1's pointer is defined (every
    # slot gets one) but never used.
    assert len(set(re.findall(r"md_rc1_\d+_\d+", body))) == 32
    assert body.index("md_rc1_0_0 = cutlass.Float32(0.0)") < body.index("for md_i")
    assert body.count("md_acc1") == 1
    assert regions.region_tmem_columns(facts, resolved) == 192
    # The store behind the inner loop reads the scalars.
    after = _after_loop(body, "md_i2")
    assert re.search(r"sts_v4_f32\(md_srow[^\n]*md_rc1_0_0, md_rc1_0_1", after)
    # The probe: acc (loop 0) is the register carry; t (loop 1, a dot's
    # accumulator) is seeded from acc's scalars into its own columns; the
    # derived value p * x of loop 0 counts acc's row in its register budget.
    bound = _bind_probe_register_carry()
    program = _match(bound)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    (acc,) = program.loops[0].carries
    (t,) = program.loops[1].carries
    assert regions.register_carries(program) == (acc.slot,)
    assert t.slot != acc.slot and t.slot in facts.tcgen05.tmem_slots
    assert t.init_frag is not None
    by_name = {step.node.name: step for step in program.derived}
    px = [step for step in program.derived if step.loop == 0 and step.slot != acc.slot]
    assert len(px) == 1
    # (Every row here is a C-column row: the budget tuples count rows.)
    # p * x's live set with acc's row: three rows, 192 columns at C = 64,
    # within the budget, so acc is resident.
    (carry_facts,) = facts.tcgen05.register_carries
    assert carry_facts.slot == acc.slot
    assert len(carry_facts.live) == 1 and len(carry_facts.live[0]) == 3
    assert program.resolve(acc.output).name in by_name
    sizes = [64, 64]
    assert tc.resident_slots(facts.tcgen05, _resolved_axes(program, bound, sizes))
    body = _instrumented_body(bound, _config(*sizes, warps=4, stages=2))
    _assert_tmem_hardware_order(bound, program, body, sizes)
    assert _version_errors(bound, _config(*sizes, warps=4, stages=2)) == []
    before1 = _split_loop(body, "md_i1")[0]
    seed = before1[before1.rindex("md_rk0 = md_rk0 + 1") :]
    # t's seed: acc's scalars into a row array, stored to t's columns.
    _assert_in_order(seed, [f"] = md_rc{acc.slot}_0_0", f"{P}.tcgen05_st("])
    assert not re.search(rf"{_TMEM_MARK} = .(ld|st) {acc.slot} ", body)
    for config in _random_tcgen05_configs(bound, "register_carry", 4):
        try:
            errors = _version_errors(bound, config)
        except (InvalidConfig, BackendUnsupported):
            continue
        assert errors == [], (config.config["block_sizes"], errors[:3])
    # The budget probe: T = T + Apow * An is a register-carry candidate, but
    # Apow * An (Apow, An, the product and T's row: four 64-column rows)
    # overruns the budget at the fixed C = 64, so T keeps its columns at every
    # config -- the render has no scalars, stores T, and the config stays legal
    # as before.
    bound = _bind_probe_register_carry_budget()
    program = _match(bound)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    (t_slot,) = regions.register_carries(program)
    (carry_facts,) = facts.tcgen05.register_carries
    assert carry_facts.slot == t_slot and len(carry_facts.live) == 1
    assert len(carry_facts.live[0]) == 4
    for sizes in ([64], [32]):
        resolved = _resolved_axes(program, bound, sizes)
        assert tc.resident_slots(facts.tcgen05, resolved) == ()
        assert dag.mma_dag_config_reason(facts, {1: sizes[0]}, 4, 2, "tcgen05") is None
    body = _instrumented_body(bound, _config(64, warps=4, stages=2))
    assert "md_rc" not in body
    assert re.search(rf"{_TMEM_MARK} = .st {t_slot} ", body)
    _assert_tmem_hardware_order(bound, program, body, [64])
    assert _version_errors(bound, _config(64, warps=4, stages=2)) == []


def test_the_checker_sees_a_value_recomputed_from_a_rewritten_slot() -> None:
    # The value marks: with ``derived_crosses`` cut back to its old rule
    # (a reader behind a dot), probe_recompute's d stays in registers and
    # is recomputed in the deferred block from s0's slot, which sv (same
    # slot) has rewritten -- the column owners agree (one logical slot), the
    # values do not.  The exact placement rule keeps d in tensor memory
    # and the render is clean.
    original = regions.derived_crosses

    def behind_a_dot(program: dag.MmaDagProgram, derived: dag.Derived) -> bool:
        if derived.node.name != "d":
            return original(program, derived)
        return False

    def recomputing_blocks(
        self: regions.Tcgen05RegionMmaDagEmitter, steps: Sequence[dag.Step]
    ) -> list[regions.Block]:
        # The pre-fix block builder: a register-only value is recomputed
        # in every block that reads it, whatever its inputs (the current one
        # asserts that such a value has no fragment inputs).
        program = self.program
        blocks: list[regions.Block] = []
        register_only: dict[int, dag.Derived] = {}
        for work, dots in regions.region_block_steps(program, steps):
            placed: list[dag.Step] = []
            for step in work:
                reads: set[int] = set()
                if isinstance(step, dag.Derived):
                    reads = {program.frag_slots[frag] for frag in step.frags}
                elif (
                    isinstance(step, (dag.Store, dag.Reduce)) and step.frag is not None
                ):
                    reads = {program.frag_slots[step.frag]}
                for slot in sorted(reads):
                    source = register_only.get(slot)
                    if source is not None and source not in placed:
                        placed.append(source)
                placed.append(step)
                if (
                    isinstance(step, dag.Derived)
                    and step.slot not in self.tc.tmem_slots
                ):
                    register_only[step.slot] = step
            blocks.append((placed, dots))
        return blocks

    needs_tmem = regions.Tcgen05RegionMmaDagEmitter.derived_needs_tmem

    def stored_operands(
        self: regions.Tcgen05RegionMmaDagEmitter, step: dag.Derived
    ) -> bool:
        # ... and the rule of that time for a derived value a dot reads:
        # into its slot, also where its own block exchanges it from the
        # registers (sv takes over the carry's slot; unstored, the carry
        # stays readable there and the recomputation is right by accident).
        if any(
            operand.frag is step.node
            for dot in self.program.dots
            for operand in (dot.a, dot.b)
        ):
            return step.slot in self.tc.tmem_slots
        return needs_tmem(self, step)

    with (
        patch.object(regions, "derived_crosses", behind_a_dot),
        patch.object(
            regions.Tcgen05RegionMmaDagEmitter, "region_blocks", recomputing_blocks
        ),
        patch.object(
            regions.Tcgen05RegionMmaDagEmitter, "derived_needs_tmem", stored_operands
        ),
    ):
        bound = _bind_probe_recompute()
        program = _match(bound)
        (d,) = [step for step in program.derived if step.node.name == "d"]
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        assert d.slot not in facts.tcgen05.tmem_slots
        sizes = [64, 128]
        body = _instrumented_body(bound, _config(*sizes, warps=4, stages=2))
    hazards = _tmem_hazards(body, _slot_spans(body, bound, program, sizes))
    assert any("the read of slot" in h and "wants value" in h for h in hazards), hazards


def test_tma_store_groups_finish_reading_before_a_loop_and_a_buffers_reuse() -> None:
    # Latent races of the TMA drains: (a) a root store flushed behind a
    # segment's last batch, then a loop whose prologue TMA lands on the root
    # staging buffer -- the pre-loop wait used to be emitted only while drains
    # were pending; now every loop entry of a plan with TMA stores waits for
    # the store groups' reads (and a barrier); (b) a dot-less loop with a
    # TMA-drained body store has no commit to wait behind, so its iteration
    # lets all but the previous group finish (wait_group(1, read)) and syncs
    # before the stage-in that reuses the buffer of two iterations ago.
    bound = _bind_probe_drainrace()
    body = _kernel_body(_source(bound, _config(64, 64, warps=4, stages=2)))
    before, loop1 = _split_loop(body, "md_i1")
    segment = before[before.rindex("md_rk0 = md_rk0 + 1") :]
    # The segment's last batch commits, its drain goes out by TMA behind
    # the commit, and -- although no drain is pending any more -- the loop
    # entry waits for the group's reads and syncs ahead of its prologue.
    _assert_in_order(
        segment,
        [
            f"{P}.tcgen05_commit(md_cb",
            f"{P}.cp_async_bulk_tensor_global_shared_cta(",
            f"{P}.cp_async_bulk_commit_group()",
            f"{P}.cp_async_bulk_wait_group(0, read=True)",
            "cute.arch.barrier()",
        ],
    )
    issue = segment.index(f"{P}.cp_async_bulk_tensor_global_shared_cta(")
    tail = segment[issue:]
    # The wait is the last thing before the loop's prologue issue.
    prologue = tail.index(f"{P}.mbarrier_arrive_expect_tx(md_full1")
    assert tail.rindex(f"{P}.cp_async_bulk_wait_group(0, read=True)") < prologue
    assert tail[:prologue].count("cute.arch.barrier()") >= 1
    assert tail.rindex("cute.arch.barrier()", 0, prologue) > tail.rindex(
        f"{P}.cp_async_bulk_wait_group(0, read=True)", 0, prologue
    )
    bound = _bind_probe_dotless_store()
    body = _kernel_body(_source(bound, _config(64, 64, warps=4, stages=2)))
    loop1 = body[body.index("for md_i1 in") : body.index(_after_loop(body, "md_i1"))]
    assert f"{P}.tcgen05_commit(md_cb" not in loop1
    _assert_in_order(
        loop1,
        [
            f"{P}.cp_async_bulk_wait_group(1, read=True)",
            "cute.arch.barrier()",
            f"{WARP_RT}.sts_v4_b32(",
            "cute.arch.barrier()",
            f"{P}.cp_async_bulk_tensor_global_shared_cta(",
            f"{P}.cp_async_bulk_commit_group()",
        ],
    )
    assert loop1.count(f"{P}.cp_async_bulk_wait_group(1, read=True)") == 1
    assert loop1.index(f"{P}.cp_async_bulk_wait_group(1, read=True)") < loop1.index(
        f"{WARP_RT}.sts_v4_b32("
    )


def test_region_seeds_skip_the_eight_warp_twin_of_an_unchanged_render() -> None:
    # Only the per-packet work (operand passes, packet drains of staging
    # tiles whose rows are not one swizzle atom) spreads over every warp;
    # a config without it renders the same body at four and eight warps,
    # so its eight-warp seed is a duplicate: state_du_kda's [16] tiles are
    # TMA-direct with TMA-drained 64-byte rows, wy's widen passes make the
    # warp count matter.
    facts = _bind_state_du_kda().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.pass_tiles == 0
    assert not tc.region_warps_matter(facts, {0: 1, 1: 16})
    seeds = _first_tcgen05_seeds(_bind_state_du_kda(), 6)
    assert ([16], 8, 2) not in seeds and ([16], 4, 2) in seeds
    facts = _bind_wy().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.pass_tiles == 2
    assert tc.region_warps_matter(facts, {0: 1, 2: 128, 4: 32, 5: 32})
    assert ([128, 32, 32], 8, 2) in _first_tcgen05_seeds(_bind_wy(), 2)


# (The value-version checker's sweep over every region binder -- its first
# two tensor-memory seeds and four random legal configs -- rides the renders
# of test_region_programs_pass_the_tensor_memory_checks_at_their_seeds and
# test_region_programs_pass_the_tensor_memory_checks_at_random_configs.)


def test_the_value_version_checker_sees_the_recompute() -> None:
    # Independence from the rules: probe_recompute with the old rule and the
    # old recomputing block builder (as in the column checker's mutation
    # test) -- d's recomputation reads s0's slot, which holds sv by then;
    # the current rules render it clean.
    original = regions.derived_crosses

    def behind_a_dot(program: dag.MmaDagProgram, derived: dag.Derived) -> bool:
        if derived.node.name != "d":
            return original(program, derived)
        return False

    def recomputing_blocks(
        self: regions.Tcgen05RegionMmaDagEmitter, steps: Sequence[dag.Step]
    ) -> list[regions.Block]:
        program = self.program
        blocks: list[regions.Block] = []
        register_only: dict[int, dag.Derived] = {}
        for work, dots in regions.region_block_steps(program, steps):
            placed: list[dag.Step] = []
            for step in work:
                reads: set[int] = set()
                if isinstance(step, dag.Derived):
                    reads = {program.frag_slots[frag] for frag in step.frags}
                elif (
                    isinstance(step, (dag.Store, dag.Reduce)) and step.frag is not None
                ):
                    reads = {program.frag_slots[step.frag]}
                for slot in sorted(reads):
                    source = register_only.get(slot)
                    if source is not None and source not in placed:
                        placed.append(source)
                placed.append(step)
                if (
                    isinstance(step, dag.Derived)
                    and step.slot not in self.tc.tmem_slots
                ):
                    register_only[step.slot] = step
            blocks.append((placed, dots))
        return blocks

    with (
        patch.object(regions, "derived_crosses", behind_a_dot),
        patch.object(
            regions.Tcgen05RegionMmaDagEmitter, "region_blocks", recomputing_blocks
        ),
    ):
        bound = _bind_probe_recompute()
        errors = _version_errors(bound, _config(64, 128, warps=4, stages=2))
    assert any(
        "derived d input" in error and "holds sv" in error for error in errors
    ), errors
    assert (
        _version_errors(_bind_probe_recompute(), _config(64, 128, warps=4, stages=2))
        == []
    )


def test_stores_of_a_loop_with_nested_loops_stage_through_one_buffer() -> None:
    # A store in a loop with nested loops stages once per outer iteration with
    # a whole inner loop between the drain and the next stage-in, so one buffer
    # serves (``staging_copies``); a store in an innermost loop keeps its two
    # (the next iteration stages in while this one's TMA store reads).  Gated
    # dqkw's dW / dq / dk_as (loop 1, nesting the tile_dv loop): 40 -> 20 KB of
    # staging at [128, 32, 32, 64, 128] s3 (108544 -> 100352 B: loops 0 and 3
    # set the extent at three stages), which lets [128, 64, 32, 64, 128] s2 fit
    # two CTAs per SM and lead the seeds.  Ahead of a block staging a
    # single-buffered, TMA-drained store the store thread waits for its groups'
    # reads and the CTA syncs; wy_dL's innermost-loop stores are unchanged.
    bound = _bind_dqkw(gated=True)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    staging = [item for item in facts.tcgen05.items if item.kind == "staging"]
    assert [(item.frame, item.copies) for item in staging] == [(1, 1), (1, 1), (1, 1)]
    assert [regions.staging_copies(program, store) for store in program.stores] == [
        1,
        1,
        1,
    ]
    assert not program.loops[1].innermost
    resolved = _resolved_axes(program, bound, [128, 32, 32, 64, 128])
    assert (
        regions.region_layout(facts.tcgen05.items, facts.loops, resolved, 3).total
        == 100352
    )
    body = _kernel_body(
        _source(bound, _config(128, 32, 32, 64, 128, warps=4, stages=3))
    )
    assert "alloc_smem(cutlass.Uint8, 100352, alignment=1024)" in body
    # No staging address flips with the parity any more.
    assert "md_pt1 * " not in body and "(md_pt1) * " not in body
    # The dq store (bf16 [64, 32]: a 64-byte row, TMA-drained) stages in
    # behind the store thread's read wait and a barrier.
    loop1 = body[body.index("for md_i1 in") : body.index(_after_loop(body, "md_i1"))]
    stage = loop1.index(f"{WARP_RT}.sts_v4_b32(md_srow")
    block = loop1[:stage]
    wait = block.rindex(f"{P}.cp_async_bulk_wait_group(0, read=True)")
    assert block.rindex("cute.arch.barrier()") > wait
    assert block.rindex("if md_epi:") > block.rindex("cute.arch.barrier()")
    for gated in (False, True):
        bound = _bind_wy_dl(gated=gated)
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        program = _match(bound)
        assert [
            regions.staging_copies(program, store)
            for store in program.stores
            if store.loop >= 0
        ] == [2, 2]


# --------------------------------------------------------------------------
# A full-slice GEMM with a row epilogue: addmm dots, keepdim reductions read
# by fragment chains, and the thread-block cluster split of the ``:`` axis
# --------------------------------------------------------------------------


def _matmul_layernorm(
    x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        mean = acc.sum(dim=-1, keepdim=True) / n
        centered = acc - mean
        var = (centered * centered).sum(dim=-1, keepdim=True) / n
        normalized = centered * torch.rsqrt(var + 1e-5)
        out[tile_m, :] = (
            normalized * weight[:].to(torch.float32) + bias[:].to(torch.float32)
        ).to(out.dtype)
    return out


def _mln_args(
    m: int,
    k: int,
    n: int,
    dtype: torch.dtype = torch.float16,
    y: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """The inputs of ``_matmul_layernorm`` (``y``: another B operand)."""
    return (
        torch.empty((m, k), dtype=dtype, device=CPU_DEVICE),
        torch.empty((k, n), dtype=dtype, device=CPU_DEVICE) if y is None else y,
        torch.empty((n,), dtype=dtype, device=CPU_DEVICE),
        torch.empty((n,), dtype=dtype, device=CPU_DEVICE),
    )


def _bind_mln(
    m: int, k: int, n: int, dtype: torch.dtype = torch.float16
) -> BoundKernel:
    return _bind_fn(_matmul_layernorm, _mln_args(m, k, n, dtype))


def _matmul_layernorm_guarded(
    x: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    live: torch.Tensor,
) -> torch.Tensor:
    """``_matmul_layernorm`` under a root guard (``MmaDagProgram.guard``):
    the kernel's body, the fixup round's barriers with it, is a branch."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        if live[0] > 0:
            acc = hl.zeros([tile_m, n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
            mean = acc.sum(dim=-1, keepdim=True) / n
            centered = acc - mean
            var = (centered * centered).sum(dim=-1, keepdim=True) / n
            normalized = centered * torch.rsqrt(var + 1e-5)
            out[tile_m, :] = (
                normalized * weight[:].to(torch.float32) + bias[:].to(torch.float32)
            ).to(out.dtype)
    return out


def _mln_config(bm: int, bk: int, stages: int, cluster: int) -> helion.Config:
    return _config(bm, bk, warps=4, stages=stages, cute_mma_dag_cluster=cluster)


def test_full_slice_gemm_row_epilogue_is_matched() -> None:
    bound = _bind_mln(2048, 2048, 2048)
    program = _program(bound)
    (dot,) = program.dots
    assert dot.node.target is torch.ops.aten.addmm.default
    assert dot.acc is not None and dot.acc_slot == dot.slot == 0
    assert dot.b.trans and dot.b.cols.kind == dag.AXIS_RDIM
    assert [r.orient for r in program.reduces] == ["rows", "rows"]
    assert len(program.vec_ops) == 4 and len(program.stores) == 1
    (store,) = program.stores
    # The variance's value and the store's value read the row vectors
    # (``check_vecs``: a vector of the program beside a fragment value, read
    # at the element's row by either emitter).
    mean, rsqrt = program.reduces[0].node, program.vec_ops[-1].node
    assert {mean, rsqrt} <= set(program.vec_leaves)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None
    assert facts.tcgen05 is not None and facts.tcgen05.regions
    assert facts.axes[facts.split_axis].kind == dag.AXIS_RDIM
    assert facts.axes[facts.split_axis].extent == 2048
    # The warp mode reads the row vectors at the fragment's rows, but the
    # 2048-column fragment exceeds its register budget.
    reason = dag.mma_dag_config_reason(facts, {0: 64, 1: 64}, 4, 4, dag.MMA_DAG_WARP)
    assert reason is not None and "registers per thread" in reason


def _row_sum_in_the_k_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        total = hl.zeros([tile_m, 1], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
            total = total + acc.sum(dim=-1, keepdim=True)
        out[tile_m, :] = (acc - total / n).to(out.dtype)
    return out


def _row_moments_in_the_k_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # The mean and the centered second moment of the accumulator's rows in
    # every K step: the pair one exchange round carries behind a loop.
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        total = hl.zeros([tile_m, 1], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
            mean = acc.sum(dim=-1, keepdim=True) / n
            centered = acc - mean
            total = total + (centered * centered).sum(dim=-1, keepdim=True)
        out[tile_m, :] = (acc - total / n).to(out.dtype)
    return out


def _row_sum_in_a_bounded_loop(
    x: torch.Tensor, y: torch.Tensor, bounds: torch.Tensor
) -> torch.Tensor:
    # The loop's trip count is ``bounds[1] - bounds[0]``: the launch's own.
    m = x.size(0)
    n = hl.specialize(y.size(1))
    hl.specialize(x.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        start = bounds[0]
        stop = bounds[1]
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        total = hl.zeros([tile_m, 1], dtype=torch.float32)
        for _step in hl.grid(start, stop):
            acc = hl.dot(x[tile_m, :], y[:, :], acc=acc)
            total = total + acc.sum(dim=-1, keepdim=True)
        out[tile_m, :] = (acc - total / n).to(out.dtype)
    return out


def _k_loop_row_stat_reference(
    x: torch.Tensor, y: torch.Tensor, bk: int, *, moments: bool = False
) -> torch.Tensor:
    """``_row_sum_in_the_k_loop`` (``moments``:
    ``_row_moments_in_the_k_loop``) in fp32."""
    n = y.shape[1]
    acc = torch.zeros((x.shape[0], n), device=x.device)
    total = torch.zeros((x.shape[0], 1), device=x.device)
    for start in range(0, x.shape[1], bk):
        acc = acc + x[:, start : start + bk].float() @ y[start : start + bk].float()
        if moments:
            centered = acc - acc.sum(dim=-1, keepdim=True) / n
            total = total + (centered * centered).sum(dim=-1, keepdim=True)
        else:
            total = total + acc.sum(dim=-1, keepdim=True)
    return acc - total / n


def test_a_cluster_round_inside_a_loop_counts_itself() -> None:
    # A row reduction along the split axis inside the K loop: its exchange
    # round runs once per iteration. Numbered by its place in the program,
    # the round took the same buffer half and waited for the same phase of
    # the same barrier in every iteration: a phase the barrier completed an
    # iteration ago, so every CTA read the half ahead of its peers' partials
    # of this iteration. The rounds of such a program are numbered as they
    # run: the half, the barrier and its phase follow the CTA's count.
    args = (
        torch.empty((512, 512), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((512, 2048), dtype=torch.float16, device=CPU_DEVICE),
    )
    bound = _bind_fn(_row_sum_in_the_k_loop, args)
    # (the split over a cluster is this kernel's default)
    default = bound.config_spec.default_config().config
    assert default["cute_mma_dag_split"] == "cluster"
    assert default["cute_mma_dag_cluster"] == 8
    config = _config(
        64, 64, warps=4, stages=2, cute_mma_dag_cluster=8, cute_mma_dag_split="cluster"
    )
    body = _kernel_body(_source(bound, config))
    _assert_in_order(
        body,
        [
            "md_cxi = cutlass.Int32(0)",
            "for md_i in cutlass.range(",
            "md_cxh = md_cxi & 1",
            # (a half: 8 CTAs of 64 rows)
            "md_cx = md_s0 + 81920 + 2048 + md_cxh * 2048",
            "md_cxb = md_clb + md_cxh",
            "md_cxr = md_clb_addr + md_cxh * 8",
            f"{P}.mbarrier_arrive_expect_tx(md_cxb, 2048)",
            # (the lanes that push nothing have read the half's last round)
            "cute.arch.sync_warp()",
            f"{RT}.st_async_remote_f32(md_cx + (md_crank * 64 + md_row64) * 4, md_cxr, 0, ",
            f"{RT}.mbar_wait_cluster(md_cxb, md_cxi >> 1 & 1)",
            "md_cxi = md_cxi + 1",
            f"{WARP_RT}.lds_f32(md_cx + (0 + md_row64) * 4)",
        ],
    )
    assert body.count("md_cxi = md_cxi + 1") == 1
    # The mean and second moment behind a loop travel as one round that
    # takes both halves (matmul + layer norm, below); inside a loop they are
    # two rounds an iteration, each on the half of its count.
    pair = _kernel_body(_source(_bind_fn(_row_moments_in_the_k_loop, args), config))
    assert pair.count(f"{RT}.mbar_wait_cluster(md_cxb") == 2
    assert pair.count("md_cxi = md_cxi + 1") == 2
    # A program whose rounds do not repeat numbers them by their place.
    plain = _kernel_body(_source(_bind_mln(512, 512, 2048), config))
    assert "md_cxi" not in plain and "md_cxh" not in plain
    assert "md_cx_1 = md_s0 + 81920 + 2048 + 2048" in plain
    assert plain.count(f"{RT}.mbar_wait_cluster(md_cxb, 0)") == 1
    # A round behind the loop goes on with the count its rounds left.
    behind = _kernel_body(
        _source(
            _bind_fn(
                _row_sum_in_a_second_k_loop,
                (
                    *args,
                    torch.empty((512, 2048), dtype=torch.float16, device=CPU_DEVICE),
                ),
            ),
            _config(
                64,
                64,
                64,
                warps=4,
                stages=2,
                cute_mma_dag_cluster=8,
                cute_mma_dag_split="cluster",
            ),
        )
    )
    assert behind.count("md_cxi = cutlass.Int32(0)") == 1
    assert behind.count("md_cxi & 1") == 2
    assert behind.count("md_cxi = md_cxi + 1") == 2


@dataclasses.dataclass
class _ExchangeSlot:
    rows: int


@dataclasses.dataclass
class _ExchangeReduce:
    frag: str
    loop: int


@dataclasses.dataclass
class _ExchangePlan:
    cluster: int


@dataclasses.dataclass
class _ExchangeProgram:
    frag_slots: dict[str, int]


class _TwoHeightExchange:
    """What ``emit_cluster_exchange`` reads of its emitter, over two fragment
    slots of 128 and 64 rows that are both reduced along the split axis."""

    cluster_reduces = True
    # (The row layout: the split epilogue's rows meet in the fixup round.)
    split = False
    cluster_rounds_counted = regions.Tcgen05RegionMmaDagEmitter.cluster_rounds_counted
    cluster_exchange_rows = regions.Tcgen05RegionMmaDagEmitter.cluster_exchange_rows

    def __init__(self, looped: bool) -> None:
        loop = 0 if looped else -1
        self.plan = _ExchangePlan(8)
        self.program = _ExchangeProgram({"tall": 0, "short": 1})
        self.split_reduces = [
            _ExchangeReduce("tall", loop),
            _ExchangeReduce("short", loop),
        ]
        self.cluster_round = 0
        self.lines: list[str] = []
        self.names: collections.Counter[str] = collections.Counter()

    def slot(self, index: int) -> _ExchangeSlot:
        return _ExchangeSlot((128, 64)[index])

    def row_var(self, index: int) -> str:
        return ("md_row128", "md_row64")[index]

    def half_rows(self, index: int) -> bool:
        return index == 1

    def cluster_exchange_base(self) -> str:
        return "md_cxbase"

    def emit(self, line: str) -> None:
        self.lines.append(line)

    def bind(self, prefix: str, expr: str) -> str:
        count = self.names[prefix]
        self.names[prefix] += 1
        name = f"{prefix}_{count}" if count else prefix
        self.emit(f"{name} = {expr}")
        return name

    @contextlib.contextmanager
    def nest(self, header: str) -> Iterator[None]:
        self.emit(header)
        yield

    @contextlib.contextmanager
    def block(self, header: str | None) -> Iterator[None]:
        if header is not None:
            self.emit(header)
        yield


@pytest.mark.parametrize("looped", (False, True))
def test_cluster_rounds_of_two_heights_keep_their_halves_apart(looped: bool) -> None:
    # A round's half was sized by its own fragment: after a 128-row round in
    # the first half, a 64-row round's second half began at byte 2048 of the
    # exchange, inside the rows the first round holds while a peer may
    # still read them. Every round's halves are the tallest reduced
    # fragment's. No program is known that reduces fragments of two heights
    # along the split axis, so this drives the round's emitter over the
    # surface it reads; each round still counts and indexes by its own rows.
    stub = _TwoHeightExchange(looped)
    emitter = cast("regions.Tcgen05RegionMmaDagEmitter", stub)
    regions.Tcgen05RegionMmaDagEmitter.emit_cluster_exchange(emitter, ["md_tall"], 0)
    regions.Tcgen05RegionMmaDagEmitter.emit_cluster_exchange(emitter, ["md_short"], 1)
    lines = stub.lines
    if looped:
        # (8 CTAs x 128 rows x 4 bytes a half, taken by the count)
        assert "md_cx = md_cxbase + md_cxh * 4096" in lines
        assert "md_cx_1 = md_cxbase + md_cxh_1 * 4096" in lines
    else:
        assert "md_cx = md_cxbase + 0" in lines
        assert "md_cx_1 = md_cxbase + 4096" in lines
    assert f"{P}.mbarrier_arrive_expect_tx(md_cxb, 4096)" in lines
    assert f"{P}.mbarrier_arrive_expect_tx(md_cxb_1, 2048)" in lines
    pushes = [line for line in lines if line.startswith(f"{RT}.st_async_remote_f32(")]
    assert len(pushes) == 16
    assert pushes[0].startswith(
        f"{RT}.st_async_remote_f32(md_cx + (md_crank * 128 + md_row128) * 4, "
    )
    assert pushes[8].startswith(
        f"{RT}.st_async_remote_f32(md_cx_1 + (md_crank * 64 + md_row64) * 4, "
    )


def test_a_static_round_takes_the_warp_barrier_where_a_round_may_follow() -> None:
    # The lanes 16-31 of a 64-row fragment read every round's half and push
    # nothing.  A peer pushes round r + 1 into the half of round r - 1 once
    # its wait for round r passes, which takes this CTA's round-r pushes of
    # the lanes 0-15 alone: the warp barrier stands ahead of the pushes of
    # every round but the first, behind the reads of the round before.  It
    # first stood at the third round, which left the first round's half
    # open to the peers' third.  (No program is known with three such
    # rounds outside a loop: the round's emitter over its stand-in.)
    stub = _TwoHeightExchange(False)
    emitter = cast("regions.Tcgen05RegionMmaDagEmitter", stub)
    for partial in ("md_a", "md_b", "md_c"):
        regions.Tcgen05RegionMmaDagEmitter.emit_cluster_exchange(emitter, [partial], 1)
    lines = stub.lines
    starts = [
        index
        for index, line in enumerate(lines)
        if line.startswith(f"{P}.mbarrier_arrive_expect_tx(")
    ]
    assert len(starts) == 3
    first, second, third = (
        lines[start:end]
        for start, end in zip(starts, [*starts[1:], len(lines)], strict=True)
    )
    assert "cute.arch.sync_warp()" not in first
    for later in (second, third):
        push = next(
            index
            for index, line in enumerate(later)
            if line.startswith(f"{RT}.st_async_remote_f32(")
        )
        assert later.index("cute.arch.sync_warp()") < push


def test_cluster_split_knob_seeds_and_normalization() -> None:
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    assert spec.cute_mma_dag_cluster is not None
    assert spec.cute_mma_dag_cluster.choices == (1, 2, 4, 8, 16)
    assert spec.cute_mma_dag_split is not None
    assert spec.cute_mma_dag_split.choices == ("cluster", "fixup", "pair")
    # The warp mode is a choice (a fragment chain may read a row vector on
    # either emitter) but no sample: the 2048-column fragment exceeds its
    # register budget at every tiling.
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
    # The search samples the tensor-memory mode alone: the SIMT fallback's
    # lane-restore pass declines most tilings of the full-row epilogue, and
    # no warp tile of the seed ladder holds the 2048-column fragment.
    assert spec.cute_mma_dag.search_choices == ("tcgen05",)
    assert spec.cute_mma_dag.random() == "tcgen05"
    facts = spec.cute_mma_dag_facts
    assert facts is not None and dag.fixup_admitted(facts)
    # Without the split the 2048-column fragment exceeds a tcgen05 tile.
    sizes: dict[int, object] = {0: 128, 1: 64}
    assert dag.apply_mma_dag_cluster(facts, sizes, 1) is None
    reason = dag.mma_dag_config_reason(facts, sizes, 4, 4, dag.MMA_DAG_TCGEN05)
    assert reason is not None and "up to 256" in reason
    assert dag.apply_mma_dag_cluster(facts, sizes, 8) is None
    assert sizes[2] == 256 and facts.cluster_of(sizes) == 8
    assert dag.mma_dag_config_reason(facts, sizes, 4, 4, dag.MMA_DAG_TCGEN05) is None
    # Sixteen CTAs exceed a portable cluster: the fixup grid splits that wide.
    bad = dag.apply_mma_dag_cluster(facts, dict(sizes), 16)
    assert bad is not None and "portable thread-block cluster" in bad
    wide = dict(sizes)
    assert dag.apply_mma_dag_cluster(facts, wide, 16, "fixup") is None
    assert wide[2] == 128 and facts.cluster_of(wide) == 16
    bad = dag.apply_mma_dag_cluster(facts, dict(sizes), 32, "fixup")
    assert bad is not None and "must be one of" in bad
    # Every seed and the promoted default slice the axis (eight CTAs, or the
    # fixup grid's tiles) and launch as programmatic dependents; the cluster
    # form leads, its fixup twin follows.
    default = spec.default_config().config
    assert default["cute_mma_dag"] == "tcgen05" and default["cute_mma_dag_cluster"] == 8
    assert default["cute_mma_dag_split"] == "cluster"
    assert default["cute_pdl"] is True
    tensor_memory = [
        c.config
        for c in spec.compiler_seed_configs
        if c.config.get("cute_mma_dag") == "tcgen05"
    ]
    assert tensor_memory and all(c["cute_mma_dag_cluster"] > 1 for c in tensor_memory)
    assert all(c["cute_pdl"] is True for c in tensor_memory)
    assert [c["cute_mma_dag_split"] for c in tensor_memory[:2]] == ["cluster", "fixup"]
    assert (
        tensor_memory[0]["cute_mma_dag_cluster"]
        == tensor_memory[1]["cute_mma_dag_cluster"]
        == 8
    )
    assert {c["cute_mma_dag_split"] for c in tensor_memory} == {
        "cluster",
        "fixup",
        "pair",
    }
    assert all(
        c["cute_mma_dag_cluster"] <= 8 or c["cute_mma_dag_split"] == "fixup"
        for c in tensor_memory
    )
    assert not any(
        c.config.get("cute_mma_dag") == "warp" for c in spec.compiler_seed_configs
    )
    with bound.env:
        # A cluster too small for the axis is repaired to one that fits.
        repaired = dict(_mln_config(64, 64, 2, 2).config)
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired["cute_mma_dag"] == "tcgen05"
        assert repaired["cute_mma_dag_cluster"] == 8
        with pytest.raises(InvalidConfig, match="up to 256"):
            spec.normalize(dict(_mln_config(64, 64, 2, 2).config))
        with pytest.raises(InvalidConfig, match="needs the tcgen05 mode"):
            # The warp mode runs one CTA per root tile: no split of the axis.
            spec.normalize({**_mln_config(64, 64, 2, 8).config, "cute_mma_dag": "warp"})
        with pytest.raises(InvalidConfig, match="portable cluster"):
            spec.normalize(dict(_mln_config(64, 64, 2, 16).config))
        # A sixteen-way split is repaired to the fixup grid, not narrowed.
        wide16 = dict(_mln_config(64, 64, 2, 16).config)
        spec.normalize(wide16, _fix_invalid=True)
        assert wide16["cute_mma_dag_cluster"] == 16
        assert wide16["cute_mma_dag_split"] == "fixup"
        spec.normalize(
            {**_mln_config(64, 64, 2, 16).config, "cute_mma_dag_split": "fixup"}
        )
        with pytest.raises(InvalidConfig, match="must be one of"):
            spec.normalize(
                {**_mln_config(64, 64, 2, 8).config, "cute_mma_dag_split": "grid"}
            )
        off = {
            "block_sizes": [64, 64],
            "cute_mma_dag": "off",
            "cute_mma_dag_cluster": 8,
            "cute_mma_dag_split": "fixup",
        }
        spec.normalize(off, _fix_invalid=True)
        assert off["cute_mma_dag"] == "off" and off["cute_mma_dag_cluster"] == 1
        assert off["cute_mma_dag_split"] == "cluster"


def test_cluster_split_codegen() -> None:
    bound = _bind_mln(2048, 2048, 2048)
    source = _source(bound, _mln_config(64, 64, 2, 8))
    body = _kernel_body(source)
    # The CTA's slice of the split axis (the trailing grid dim is the rank):
    # every base along it and the B / output TMA coordinates start there.
    assert "md_a2 = cutlass.Int32(cute.arch.block_idx()[1]) * 256" in body
    assert "y.iterator.toint() + cutlass.Int64(md_a2) * 2" in body
    assert "weight.iterator.toint() + cutlass.Int64(md_a2) * 2" in body
    assert "md_tma1.get_ptr(), [cutlass.Int32(md_a2), " in body
    assert f"{P}.mbarrier_init(md_clb, 1)" in body
    _assert_in_order(
        body,
        [
            f"{P}.fence_mbarrier_init()",
            "cute.arch.cluster_arrive_relaxed()",
            "cute.arch.cluster_wait()",
            "for md_i in cutlass.range(0, 32):",
            # The streamed K loop: warp 0 alone waits for the slot's tile,
            # issues the batch and commits it to the slot's ``md_empty``;
            # the producer warp waits for the slot's previous reader alone
            # and refills; the loop exit waits for the last slot, commits
            # ``md_cb`` once for every batch, then waits for it.
            f"{RT}.mbar_wait(md_full0 + md_st0, md_rd0)",
            f"{P}.tcgen05_commit(md_empty0 + md_st0,",
            "if md_warp == 1:",
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 + 1) % 2, (md_rk0 + 1) // 2 & 1)",
            "md_tma1.get_ptr(), [cutlass.Int32(md_a2), cutlass.Int32((md_i + 1) * 64)]",
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 - 1) % 2, (md_rk0 - 1) // 2 + 1 & 1)",
            f"{P}.tcgen05_commit(md_cb,",
            "md_cn = md_cn + 1",
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
            # The mean and the centered variance share one round: this
            # CTA's row sum and its second moment about its own mean (the
            # slice of 256 columns) pushed into every peer's two exchange
            # buffers, the own barrier waited, the ranks' pairs combined in
            # rank order from local shared memory (Chan's update).
            "/ cutlass.Float32(256.0)",
            f"{P}.mbarrier_arrive_expect_tx(md_cxb, 4096)",
            f"{RT}.st_async_remote_f32(md_cx + (md_crank * 64 + md_row64) * 4, md_clb_addr + 0, 0,",
            f"{RT}.st_async_remote_f32(md_cx + (md_crank * 64 + md_row64) * 4, md_clb_addr + 0, 7,",
            f"{RT}.st_async_remote_f32(md_cx_1 + (md_crank * 64 + md_row64) * 4, md_clb_addr + 0, 0,",
            f"{RT}.mbar_wait_cluster(md_cxb, 0)",
            f"{WARP_RT}.lds_f32(md_cx + (0 + md_row64) * 4)",
            f"{WARP_RT}.lds_f32(md_cx + (448 + md_row64) * 4)",
            f"{WARP_RT}.lds_f32(md_cx_1 + (448 + md_row64) * 4)",
            "* cutlass.Float32(128.0)",
            "/ cutlass.Float32(512.0)",
            "md_vv0 = ",
            "md_vv1 = ",
            "cute.arch.cluster_arrive()",
            "cute.arch.cluster_wait()",
            f"{P}.tcgen05_dealloc(",
        ],
    )
    assert body.count(f"{RT}.st_async_remote_f32(") == 16
    assert body.count(f"{RT}.mbar_wait_cluster(") == 1
    assert "md_cx = md_s0 + 81920 + 2048 + 0" in body
    assert "md_cx_1 = md_s0 + 81920 + 2048 + 2048" in body
    assert "md_clc" not in body
    assert f"{P}.mbarrier_init(md_clb + 1, 1)" in body
    # The streamed K loop (no pass, no aux tile): warp 0 alone, no CTA
    # barrier or commit wait inside the loop body.
    start = body.index("for md_i in cutlass.range(0, 32):")
    indent = start - (body.rfind("\n", 0, start) + 1)
    lines = body[start:].split("\n")
    end = next(
        i
        for i, line in enumerate(lines[1:], 1)
        if line.strip() and len(line) - len(line.lstrip()) <= indent
    )
    loop = "\n".join(lines[:end])
    assert "cute.arch.barrier()" not in loop and f"{RT}.mbar_wait(md_cb" not in loop
    assert loop.count(f"{P}.tcgen05_mma(") == 4
    # The launch: one cluster of eight CTAs per root tile.
    host = source[source.index("def _matmul_layernorm(") :]
    assert "_helion_cute_cluster_shape = (1, 8, 1)" in source
    assert "_launcher(_helion__matmul_layernorm, (*(32,), 8), " in host, host


def test_the_fixup_form_is_offered_only_where_it_lowers() -> None:
    # The fixup grid folds the row tile and the N tile into one launch dim:
    # a program with a leading (batch) axis or two root axes does not admit
    # it.  Such a program gets no split fragment, cluster choices up to a
    # portable cluster, no fixup seed, and every "fixup" request repaired or
    # refused -- the lowering's admission check is never the first to see it.
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and dag.fixup_admitted(facts)
    batched = dataclasses.replace(
        facts, axes=(dag.AxisFacts(7, dag.AXIS_LEAD, 4), *facts.axes)
    )
    assert not dag.fixup_admitted(batched)
    sizes: dict[int, object] = {0: 64, 1: 64}
    reason = dag.apply_mma_dag_cluster(batched, sizes, 8, "fixup")
    assert reason is not None and "one root tile axis and no leading axes" in reason
    assert dag.apply_mma_dag_cluster(batched, sizes, 8, "cluster") is None
    two_roots = dataclasses.replace(
        facts, axes=(*facts.axes, dag.AxisFacts(8, dag.AXIS_ROOT, 16))
    )
    assert not dag.fixup_admitted(two_roots)
    # The knobs of a program that does not admit the fixup form.
    enable_cute_mma_dag_search(spec, batched)
    assert spec.cute_mma_dag_split is None
    assert spec.cute_mma_dag_cluster is not None
    assert spec.cute_mma_dag_cluster.choices == (1, 2, 4, 8)
    with bound.env:
        config = {**_mln_config(64, 64, 2, 8).config, "cute_mma_dag_split": "fixup"}
        with pytest.raises(InvalidConfig, match="cute_mma_dag_split must be one of"):
            spec.normalize(dict(config))
        spec.normalize(config, _fix_invalid=True)
        assert config["cute_mma_dag_split"] == "cluster"
        # (The synthetic facts do not match the bound program's tcgen05
        # geometry, so the repair may also re-slice the split axis.)
        assert config["cute_mma_dag_cluster"] in (1, 8)
        wide = {**_mln_config(64, 64, 2, 16).config, "cute_mma_dag_split": "fixup"}
        spec.normalize(wide, _fix_invalid=True)
        assert wide["cute_mma_dag_split"] == "cluster"
        assert wide["cute_mma_dag_cluster"] in (1, 8)


def test_the_fixup_grid_is_seeded_at_twice_the_cluster_split() -> None:
    # A portable cluster holds eight CTAs, the fixup grid sixteen tiles of a
    # row: the first seed's fixup grid is also seeded at half its slice per
    # CTA, at four warps and the deepest ring that leave two CTAs per SM
    # (their shared memory and their registers).  The search reaches that
    # form from the seeds only by changing the split, the ring and the
    # warps together.
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.smem_capacity
    split_block = facts.axes[facts.split_axis].block_id
    seeds = [dict(seed.config) for seed in spec.compiler_seed_configs]
    first = seeds[0]
    assert first["cute_mma_dag_cluster"] == 8 and first["cute_mma_dag_stages"] == 4
    wider = [seed for seed in seeds if seed.get("cute_mma_dag_cluster") == 16]
    assert len(wider) == 1
    (seed,) = wider
    assert seed["cute_mma_dag_split"] == "fixup"
    assert seed["block_sizes"] == first["block_sizes"]
    assert first["cute_mma_dag_warps"] == 8 and seed["cute_mma_dag_warps"] == 4
    assert seed["cute_mma_dag_stages"] == 3
    with bound.env:
        spec.normalize(dict(seed))
    sizes = dict(
        zip(spec.block_sizes.valid_block_ids(), first["block_sizes"], strict=True)
    )
    sizes[split_block] = 2048 // 8
    assert tc.tcgen05_wider_fixup_seed(facts, sizes) == (
        {**sizes, split_block: 128},
        4,
        3,
    )
    resolved = [
        facts.block_size(index, {**sizes, split_block: 128})
        for index in range(len(facts.axes))
    ]
    # Two CTAs per SM at three stages, one at the next depth: by the
    # occupancy the seeds rank with, which counts the driver's per-CTA
    # reservation.
    for stages, ctas in ((3, 2), (4, 1)):
        smem = tc.tcgen05_smem_bytes(facts, resolved, stages, True)
        assert dag.mma_dag_ctas_per_sm(smem, facts.smem_capacity) == ctas
    # A capacity at which two CTAs of the three-stage ring fit by their own
    # bytes but not with the reservation: the seed takes the ring below.
    smem = tc.tcgen05_smem_bytes(facts, resolved, 3, True)
    tight = dataclasses.replace(facts, smem_capacity=2 * smem)
    assert dag.mma_dag_ctas_per_sm(smem, tight.smem_capacity) == 1
    assert tc.tcgen05_wider_fixup_seed(tight, sizes) == (
        {**sizes, split_block: 128},
        4,
        2,
    )
    # The grid holds no tile beyond sixteen of a row, and a program that
    # does not admit the fixup form gets no such seed.
    assert tc.tcgen05_wider_fixup_seed(facts, {**sizes, split_block: 128}) is None
    batched = dataclasses.replace(
        facts, axes=(dag.AxisFacts(7, dag.AXIS_LEAD, 4), *facts.axes)
    )
    assert tc.tcgen05_wider_fixup_seed(batched, sizes) is None


def test_fixup_split_codegen() -> None:
    # ``cute_mma_dag_split = "fixup"``: the N tiles of a row tile folded into
    # the one launch dim (N tile fastest), no cluster, the row sums combined
    # through the launcher's workspace.  Thread 0 draws the launch's ticket
    # behind the dependent-launch wait (a relaxed add nobody waits for); the
    # K loop's exit barrier carries it to the threads.  A partial goes out as
    # one 64-bit record, the launch's tag above its fp32 bits; behind a CTA
    # barrier and a pause every thread reads its row's records once, and
    # again while a tag is another launch's.  Nothing else says when to
    # read: no arrival, no counter, no spin on one.
    bound = _bind_mln(2048, 2048, 2048)
    config = _config(128, 64, warps=4, stages=4, cute_mma_dag_cluster=8)
    config = helion.Config(**{**config.config, "cute_mma_dag_split": "fixup"})
    source = _source(bound, config)
    body = _kernel_body(source)
    assert "md_ws: cutlass.Int64" in body
    assert "cluster" not in body.replace("_helion_cute_cluster", "")
    read = [
        f"md_fw = {RT}.ld_relaxed_gpu_b64(md_fx + cutlass.Int64(0 + md_row128) * 8)",
        f"{RT}.ld_relaxed_gpu_b64(md_fx + cutlass.Int64(896 + md_row128) * 8)",
        f"{RT}.ld_relaxed_gpu_b64(md_fx_1 + cutlass.Int64(0 + md_row128) * 8)",
        f"{RT}.ld_relaxed_gpu_b64(md_fx_1 + cutlass.Int64(896 + md_row128) * 8)",
        "md_fb = (md_fw ^ md_fxw | ",
    ]
    _assert_in_order(
        body,
        [
            "md_crank = cutlass.Int32(cute.arch.block_idx()[0]) % 8",
            "md_mtile = cutlass.Int32(cute.arch.block_idx()[0]) // 8",
            "md_rows = cutlass.Int32(cute.arch.grid_dim()[0]) // 8",
            "md_fxk = cutlass.Uint32(0)",
            "md_fxw = cutlass.Int64(0)",
            "md_a1 = md_mtile * 128",
            "md_a2 = md_crank * 256",
            "md_fxs = cute.make_tensor(cute.arch.alloc_smem(cutlass.Uint32, 1, alignment=4), ",
            # The ticket: the row tile's counter (one u32 per row tile
            # behind the two slabs of 8 x 128 records of 8 bytes).
            "if md_tidx == 0:",
            (
                f"md_fxk = {RT}.atom_add_relaxed_gpu_u32(md_ws + cutlass.Int64(md_rows) "
                "* 16384 + cutlass.Int64(md_mtile) * 4, 1)"
            ),
            "for md_i in cutlass.range(0, 32):",
            # The loop's exit barrier carries the ticket; the tag is the
            # launch's generation (the ticket without its three low bits:
            # eight tickets a launch) made odd, in the records' high word.
            "if md_tidx == 0:",
            "md_fxs[0] = md_fxk",
            "cute.arch.barrier()",
            "md_fxk = cutlass.Uint32(md_fxs[0])",
            "md_fxw = cutlass.Int64((md_fxk >> 3) * 2 + 1) << 32",
            # The one round (mean and variance fused): this tile's row sum
            # and second moment about its own mean to their slabs, one
            # record per row each.
            "/ cutlass.Float32(256.0)",
            "md_fx = md_ws + cutlass.Int64(0 * md_rows + md_mtile) * 8192",
            (
                f"{RT}.st_relaxed_gpu_b64(md_fx + cutlass.Int64(md_crank * 128 + "
                f"md_row128) * 8, md_fxw | cutlass.Int64({WARP_RT}.f32_bits("
            ),
            "md_fx_1 = md_ws + cutlass.Int64(1 * md_rows + md_mtile) * 8192",
            f"{RT}.st_relaxed_gpu_b64(md_fx_1 + cutlass.Int64(md_crank * 128 + md_row128) * 8, ",
            # The whole-row epilogue holds the tile's fragment in registers,
            # so nothing behind the round reads tensor memory: warp 0 gives
            # it back at the round's barrier, under the pause every warp
            # starts behind a second one.
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.BEFORE_THREAD_SYNC)",
            "cute.arch.barrier()",
            "if md_warp == 0:",
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.AFTER_THREAD_SYNC)",
            f"{P}.tcgen05_dealloc(md_acc0, 256, group={P}.CTAGroup.CTA_1)",
            "cute.arch.barrier()",
            f"{RT}.spin_cycles_u32(cutlass.Uint32({dag.MMA_DAG_FIXUP_SETTLE_DEFAULT}))",
            # The speculative read, straight-line, and the loop that reads
            # again while a record is another launch's.
            *read,
            "while md_fb != 0:",
            *read,
            f"{WARP_RT}.bits_f32(cutlass.Uint32(md_fw & 4294967295))",
            # Chan's combine in tile order: the running mean over k tiles,
            # the tile's mean, delta^2 * (k * 256) * 256 / ((k + 1) * 256).
            "* cutlass.Float32(128.0)",
            "/ cutlass.Float32(512.0)",
            "md_vv0 = ",
            "md_vv1 = ",
        ],
    )
    # One ticket; sixteen records per read, the speculative one and the
    # loop's; the release once, at the round.
    assert body.count(f"{RT}.atom_add_relaxed_gpu_u32(") == 1
    assert body.count(f"{RT}.ld_relaxed_gpu_b64(") == 32
    assert body.count(f"{RT}.st_relaxed_gpu_b64(") == 2
    assert body.count(f"{P}.tcgen05_dealloc(") == 1
    assert f"{RT}.st_async_remote_f32(" not in body and "md_clb" not in body
    # Nothing in the round orders a store or waits for a counter: no
    # release, no fence, no acquire, no weak load of another CTA's partial.
    for name in (
        "atom_add_release_gpu_u32",
        "fence_acq_rel_gpu",
        "ld_acquire_gpu_u32",
        "ld_relaxed_gpu_u32",
        "ldcg_f32",
        "stg_f32",
    ):
        assert f".{name}(" not in body, name
    # The launch: sixteen row tiles times eight N tiles in one dim, the
    # workspace plan (one round, two slabs of two fp32 words a record, one
    # counter a row tile) behind the tensor maps.
    host = source[source.index("def _matmul_layernorm(") :]
    assert "_helion_cute_cluster_shape" not in source
    assert "_launcher(_helion__matmul_layernorm, ((16,)[0] * 8,), " in host, host
    assert (
        "{'kind': 'helion_mma_dag_fixup', 'param': 'md_ws', 'tiles': 8, "
        "'rounds': 1, 'slabs': 4, 'rows': 128, 'counters': 1}" in source
    )
    # Sixteen tiles of 64-row fragments: the lanes 16-31 of the 16x32bx2
    # halves hold their lane's row too, so lanes 0-15 alone store.
    config = _config(64, 64, warps=4, stages=2, cute_mma_dag_cluster=16)
    config = helion.Config(**{**config.config, "cute_mma_dag_split": "fixup"})
    body = _kernel_body(_source(bound, config))
    assert "md_a2 = md_crank * 128" in body
    _assert_in_order(
        body,
        [
            "md_fxw = cutlass.Int64((md_fxk >> 4) * 2 + 1) << 32",
            "if md_lane < 16:",
            f"{RT}.st_relaxed_gpu_b64(md_fx + cutlass.Int64(md_crank * 64 + md_row64) * 8, ",
            f"{P}.tcgen05_dealloc(md_acc0, 128, group={P}.CTAGroup.CTA_1)",
            f"{RT}.spin_cycles_u32(",
            f"md_fw = {RT}.ld_relaxed_gpu_b64(md_fx + cutlass.Int64(0 + md_row64) * 8)",
            "while md_fb != 0:",
        ],
    )
    assert body.count(f"{RT}.ld_relaxed_gpu_b64(") == 64


def test_the_tensor_memory_release_moves_to_the_round_only_where_nothing_reads_it_after() -> (
    None
):
    # The release hides under the round's pause when nothing behind the round
    # touches tensor memory.  The streamed epilogue reads the chunks again
    # for its stores: it keeps the release at the kernel's end, behind the
    # output's store.  So does the pair split, whose two CTAs (of two row
    # tiles) free their shared allocation behind each other's arrival.
    #
    # The round runs in the epilogue warps' branch, so its barriers are
    # theirs: the CTA barrier where the CTA has no other warp (four warps,
    # or eight under the split epilogue), their counted barrier in an
    # eight-warp CTA whose warps 4 to 7 skip the branch and would join a CTA
    # barrier from the next barrier they reach.
    bound = _bind_mln(2048, 2048, 2048)
    dealloc = f"{P}.tcgen05_dealloc("
    pause = f"{RT}.spin_cycles_u32("
    cta_barrier = "cute.arch.barrier()"
    epilogue_barrier = "cute.arch.barrier(barrier_id=1, number_of_threads=128)"
    for warps, extra, hoisted, reads in (
        (8, {"cute_mma_dag_epilogue": "row"}, True, False),
        (8, {"cute_mma_dag_epilogue": "streamed"}, False, True),
        (4, {"cute_mma_dag_epilogue": "row"}, True, False),
        (8, {"cute_mma_dag_epilogue": "split"}, True, False),
        (
            8,
            {"cute_mma_dag_epilogue": "split", "cute_mma_dag_split": "pair"},
            False,
            False,
        ),
    ):
        base = _config(128, 64, warps=warps, stages=3, cute_mma_dag_cluster=8).config
        config = helion.Config(**{**base, "cute_mma_dag_split": "fixup", **extra})
        body = _kernel_body(_source(bound, config))
        assert body.count(dealloc) == 1 and body.count(pause) == 1, extra
        assert (body.index(dealloc) < body.index(pause)) is hoisted, extra
        behind = body[body.index(pause) :]
        assert (f"{P}.tcgen05_ld(" in behind) is reads, extra
        assert ("md_dlb" in behind) is ("cute_mma_dag_split" in extra), extra
        # One barrier between the records and the pause, no fence: the round
        # as it is without the release. Two around the release.
        round_ = body[body.rindex(f"{RT}.st_relaxed_gpu_b64(") : body.index(pause)]
        sync, other = (
            (epilogue_barrier, cta_barrier)
            if warps == 8 and extra["cute_mma_dag_epilogue"] != "split"
            else (cta_barrier, epilogue_barrier)
        )
        assert round_.count(sync) == (2 if hoisted else 1), (warps, extra)
        assert other not in round_, (warps, extra)
        assert (f"{P}.tcgen05_fence(" in round_) is hoisted, extra


def test_a_fixup_round_under_a_root_guard_reads_its_ticket_as_unsigned() -> None:
    # Under a root guard the kernel's body is a branch, and the barrier that
    # carries the ticket to the threads stands in it.  The DSL joins a
    # name's types where a branch ends: the ticket is a Uint32 ahead of the
    # guard (its zero) and in thread 0's add, and an element of the shared
    # word reads as an Int32, so the copy every thread takes is converted.
    # A bare read compiled only where the round is no branch.
    #
    # Thread 0 draws the ticket in the guard's branch, where the records
    # are stored: a launch whose guard is false writes no record, and a
    # ticket it drew would move the generation on past records that the
    # next launches do not rewrite.
    args = (
        torch.empty((2048, 2048), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((2048, 2048), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((2048,), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((2048,), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((1,), dtype=torch.int32, device=CPU_DEVICE),
    )
    bound = _bind_fn(_matmul_layernorm_guarded, args)
    assert _program(bound).guard is not None
    for extra in (
        {},
        {"cute_mma_dag_epilogue": "split"},
        {"cute_mma_dag_epilogue": "split", "cute_mma_dag_ring_prefetch": 2},
    ):
        config = _config(
            128,
            64,
            warps=8,
            stages=4,
            cute_mma_dag_cluster=8,
            cute_mma_dag_split="fixup",
            **extra,
        )
        normalized = bound.config_spec.normalized_config(config)
        for key, value in extra.items():
            assert normalized.config[key] == value
        body = _kernel_body(_source(bound, normalized))
        _assert_in_order(
            body,
            [
                "md_fxk = cutlass.Uint32(0)",
                "if md_guard:",
                "if md_tidx == 0:",
                f"md_fxk = {RT}.atom_add_relaxed_gpu_u32(",
                "md_fxs[0] = md_fxk",
                "md_fxk = cutlass.Uint32(md_fxs[0])",
                "md_fxw = cutlass.Int64((md_fxk >> 3) * 2 + 1) << 32",
            ],
        )
        assert body.count("md_fxk = ") == 3
        lines = body.splitlines()
        (draw,) = [
            index
            for index, line in enumerate(lines)
            if "atom_add_relaxed_gpu_u32(" in line
        ]
        assert _enclosing_headers(lines, draw)[:2] == (
            "if md_tidx == 0:",
            "if md_guard:",
        )
    # Without a guard the draw stands at the kernel's top level, behind the
    # dependent-launch wait.
    plain = _kernel_body(
        _source(
            _bind_mln(2048, 2048, 2048),
            _config(
                128,
                64,
                warps=8,
                stages=4,
                cute_mma_dag_cluster=8,
                cute_mma_dag_split="fixup",
            ),
        )
    )
    lines = plain.splitlines()
    (draw,) = [
        index for index, line in enumerate(lines) if "atom_add_relaxed_gpu_u32(" in line
    ]
    blocks = [
        header
        for header in _enclosing_headers(lines, draw)
        if header.startswith(("if ", "for ", "while ", "with "))
    ]
    assert blocks == ["if md_tidx == 0:"]


def test_the_fixup_rounds_pause_is_a_knob_of_programs_with_a_round() -> None:
    # ``cute_mma_dag_fixup_settle``: the cycles a CTA lets pass between its
    # own records and its first, speculative read of the row tile's.  How far
    # apart the CTAs of a row tile store is the kernel's, so the pause is a
    # search coordinate where the fixup grid has a round: a program that
    # reduces a fragment's rows along the split axis.
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    default = dag.MMA_DAG_FIXUP_SETTLE_DEFAULT
    assert (default, 600, 1000) == dag.MMA_DAG_FIXUP_SETTLE_CHOICES
    assert facts.tcgen05.split_rounds
    assert dag.mma_dag_fixup_settle_reason(facts, "tcgen05") is None
    reason = dag.mma_dag_fixup_settle_reason(facts, "warp")
    assert reason is not None and "warp mode" in reason
    assert spec.cute_mma_dag_fixup_settle is not None
    assert spec.cute_mma_dag_fixup_settle.choices == dag.MMA_DAG_FIXUP_SETTLE_CHOICES
    # The indexer's logits split their axis as well and reduce no row along
    # it: a grid without a round, and no knob.
    head_sum = _bind_head_sum().config_spec
    head_facts = head_sum.cute_mma_dag_facts
    assert head_facts is not None and head_facts.tcgen05 is not None
    assert not head_facts.tcgen05.split_rounds
    assert dag.mma_dag_fixup_settle_reason(head_facts, "tcgen05") is not None
    assert head_sum.cute_mma_dag_fixup_settle is None
    base = {
        **_config(128, 64, warps=4, stages=2, cute_mma_dag_cluster=8).config,
        "cute_mma_dag_split": "fixup",
    }

    def normalized(fix: bool = False, **knobs: object) -> dict[str, object]:
        values = {**base, **knobs}
        with bound.env:
            spec.normalize(values, _fix_invalid=fix)
        return values

    key = "cute_mma_dag_fixup_settle"
    assert normalized()[key] == default
    for choice in dag.MMA_DAG_FIXUP_SETTLE_CHOICES:
        assert normalized(**{key: choice})[key] == choice
        assert normalized(**{key: choice, "cute_mma_dag_split": "pair"})[key] == choice
    with pytest.raises(InvalidConfig, match=f"{key} must be one of"):
        normalized(**{key: 700})
    assert normalized(fix=True, **{key: 700})[key] == default
    # Without the grid there is no round: one identity.
    for knobs in (
        {"cute_mma_dag_split": "cluster"},
        {"cute_mma_dag": "off", "block_sizes": [64, 64]},
    ):
        assert normalized(fix=True, **{key: 1000, **knobs})[key] == default, knobs
    whole = _bind_mln(256, 256, 256)
    values = {
        **_config(128, 64, warps=4, stages=2, cute_mma_dag_cluster=1).config,
        "cute_mma_dag_split": "fixup",
        key: 1000,
    }
    with whole.env:
        whole.config_spec.normalize(values, _fix_invalid=True)
    assert values["cute_mma_dag_cluster"] == 1 and values[key] == default
    with bound.env:
        assert spec.default_config().config[key] == default
    # The render: the pause's constant and nothing else.
    bodies = {
        choice: _kernel_body(_source(bound, helion.Config(**{**base, key: choice})))
        for choice in dag.MMA_DAG_FIXUP_SETTLE_CHOICES
    }
    for choice, body in bodies.items():
        pause = f"{RT}.spin_cycles_u32(cutlass.Uint32({choice}))"
        assert body.count(pause) == 1 and body.count(f"{RT}.spin_cycles_u32(") == 1
        assert body.replace(pause, "") == bodies[default].replace(
            f"{RT}.spin_cycles_u32(cutlass.Uint32({default}))", ""
        )
    # The planner fails closed for a caller past the normalization.
    with (
        patch.object(type(spec), "normalize", lambda *args, **kwargs: None),
        pytest.raises(Exception, match=key),
    ):
        _source(bound, helion.Config(**{**base, key: 700}))


def _derived_gemm_scaled_along_its_columns(
    g: torch.Tensor, x: torch.Tensor, w: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """A GEMM over a derived A operand (a region program) whose columns are
    a root tile axis, scaled by a vector along them: a side vector in a
    program without a split axis."""
    m, n = x.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(n):
            a = (
                2.0
                * g[tile_m, tile_k].to(torch.float32)
                * x[tile_m, tile_k].to(torch.float32)
            )
            acc += a @ w[tile_n, tile_k].to(torch.float32).T
        out[tile_m, tile_n] = (acc * v[tile_n]).to(x.dtype)
    return out


def test_the_side_vectors_staging_is_a_knob_of_programs_with_one() -> None:
    # ``cute_mma_dag_side``: the layer norm's weight and bias along the
    # fragment's columns, widened once per CTA into shared memory
    # (``staged``, the default) or read by every epilogue thread as global
    # packets (``global``).  Which is faster is the kernel's, so it is a
    # search coordinate of the region programs that load such a vector.
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert dag.MMA_DAG_SIDE_CHOICES == ("staged", "global")
    assert facts.tcgen05.side_vectors
    assert dag.mma_dag_side_reason(facts, "tcgen05") is None
    reason = dag.mma_dag_side_reason(facts, "warp")
    assert reason is not None and "warp mode" in reason
    assert spec.cute_mma_dag_side is not None
    assert spec.cute_mma_dag_side.choices == dag.MMA_DAG_SIDE_CHOICES
    # The indexer's logits load no vector along their columns: no knob.
    head_sum = _bind_head_sum().config_spec
    head_facts = head_sum.cute_mma_dag_facts
    assert head_facts is not None and head_facts.tcgen05 is not None
    assert not head_facts.tcgen05.side_vectors
    assert dag.mma_dag_side_reason(head_facts, "tcgen05") is not None
    assert head_sum.cute_mma_dag_side is None
    base = _fixup_config(8, 4, 8, "split").config

    def normalized(fix: bool = False, **knobs: object) -> dict[str, object]:
        values = {**base, **knobs}
        with bound.env:
            spec.normalize(values, _fix_invalid=fix)
        return values

    key = "cute_mma_dag_side"
    assert normalized()[key] == "staged"
    assert normalized(**{key: "global"})[key] == "global"
    with pytest.raises(InvalidConfig, match=f"{key} must be one of"):
        normalized(**{key: "shared"})
    assert normalized(fix=True, **{key: "shared"})[key] == "staged"
    # Off the tensor-memory mode nothing is staged: one identity.
    off = normalized(
        fix=True, **{key: "global", "cute_mma_dag": "off", "block_sizes": [64, 64]}
    )
    assert off[key] == "staged"
    with bound.env:
        assert spec.default_config().config[key] == "staged"
    # The render: ``global`` is the kernel without the buffers, their
    # staging and its barrier, with the global packets in the epilogue.
    staged = _kernel_body(_source(bound, helion.Config(**base)))
    plain = _kernel_body(_source(bound, helion.Config(**{**base, key: "global"})))
    assert "md_sd0 = cute.arch.alloc_smem(" in staged
    assert f"{WARP_RT}.lds_v4_f32(md_sp" in staged
    assert f"{WARP_RT}.ldg_v4_b32(" not in staged[staged.index("md_cn = md_cn + 1") :]
    assert "md_sd0" not in plain and "md_sp0" not in plain
    assert f"{WARP_RT}.sts_f32(md_sp" not in plain
    epilogue = plain[plain.index("md_cn = md_cn + 1") :]
    assert epilogue.count(f"{WARP_RT}.ldg_v4_b32(") == 32
    assert epilogue.count(f"{WARP_RT}.unpack_f16x2(") == 128
    # A region program without a split axis (its columns are a root tile
    # axis) stages its side vector all the same: the knob is its as well.
    f16 = torch.float16
    tiled = _bind_fn(
        _derived_gemm_scaled_along_its_columns,
        (
            torch.empty((256, 128), dtype=f16, device=CPU_DEVICE),
            torch.empty((256, 128), dtype=f16, device=CPU_DEVICE),
            torch.empty((128, 128), dtype=f16, device=CPU_DEVICE),
            torch.empty((128,), dtype=f16, device=CPU_DEVICE),
        ),
    )
    tiled_spec = tiled.config_spec
    tiled_facts = tiled_spec.cute_mma_dag_facts
    assert tiled_facts is not None and tiled_facts.tcgen05 is not None
    assert tiled_facts.split_axis < 0 and tiled_facts.tcgen05.side_vectors
    assert tiled_spec.cute_mma_dag_cluster is None
    assert tiled_spec.cute_mma_dag_side is not None
    seed = next(
        dict(seed.config)
        for seed in tiled_spec.compiler_seed_configs
        if seed.config.get("cute_mma_dag") == "tcgen05"
    )
    assert key not in seed
    for side, buffers in (("staged", True), ("global", False)):
        with tiled.env:
            named = tiled_spec.normalized_config(helion.Config(**{**seed, key: side}))
        assert named.config[key] == side
        assert ("md_sd0" in _kernel_body(_source(tiled, named))) is buffers
    # The seeds: the fixup grid at twice the split, the narrowest tiles,
    # reads global packets; every other seed stages.
    small = _bind_mln(512, 1024, 1024)
    seeds = [dict(seed.config) for seed in small.config_spec.compiler_seed_configs]
    named = [seed for seed in seeds if key in seed]
    assert len(named) == 1 and named[0][key] == "global"
    assert named[0]["cute_mma_dag_split"] == "fixup"
    assert named[0]["cute_mma_dag_cluster"] == max(
        seed.get("cute_mma_dag_cluster", 1) for seed in seeds
    )
    # The planner fails closed for a caller past the normalization.
    with (
        patch.object(type(spec), "normalize", lambda *args, **kwargs: None),
        pytest.raises(Exception, match=key),
    ):
        _source(bound, helion.Config(**{**base, key: "shared"}))
    with (
        patch.object(type(head_sum), "normalize", lambda *args, **kwargs: None),
        pytest.raises(Exception, match=key),
    ):
        _source(
            _bind_head_sum(),
            helion.Config(
                **{
                    **_bind_head_sum().config_spec.default_config().config,
                    "cute_mma_dag": "tcgen05",
                    key: "global",
                }
            ),
        )


def test_a_fixup_round_inside_a_loop_counts_itself() -> None:
    # A row reduction along the split axis inside the K loop: its exchange
    # round runs once per iteration. A record of the launch is not yet a
    # record of the iteration, so the round counts itself: it writes the
    # slab of its count's parity (a CTA a round ahead of a peer writes
    # beside the record that peer still reads) and tags with the count too
    # (the record a slab holds from two rounds back is not taken). The
    # ticket reaches the threads ahead of the loop, where every owner lane
    # also clears its records of both slabs: a launch leaves no record of
    # an earlier one behind, however many rounds it runs.
    args = (
        torch.empty((512, 512), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((512, 2048), dtype=torch.float16, device=CPU_DEVICE),
    )
    bound = _bind_fn(_row_sum_in_the_k_loop, args)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and dag.fixup_admitted(facts)
    config = _config(
        64, 64, warps=4, stages=2, cute_mma_dag_cluster=8, cute_mma_dag_split="fixup"
    )
    source = _source(bound, config)
    # two slabs of 8-byte records for the one reduce
    assert (
        "{'kind': 'helion_mma_dag_fixup', 'param': 'md_ws', 'tiles': 8, "
        "'rounds': 1, 'slabs': 4, 'rows': 64, 'counters': 1}" in source
    )
    body = _kernel_body(source)
    loop = body.index("for md_i in cutlass.range(")
    _assert_in_order(
        body,
        [
            "md_fxi0 = cutlass.Int32(0)",
            "md_fxs[0] = md_fxk",
            "cute.arch.barrier()",
            "md_fxk = cutlass.Uint32(md_fxs[0])",
            "md_fxw = cutlass.Int64((md_fxk >> 3) * 2 + 1) << 32",
            "if md_epi:",
            "if md_lane < 16:",
            (
                f"{RT}.st_relaxed_gpu_b64(md_ws + cutlass.Int64(0 * md_rows + md_mtile) "
                "* 4096 + cutlass.Int64(md_crank * 64 + md_row64) * 8, cutlass.Int64(0))"
            ),
            (
                f"{RT}.st_relaxed_gpu_b64(md_ws + cutlass.Int64(1 * md_rows + md_mtile) "
                "* 4096 + cutlass.Int64(md_crank * 64 + md_row64) * 8, cutlass.Int64(0))"
            ),
            "for md_i in cutlass.range(",
            # (the shift binds first: the count in the record's top bits)
            "md_fxt = md_fxw ^ cutlass.Int64(md_fxi0 & 3) << 62",
            "md_fx = md_ws + cutlass.Int64((0 + (md_fxi0 & 1)) * md_rows + md_mtile) * 4096",
            (
                f"{RT}.st_relaxed_gpu_b64(md_fx + cutlass.Int64(md_crank * 64 "
                "+ md_row64) * 8, md_fxt | cutlass.Int64("
            ),
            f"{RT}.spin_cycles_u32(",
            f"md_fw = {RT}.ld_relaxed_gpu_b64(md_fx + cutlass.Int64(0 + md_row64) * 8)",
            "while md_fb != 0:",
            "md_fxi0 = md_fxi0 + 1",
        ],
    )
    # the ticket is assigned once, ahead of the loop, and the tensor memory
    # is released where it was: the round is not the launch's last use
    assert body.count("md_fxk = cutlass.Uint32(md_fxs[0])") == 1
    assert body.index("md_fxk = cutlass.Uint32(md_fxs[0])") < loop
    assert body.index(f"{P}.tcgen05_dealloc(") > body.index("md_fxi0 = md_fxi0 + 1")
    assert body.count(", cutlass.Int64(0))") == 2
    # The mean and second moment inside the loop: one round of two partials
    # an iteration, two slabs each, all four cleared.
    pair = _source(_bind_fn(_row_moments_in_the_k_loop, args), config)
    assert "'rounds': 1, 'slabs': 8, 'rows': 64, 'counters': 1}" in pair
    pair = _kernel_body(pair)
    assert pair.count(", cutlass.Int64(0))") == 4
    assert pair.count(f"{RT}.spin_cycles_u32(") == 1
    assert pair.count("md_fxi0 = md_fxi0 + 1") == 1
    # matmul + layer norm reduces behind its loop: one slab a partial, the
    # launch's tag, no count, nothing cleared (the tests above).
    plain = _kernel_body(
        _source(
            _bind_mln(512, 512, 2048),
            _config(
                64,
                64,
                warps=4,
                stages=2,
                cute_mma_dag_cluster=8,
                cute_mma_dag_split="fixup",
            ),
        )
    )
    assert "md_fxi" not in plain and "md_fxt" not in plain
    assert ", cutlass.Int64(0))" not in plain


def test_the_split_epilogue_meets_a_reduced_rows_halves_in_the_fixup_round() -> None:
    # A row reduction along the split axis no longer keeps a program off the
    # split epilogue: on the fixup grid the warp pair's halves of a row are
    # two partials of the round (a tile's first half, then its second), so
    # eight warps run the epilogue of a one-CTA-per-SM grid, two threads per
    # row.  Everything else keeps the row layout: the cluster split, the
    # whole axis in one CTA, four warps.
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    assert regions.region_split_exchange(program)
    assert regions.region_split_reason(program) is None
    assert facts.tcgen05.split_epilogue and facts.tcgen05.split_exchange
    assert dag.mma_dag_epilogue_reason(facts, 8, "tcgen05", fixup=True) is None
    reason = dag.mma_dag_epilogue_reason(facts, 8, "tcgen05", fixup=False)
    assert reason is not None and "fixup grid's round" in reason
    reason = dag.mma_dag_epilogue_reason(facts, 4, "tcgen05", fixup=True)
    assert reason is not None and "8 warps" in reason
    # A program without reductions keeps its split on every launch form.
    head_sum = _bind_head_sum().config_spec.cute_mma_dag_facts
    assert head_sum is not None and head_sum.tcgen05 is not None
    assert head_sum.tcgen05.split_epilogue and not head_sum.tcgen05.split_exchange
    assert dag.mma_dag_epilogue_reason(head_sum, 8, "tcgen05", fixup=False) is None

    def normalized(**knobs: object) -> dict[str, object]:
        config = _config(128, 64, warps=8, stages=4, cute_mma_dag_cluster=8)
        values = {
            **config.config,
            "cute_mma_dag_split": "fixup",
            "cute_mma_dag_epilogue": "split",
            **knobs,
        }
        with bound.env:
            spec.normalize(values, _fix_invalid=True)
        return values

    assert normalized()["cute_mma_dag_epilogue"] == "split"
    assert normalized(cute_mma_dag_split="cluster")["cute_mma_dag_epilogue"] == "row"
    assert normalized(cute_mma_dag_warps=4)["cute_mma_dag_epilogue"] == "row"
    assert normalized(cute_mma_dag_cluster=1)["cute_mma_dag_epilogue"] == "row"
    # The render: every warp an epilogue warp over its half of the 256
    # columns, each thread's pair (its half's sum, and second moment about
    # the half's own mean) into the round's slabs at [tile][half][row], the
    # sixteen halves read back and combined in column order.
    config = helion.Config(**normalized())
    source = _source(bound, config)
    body, versions = _checked_body(bound, config)
    assert versions == [], versions[:3]
    _assert_tmem_hardware_order(bound, program, body, [128, 64], split=True)
    body = _kernel_body(source)
    _assert_in_order(
        body,
        [
            "md_epi = md_warp < 8",
            "md_crank = cutlass.Int32(cute.arch.block_idx()[0]) % 8",
            "md_cb0 = md_warp // 4 * 128",
            "md_a2 = md_crank * 256",
            "for md_i in cutlass.range(0, 32):",
            # One ticket per CTA, as in the row layout: eight tiles a
            # launch share a generation.
            "md_fxw = cutlass.Int64((md_fxk >> 3) * 2 + 1) << 32",
            "/ cutlass.Float32(128.0)",
            "md_fx = md_ws + cutlass.Int64(0 * md_rows + md_mtile) * 16384",
            f"{RT}.st_relaxed_gpu_b64(md_fx + cutlass.Int64((md_crank * 2 + md_warp // 4) * 128 + md_row128) * 8, ",
            "md_fx_1 = md_ws + cutlass.Int64(1 * md_rows + md_mtile) * 16384",
            f"{RT}.st_relaxed_gpu_b64(md_fx_1 + cutlass.Int64((md_crank * 2 + md_warp // 4) * 128 + md_row128) * 8, ",
            "cute.arch.barrier()",
            # Every warp is in the epilogue and holds its half row in
            # registers: the tensor memory goes at the round.
            f"{P}.tcgen05_dealloc(",
            "cute.arch.barrier()",
            f"{RT}.spin_cycles_u32(cutlass.Uint32({dag.MMA_DAG_FIXUP_SETTLE_DEFAULT}))",
            f"md_fw = {RT}.ld_relaxed_gpu_b64(md_fx + cutlass.Int64(0 + md_row128) * 8)",
            f"{RT}.ld_relaxed_gpu_b64(md_fx + cutlass.Int64(1920 + md_row128) * 8)",
            f"{RT}.ld_relaxed_gpu_b64(md_fx_1 + cutlass.Int64(1920 + md_row128) * 8)",
            "while md_fb != 0:",
            # Chan's combine over halves of 128 columns.
            "* cutlass.Float32(64.0)",
            "/ cutlass.Float32(256.0)",
            "md_vv0 = ",
            "md_vv1 = ",
        ],
    )
    # One ticket; the sixteen halves of two slabs per read, the speculative
    # one and the loop's.
    assert body.count(f"{RT}.atom_add_relaxed_gpu_u32(") == 1
    assert body.count(f"{RT}.ld_relaxed_gpu_b64(") == 64
    assert body.count(f"{RT}.st_relaxed_gpu_b64(") == 2
    assert body.count(f"{P}.tcgen05_dealloc(") == 1
    epilogue = body[body.index("md_cn = md_cn + 1") :]
    # A thread's half row: two 64-column loads, sixteen staged packets.
    assert epilogue.count(f"{P}.tcgen05_ld(") == 2
    assert epilogue.count(f"{WARP_RT}.sts_v4_b32(") == 16
    host = source[source.index("def _matmul_layernorm(") :]
    assert "block=(256, 1, 1)" in host, host
    assert (
        "{'kind': 'helion_mma_dag_fixup', 'param': 'md_ws', 'tiles': 8, "
        "'rounds': 1, 'slabs': 4, 'rows': 256, 'counters': 1}" in source
    )
    # The cluster form of the same config is declined, should a caller get
    # past the normalization.
    cluster = helion.Config(**{**config.config, "cute_mma_dag_split": "cluster"})
    with (
        patch.object(type(spec), "normalize", lambda *args, **kwargs: None),
        pytest.raises(Exception, match="split epilogue"),
    ):
        _source(bound, cluster)
    # The seeds: the first seed's fixup grid once more, at eight warps under
    # the split epilogue.
    seeds = [dict(seed.config) for seed in spec.compiler_seed_configs]
    split = [
        seed
        for seed in seeds
        if seed.get("cute_mma_dag_epilogue") == "split"
        and seed["cute_mma_dag_split"] == "fixup"
    ]
    assert len(split) == 1
    (seed,) = split
    first = seeds[0]
    assert seed["block_sizes"] == first["block_sizes"]
    assert seed["cute_mma_dag_cluster"] == first["cute_mma_dag_cluster"] == 8
    assert seed["cute_mma_dag_split"] == "fixup" and seed["cute_mma_dag_warps"] == 8
    assert seed["cute_mma_dag_stages"] == first["cute_mma_dag_stages"]
    with bound.env:
        assert (
            spec.normalized_config(helion.Config(**seed)).config[
                "cute_mma_dag_epilogue"
            ]
            == "split"
        )


def test_the_pair_split_is_offered_where_one_plain_k_loop_feeds_the_grid() -> None:
    # ``cute_mma_dag_split = "pair"``: the fixup grid whose adjacent row
    # tiles are two-CTA clusters issuing one cta_group::2 MMA.  Its subject
    # is the program whose one dot accumulates in a plain K loop over two
    # loaded 16-bit tiles, the B columns along the split axis; its tile has
    # 128 rows, an even row tile count and whole 128-byte slabs in half of
    # the B tile; it keeps one tile per CTA in program order.
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    found = regions.region_pair(program)
    assert found is not None
    (dot,) = program.dots
    assert found == (dot, dot.b)
    assert dag.pair_admitted(facts)
    item = facts.tcgen05.items[facts.tcgen05.pair_item]
    assert item.kind == regions.ITEM_TILE and item.copies == 0 and not item.halved
    assert item.cols == facts.split_axis
    # A CTA of the pair stages half of the B tile: 16 KiB of A and 16 KiB of
    # B per K64 slot where the one-CTA grid stages 16 + 32.
    sizes: dict[int, object] = {0: 128, 1: 64}
    assert dag.apply_mma_dag_cluster(facts, sizes, 8, "pair") is None
    assert sizes[2] == 256
    resolved = [
        cast("int", facts.block_size(index, sizes)) for index in range(len(facts.axes))
    ]
    plain = regions.region_smem_bytes(facts, resolved, 4)
    paired = regions.region_smem_bytes(facts, resolved, 4, pair=True)
    assert plain - paired == 4 * 16384 - regions.PAIR_BARRIER_BYTES
    # Six K64 slots fit where the one-CTA grid holds four.
    assert dag.mma_dag_config_reason(facts, sizes, 8, 6, "tcgen05", pair=True) is None
    reason = dag.mma_dag_config_reason(facts, sizes, 8, 6, "tcgen05")
    assert reason is not None and reason.knob == dag.MMA_DAG_STAGES_KEY
    reason = dag.mma_dag_config_reason(facts, sizes, 8, 8, "tcgen05", pair=True)
    assert reason is not None and reason.knob == dag.MMA_DAG_STAGES_KEY
    # A K loop whose bound follows the row tile gives the two CTAs of a pair
    # different trip counts, and the leader issues the MMAs of both: such a
    # program keeps the one-CTA grid.
    causal = _bind_fn(causal_full_slice_gemm, (_cpu(256, 256), _cpu(256, 1024)))
    causal_facts = causal.config_spec.cute_mma_dag_facts
    assert causal_facts is not None and dag.fixup_admitted(causal_facts)
    assert regions.region_pair(_match(causal)) is None
    assert not dag.pair_admitted(causal_facts)
    # So does a program under a root guard, over a runtime-range loop or a
    # row-mapped tile (``MmaDagProgram.region_forms``): the leader would
    # issue for a peer whose guard is false, and the staged side vectors'
    # first loop may run no trip.
    assert not program.region_forms
    assert regions.side_stage_candidates(program, resolved)
    guarded = dataclasses.replace(program, guard=dot.node)
    assert guarded.region_forms
    assert regions.region_pair(guarded) is None
    assert regions.side_stage_candidates(guarded, resolved) == ()
    # 64-row tiles, an odd row tile count, a half tile that is no whole
    # slab, the warp mode and the other schedules are refused.
    reason = dag.mma_dag_config_reason(
        facts, {0: 64, 1: 64, 2: 256}, 8, 2, "tcgen05", pair=True
    )
    assert reason is not None and "row tiles of 128 rows" in reason
    odd = dataclasses.replace(
        facts,
        axes=tuple(
            dataclasses.replace(axis, extent=128 * 15)
            if axis.kind == dag.AXIS_ROOT
            else axis
            for axis in facts.axes
        ),
    )
    reason = dag.apply_mma_dag_cluster(odd, {0: 128, 1: 64}, 8, "pair")
    assert reason is not None and "an odd count" in reason
    assert dag.apply_mma_dag_cluster(odd, {0: 128, 1: 64}, 8, "fixup") is None
    reason = dag.mma_dag_config_reason(
        facts, {0: 128, 1: 64, 2: 64}, 8, 2, "tcgen05", pair=True
    )
    assert reason is not None and "whole 128-byte slabs" in reason
    reason = dag.mma_dag_config_reason(facts, sizes, 4, 2, "warp", pair=True)
    assert reason is not None and reason.knob == dag.MMA_DAG_SPLIT_KEY
    for knobs, key in (
        ({"lookahead": "on"}, dag.MMA_DAG_LOOKAHEAD_KEY),
        ({"persistent": True}, dag.MMA_DAG_PERSISTENT_KEY),
    ):
        reason = regions.region_config_reason(
            facts,
            resolved,
            4,
            pair=True,
            lookahead=knobs.get("lookahead") == "on",
            persistent=bool(knobs.get("persistent")),
        )
        assert reason is not None and reason.knob == key, (knobs, reason)
    # A program with another reader of the ring, or without the split axis
    # under the dot's columns, has no pair: no choice, no seed.
    head_sum = _bind_head_sum()
    head_facts = head_sum.config_spec.cute_mma_dag_facts
    assert head_facts is not None and head_facts.tcgen05 is not None
    assert regions.region_pair(_match(head_sum)) is None
    assert head_facts.tcgen05.pair_item == -1 and not dag.pair_admitted(head_facts)
    head_split = head_sum.config_spec.cute_mma_dag_split
    assert head_split is None or "pair" not in head_split.choices
    batched = dataclasses.replace(
        facts, axes=(dag.AxisFacts(7, dag.AXIS_LEAD, 4), *facts.axes)
    )
    assert not dag.pair_admitted(batched)

    def normalized(**knobs: object) -> dict[str, object]:
        config = _config(128, 64, warps=8, stages=6, cute_mma_dag_cluster=8)
        values = {
            **config.config,
            "cute_mma_dag_split": "pair",
            "cute_mma_dag_epilogue": "split",
            **knobs,
        }
        with bound.env:
            spec.normalize(values, _fix_invalid=True)
        return values

    kept = normalized()
    assert (kept["cute_mma_dag_split"], kept["cute_mma_dag_stages"]) == ("pair", 6)
    assert kept["cute_mma_dag_epilogue"] == "split"
    with bound.env:
        spec.normalize(dict(kept))
    # A ring deeper than the pair's shared memory sheds stages, not the pair.
    deep = normalized(cute_mma_dag_stages=8)
    assert (deep["cute_mma_dag_split"], deep["cute_mma_dag_stages"]) == ("pair", 6)
    with bound.env, pytest.raises(InvalidConfig, match="shared memory"):
        spec.normalize(
            {**kept, "cute_mma_dag_stages": 8},
        )
    # What the pair cannot run falls back to the one-CTA grid over the same
    # tile (64-row tiles), which the tile repair then judges (six stages of
    # the one-CTA slots do not fit: the repair sheds stages there).
    rows64 = normalized(block_sizes=[64, 64], cute_mma_dag_stages=2)
    assert rows64["cute_mma_dag_split"] == "fixup" and rows64["block_sizes"] == [64, 64]
    assert rows64["cute_mma_dag_cluster"] == 8
    # The whole axis in one CTA has no split to pair.
    whole = _bind_mln(256, 256, 256)
    values = {
        **_config(128, 64, warps=8, stages=4, cute_mma_dag_cluster=1).config,
        "cute_mma_dag_split": "pair",
    }
    with whole.env:
        whole.config_spec.normalize(values, _fix_invalid=True)
    assert values["cute_mma_dag_split"] == "cluster"
    # The lookahead and the persistent launch are the one-CTA grid's: the
    # knobs are shed, the pair stays.
    for knob, value, off in (
        ("cute_mma_dag_lookahead", "on", "off"),
        ("cute_mma_dag_persistent", 1, 0),
    ):
        shed = normalized(**{knob: value})
        assert shed["cute_mma_dag_split"] == "pair" and shed[knob] == off, (knob, shed)
    # The seeds: the first seed's grid once more as pairs, under the split
    # epilogue, at the deepest ring its slots admit.
    # (And its twins: one with the K loop's L2 prefetch, one with the
    # longest pause ahead of the exchange round's read.)
    seeds = [dict(seed.config) for seed in spec.compiler_seed_configs]
    pairs = [seed for seed in seeds if seed.get("cute_mma_dag_split") == "pair"]
    assert len(pairs) == 3
    seed, twin, late = pairs
    assert "cute_mma_dag_ring_prefetch" not in seed
    assert "cute_mma_dag_fixup_settle" not in seed
    assert twin == {**seed, "cute_mma_dag_ring_prefetch": 4}
    assert late == {**seed, "cute_mma_dag_fixup_settle": 1000}
    assert seed["block_sizes"] == seeds[0]["block_sizes"] == [128, 64]
    assert seed["cute_mma_dag_cluster"] == seeds[0]["cute_mma_dag_cluster"] == 8
    assert seed["cute_mma_dag_warps"] == 8 and seed["cute_mma_dag_epilogue"] == "split"
    assert seed["cute_mma_dag_stages"] == 6 > seeds[0]["cute_mma_dag_stages"]
    with bound.env:
        again = spec.normalized_config(helion.Config(**seed)).config
    assert again["cute_mma_dag_split"] == "pair" and again["cute_mma_dag_stages"] == 6


def _matmul_layernorm_fixed_root(
    x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """``_matmul_layernorm`` with its row tile fixed in the kernel."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m, block_size=128):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        mean = acc.sum(dim=-1, keepdim=True) / n
        centered = acc - mean
        var = (centered * centered).sum(dim=-1, keepdim=True) / n
        normalized = centered * torch.rsqrt(var + 1e-5)
        out[tile_m, :] = (
            normalized * weight[:].to(torch.float32) + bias[:].to(torch.float32)
        ).to(out.dtype)
    return out


def _pair_seeds(bound: BoundKernel) -> list[dict[str, object]]:
    return [
        seed.config
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_mma_dag_split") == "pair"
    ]


def _matmul_layernorm_offset_rows(
    x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """``_matmul_layernorm`` over the rows of ``x`` three below the tile's."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m.index + 3, tile_k], y[tile_k, :])
        mean = acc.sum(dim=-1, keepdim=True) / n
        centered = acc - mean
        var = (centered * centered).sum(dim=-1, keepdim=True) / n
        normalized = centered * torch.rsqrt(var + 1e-5)
        out[tile_m, :] = (
            normalized * weight[:].to(torch.float32) + bias[:].to(torch.float32)
        ).to(out.dtype)
    return out


def test_the_pair_split_has_no_subject_where_an_index_picks_the_rows() -> None:
    # Rows at an offset from the tile's are staged by a pass (the sync
    # route), which a pair's CTAs do not run: no pair item and no choice,
    # and the other splits stay.
    bound = _bind_fn(_matmul_layernorm_offset_rows, _mln_args(512, 512, 1024))
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    program = _match(bound)
    (dot,) = program.dots
    assert dot.a.load is not None and dot.a.load.gather is not None
    assert regions.region_pair(program) is None
    assert facts.tcgen05.pair_item == -1 and not dag.pair_admitted(facts)
    assert dag.fixup_admitted(facts)
    split = bound.config_spec.cute_mma_dag_split
    assert split is not None and "pair" not in split.choices


def test_the_pair_split_falls_back_where_tma_cannot_stage_a_tile() -> None:
    # The pair's tiles reach the ring by TMA alone: a source whose rows are
    # no whole 16-byte packets apart takes the synchronous pass, which the
    # planner refuses under the pair.  Such a bind keeps the kernel's config
    # space (its alignment is no part of it: ``autotune_multi`` compares the
    # fingerprints of its cases), is seeded no pair, and its normalization
    # falls back to the one-CTA grid (the pair was seeded and kept, and
    # every one of those configs failed to compile).
    pair = _config(128, 64, warps=4, stages=3, cute_mma_dag_cluster=8)
    pair = helion.Config(**{**pair.config, "cute_mma_dag_split": "pair"})
    aligned = _bind_fn(_matmul_layernorm, _mln_args(512, 512, 2048))
    assert dag.pair_bind_reason(aligned.config_spec.cute_mma_dag_facts) is None
    assert _pair_seeds(aligned)
    # An fp16 B of 2049 columns read through its first 2048: 4098-byte rows.
    y = torch.empty((512, 2049), dtype=torch.float16, device=CPU_DEVICE)[:, :2048]
    bound = _bind_fn(_matmul_layernorm, _mln_args(512, 512, 2048, y=y))
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert dag.pair_admitted(facts) and not facts.tcgen05.pair_direct
    assert spec.cute_mma_dag_split is not None
    assert spec.cute_mma_dag_split.choices == ("cluster", "fixup", "pair")
    assert spec.structural_fingerprint() == (
        aligned.config_spec.structural_fingerprint()
    )
    assert not _pair_seeds(bound)
    with bound.env, pytest.raises(InvalidConfig, match="staged by TMA"):
        spec.normalized_config(pair)
    repaired = dict(pair.config)
    with bound.env:
        spec.normalize(repaired, _fix_invalid=True)
    assert repaired["cute_mma_dag_split"] == "fixup"
    assert repaired["cute_mma_dag_cluster"] == 8
    _source(bound, helion.Config(**repaired))
    # One row expanded to 512: a stride of 0, which no tensor map describes.
    y = torch.empty((1, 2048), dtype=torch.float16, device=CPU_DEVICE).expand(512, -1)
    bound = _bind_fn(_matmul_layernorm, _mln_args(512, 512, 2048, y=y))
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert not facts.tcgen05.pair_direct
    assert not _pair_seeds(bound)
    repaired = dict(pair.config)
    with bound.env:
        spec.normalize(repaired, _fix_invalid=True)
    assert repaired["cute_mma_dag_split"] == "fixup"
    _source(bound, helion.Config(**repaired))


def test_the_pair_split_counts_the_row_tiles_of_a_tile_the_kernel_fixes() -> None:
    # A row tile whose size the kernel fixes is in no config's block sizes:
    # one 128-row tile over 128 rows is an odd count all the same (the
    # normalization kept the pair, which the planner then refused, and the
    # seeds held such pairs).
    bound = _bind_fn(_matmul_layernorm_fixed_root, _mln_args(128, 512, 2048))
    spec = bound.config_spec
    assert dag.pair_admitted(spec.cute_mma_dag_facts)
    assert not _pair_seeds(bound)
    config = helion.Config(
        block_sizes=[64],
        cute_mma_dag="tcgen05",
        cute_mma_dag_warps=4,
        cute_mma_dag_cluster=8,
        cute_mma_dag_split="pair",
    )
    with bound.env, pytest.raises(InvalidConfig, match="1 tiles of 128 rows"):
        spec.normalized_config(config)


def _causal_row_sum_in_the_k_loop(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``causal_full_slice_gemm`` with a row sum of the accumulator in every
    trip of its K loop."""
    m, k = a.size()
    n = hl.specialize(b.size(1))
    block_m = hl.register_block_size(m)
    block_k = hl.register_block_size(64, 64)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m in hl.tile(m, block_size=block_m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        s = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile((tile_m.id + 1) * block_m, block_size=block_k):
            acc = hl.dot(a[tile_m, tile_k], b[tile_k, :], acc=acc)
            s = s + acc.sum(-1)
        out[tile_m, :] = (acc * s[:, None]).to(out.dtype)
    return out


def test_a_looped_round_under_a_row_tiles_bound_keeps_to_the_cluster_split() -> None:
    # A program whose loop bound follows the row tile did not compile on the
    # fixup grid until the grid defined its trip counts.  With a row
    # reduction along the split axis inside a loop it is not admitted there
    # (the grid's counted round was run on the device under static and
    # loaded bounds alone): no split to choose, the portable cluster's
    # counts, no grid seed, and a grid config normalizes to the cluster
    # split, whose round counts itself too.
    args = (_cpu(256, 256), _cpu(256, 1024))
    bound = _bind_fn(_causal_row_sum_in_the_k_loop, args)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.looped_split_reduces
    assert any(loop.end is not None for loop in facts.loops)
    assert not dag.fixup_admitted(facts) and not dag.pair_admitted(facts)
    assert spec.cute_mma_dag_split is None
    assert spec.cute_mma_dag_cluster is not None
    assert spec.cute_mma_dag_cluster.choices == (1, 2, 4, 8)
    assert not any(
        seed.config.get("cute_mma_dag_split") in ("fixup", "pair")
        for seed in spec.compiler_seed_configs
    )
    grid = _config(128, 64, warps=4, stages=2, cute_mma_dag_cluster=4)
    grid = helion.Config(**{**grid.config, "cute_mma_dag_split": "fixup"})
    with bound.env, pytest.raises(InvalidConfig, match="cute_mma_dag_split"):
        spec.normalized_config(grid)
    repaired = dict(grid.config)
    with bound.env:
        spec.normalize(repaired, _fix_invalid=True)
    assert repaired.get("cute_mma_dag_split", "cluster") == "cluster"
    assert repaired["cute_mma_dag_cluster"] == 4
    body = _kernel_body(_source(bound, helion.Config(**repaired)))
    assert "for md_i in cutlass.range(0, md_trips0):" in body
    assert "md_cxi = md_cxi + 1" in body
    assert "md_fxi" not in body and "ld_relaxed_gpu_b64" not in body
    # The same loop without the reduction keeps the grid, and so do the
    # reduction at the root of a program whose loops are static and the
    # reduction inside a static loop (the grid's counted round).
    causal = _bind_fn(causal_full_slice_gemm, args)
    assert dag.fixup_admitted(causal.config_spec.cute_mma_dag_facts)
    static = _bind_mln(512, 512, 1024).config_spec.cute_mma_dag_facts
    assert not static.looped_split_reduces and dag.fixup_admitted(static)
    looped = _bind_fn(
        _row_sum_in_the_k_loop,
        (_cpu(512, 512), _cpu(512, 2048)),
    ).config_spec.cute_mma_dag_facts
    assert looped.looped_split_reduces and dag.fixup_admitted(looped)
    assert not any(loop.end is not None for loop in looped.loops)


def _row_sum_in_a_second_k_loop(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    """A plain K loop, then one whose every trip sums the accumulator's
    rows along the full-slice axis."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        s = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        for tile_j in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_j], z[tile_j, :])
            s = s + acc.sum(-1)
        out[tile_m, :] = (acc + (s + acc.sum(-1))[:, None]).to(out.dtype)
    return out


def test_the_new_split_configs_keep_off_a_round_inside_a_loop() -> None:
    # An exchange round inside a loop counts itself, and the fixup grid's
    # was run on the device on the configs the grid had before the pair,
    # the ring prefetch and the wider seed.  What is new on the splits puts
    # no config on a program with such a round: its first loop is a plain
    # streamed K loop, the ring prefetch's subject, and it has no prefetch
    # to choose; it is no pair's program and is seeded no wider fixup grid.
    f16 = torch.float16
    x = torch.empty((512, 512), dtype=f16, device=CPU_DEVICE)
    y = torch.empty((512, 1024), dtype=f16, device=CPU_DEVICE)
    bound = _bind_fn(_row_sum_in_a_second_k_loop, (x, y, y.clone()))
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.looped_split_reduces
    assert any(
        loop.passes == 0 and loop.chains == 0 and loop.contiguous
        for loop in facts.tcgen05.streamed
    )
    assert dag.mma_dag_ring_prefetch_reason(facts, "tcgen05") == (
        "a row reduction along the split axis runs inside a loop"
    )
    assert spec.cute_mma_dag_ring_prefetch is None
    assert not dag.pair_admitted(facts)
    assert not dag.pair_admitted(
        dataclasses.replace(
            _bind_mln(512, 512, 1024).config_spec.cute_mma_dag_facts,
            looped_split_reduces=True,
        )
    )
    split_block = facts.axes[facts.split_axis].block_id
    sizes = dict(zip(spec.block_sizes.valid_block_ids(), [128, 64, 64], strict=True))
    sizes[split_block] = 1024 // 8
    assert tc.tcgen05_wider_fixup_seed(facts, sizes) is None
    wider = dataclasses.replace(facts, looped_split_reduces=False)
    assert tc.tcgen05_wider_fixup_seed(wider, sizes) is not None
    seeds = [seed.config for seed in spec.compiler_seed_configs]
    assert not any(seed.get("cute_mma_dag_ring_prefetch") for seed in seeds)
    assert not any(seed.get("cute_mma_dag_split") == "pair" for seed in seeds)
    config = _config(128, 64, 64, warps=4, stages=3, cute_mma_dag_cluster=4)
    config = helion.Config(**{**config.config, "cute_mma_dag_ring_prefetch": 2})
    with bound.env, pytest.raises(InvalidConfig, match="cute_mma_dag_ring_prefetch"):
        spec.normalized_config(config)
    repaired = dict(config.config)
    with bound.env:
        spec.normalize(repaired, _fix_invalid=True)
    assert repaired.get("cute_mma_dag_ring_prefetch", 0) == 0


def _matmul_layernorm_row_tile_id(
    x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """``_matmul_layernorm`` plus the row tile's id in every element."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        mean = acc.sum(dim=-1, keepdim=True) / n
        centered = acc - mean
        var = (centered * centered).sum(dim=-1, keepdim=True) / n
        normalized = centered * torch.rsqrt(var + 1e-5)
        out[tile_m, :] = (
            normalized * weight[:].to(torch.float32)
            + bias[:].to(torch.float32)
            + tile_m.id
        ).to(out.dtype)
    return out


@pytest.mark.parametrize("split", ["cluster", "fixup", "pair"])
def test_a_row_tiles_id_is_the_row_tiles_on_every_grid(split: str) -> None:
    # The fixup and pair grids fold a row tile's N tiles (and a pair's two
    # row tiles) into the launch dim, so the launch index times the block
    # size, which the device function calls the tile's begin, is no row of
    # the CTA there: a recipe that reads ``tile.id`` got another id in every
    # N tile of one row tile.  It reads the base the grid decodes.
    bound = _bind_fn(_matmul_layernorm_row_tile_id, _mln_args(512, 512, 2048))
    config = _config(128, 64, warps=4, stages=3, cute_mma_dag_cluster=8)
    config = helion.Config(**{**config.config, "cute_mma_dag_split": split})
    with bound.env:
        config = bound.config_spec.normalized_config(config)
    assert config.config["cute_mma_dag_split"] == split
    body = _kernel_body(_source(bound, config))
    if split == "cluster":
        # The launch's first dim is the row tile.
        assert "md_a1 = cutlass.Int32(tile_offset_0)" in body
        assert " = tile_offset_0 // _BLOCK_SIZE_0" in body
        return
    assert "md_a1 = md_mtile * 128" in body
    assert " = md_a1 // _BLOCK_SIZE_0" in body
    assert "tile_offset_0" not in body


def test_pair_split_codegen() -> None:
    # The pair's kernel: the launch dim holds (row tile pair, N tile, half),
    # clusters of two; tensor memory allocated for the pair behind a cluster
    # barrier and freed once the peer arrived; the leader alone arms the slot
    # barriers (both CTAs' bytes), issues the M = 256 MMAs and commits to
    # both CTAs' barriers; every CTA loads its rows of A and its half of the
    # B columns with cta_group::2 boxes that complete on the leader's
    # barrier.  The epilogue and the fixup round are the one-CTA grid's.
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    config = _config(128, 64, warps=8, stages=6, cute_mma_dag_cluster=8)
    config = helion.Config(
        **{
            **config.config,
            "cute_mma_dag_split": "pair",
            "cute_mma_dag_epilogue": "split",
        }
    )
    with bound.env:
        config = spec.normalized_config(config)
    assert config.config["cute_mma_dag_split"] == "pair"
    source = _source(bound, config)
    body = _kernel_body(source)
    cta2 = f"{P}.CTAGroup.CTA_2"
    assert "CTA_1" not in body
    full = "md_full0 + (md_rk0 + 5) % 6"
    box0 = (
        f"{P}.cp_async_bulk_tensor_shared_cluster_global("
        "md_smem + (0 + md_rk0 % 6 * 32768 + "
    )
    bar0 = f"{RT}.cta2_mbar(md_full0 + md_rk0 % 6), [], group={cta2})"
    _assert_in_order(
        body,
        [
            "md_half = cutlass.Int32(cute.arch.block_idx()[0]) % 2",
            "md_crank = cutlass.Int32(cute.arch.block_idx()[0]) // 2 % 8",
            "md_mtile = cutlass.Int32(cute.arch.block_idx()[0]) // 16 * 2 + md_half",
            "md_rows = cutlass.Int32(cute.arch.grid_dim()[0]) // 8",
            "md_a1 = md_mtile * 128",
            "md_a2 = md_crank * 256",
            "md_full0 = cute.arch.alloc_smem(cutlass.Int64, 6, alignment=8)",
            "md_dlb = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)",
            f"{P}.mbarrier_init(md_dlb, 32)",
            f"{P}.fence_mbarrier_init()",
            "if md_warp == 0:",
            f"{P}.tcgen05_alloc(md_tslot, 256, group={cta2})",
            "cute.arch.cluster_arrive_relaxed()",
            "cute.arch.cluster_wait()",
            "cute.arch.barrier()",
            "if md_warp == 0:",
            f"{P}.tcgen05_relinquish_alloc_permit(group={cta2})",
            # The CTA's ticket of the launch, one per N tile of its row tile.
            (
                f"md_fxk = {RT}.atom_add_relaxed_gpu_u32(md_ws + "
                "cutlass.Int64(md_rows) * 32768 + cutlass.Int64(md_mtile) * 4, 1)"
            ),
            "n_dim=256, m_dim=256,",
            # The accumulator's seeds and a barrier of the cluster behind
            # both CTAs': the leader's batches accumulate into the peer's
            # tensor memory as well.
            f"{P}.tcgen05_st(",
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.BEFORE_THREAD_SYNC)",
            "cute.arch.cluster_arrive()",
            "cute.arch.cluster_wait()",
            # The ring prologue: five of the six slots, behind the cluster
            # barrier that set up the leader's barriers (it is not issued
            # at the kernel's entry, as the one-CTA grid's is).
            f"{RT}.mbar_wait(md_empty0 + md_rk0 % 6, md_rk0 // 6 & 1)",
            "if md_half == 0:",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + md_rk0 % 6, 65536)",
            box0
            + "0), md_tma0.get_ptr(), [cutlass.Int32(0 * 64), cutlass.Int32(md_a1)], "
            + bar0,
            box0
            + "16384), md_tma1.get_ptr(), "
            + "[cutlass.Int32(md_a2 + md_half * 128), cutlass.Int32(0 * 64)], "
            + bar0,
            box0
            + "24576), md_tma1.get_ptr(), "
            + "[cutlass.Int32(md_a2 + md_half * 128 + 64), cutlass.Int32(0 * 64)], "
            + bar0,
            "for md_i in cutlass.range(0, 32):",
            "if md_warp == 0 and md_half == 0:",
            f"{RT}.mbar_wait(md_full0 + md_st0, md_rd0)",
            f"{P}.tcgen05_mma({P}.Tcgen05MMAKind.F16, {cta2}, md_acc0, ",
            f"{P}.tcgen05_commit(md_empty0 + md_st0, multicast_mask=3, group={cta2})",
            # The refill: every CTA's producer warp, behind its own copy of
            # the slot's barrier (the leader's commit arrives on both).
            "if md_warp == 1:",
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 + 5) % 6, (md_rk0 + 5) // 6 & 1)",
            "if md_half == 0:",
            f"{P}.mbarrier_arrive_expect_tx({full}, 65536)",
            f"{RT}.cta2_mbar({full}), [], group={cta2})",
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 - 1) % 6, (md_rk0 - 1) // 6 + 1 & 1)",
            "if md_warp == 0 and md_half == 0:",
            f"{P}.tcgen05_commit(md_cb, multicast_mask=3, group={cta2})",
            # The epilogue and the round, the one-CTA grid's.
            "md_fxw = cutlass.Int64((md_fxk >> 3) * 2 + 1) << 32",
            "md_fx = md_ws + cutlass.Int64(0 * md_rows + md_mtile) * 16384",
            f"{RT}.st_relaxed_gpu_b64(md_fx + cutlass.Int64((md_crank * 2 + md_warp // 4) * 128 + md_row128) * 8, ",
            "cute.arch.barrier()",
            f"{RT}.spin_cycles_u32(cutlass.Uint32({dag.MMA_DAG_FIXUP_SETTLE_DEFAULT}))",
            f"md_fw = {RT}.ld_relaxed_gpu_b64(md_fx + cutlass.Int64(0 + md_row128) * 8)",
            "while md_fb != 0:",
            f"{P}.cp_async_bulk_tensor_global_shared_cta(md_tma2.get_ptr(), ",
            # The exit: the pair's tensor memory goes once both are done (the
            # round does not release it: the two CTAs of a pair are of two
            # row tiles).
            "cute.arch.mbarrier_arrive(md_dlb, md_half ^ 1)",
            f"{RT}.mbar_wait(md_dlb, 0)",
            f"{P}.tcgen05_dealloc(md_acc0, 256, group={cta2})",
        ],
    )
    # Three boxes per slot and CTA: one of A, two 64-column slabs of B.
    assert body.count(f"{P}.cp_async_bulk_tensor_shared_cluster_global(") == 6 * 3
    assert f"{P}.cp_async_bulk_tensor_shared_cta_global(" not in body
    assert body.count(f"{P}.tcgen05_mma(") == 4
    assert "'tma1_box': [64, 64]" in source
    # The launch: sixteen row tiles times eight N tiles in one dim, in
    # clusters of two; the workspace as on the one-CTA grid.
    host = source[source.index("def _matmul_layernorm(") :]
    assert "_helion__matmul_layernorm._helion_cute_cluster_shape = (2, 1, 1)" in source
    assert "_launcher(_helion__matmul_layernorm, ((16,)[0] * 8,), " in host, host
    assert (
        "{'kind': 'helion_mma_dag_fixup', 'param': 'md_ws', 'tiles': 8, "
        "'rounds': 1, 'slabs': 4, 'rows': 256, 'counters': 1}" in source
    )
    # The one release, at the kernel's end, and no ring issued at its entry.
    assert body.count(f"{P}.tcgen05_dealloc(") == 1
    assert body.index(f"{P}.tcgen05_dealloc(") > body.index("while md_fb != 0:")
    assert body.index(f"{P}.tcgen05_alloc(") < body.index(
        f"{RT}.mbar_wait(md_empty0 + md_rk0 % 6, md_rk0 // 6 & 1)"
    )
    # The one-CTA grid's render of the same tile is unchanged by the mode's
    # existence: one-CTA MMAs, its own barrier for every box.
    fixup = helion.Config(
        **{**config.config, "cute_mma_dag_split": "fixup", "cute_mma_dag_stages": 4}
    )
    plain = _kernel_body(_source(bound, fixup))
    assert "CTA_2" not in plain and "md_half" not in plain and "md_dlb" not in plain
    assert "cluster" not in plain.replace("_helion_cute_cluster", "")
    # The planner fails closed for a caller past the normalization.
    persistent = helion.Config(**{**config.config, "cute_mma_dag_persistent": 1})
    with (
        patch.object(type(spec), "normalize", lambda *args, **kwargs: None),
        pytest.raises(Exception, match="cute_mma_dag_persistent|pair"),
    ):
        _source(bound, persistent)


def test_the_plain_k_loops_idle_warps_prefetch_the_ring_into_l2() -> None:
    # ``cute_mma_dag_ring_prefetch``: in a plain streamed K loop warp 0
    # issues the MMAs and warp 1 refills the ring; the other warps touch the
    # source lines of the tiles d iterations past the refill's with
    # prefetch.global.L2, one warp per tile, behind the refill's own wait.
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None
    assert spec.cute_mma_dag_ring_prefetch is not None
    assert spec.cute_mma_dag_ring_prefetch.choices == (0, 2, 4, 6)
    assert dag.mma_dag_ring_prefetch_reason(facts, "tcgen05") is None
    reason = dag.mma_dag_ring_prefetch_reason(facts, "warp")
    assert reason is not None and "warp mode" in reason
    with bound.env:
        default = spec.default_config().config
        assert default.get("cute_mma_dag_ring_prefetch", 0) == 0
        base = {
            **_config(128, 64, warps=8, stages=4, cute_mma_dag_cluster=8).config,
            "cute_mma_dag_split": "fixup",
            "cute_mma_dag_epilogue": "split",
        }
        kept = {**base, "cute_mma_dag_ring_prefetch": 2}
        spec.normalize(kept)
        assert kept["cute_mma_dag_ring_prefetch"] == 2
        with pytest.raises(InvalidConfig, match="cute_mma_dag_ring_prefetch must be"):
            spec.normalize({**base, "cute_mma_dag_ring_prefetch": 3})
        repaired = {**base, "cute_mma_dag_ring_prefetch": 3}
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired["cute_mma_dag_ring_prefetch"] == 0
        off = {
            "block_sizes": [64, 64],
            "cute_mma_dag": "off",
            "cute_mma_dag_ring_prefetch": 4,
        }
        spec.normalize(off, _fix_invalid=True)
        assert off["cute_mma_dag_ring_prefetch"] == 0
    # A program whose K loop's tiles take a pass has no idle warps: no knob.
    tc = facts.tcgen05
    assert tc is not None
    passed = dataclasses.replace(
        facts,
        tcgen05=dataclasses.replace(
            tc,
            streamed=tuple(dataclasses.replace(loop, passes=1) for loop in tc.streamed),
        ),
    )
    reason = dag.mma_dag_ring_prefetch_reason(passed, "tcgen05")
    assert reason is not None and "plain loaded tiles" in reason
    # Nor has one whose K loop walks a runtime range in steps or reads a
    # row-mapped tile: the prefetch computes a later trip's lines from tiles
    # that lie one tile apart a trip.
    assert all(loop.contiguous for loop in tc.streamed)
    program = _match(bound)
    (k_loop,) = program.loops
    assert regions.streamed_loop_contiguous(program, k_loop)
    stepped = dataclasses.replace(k_loop, step=sympy.Integer(4))
    assert not regions.streamed_loop_contiguous(program, stepped)
    scattered = dataclasses.replace(
        facts,
        tcgen05=dataclasses.replace(
            tc,
            streamed=tuple(
                dataclasses.replace(loop, contiguous=False) for loop in tc.streamed
            ),
        ),
    )
    reason = dag.mma_dag_ring_prefetch_reason(scattered, "tcgen05")
    assert reason is not None and "plain loaded tiles" in reason
    # The render on the one-CTA grid (four stages: the refill is three
    # iterations ahead, the prefetch two more): warp 2 the A tile's 128 rows
    # (one line a row, four rows a thread), warp 3 the 64 K rows of the B
    # tile (512 bytes: four lines a row, two rows a thread).
    config = helion.Config(**kept)
    body = _kernel_body(_source(bound, config))
    plain = _kernel_body(_source(bound, helion.Config(**base)))
    assert f"{P}.prefetch_l2(" not in plain
    # The pace is the producer's progress word (the running count of the
    # iteration whose refill it is at, published ahead of its wait for the
    # slot's previous reader), which only grows: a prefetch warp that falls
    # behind runs on -- and skips a tile the refill has requested -- where
    # a wait on the slot's barrier would be for a phase that has come and
    # gone.  The poll is a volatile load: ptxas drops a polling loop over a
    # plain ld.shared.
    wait = f"{RT}.mbar_wait(md_empty0 + (md_rk0 + 3) % 4, (md_rk0 + 3) // 4 & 1)"
    pace = f"md_rpl = {RT}.spin_until_progress(md_rpa, md_rk0)"
    a_line = (
        f"{P}.prefetch_l2(cutlass.inttoptr(md_base + cutlass.Int64(md_i + 5) * 128 + "
    )
    b_line = f"{P}.prefetch_l2(cutlass.inttoptr(md_base_1 + cutlass.Int64(md_i + 5) * 262144 + "
    _assert_in_order(
        body,
        [
            "md_rpw = cute.arch.alloc_smem(cutlass.Int32, 1, alignment=4)",
            "md_rpa = cutlass.Int32(md_rpw.toint())",
            f"{WARP_RT}.sts_b32(md_rpa, cutlass.Uint32(4294967295))",
            f"{P}.fence_mbarrier_init()",
            "for md_i in cutlass.range(0, 32):",
            "if md_warp == 1:",
            # The pace of every iteration, the first one's too: this grid's
            # prologue is issued at the kernel's entry and fills all four
            # slots, so the first iteration has no refill to stand behind.
            "if md_i + 3 < 32 - 0:",
            f"{WARP_RT}.sts_b32(md_rpa, cutlass.Uint32(md_rk0))",
            "if 0 < md_i and md_i + 3 < 32 - 0:",
            wait,
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 3) % 4, ",
            "if md_warp == 2:",
            "if md_i + 5 < 32 - 0:",
            pace,
            "if md_rpl - md_rk0 < 2:",
            a_line + "cutlass.Int64(md_lane) * 4096, 1, cutlass.Uint8))",
            a_line + "cutlass.Int64(md_lane + 96) * 4096, 1, cutlass.Uint8))",
            "if md_warp == 3:",
            "if md_i + 5 < 32 - 0:",
            pace,
            "if md_rpl - md_rk0 < 2:",
            b_line + "cutlass.Int64(md_lane) * 4096, 1, cutlass.Uint8))",
            b_line + "cutlass.Int64(md_lane) * 4096 + 384, 1, cutlass.Uint8))",
            b_line + "cutlass.Int64(md_lane + 32) * 4096 + 384, 1, cutlass.Uint8))",
            "md_rk0 = md_rk0 + 1",
        ],
    )
    assert body.count(f"{P}.prefetch_l2(") == 4 + 8
    # (The wait stands once in the entry prologue, for its fourth slot.)
    assert body.count(wait) == 2 and body.count(pace) == 2
    # Everything else is the kernel without the knob.
    start = body.index("        if md_warp == 2:\n")
    end = body.index("        md_rk0 = md_rk0 + 1\n", start)
    stripped = body[:start] + body[end:]
    for line in (
        "    md_rpw = cute.arch.alloc_smem(cutlass.Int32, 1, alignment=4)\n",
        "    md_rpa = cutlass.Int32(md_rpw.toint())\n",
        f"        {WARP_RT}.sts_b32(md_rpa, cutlass.Uint32(4294967295))\n",
        "                if md_i + 3 < 32 - 0:\n",
        f"                    {WARP_RT}.sts_b32(md_rpa, cutlass.Uint32(md_rk0))\n",
    ):
        assert stripped.count(line) == 1, line
        stripped = stripped.replace(line, "")
    assert stripped == plain
    runtime = Path(regions.__file__).with_name("_mma_dag_tcgen05_runtime.py")
    assert "progress = lds_volatile_s32(smem_address)" in runtime.read_text()
    ptx = Path(regions.__file__).parent / "device" / "ptx.py"
    assert '"ld.volatile.shared.s32 $0, [$1];"' in ptx.read_text()
    # Under the pair split a CTA prefetches its own half of the B tile.
    pair = {
        **base,
        "cute_mma_dag_split": "pair",
        "cute_mma_dag_stages": 6,
        "cute_mma_dag_ring_prefetch": 4,
    }
    with bound.env:
        spec.normalize(pair)
    body = _kernel_body(_source(bound, helion.Config(**pair)))
    half = (
        f"{P}.prefetch_l2(cutlass.inttoptr(md_base_1 + cutlass.Int64(md_i + 9) * 262144 + "
        "cutlass.Int64(md_half) * 256 + cutlass.Int64(md_lane) * 4096"
    )
    assert half + ", 1, cutlass.Uint8))" in body
    assert half + " + 128, 1, cutlass.Uint8))" in body
    assert body.count(f"{P}.prefetch_l2(") == 4 + 4


def test_whole_axis_keeps_the_plain_launch() -> None:
    bound = _bind_mln(128, 256, 256)
    spec = bound.config_spec
    assert spec.cute_mma_dag_cluster is not None
    source = _source(bound, _mln_config(64, 64, 2, 1))
    body = _kernel_body(source)
    assert "block_idx()[1]" not in body and "md_clb" not in body
    assert "cluster" not in body
    assert "_helion_cute_cluster_shape" not in source
    # The row sums stay CTA-local; the chains read them as the thread's row.
    _assert_in_order(
        body,
        [
            f"{P}.tcgen05_ld(",
            "cute.arch.shuffle_sync_bfly(",
            "md_vv0 = ",
            " - md_vv0",
            "cute.arch.shuffle_sync_bfly(",
            "md_vv1 = ",
            " * md_vv1",
        ],
    )
    assert f"{RT}.lds_cluster_f32(" not in body
    # Two CTAs along the axis (128 columns each) are a legal slice too.
    split = _kernel_body(_source(bound, _mln_config(64, 64, 2, 2)))
    assert "md_a2 = cutlass.Int32(cute.arch.block_idx()[1]) * 128" in split
    assert f"{P}.mbarrier_init(md_clb, 1)" in split


def test_epilogue_side_vectors_load_in_packets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # weight[:] / bias[:] along the fragment's columns, where the CTA does
    # not stage them in shared memory (no room: the next test): eight fp16
    # elements per 16-byte load at the thread's static columns, the
    # elements read from registers; nothing else of the epilogue changes.
    monkeypatch.setattr(regions, "side_stage_candidates", lambda program, sizes: ())
    bound = _bind_mln(2048, 2048, 2048)
    body = _kernel_body(_source(bound, _mln_config(64, 32, 4, 8)))
    epilogue = body[body.index("md_cn = md_cn + 1") :]
    # 128 columns per thread (a 64-row fragment reads half rows), two vectors.
    assert epilogue.count(f"{WARP_RT}.ldg_v4_b32(") == 32
    assert f"{WARP_RT}.ldg_f16_as_f32(" not in epilogue
    assert epilogue.count(f"{WARP_RT}.unpack_f16x2(") == 128
    # The first packet of each vector starts at the half-row's first column.
    assert "cutlass.Int64((md_cb0 + 0)) * 2" in epilogue or "(md_cb0 + 0)" in epilogue
    # A 128-row fragment holds whole rows: columns are plain integers.
    body = _kernel_body(_source(bound, _mln_config(128, 32, 2, 8)))
    epilogue = body[body.index("md_cn = md_cn + 1") :]
    assert epilogue.count(f"{WARP_RT}.ldg_v4_b32(") == 64
    assert f"{WARP_RT}.ldg_f16_as_f32(" not in epilogue


def _fixup_config(
    warps: int, stages: int, cluster: int, epilogue: str = "row"
) -> helion.Config:
    config = _config(128, 64, warps=warps, stages=stages, cute_mma_dag_cluster=cluster)
    return helion.Config(
        **{
            **config.config,
            "cute_mma_dag_split": "fixup",
            "cute_mma_dag_epilogue": epilogue,
        }
    )


def test_side_vectors_are_staged_as_fp32_in_shared_memory() -> None:
    # weight[:] / bias[:] of the row epilogue, widened once per CTA: thread
    # t converts column t of the tile behind the K loop's ring prologue (the
    # first tiles' latency hides the two global loads), a CTA barrier
    # publishes the buffers, and the epilogue threads read fp32 packets from
    # shared memory -- no global packet, unpack or conversion per element
    # and thread (256 of the split thread's 1320 instructions at 128
    # columns), and no global load under the output's TMA store.
    bound = _bind_mln(2048, 2048, 2048)
    body = _kernel_body(_source(bound, _fixup_config(8, 4, 8, "split")))
    for index in range(2):
        assert (
            f"md_sd{index} = cute.arch.alloc_smem(cutlass.Float32, 256, alignment=16)"
            in body
        )
    prologue, loop = body.split("for md_i in cutlass.range(0, 32):", 1)
    epilogue = loop[loop.index("md_cn = md_cn + 1") :]
    # The staging follows the ring prologue's last issue and precedes the
    # loop, with its own barrier.
    issue = prologue.rindex(f"{P}.cp_async_bulk_tensor_shared_cta_global(")
    staging = prologue[issue:]
    assert staging.count(f"{WARP_RT}.sts_f32(md_sp") == 2
    for index in range(2):
        assert (
            f"{WARP_RT}.sts_f32(md_sp{index} + md_tidx * 4, {WARP_RT}.ldg_f16_as_f32("
            in staging
        )
    assert "cutlass.Int64(md_tidx) * 2, nc=True))" in staging
    assert staging.rstrip().endswith("cute.arch.barrier()")
    assert f"{WARP_RT}.sts_f32(md_sp" not in prologue[:issue]
    # Behind a dependent launch's wait the staging takes the ordinary load:
    # ptxas may issue a read-only one ahead of the wait
    # (``pdl_ops.pdl_allows_noncoherent_loads``).
    waiting = _fixup_config(8, 4, 8, "split")
    waiting = helion.Config(**{**waiting.config, "cute_pdl": True})
    waiting_body = _kernel_body(_source(bound, waiting))
    staged = [
        line for line in waiting_body.splitlines() if f"{WARP_RT}.sts_f32(md_sp" in line
    ]
    assert len(staged) == 2
    for line in staged:
        assert f"{WARP_RT}.ldg_f16_as_f32(" in line
        assert line.endswith("cutlass.Int64(md_tidx) * 2))")
    assert waiting_body.index("cute.arch.griddepcontrol_wait()") < waiting_body.index(
        staged[0]
    )
    # 128 columns per thread: sixteen four-wide packets per vector, at the
    # thread's first column plus the packet's.
    assert f"{WARP_RT}.ldg_v4_b32(" not in epilogue
    assert f"{WARP_RT}.unpack_f16x2(" not in epilogue
    assert epilogue.count(f"{WARP_RT}.lds_v4_f32(md_sp") == 64
    assert f"{WARP_RT}.lds_v4_f32(md_sp0 + (md_cb0 + 124) * 4)" in epilogue
    # The widening reads the staged register (no fp16 round trip).
    packet = re.search(
        rf"(md_pf\w*), md_pf\w*, md_pf\w*, md_pf\w* = {re.escape(WARP_RT)}"
        r"\.lds_v4_f32\(md_sp\d \+ \(md_cb0 \+ 0\) \* 4\)",
        epilogue,
    )
    assert packet is not None
    assert re.search(rf"md_v\w* = {packet.group(1)}\n", epilogue)
    # A tile wider than the CTA's threads: every thread stages two columns.
    wide = _kernel_body(_source(bound, _mln_config(64, 32, 4, 8)))
    assert wide.count(f"{WARP_RT}.sts_f32(md_sp0 + md_tidx * 4, ") == 1
    assert wide.count(f"{WARP_RT}.sts_f32(md_sp0 + (md_tidx + 128) * 4, ") == 1
    assert "cutlass.Int64(md_tidx + 128) * 2" in wide


def test_side_vectors_stay_global_where_staging_costs_a_resident_cta(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Sixteen tiles of 128 columns at two stages: three CTAs fit an SM's
    # shared memory, and the two buffers (1 KiB) would make that two.  The
    # layout and the occupancy the config was admitted with stand: the
    # vectors keep their global packets.  With three stages (two CTAs per
    # SM either way) they are staged.
    bound = _bind_mln(2048, 2048, 2048)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    body = _kernel_body(_source(bound, _fixup_config(4, 2, 16)))
    tile = re.search(r"md_smem = cute\.arch\.alloc_smem\(cutlass\.Uint8, (\d+),", body)
    assert tile is not None
    smem = int(tile.group(1)) + regions.region_barrier_bytes(facts.tcgen05, 2)
    assert dag.mma_dag_ctas_per_sm(smem, facts.smem_capacity, 128) == 3
    assert dag.mma_dag_ctas_per_sm(smem + 1024, facts.smem_capacity, 128) == 2
    assert "md_sd0" not in body and f"{WARP_RT}.lds_v4_f32(md_sp" not in body
    assert body.count(f"{WARP_RT}.ldg_v4_b32(") == 32
    body = _kernel_body(_source(bound, _fixup_config(4, 3, 16)))
    for index in range(2):
        assert (
            f"md_sd{index} = cute.arch.alloc_smem(cutlass.Float32, 128, alignment=16)"
            in body
        )
    assert f"{WARP_RT}.ldg_v4_b32(" not in body
    assert body.count(f"{WARP_RT}.lds_v4_f32(md_sp") == 64
    # The decision keeps ``SIDE_STAGE_SLACK_BYTES`` clear of the boundary
    # for what the kernel allocates beside the bytes counted here (other
    # barriers, the buffers' alignment): the vectors are staged up to that
    # distance from the two-CTA boundary and not a byte closer.
    tile = re.search(r"md_smem = cute\.arch\.alloc_smem\(cutlass\.Uint8, (\d+),", body)
    assert tile is not None
    smem = int(tile.group(1)) + regions.region_barrier_bytes(facts.tcgen05, 3)
    reserved = dag.MMA_DAG_SMEM_CTA_RESERVED
    headroom = (facts.smem_capacity + reserved) // 2 - reserved - (smem + 1024)
    assert headroom > regions.SIDE_STAGE_SLACK_BYTES
    monkeypatch.setattr(regions, "SIDE_STAGE_SLACK_BYTES", headroom)
    assert "md_sd0" in _kernel_body(_source(bound, _fixup_config(4, 3, 16)))
    monkeypatch.setattr(regions, "SIDE_STAGE_SLACK_BYTES", headroom + 1)
    assert "md_sd0" not in _kernel_body(_source(bound, _fixup_config(4, 3, 16)))


def test_a_wide_root_store_sends_its_first_half_under_the_second() -> None:
    # The output tile's TMA store is the kernel's last phase and runs at
    # the memory's rate.  Once every thread has staged the first half of
    # its columns, a CTA barrier lets the store thread issue those slabs'
    # boxes; they drain under the second half's math and the end issues
    # the rest.  Under the split epilogue a thread's 128 columns are two
    # slabs of the 256-column tile: slabs 0 and 2 (the warp pair's halves)
    # go out after the eighth packet, slabs 1 and 3 at the end.
    bound = _bind_mln(2048, 2048, 2048)
    body = _kernel_body(_source(bound, _fixup_config(8, 4, 8, "split")))
    epilogue = body[body.index("md_cn = md_cn + 1") :]
    store = f"{P}.cp_async_bulk_tensor_global_shared_cta("
    assert epilogue.count(store) == 4
    assert epilogue.count(f"{P}.cp_async_bulk_commit_group()") == 2
    assert epilogue.count(f"{P}.cp_async_bulk_wait_group(0)") == 1
    first, second = epilogue.split(f"{P}.cp_async_bulk_commit_group()")[:2]
    assert first.count(f"{WARP_RT}.sts_v4_b32(") == 8
    assert second.count(f"{WARP_RT}.sts_v4_b32(") == 8
    _assert_in_order(
        first[first.rindex(f"{WARP_RT}.sts_v4_b32(") :],
        [
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            "if md_tidx == 0:",
            "[cutlass.Int32(md_a2), cutlass.Int32(md_a1)]",
            "[cutlass.Int32(md_a2 + 128), cutlass.Int32(md_a1)]",
        ],
    )
    assert first.count(store) == 2 and second.count(store) == 2
    assert "[cutlass.Int32(md_a2 + 64), cutlass.Int32(md_a1)]" in second
    assert "[cutlass.Int32(md_a2 + 192), cutlass.Int32(md_a1)]" in second
    # The row layout on four warps: four slabs per thread, two of them early.
    body = _kernel_body(_source(bound, _fixup_config(4, 4, 8)))
    epilogue = body[body.index("md_cn = md_cn + 1") :]
    first, second = epilogue.split(f"{P}.cp_async_bulk_commit_group()")[:2]
    assert first.count(store) == 2 and second.count(store) == 2
    assert first.count(f"{WARP_RT}.sts_v4_b32(") == 16
    # One group where the barrier would not be the CTA's (eight warps, four
    # of them in the epilogue) or a lane-divergent row guard is open (the
    # 64-row tile's half rows).
    for config in (_fixup_config(8, 4, 8), _mln_config(64, 32, 4, 8)):
        body = _kernel_body(_source(bound, config))
        epilogue = body[body.index("md_cn = md_cn + 1") :]
        assert epilogue.count(store) == 4
        assert epilogue.count(f"{P}.cp_async_bulk_commit_group()") == 1


def test_a_plain_streamed_k_loop_refills_from_a_producer_warp() -> None:
    # The plain K loop (no pass, no aux tile) streams with two warps: warp
    # 0 waits for the slot's tile, issues the batch and commits it to
    # ``md_cb`` and the slot's ``md_empty``; warp 1 waits for the previous
    # batch's commit on the slot it refills and issues the TMA.  With warp
    # 0 doing both, batch i+1 was issued only once batch i-1 had completed
    # and the tensor core's queue drained every iteration (matmul_layernorm
    # at (512, 1024, 1024): 7.27 -> 6.2 us per call).
    bound = _bind_mln(512, 1024, 1024)
    body = _kernel_body(_source(bound, _mln_config(64, 128, 4, 8)))
    prologue, loop = body.split("for md_i in cutlass.range(0, 8):", 1)
    body_text, after = loop.split("md_rk0 = md_rk0 + 1", 1)
    # The prologue's issues are warp 0's (the loop has not started): every
    # slot of the ring, at the kernel's entry
    # (``test_the_first_k_loops_ring_prologue_goes_out_at_the_kernels_entry``),
    # so the producer's first iteration has nothing to refill.
    assert "if md_warp == 1:" not in prologue
    assert prologue.count(f"{P}.mbarrier_arrive_expect_tx(md_full0") == 4
    _assert_in_order(
        body_text,
        [
            "if md_warp == 0:",
            f"{RT}.mbar_wait(md_full0 + md_st0, md_rd0)",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_empty0 + md_st0,",
            "if md_warp == 1:",
            f"if {P}.elect_sync():",
            "if 0 < md_i and md_i + 3 < 8 - 0:",
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 + 3) % 4, (md_rk0 + 3) // 4 & 1)",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 3) % 4, 49152)",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(",
        ],
    )
    # No CTA barrier, no ``md_cb`` commit or wait and no commit count
    # inside the iteration (the batches commit to their slots alone); warp
    # 0 never waits on a slot's ``md_empty`` (the producer does).
    assert "cute.arch.barrier()" not in body_text
    assert f"{RT}.mbar_wait(md_cb" not in body_text
    assert f"{P}.tcgen05_commit(md_cb" not in body_text
    assert "md_cn = md_cn + 1" not in body_text
    assert f"{P}.cp_async_bulk_wait_group(" not in body_text
    warp0 = body_text.split("if md_warp == 1:", 1)[0]
    assert f"{RT}.mbar_wait(md_empty0" not in warp0
    assert body_text.count("if md_warp == 1:") == 1
    # The loop exit waits for the last slot (every batch is done), then
    # one ``md_cb`` commit stands for them all, counted once, and the
    # epilogue waits for it.
    _assert_in_order(
        after,
        [
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 - 1) % 4, (md_rk0 - 1) // 4 + 1 & 1)",
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.AFTER_THREAD_SYNC)",
            "if md_warp == 0:",
            f"{P}.tcgen05_commit(md_cb,",
            "md_cn = md_cn + 1",
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
        ],
    )
    assert after.count(f"{P}.tcgen05_commit(md_cb") == 1
    assert _commits_while_one_is_outstanding(body) == []
    # A streamed loop whose passes write the slot keeps warp 0 as the
    # refilling warp behind the iteration's barrier (se_block dx under
    # ``pass``: ``test_a_k_loop_over_ring_tiles_streams_behind_slot_barriers``).
    passes = _kernel_body(
        _source(
            bind_se_block("se_block_bwd_dx"),
            _config(64, 64, 64, warps=4, stages=3, cute_mma_dag_derived="pass"),
        )
    )
    assert "if md_warp == 1:" not in passes.split("for md_i in cutlass.range(", 1)[1]


def test_the_first_k_loops_ring_prologue_goes_out_at_the_kernels_entry() -> None:
    # A launch-bound kernel's time is its first tiles' way from DRAM, and
    # nothing ahead of the K loop depends on them: the tensor-map prefetch
    # and the ring prologue of the kernel's first plain K loop go out right
    # behind the barrier setup -- warp 0's own dependent-launch wait in
    # front -- and the tensor-memory allocation, the CTA barriers and the
    # accumulator seeds run under the tiles' latency.  The prologue fills
    # every slot (the producer warp's first iteration refills nothing).
    # Thread 0 issues both blocks: it initialized the barriers, and no CTA
    # barrier stands behind their init here to show it to another thread.
    bound = _bind_mln(512, 1024, 1024)
    config = helion.Config(**{**_mln_config(64, 256, 3, 16).config, "cute_pdl": True})
    config = helion.Config(**{**config.config, "cute_mma_dag_split": "fixup"})
    body = _kernel_body(_source(bound, config))
    _assert_in_order(
        body,
        [
            f"{P}.fence_mbarrier_init()",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "md_rk0 = cutlass.Int32(0)",
            "if md_warp == 0:",
            "cute.arch.griddepcontrol_wait()",
            "if md_tidx == 0:",
            f"{P}.prefetch_tensormap(md_tma0.get_ptr())",
            "if md_tidx == 0:",
            f"{RT}.mbar_wait(md_empty0 + md_rk0 % 3, md_rk0 // 3 & 1)",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + md_rk0 % 3, 65536)",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 1) % 3, 65536)",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 2) % 3, 65536)",
            f"{P}.tcgen05_alloc(md_tslot,",
            "cute.arch.barrier()",
            "cute.arch.griddepcontrol_wait()",
            "md_rk0 = cutlass.Int32(0)",
            "cute.arch.barrier()",
            # The accumulator's zero seed (every epilogue warp's stores),
            # a CTA barrier -- the first batch no longer has a tile's way
            # from DRAM between it and the seeds -- and the loop: no issue
            # between.
            f"{P}.tcgen05_st(",
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.BEFORE_THREAD_SYNC)",
            "cute.arch.barrier()",
            "for md_i in cutlass.range(0, 4):",
            "if md_warp == 1:",
            "if 0 < md_i and md_i + 2 < 4 - 0:",
        ],
    )
    entry, rest = body.split(f"{P}.tcgen05_alloc(md_tslot,", 1)
    assert entry.count(f"{P}.mbarrier_arrive_expect_tx(md_full0") == 3
    assert entry.count(f"{P}.prefetch_tensormap(") == 3
    # (no election between the barriers' init and the first CTA barrier)
    assert f"{P}.elect_sync()" not in entry[entry.index(f"{P}.mbarrier_init(") :]
    head = rest.split("for md_i in cutlass.range(0, 4):", 1)[0]
    assert f"{P}.cp_async_bulk_tensor_shared_cta_global(" not in head
    assert f"{P}.prefetch_tensormap(" not in head
    # The side vectors are staged between the seeds and the loop, and the
    # CTA barrier that publishes them is the one behind the seeds: one
    # barrier, not two.
    seeded = head[head.rindex(f"{P}.tcgen05_st(") :]
    assert f"{WARP_RT}.sts_f32(md_sp0 + md_tidx * 4, " in seeded
    assert seeded.count("cute.arch.barrier()") == 1
    # Without the dependent launch: the same blocks, no wait.
    plain = _kernel_body(
        _source(bound, helion.Config(**{**config.config, "cute_pdl": False}))
    )
    assert "griddepcontrol" not in plain
    entry = plain.split(f"{P}.tcgen05_alloc(md_tslot,", 1)[0]
    assert entry.count(f"{P}.mbarrier_arrive_expect_tx(md_full0") == 3
    # A ring of one slot keeps its one issue; a trip count below the ring
    # issues what the loop reads.
    one = _kernel_body(
        _source(bound, helion.Config(**{**config.config, "cute_mma_dag_stages": 1}))
    )
    entry = one.split(f"{P}.tcgen05_alloc(md_tslot,", 1)[0]
    assert entry.count(f"{P}.mbarrier_arrive_expect_tx(md_full0") == 1
    assert "if 0 < md_i" not in one
    # A streamed loop whose passes write the slot (se_block dx under
    # ``pass``) keeps its prologue where it was, ``stages - 1`` slots deep.
    passes = _kernel_body(
        _source(
            bind_se_block("se_block_bwd_dx"),
            _config(64, 64, 64, warps=4, stages=3, cute_mma_dag_derived="pass"),
        )
    )
    entry, rest = passes.split(f"{P}.tcgen05_alloc(md_tslot,", 1)
    assert f"{P}.cp_async_bulk_tensor_shared_cta_global(" not in entry
    assert f"{P}.prefetch_tensormap(" not in entry
    assert "if 0 < md_i" not in rest


def test_wide_rows_stream_the_epilogue_chunk_by_chunk() -> None:
    # A 128-row fragment of 256 columns is 256 fp32 values per thread: held
    # whole across the epilogue they spill (ptxas reports spills; the
    # layer-norm epilogue cost 4.7 us over a plain-store twin at 2048^3).
    # The root epilogue block streams the row from tensor memory a
    # 64-column chunk at a time per phase: the statistics phase loads each
    # chunk, sums it, takes its second moment about its own mean and folds
    # it into the running pair (Chan), the split's round follows, and the
    # normalize / store phase re-loads each chunk with its side-vector
    # packets issued ahead of the chunk's math.
    bound = _bind_mln(2048, 2048, 2048)
    spec = bound.config_spec
    assert spec.cute_mma_dag_epilogue is not None
    assert spec.cute_mma_dag_epilogue.choices == ("row", "split", "streamed")
    config = _config(128, 64, warps=8, stages=3, cute_mma_dag_cluster=8)
    config = helion.Config(
        **{
            **config.config,
            "cute_mma_dag_split": "fixup",
            "cute_mma_dag_epilogue": "streamed",
        }
    )
    # The whole-row form (the default): one load per chunk, one wait, the
    # row's 256 values live through the round.
    whole = helion.Config(**{**config.config, "cute_mma_dag_epilogue": "row"})
    body = _kernel_body(_source(bound, whole))
    epilogue = body[body.index("md_cn = md_cn + 1") :]
    assert epilogue.count(f"{P}.tcgen05_ld(") == 4
    assert epilogue.count(f"{P}.tcgen05_wait(kind={P}.Tcgen05Wait.LOAD)") == 1
    assert spec.normalized_config(whole).config["cute_mma_dag_epilogue"] == "row"
    body = _kernel_body(_source(bound, config))
    epilogue = body[body.index("md_cn = md_cn + 1") :]
    loads = [
        i for i, line in enumerate(epilogue.splitlines()) if f"{P}.tcgen05_ld(" in line
    ]
    # Two passes of four chunks, one wait per chunk load.
    assert len(loads) == 8
    assert epilogue.count(f"{P}.tcgen05_wait(kind={P}.Tcgen05Wait.LOAD)") == 8
    lines = epilogue.splitlines()
    # Statistics: each chunk's mean (over 64 columns) and the running
    # combine (over 128, then 192 columns) precede the next chunk's load;
    # the tile's pair goes out once, after the fourth chunk.
    first = "\n".join(lines[loads[0] : loads[1]])
    assert (
        "/ cutlass.Float32(64.0)" in first and "st_relaxed_gpu_b64(md_fx" not in first
    )
    third = "\n".join(lines[loads[2] : loads[3]])
    assert "/ cutlass.Float32(128.0)" in third
    fourth = "\n".join(lines[loads[3] : loads[4]])
    assert "/ cutlass.Float32(192.0)" in fourth
    assert fourth.count(f"{RT}.st_relaxed_gpu_b64(md_fx") == 2
    assert f"{RT}.spin_cycles_u32(" in fourth and f"{P}.tcgen05_dealloc(" not in fourth
    assert "md_vv1 = " in fourth
    # Normalize / store: the chunk's weight and bias packets (staged as
    # fp32 in shared memory: sixteen four-wide packets each) are issued
    # before its first staged packet; four chunks stage 32 packets in all
    # and the four TMA boxes follow the last chunk.
    for chunk in range(4):
        end = loads[5 + chunk] if chunk < 3 else len(lines)
        part = "\n".join(lines[loads[4 + chunk] : end])
        packets = part.index(f"{WARP_RT}.sts_v4_b32(")
        assert part[:packets].count(f"{WARP_RT}.lds_v4_f32(md_sp") == 32
        assert part.count(f"{WARP_RT}.lds_v4_f32(md_sp") == 32
        assert f"{WARP_RT}.ldg_v4_b32(" not in part
        assert part.count(f"{WARP_RT}.sts_v4_b32(") == 8
    assert epilogue.count(f"{P}.cp_async_bulk_tensor_global_shared_cta(") == 4
    _assert_in_order(
        epilogue,
        [
            f"{WARP_RT}.sts_v4_b32(",
            f"{P}.tcgen05_ld(",
            f"{WARP_RT}.sts_v4_b32(",
            f"{P}.cp_async_bulk_tensor_global_shared_cta(",
        ],
    )
    # A 64-row fragment reads half rows (64 columns per lane): the
    # whole-row form stays under the knob, one load per chunk and one wait.
    narrow = _mln_config(64, 32, 4, 8)
    narrow = helion.Config(**{**narrow.config, "cute_mma_dag_epilogue": "streamed"})
    body = _kernel_body(_source(bound, narrow))
    epilogue = body[body.index("md_cn = md_cn + 1") :]
    assert epilogue.count(f"{P}.tcgen05_ld(") == 2
    assert epilogue.count(f"{P}.tcgen05_wait(kind={P}.Tcgen05Wait.LOAD)") == 1
    # The knob is inert off the tensor-memory mode and where no epilogue
    # store exists (no fragment), and the seeds stream the wide rows only.
    off = helion.Config(
        **{
            **config.config,
            "cute_mma_dag": "off",
            "cute_mma_dag_cluster": 1,
            "cute_mma_dag_epilogue": "streamed",
        }
    )
    assert spec.normalized_config(off).config["cute_mma_dag_epilogue"] == "row"
    assert _bind_fwd().config_spec.cute_mma_dag_epilogue is not None
    assert "streamed" not in _bind_fwd().config_spec.cute_mma_dag_epilogue.choices
    seeds = [c.config for c in spec.compiler_seed_configs]
    # (The first seed's tile is seeded once more under the split epilogue:
    # ``test_the_split_epilogue_meets_a_reduced_rows_halves_in_the_fixup_round``.)
    forms = {
        (tuple(seed["block_sizes"]), seed["cute_mma_dag_cluster"]): (
            seed.get("cute_mma_dag_epilogue", "row")
        )
        for seed in seeds
        if seed["cute_mma_dag"] == "tcgen05"
        and seed.get("cute_mma_dag_epilogue") != "split"
    }
    assert forms
    for ((bm, _bk), cluster), form in forms.items():
        local = (2048 // cluster) if bm > 64 else (2048 // cluster) // 2
        assert form == ("streamed" if local > 128 else "row"), (bm, cluster, forms)


def test_wide_row_stores_go_out_by_tma_slab_by_slab() -> None:
    # A 256-column fp16 store row is 512 bytes: four 128-byte slabs staged in
    # the swizzle-atom layout and stored as four TMA boxes by one thread,
    # instead of every thread draining 16-byte packets.
    bound = _bind_mln(2048, 2048, 2048)
    body = _kernel_body(_source(bound, _mln_config(64, 32, 4, 8)))
    epilogue = body[body.index("md_cn = md_cn + 1") :]
    stores = [
        line.strip()
        for line in epilogue.splitlines()
        if f"{P}.cp_async_bulk_tensor_global_shared_cta(" in line
    ]
    assert len(stores) == 4
    assert f"{WARP_RT}.stg_v4_b32(" not in epilogue
    assert f"{WARP_RT}.lds_v4_b32(" not in epilogue
    # Slab k lands 64 columns further along the split axis, 8 KB (64 rows x
    # 128 bytes) further in the staging buffer.
    assert "[cutlass.Int32(md_a2), cutlass.Int32(md_a1)]" in stores[0]
    assert "+ 8192), [cutlass.Int32(md_a2 + 64), cutlass.Int32(md_a1)]" in stores[1]
    assert "+ 24576), [cutlass.Int32(md_a2 + 192), cutlass.Int32(md_a1)]" in stores[3]
    assert f"{P}.cp_async_bulk_commit_group()" in epilogue


def _gemm_full_slice(
    x: torch.Tensor, y: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        out[tile_m, :] = (
            acc * weight[:].to(torch.float32) + bias[:].to(torch.float32)
        ).to(out.dtype)
    return out


def test_a_wide_full_slice_gemm_takes_the_cluster_split_without_reductions() -> None:
    # No row sums: the single-loop emitter would own the program, but a
    # 2048-column fragment exceeds a tcgen05 tile, so the region renderer
    # and its cluster split take it (the knob is offered, the default splits).
    args = (
        torch.empty((2048, 2048), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((2048, 2048), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((2048,), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((2048,), dtype=torch.float16, device=CPU_DEVICE),
    )
    bound = _bind_fn(_gemm_full_slice, args)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and facts.tcgen05.regions
    assert spec.cute_mma_dag is not None
    assert spec.cute_mma_dag.choices == ("off", "warp", "tcgen05")
    assert spec.cute_mma_dag_cluster is not None
    default = spec.default_config().config
    assert default["cute_mma_dag"] == "tcgen05" and default["cute_mma_dag_cluster"] == 8
    body = _kernel_body(_source(bound, _mln_config(64, 64, 2, 8)))
    assert "md_a2 = cutlass.Int32(cute.arch.block_idx()[1]) * 256" in body
    # No row sum along the split axis: no exchange, no cluster barriers.
    assert "md_clb" not in body and "cute.arch.cluster_" not in body
    # A 256-column axis stays with the single-loop emitter.
    small = (
        torch.empty((128, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256, 256), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256,), dtype=torch.float16, device=CPU_DEVICE),
        torch.empty((256,), dtype=torch.float16, device=CPU_DEVICE),
    )
    facts = _bind_fn(_gemm_full_slice, small).config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert not facts.tcgen05.regions


def test_cute_pdl_waits_after_the_prologue_and_releases_after_the_loop() -> None:
    # The renderer places the programmatic-dependent-launch calls itself:
    # every thread waits after the barrier / tensor-memory / cluster
    # prologue (ahead of its first global access), warp 0 ahead of the ring
    # prologue's TMA at the kernel's entry
    # (``test_the_first_k_loops_ring_prologue_goes_out_at_the_kernels_entry``);
    # the release of the dependents after the last top-level loop (ahead of
    # the epilogue); the launcher gets ``use_pdl`` through the alias plan.
    bound = _bind_mln(2048, 2048, 2048)
    config = helion.Config(
        block_sizes=[64, 32],
        cute_mma_dag="tcgen05",
        cute_mma_dag_warps=4,
        cute_mma_dag_stages=4,
        cute_mma_dag_cluster=8,
        cute_pdl=True,
    )
    source = _source(bound, config)
    body = _kernel_body(source)
    _assert_in_order(
        body,
        [
            "if md_warp == 0:",
            "cute.arch.griddepcontrol_wait()",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(",
            f"{P}.tcgen05_alloc(",
            "cute.arch.cluster_wait()",
            "cute.arch.griddepcontrol_wait()",
            "for md_i in cutlass.range(0, 64):",
            f"{P}.tcgen05_commit(md_cb,",
            "cute.arch.griddepcontrol_launch_dependents()",
            f"{P}.tcgen05_ld(",
        ],
    )
    assert body.count("cute.arch.griddepcontrol_wait()") == 2
    assert body.count("cute.arch.griddepcontrol_launch_dependents()") == 1
    assert "'use_pdl': True" in source
    # Without the knob: no griddepcontrol calls, no use_pdl.
    source = _source(bound, _mln_config(64, 32, 4, 8))
    assert "griddepcontrol" not in source and "use_pdl" not in source


def test_dwk_relays_the_column_sum_into_the_fragment_rows() -> None:
    # Tensor-memory rows are threads: ``dgc_last`` (a vector along the
    # ``[C, bk]`` fragment's columns) is held one element per thread-row of
    # its family, so the masked store reads it through the scratch at the
    # register's column (``md_fv_{c}``), behind the epilogue barrier.
    bound = _bind_dwk()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and facts.tcgen05.regions
    body = _kernel_body(_source(bound, _config(1, 64, 64, warps=4, stages=2)))
    assert f"{P}.tcgen05_mma(" in body
    relaid = re.findall(r"(md_fv_\d+) = _helion_mma_dag\.lds_f32\(", body)
    assert relaid and len(relaid) == len(set(relaid))
    first = body.index("md_fv_0 = ")
    # The owning thread-rows write their element (guarded by the vector's
    # extent), the epilogue barrier, the reads at the columns, a barrier.
    writes = body.rindex(f"{WARP_RT}.sts_f32(", 0, first)
    assert writes < first
    assert re.search(r"if .*md_row\d+ < \d+:", body[writes - 200 : writes])
    assert re.search(r"= md_vv\d+ \* md_v_\d+|= md_v_\d+ \* md_fv_0\b", body[first:])


def test_anchored_wy_seeds_the_tmem_carries_from_the_loaded_gram() -> None:
    # Both Neumann carries are seeded per element of the thread's row: the
    # gram's bf16 pairs unpacked, the chain evaluated, the row stored to
    # tensor memory (``md_seed``) -- before any accumulator is read (the
    # first ``tcgen05_ld`` is the Apow operand's exchange).
    bound = _bind_wy_anchored()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and facts.tcgen05.regions
    program = _match(bound)
    assert not program.simple
    body = _kernel_body(_source(bound, _config(32, 64, warps=4, stages=1)))
    assert f"{P}.tcgen05_mma(" in body
    seed = body[: body.index(f"{P}.tcgen05_ld(")]
    assert f"{WARP_RT}.unpack_bf16x2({WARP_RT}.ldg_b32(" in seed
    assert re.search(r"md_seed\[\d+\] = cutlass\.Float32\(md_v_\d+\)", seed)
    assert f"{P}.tcgen05_mma(" not in seed


def test_a_seed_derived_at_the_root_takes_a_tmem_slot() -> None:
    # se_block dx's ``acc += 2.0 * grad_out * s`` before the K loop: the
    # half-typed derived value computed at the root seeds the loop's carry,
    # so it crosses into tensor memory (a reader the block renderer must not
    # keep in registers).
    bound = bind_se_block("se_block_bwd_dx")
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and facts.tcgen05.regions
    program = _match(bound)
    (loop,) = program.loops
    (carry,) = loop.carries
    (seed,) = [d for d in program.derived if d.node is carry.init_frag]
    assert regions.derived_crosses(program, seed)
    assert seed.slot in regions.tmem_slots(program)
    body = _kernel_body(_source(bound, _config(128, 64, 64, warps=4, stages=2)))
    assert f"{P}.tcgen05_mma(" in body
    assert "tf32" in body.lower()


def test_a_non_finite_fill_beside_a_fragment_renders_as_a_call() -> None:
    # The region renderer evaluates the ``where(mask, acc, -inf)`` store per
    # element of the thread's row through the same evaluator: the ``hl.full``
    # fill is spelled ``float('-inf')``, never the bare name.
    from test.test_cute_mma_dag import _masked_neg_inf_inputs
    from test.test_cute_mma_dag import _masked_neg_inf_stored

    bound = _bind_fn(_masked_neg_inf_stored, _masked_neg_inf_inputs())
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    body = _kernel_body(_source(bound, _config(64, warps=4, stages=2)))
    assert f"{P}.tcgen05_mma(" in body
    assert "cutlass.Float32(float('-inf'))" in body
    assert "Float32(-inf)" not in body
    assert "Float32(inf)" not in body


def test_a_pass_chain_operand_is_a_ring_tile_written_by_the_derived_pass() -> None:
    # se_block dx under ``cute_mma_dag_derived='pass'`` on the region
    # renderer: the chain's exchange item becomes a ring tile of the loop
    # (``derived_items``), its three source tiles are aux items the layout
    # never drops, and the render has no tensor-memory round trip of the
    # chain (``tcgen05_st`` / ``md_dr`` arrays): the pass loads the aux
    # chunks, writes two fp32 packets per group into the ring slot and the
    # A descriptor reads that slot.  The exchange route is unchanged.
    from helion._compiler.cute.cute_mma_dag_tcgen05 import derived_items

    bound = bind_se_block("se_block_bwd_dx")
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and facts.tcgen05.regions
    tc = facts.tcgen05
    (item,) = [item for item in tc.items if item.pass_ring]
    assert item.kind == "exchange" and item.copies == 1
    assert sum(1 for item in tc.items if item.pass_source) == 3
    passed = derived_items(tc.items, "pass")
    assert derived_items(tc.items, "exchange") == tc.items
    (ring_item,) = [item for item in passed if item.pass_ring]
    assert (ring_item.kind, ring_item.copies, ring_item.segment) == ("tile", 0, -1)
    sizes = {0: 128, 1: 64, 2: 64}
    resolved = [facts.block_size(i, sizes) for i in range(len(facts.axes))]
    assert all(isinstance(size, int) for size in resolved)
    exchange_bytes = regions.region_smem_bytes(facts, resolved, 2)  # type: ignore[arg-type]
    pass_bytes = regions.region_smem_bytes(facts, resolved, 2, derived="pass")  # type: ignore[arg-type]
    # One more ring slot of the 128x64 fp32 A tile against the one exchange copy.
    assert pass_bytes - exchange_bytes == 128 * 64 * 4
    assert dag.mma_dag_config_reason(facts, sizes, 4, 2, "tcgen05", "pass") is None
    # The loads route ``lane`` leaves the aux tiles to the lanes: the pass
    # has no sources there, so the knob is pinned to the exchange route.
    with bound.env:
        lane = bound.config_spec.normalized_config(
            _config(
                128,
                64,
                64,
                warps=4,
                stages=2,
                cute_mma_dag_loads="lane",
                cute_mma_dag_derived="pass",
            )
        )
        # Three stages of ring tiles overflow the shared memory under
        # ``pass`` alone (the exchange route fits): an explicit pin is
        # invalid, the autotuner's repair yields the route and keeps the
        # tile.
        with pytest.raises(InvalidConfig, match="cute_mma_dag_derived='pass'"):
            bound.config_spec.normalized_config(
                _config(128, 64, 64, warps=4, stages=3, cute_mma_dag_derived="pass")
            )
        over = dict(
            _config(128, 64, 64, warps=4, stages=3, cute_mma_dag_derived="pass").config
        )
        bound.config_spec.normalize(over, _fix_invalid=True)
    assert lane.config["cute_mma_dag_derived"] == "exchange"
    assert over["cute_mma_dag_derived"] == "exchange"
    assert over["block_sizes"] == [128, 64, 64]
    assert over["cute_mma_dag_stages"] == 3
    exchange = _loop(
        _kernel_body(_source(bound, _config(128, 64, 64, warps=4, stages=2)))
    )
    passed_body = _kernel_body(
        _source(
            bound,
            _config(128, 64, 64, warps=4, stages=2, cute_mma_dag_derived="pass"),
        )
    )
    loop = _loop(passed_body)
    # The exchange route computes the chain in registers and writes its
    # exchange tile from them (the root takes over its input's slot, which
    # nothing reads again: no tensor-memory store, ``derived_needs_tmem``).
    assert f"{P}.tcgen05_st(" not in exchange and "md_dr_" in exchange
    assert f"{RT}.sts_v4_f32(" in exchange
    assert f"{P}.tcgen05_st(" not in loop and "md_dr_" not in loop
    assert f"{P}.tcgen05_mma({P}.Tcgen05MMAKind.TF32" in loop
    # The pass: 128x64 / 8 = 1024 groups over 128 threads, eight per thread,
    # three source chunks each, two fp32 packets out.
    assert (
        loop.count(f"{WARP_RT}.lds_v4_b32(")
        == 8 * 3 + exchange.count(f"{WARP_RT}.lds_v4_b32(") - 4 * 8
    )
    assert loop.count(f"{RT}.sts_v4_f32(md_s0 + 0 + md_st0 * ") >= 16
    # A reads its ring slot; in the exchange render A was the fixed tile.
    assert re.search(
        r"md_da0 = .*Tcgen05SmemDesc\.build\(md_s0 \+ 0 \+ md_st0 \* ", loop
    )
    assert re.search(r"md_da0 = .*Tcgen05SmemDesc\.build\(md_s0 \+ \d+,", exchange)
    _assert_in_order(
        loop,
        [
            f"{RT}.mbar_wait(md_full0 + md_st0, md_rd0)",
            f"{RT}.sts_v4_f32(md_s0 + 0 + md_st0 * ",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            f"{P}.tcgen05_mma(",
        ],
    )


# --------------------------------------------------------------------------
# The split epilogue (``cute_mma_dag_epilogue='split'``)
# --------------------------------------------------------------------------


def _bind_head_sum(m: int = 512, h: int = 32, n: int = 4096) -> BoundKernel:
    """The sparse-attention indexer's logits at the campaign's prefill shape
    (M = 512, H = 32, N = 4096): a root-tile region program whose loop body
    is one dot and a derived carry."""
    return _bind_fn(_head_sum_logits, _head_sum_inputs(m=m, h=h, n=n))


def _sizes_of(bound: BoundKernel, block_sizes: list[int]) -> dict[int, int]:
    return {
        spec.block_id: size
        for spec, size in zip(bound.config_spec.block_sizes, block_sizes, strict=True)
    }


def test_the_fixup_rounds_barriers_span_the_epilogue_warps() -> None:
    # The round's barriers (the one behind the records' stores, and the
    # second behind warp 0's release of the tensor memory, which starts
    # every warp's pause) sit in the epilogue warps' branch.  Under the row
    # layout on eight warps the other four are not in it, and a CTA-wide
    # barrier there would pair with whichever barrier those warps reach
    # next: the round's are the epilogue's own, as wide as its warps.
    # Where every warp runs the epilogue they are the CTA's.
    bound = _bind_mln(2048, 2048, 2048)
    wide = "cute.arch.barrier()"
    narrow = "cute.arch.barrier(barrier_id=1, number_of_threads=128)"
    for warps, epilogue, expected in (
        (8, "row", narrow),
        (4, "row", wide),
        (8, "split", wide),
    ):
        config = _config(128, 64, warps=warps, stages=2, cute_mma_dag_cluster=8)
        config = helion.Config(
            **{
                **config.config,
                "cute_mma_dag_split": "fixup",
                "cute_mma_dag_epilogue": epilogue,
            }
        )
        body = _kernel_body(_source(bound, config))
        assert f"md_epi = md_warp < {8 if epilogue == 'split' else 4}" in body
        round_trip = body[
            body.index("md_fx = md_ws") : body.index(f"{RT}.ld_relaxed_gpu_b64(md_fx")
        ]
        assert round_trip.count("cute.arch.barrier(") == 2, (warps, epilogue)
        assert round_trip.count(expected + "\n") == 2, (warps, epilogue)


def test_the_split_epilogue_counts_the_threads_half_rows() -> None:
    # One epilogue thread's fp32 columns of a fragment: the row (128-row
    # tiles), half of it where the 64-row tile's lane halves split it, and
    # half again under the split epilogue (the warp pair shares the row).
    assert tc.tcgen05_thread_cols(128, 128) == 128
    assert tc.tcgen05_thread_cols(64, 128) == 64
    assert tc.tcgen05_thread_cols(64, 8) == 8
    assert tc.tcgen05_thread_cols(128, 128, split=True) == 64
    assert tc.tcgen05_thread_cols(64, 128, split=True) == 32
    assert tc.tcgen05_thread_cols(64, 64, split=True) == 16
    assert tc.tcgen05_thread_cols(64, 32, split=True) == 8
    # (A 64 x 16 tile's warp half of eight columns stays with lanes 0-15:
    # no lane split below one packet per lane.)
    assert tc.tcgen05_thread_cols(64, 16, split=True) == 8
    assert tc.tcgen05_thread_cols(128, 8, split=True) == 4


def test_the_split_epilogue_lifts_the_row_layouts_budget() -> None:
    # The indexer's logits: the derived carry ``acc + relu(score) * w`` holds
    # the score's row, the carry's and its own -- three 128-column rows at
    # 128 x 128 under the row layout (384 > 192), three half rows under the
    # split (192).  The split has a subject at eight warps of the tcgen05
    # mode only, and the layout's 16-byte packets need eight columns per
    # thread.
    bound = _bind_head_sum()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    tcf = facts.tcgen05
    assert tcf.regions and tcf.split_epilogue
    assert len(tcf.derived_cols) == 1 and len(tcf.derived_cols[0]) == 3
    assert len(tcf.derived_frags) == 1 and len(tcf.derived_frags[0]) == 3
    big = _sizes_of(bound, [128, 128])
    reason = dag.mma_dag_config_reason(facts, big, 8, 2, "tcgen05")
    assert reason is not None and "derived value holds 384" in reason
    assert (
        dag.mma_dag_config_reason(facts, big, 8, 2, "tcgen05", epilogue="split") is None
    )
    reason = dag.mma_dag_config_reason(facts, big, 4, 2, "tcgen05", epilogue="split")
    assert reason is not None and "pairs warps 4-7" in reason
    reason = dag.mma_dag_config_reason(facts, big, 8, 2, "warp", epilogue="split")
    assert reason is not None and "needs the tcgen05 mode" in reason
    wide = _sizes_of(bound, [64, 128])
    reason = dag.mma_dag_config_reason(facts, wide, 4, 2, "tcgen05")
    assert reason is not None and "derived value holds 384" in reason
    assert (
        dag.mma_dag_config_reason(facts, wide, 8, 2, "tcgen05", epilogue="split")
        is None
    )
    assert (
        dag.mma_dag_config_reason(facts, _sizes_of(bound, [128, 64]), 4, 2, "tcgen05")
        is None
    )
    narrow = _sizes_of(bound, [128, 8])
    assert dag.mma_dag_config_reason(facts, narrow, 8, 2, "tcgen05") is None
    reason = dag.mma_dag_config_reason(facts, narrow, 8, 2, "tcgen05", epilogue="split")
    assert reason is not None and "4 columns" in reason and "at least 8" in reason
    assert dag.mma_dag_epilogue_reason(facts, 8, "tcgen05") is None
    # A program whose reduction sums whole rows keeps the row layout.
    facts = _bind_wy_dl().config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert not facts.tcgen05.split_epilogue
    reason = dag.mma_dag_epilogue_reason(facts, 8, "tcgen05")
    assert reason is not None and "whole rows" in reason
    assert tc.tcgen05_split_seed(facts) is None


def test_the_split_epilogue_renders_every_warp_over_half_a_row() -> None:
    # 128 x 128 at eight warps: ``md_epi`` covers all warps, warp w + 4 reads
    # its lanes 64 columns in (``md_cb0``), one 32x32b load of 64 columns per
    # head, a register carry of 64 scalars, the staging tile's row written as
    # 16 packets per thread; 128 CTAs of 256 threads.  At 64 x 128 the lane
    # halves split the warp's 64 columns again (16x32bx2, offset 32).
    bound = _bind_head_sum()
    program = _match(bound)
    config = _config(128, 128, warps=8, stages=2, cute_mma_dag_epilogue="split")
    source = _source(bound, config)
    body = _kernel_body(source)
    assert "md_epi = md_warp < 8" in body
    assert "md_cb0 = md_warp // 4 * 64" in body
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
    assert (
        f"{P}.tcgen05_ld('32x32b', cutlass.inttoptr(md_warp % 4 * 32 << 16 | "
        "md_tmem + 0 + md_warp // 4 * 64, "
    ) in body
    assert "num=64)" in body
    assert "md_rc0_0_63 = " in body and "md_rc0_0_64" not in body
    assert "md_rc0_1_0" not in body
    assert "(md_cb0 // 4 + 15)" in body and "(md_cb0 // 4 + 16)" not in body
    assert "block=(256, 1, 1)" in source
    assert re.search(r"_launcher\(_helion__head_sum_logits, \(128,\),", source)
    assert _version_errors(bound, config) == []
    instrumented = _instrumented_body(bound, config)
    _assert_tmem_hardware_order(bound, program, instrumented, [128, 128], split=True)
    config = _config(64, 128, warps=8, stages=2, cute_mma_dag_epilogue="split")
    body = _kernel_body(_source(bound, config))
    assert "md_cb0 = md_warp // 4 * 64 + md_lane // 16 * 32" in body
    assert "md_rowok" not in body
    assert (
        f"{P}.tcgen05_ld('16x32bx2', cutlass.inttoptr(md_warp % 4 * 32 << 16 | "
        "md_tmem + 0 + md_warp // 4 * 64, "
    ) in body
    assert "num=32, offset=32)" in body
    assert "md_rc0_0_31 = " in body and "md_rc0_0_32" not in body
    assert _version_errors(bound, config) == []
    # The row layout is untouched: the knob spelled out renders the same
    # bytes as left out.
    plain = _source(bound, _config(64, 64, warps=4, stages=2))
    assert plain == _source(
        bound, _config(64, 64, warps=4, stages=2, cute_mma_dag_epilogue="row")
    )
    assert "md_epi = md_warp < 4" in plain
    assert "md_cb0 = md_lane // 16 * 32" in plain


def test_the_split_epilogue_is_normalized_to_its_subject() -> None:
    # The knob is inert (pinned to ``row``) in the warp mode and at four
    # warps; a split config the row layout refuses keeps its tile; a tile
    # only the row layout runs drops the split (an error unless the
    # normalization may fix it); a tile neither layout runs is repaired
    # under the row layout.
    bound = _bind_head_sum()
    spec = bound.config_spec
    assert spec.cute_mma_dag_epilogue is not None
    assert spec.cute_mma_dag_epilogue.choices == ("row", "split", "streamed")

    def normalized(config: helion.Config) -> dict[str, object]:
        with bound.env:
            return spec.normalized_config(config).config

    def fixed(config: helion.Config) -> dict[str, object]:
        values = dict(config.config)
        with bound.env:
            spec.normalize(values, _fix_invalid=True)
        return values

    split = normalized(
        _config(128, 128, warps=8, stages=2, cute_mma_dag_epilogue="split")
    )
    assert split["cute_mma_dag_epilogue"] == "split"
    assert split["block_sizes"] == [128, 128]
    four = normalized(_config(64, 64, warps=4, stages=2, cute_mma_dag_epilogue="split"))
    assert four["cute_mma_dag_epilogue"] == "row" and four["block_sizes"] == [64, 64]
    warp = normalized(
        helion.Config(
            block_sizes=[128, 128],
            cute_mma_dag="warp",
            cute_mma_dag_warps=8,
            cute_mma_dag_stages=2,
            cute_mma_dag_epilogue="split",
        )
    )
    assert warp["cute_mma_dag_epilogue"] == "row" and warp["cute_mma_dag"] == "warp"
    narrow = _config(128, 8, warps=8, stages=2, cute_mma_dag_epilogue="split")
    with pytest.raises(InvalidConfig, match="cute_mma_dag_epilogue='split'"):
        normalized(narrow)
    values = fixed(narrow)
    assert values["cute_mma_dag_epilogue"] == "row"
    assert values["block_sizes"] == [128, 8] and values["cute_mma_dag"] == "tcgen05"
    values = fixed(_config(128, 128, warps=4, stages=2, cute_mma_dag_epilogue="split"))
    assert values["cute_mma_dag_epilogue"] == "row"
    assert values["cute_mma_dag"] == "tcgen05" and values["block_sizes"] == [128, 64]


def test_the_split_epilogue_seeds_the_largest_root_tile() -> None:
    # Right behind the first tensor-memory seed: the 128 x 128 tile at eight
    # warps under the split (the one the row budget refuses), two stages (two
    # CTAs per SM); the promoted default stays.  A program without a root
    # tile (dk) admits the knob to the search but seeds nothing.
    bound = _bind_head_sum()
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None
    seed = tc.tcgen05_split_seed(facts)
    assert seed is not None and seed[1:] == (8, 2)
    big = _sizes_of(bound, [128, 128])
    assert {block_id: seed[0][block_id] for block_id in big} == big
    seeds = [c.config for c in spec.compiler_seed_configs]
    split = [
        c
        for c in seeds
        if c.get("cute_mma_dag_epilogue") == "split"
        and c.get("cute_mma_dag_lookahead", "off") == "off"
    ]
    # The first tensor-memory seed's split twins (``tcgen05_split_twins``:
    # its 64 x 64 tile with the rows doubled and with the columns doubled,
    # at eight warps and its two stages) lead, the largest tile last.
    assert [c["block_sizes"] for c in split] == [[128, 64], [64, 128], [128, 128]]
    assert all(c["cute_mma_dag"] == "tcgen05" for c in split)
    assert all(c["cute_mma_dag_warps"] == 8 for c in split)
    assert all(c["cute_mma_dag_stages"] == 2 for c in split)
    first = next(i for i, c in enumerate(seeds) if c["cute_mma_dag"] == "tcgen05")
    # (Each seed's lookahead variant sits right behind it.)
    assert seeds[first + 2] is split[0]
    assert seeds[first + 4] is split[1]
    assert seeds[first + 6] is split[2]
    top = tc.tcgen05_seed_configs(facts)[0]
    twins = tc.tcgen05_split_twins(facts, top)

    def tunable(sizes: dict[int, int]) -> dict[int, int]:
        return {block_id: sizes[block_id] for block_id in big}

    assert [tunable(sizes) for sizes, _w, _s in twins] == [
        _sizes_of(bound, [128, 64]),
        _sizes_of(bound, [64, 128]),
    ]
    assert all(warps == 8 and stages == 2 for _sizes, warps, stages in twins)
    # A 128-row tile has no row twin; an eight-warp seed none at all.
    wide = {**top[0], **_sizes_of(bound, [128, 64])}
    assert [
        (tunable(sizes), warps, stages)
        for sizes, warps, stages in tc.tcgen05_split_twins(facts, (wide, 4, 2))
    ] == [(_sizes_of(bound, [128, 128]), 8, 2)]
    assert tc.tcgen05_split_twins(facts, (top[0], 8, 2)) == []
    # A program without a root tile (dk) has none.
    dk_facts = _bind_dk().config_spec.cute_mma_dag_facts
    assert dk_facts is not None
    assert tc.tcgen05_split_twins(dk_facts, tc.tcgen05_seed_configs(dk_facts)[0]) == []
    assert spec.default_config().config["cute_mma_dag_epilogue"] == "row"
    assert spec.default_config().config["cute_mma_dag"] == "warp"
    dk = _bind_dk().config_spec
    facts = dk.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.split_epilogue
    assert tc.tcgen05_split_seed(facts) is None
    assert all(
        c.config.get("cute_mma_dag_epilogue", "row") == "row"
        for c in dk.compiler_seed_configs
    )


def test_the_streamed_split_seed_checks_the_pass_route_under_its_own_epilogue() -> None:
    # The anchored output at the production shape (2048 chunks, D = DV = 128)
    # is a streamed K-loop program with a pass chain (qg = q * exp2(gc)) whose
    # 128-column epilogue value the row layout's register budget refuses at
    # four warps (384 fp32 columns per thread) and the split epilogue admits
    # at eight.  The streamed seed rank drops a tile whose pass route is not
    # legal; that check used to run under the row epilogue whatever epilogue
    # the seeds were for, so no split seed ever reached the 128-column tile
    # and ``tcgen05_split_seed`` (the largest root tile the split admits)
    # stopped at 64.
    bound = _bind_fwd_o_anch(bhn=2048, d=128, dv=128)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.streamed_loops == 1 and facts.pass_chains
    root = next(axis.block_id for axis in facts.axes if axis.kind == dag.AXIS_ROOT)
    loop = next(axis.block_id for axis in facts.axes if axis.kind == dag.AXIS_LOOP)
    wide = {0: 1, root: 128, loop: 128}
    assert (
        dag.mma_dag_config_reason(
            facts, wide, 8, 1, "tcgen05", "pass", epilogue="split"
        )
        is None
    )
    reason = dag.mma_dag_config_reason(facts, wide, 4, 1, "tcgen05", "pass")
    assert reason is not None and "384 fp32 columns" in reason
    split_seeds = tc.tcgen05_seed_configs(facts, epilogue="split")
    assert {sizes[root] for sizes, _w, _s in split_seeds} == {16, 32, 64, 128}
    assert all(warps == 8 for _sizes, warps, _s in split_seeds)
    seed = tc.tcgen05_split_seed(facts)
    assert seed is not None and seed[0][root] == 128 and seed[1] == 8
    # The row seeds keep the budget's verdict: no 128-column tile at four warps.
    assert all(sizes[root] < 128 for sizes, _w, _s in tc.tcgen05_seed_configs(facts))
    seeds = [c.config for c in bound.config_spec.compiler_seed_configs]
    assert any(
        c.get("cute_mma_dag_epilogue") == "split" and c["block_sizes"][root] == 128
        for c in seeds
    )


@pytest.mark.parametrize("kernel", sorted(_REGION_BINDERS))
def test_region_programs_render_the_split_epilogue_or_decline_it(kernel: str) -> None:
    # Every region binder (one case per program the examples admit): the
    # split either has no subject (reductions, vectors), refuses the tile (a
    # thread below one packet), or renders the first tensor-memory seed's
    # tile at eight warps -- one render under both checkers -- with the
    # hardware-order checker clean (the warp pair's halves share every
    # slot's columns and tensor-memory round trips) and the value versions
    # clean.
    bound = _REGION_BINDERS[kernel]()
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    first = next(
        c.config
        for c in spec.compiler_seed_configs
        if c.config["cute_mma_dag"] == "tcgen05"
    )
    sizes = cast("list[int]", first["block_sizes"])
    config = helion.Config(
        **{**first, "cute_mma_dag_warps": 8, "cute_mma_dag_epilogue": "split"}
    )
    with bound.env:
        values = dict(config.config)
        spec.normalize(values, _fix_invalid=True)
    stages = cast("int", first["cute_mma_dag_stages"])
    reason = dag.mma_dag_config_reason(
        facts, _sizes_of(bound, sizes), 8, stages, "tcgen05", epilogue="split"
    )
    if not facts.tcgen05.split_epilogue or reason is not None:
        assert values["cute_mma_dag_epilogue"] == "row"
        return
    assert values["cute_mma_dag_epilogue"] == "split", values
    assert values["block_sizes"] == sizes
    config = helion.Config(**values)
    body, versions = _checked_body(bound, config)
    assert "md_epi = md_warp < 8" in body
    _assert_tmem_hardware_order(bound, _match(bound), body, sizes, split=True)
    assert versions == [], (kernel, versions[:3])


# --------------------------------------------------------------------------
# The lookahead schedule (``cute_mma_dag_lookahead='on'``)
# --------------------------------------------------------------------------


def test_the_lookahead_schedule_runs_the_dot_one_iteration_ahead() -> None:
    # The indexer's loop -- one fresh dot per head, the derived carry over
    # it -- admits the schedule: iteration i waits its own dot's commit on
    # the barrier of its parity, refills the ring slot that dot read two
    # tiles ahead, issues head i + 1's dot into the slot's other half behind
    # the CTA barrier, and runs its epilogue over its half (``md_pt0``) while
    # that dot and its commit are in flight; the first head's dot runs ahead
    # of the loop with both ring slots filled.  The dot slot doubles in
    # tensor memory; off renders the bytes it did.
    bound = _bind_head_sum()
    program = _match(bound)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    (dot,) = program.dots
    assert regions.region_lookahead(program) == (0, dot.slot)
    assert facts.tcgen05.lookahead_loop == 0
    assert facts.tcgen05.lookahead_slot == dot.slot
    sizes = _sizes_of(bound, [64, 64])
    assert dag.mma_dag_lookahead_reason(facts, 2, "tcgen05") is None
    reason = dag.mma_dag_lookahead_reason(facts, 1, "tcgen05")
    assert reason is not None and "stages >= 2" in reason
    reason = dag.mma_dag_config_reason(facts, sizes, 4, 1, "tcgen05", lookahead="on")
    assert reason is not None and "stages >= 2" in reason
    assert (
        dag.mma_dag_config_reason(facts, sizes, 4, 2, "tcgen05", lookahead="on") is None
    )
    reason = dag.mma_dag_config_reason(facts, sizes, 8, 2, "warp", lookahead="on")
    assert reason is not None and "needs the tcgen05 mode" in reason
    resolved = _resolved_axes(program, bound, [64, 64])
    assert regions.region_tmem_columns(facts, resolved) == 64
    assert regions.region_tmem_columns(facts, resolved, lookahead=True) == 128
    resolved = _resolved_axes(program, bound, [128, 128])
    assert (
        regions.region_tmem_columns(facts, resolved, split=True, lookahead=True) == 256
    )
    config = _config(64, 64, warps=4, stages=2, cute_mma_dag_lookahead="on")
    body = _kernel_body(_source(bound, config))
    assert "md_lkb = cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)" in body
    assert "md_lke = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)" in body
    assert f"{P}.mbarrier_init(md_lkb + 0, 1)" in body
    assert f"{P}.mbarrier_init(md_lkb + 1, 1)" in body
    assert f"{P}.mbarrier_init(md_lke, 128)" in body
    assert f"{P}.tcgen05_alloc(md_tslot, 128," in body
    prologue, loop = body.split("for md_i in cutlass.range(0, 32):", 1)
    assert prologue.count(f"{P}.mbarrier_arrive_expect_tx(md_full0 + ") == 2
    assert f"{P}.mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 1) % 2, " in prologue
    assert "md_lka = cutlass.inttoptr(md_tmem + 0 + md_rk0 % 2 * 64, " in prologue
    assert f"{P}.tcgen05_commit(md_lkb + md_rk0 % 2, " in prologue
    iteration = loop[: loop.index("md_rk0 = md_rk0 + 1")]
    _assert_in_order(
        iteration,
        [
            f"{RT}.mbar_wait(md_lkb + md_rk0 % 2, md_rk0 // 2 & 1)",
            "if md_i + 2 < 32 - 0:",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 2) % 2, ",
            f"{RT}.mbar_wait(md_lke, md_rk0 + 1 & 1)",
            "if md_i + 1 < 32 - 0:",
            f"{RT}.mbar_wait(md_full0 + (md_rk0 + 1) % 2, (md_rk0 + 1) // 2 & 1)",
            "md_lka = cutlass.inttoptr(md_tmem + 0 + (md_rk0 + 1) % 2 * 64, ",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_lkb + (md_rk0 + 1) % 2, ",
            (
                f"{P}.tcgen05_ld('16x32bx2', cutlass.inttoptr(md_warp % 4 * 32 << 16 | "
                "md_tmem + 0 + md_pt0 * 64, "
            ),
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.BEFORE_THREAD_SYNC)",
            f"{P}.mbarrier_arrive(md_lke)",
        ],
    )
    # No CTA barrier and no commit on the batch barrier inside the loop.
    assert "cute.arch.barrier()" not in iteration
    assert f"{P}.tcgen05_commit(md_cb" not in iteration
    assert iteration.count(f"{P}.tcgen05_mma(") == 8
    plain = _source(bound, _config(64, 64, warps=4, stages=2))
    assert plain == _source(
        bound, _config(64, 64, warps=4, stages=2, cute_mma_dag_lookahead="off")
    )
    assert "md_lkb" not in plain


def test_the_lookahead_schedule_is_normalized_to_its_subject() -> None:
    # No subject: one ring slot, the warp mode, a program whose loop holds
    # more than the one dot and its derived values (wy_dL's reductions,
    # probe_register_carry's two loops); the knob stays with the split.
    bound = _bind_head_sum()
    spec = bound.config_spec
    assert spec.cute_mma_dag_lookahead is not None
    assert spec.cute_mma_dag_lookahead.choices == ("off", "on")

    def normalized(config: helion.Config) -> dict[str, object]:
        with bound.env:
            return spec.normalized_config(config).config

    on = normalized(_config(64, 64, warps=4, stages=2, cute_mma_dag_lookahead="on"))
    assert on["cute_mma_dag_lookahead"] == "on"
    one = normalized(_config(64, 64, warps=4, stages=1, cute_mma_dag_lookahead="on"))
    assert one["cute_mma_dag_lookahead"] == "off" and one["cute_mma_dag_stages"] == 1
    both = normalized(
        _config(
            128,
            128,
            warps=8,
            stages=2,
            cute_mma_dag_epilogue="split",
            cute_mma_dag_lookahead="on",
        )
    )
    assert both["cute_mma_dag_lookahead"] == "on"
    assert both["cute_mma_dag_epilogue"] == "split"
    assert both["block_sizes"] == [128, 128]
    warp = normalized(
        helion.Config(
            block_sizes=[64, 64],
            cute_mma_dag="warp",
            cute_mma_dag_warps=8,
            cute_mma_dag_stages=2,
            cute_mma_dag_lookahead="on",
        )
    )
    assert warp["cute_mma_dag_lookahead"] == "off"
    for binder in (_bind_wy_dl, _bind_probe_register_carry):
        other = binder()
        facts = other.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        assert facts.tcgen05.lookahead_loop < 0
        assert regions.region_lookahead(_match(other)) is None
        first = next(
            c.config
            for c in other.config_spec.compiler_seed_configs
            if c.config["cute_mma_dag"] == "tcgen05"
        )
        values = {**first, "cute_mma_dag_lookahead": "on"}
        with other.env:
            other.config_spec.normalize(values, _fix_invalid=True)
        assert values["cute_mma_dag_lookahead"] == "off"
        assert all(
            c.config.get("cute_mma_dag_lookahead", "off") == "off"
            for c in other.config_spec.compiler_seed_configs
        )


def test_the_autotune_viability_screen_sees_the_configs_own_layout() -> None:
    # The backend's pre-screen (``autotune_config_is_viable``: the budget
    # check ``normalize`` would repair or refuse) judges a config under its
    # own epilogue layout, schedule and derived route: the split's
    # 128-column tiles, which the row layout's budget refuses, are viable
    # under the split -- every compiler seed passes -- while the row layout
    # at 128 x 128 does not (screened under the row layout, the split seeds
    # never reached a benchmark).
    bound = _bind_head_sum()
    spec = bound.config_spec
    backend = spec.backend
    with bound.env:
        for seed in spec.compiler_seed_configs:
            normalized = spec.normalized_config(seed)
            assert backend.autotune_config_is_viable(spec, normalized), seed
        wide = [
            c
            for c in spec.compiler_seed_configs
            if c.config["block_sizes"] in ([64, 128], [128, 128])
            and c.config["cute_mma_dag"] == "tcgen05"
        ]
        assert len(wide) == 4
        assert all(c.config["cute_mma_dag_epilogue"] == "split" for c in wide)
        row = helion.Config(
            **{
                **wide[-1].config,
                "cute_mma_dag_epilogue": "row",
                "cute_mma_dag_lookahead": "off",
            }
        )
        assert not backend.autotune_config_is_viable(spec, row)
        reason = dag.mma_dag_config_reason(
            spec.cute_mma_dag_facts,
            _sizes_of(bound, [128, 128]),
            8,
            2,
            "tcgen05",
        )
        assert reason is not None


def test_a_bf16_rounded_dot_read_widens_in_one_fma_pipe_conversion() -> None:
    # ``.to(float32)`` of a bf16 ``torch.matmul`` result (the fp32 product
    # read rounded) renders as ``round_bf16_f32`` -- ``cvt.rn.bf16x2.f32``
    # of the register with itself and a mask, the same bits as the DSL's
    # ``Float32(BFloat16(x))`` casts, off the conversion unit -- on both
    # tensor-memory layouts and the warp mode.
    bound = _bind_head_sum()
    for config in (
        _config(64, 64, warps=4, stages=2),
        _config(128, 64, warps=8, stages=3, cute_mma_dag_epilogue="split"),
        helion.Config(
            block_sizes=[64, 64],
            cute_mma_dag="warp",
            cute_mma_dag_warps=4,
            cute_mma_dag_stages=2,
        ),
    ):
        body = _kernel_body(_source(bound, config))
        assert f"{RT.replace('_tc', '')}.round_bf16_f32(" in body
        assert "cutlass.BFloat16(" not in body
        epilogue = body[body.index("round_bf16_f32(") :]
        assert "cutlass.Float32(md_v)" not in epilogue[: epilogue.index("\n")]


def test_the_lookahead_schedule_seeds_behind_its_subjects() -> None:
    # The first tensor-memory seed and the split seeds again with the
    # schedule on, each right behind its subject, at the subject's ring
    # depth where two CTAs share an SM and three slots where the tile runs
    # one CTA per SM (``tcgen05_lookahead_stages``: the 128 x 128 split's
    # 128 CTAs on 148 SMs); the default stays.
    bound = _bind_head_sum()
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None
    seeds = [c.config for c in spec.compiler_seed_configs]
    first = next(i for i, c in enumerate(seeds) if c["cute_mma_dag"] == "tcgen05")
    top, ahead = seeds[first : first + 2]
    assert top["block_sizes"] == [64, 64]
    assert top.get("cute_mma_dag_lookahead", "off") == "off"
    assert ahead["cute_mma_dag_lookahead"] == "on"
    assert {k: v for k, v in ahead.items() if k != "cute_mma_dag_lookahead"} == top
    for split, split_ahead in zip(
        seeds[first + 2 : first + 8 : 2], seeds[first + 3 : first + 8 : 2], strict=True
    ):
        assert split["cute_mma_dag_epilogue"] == "split"
        assert split.get("cute_mma_dag_lookahead", "off") == "off"
        assert split_ahead["cute_mma_dag_epilogue"] == "split"
        assert split_ahead["cute_mma_dag_lookahead"] == "on"
        assert split_ahead["block_sizes"] == split["block_sizes"]
        assert split_ahead["cute_mma_dag_warps"] == 8
        one_per_sm = split["block_sizes"] == [128, 128]
        assert split_ahead["cute_mma_dag_stages"] == (3 if one_per_sm else 2)
    assert sum(c.get("cute_mma_dag_lookahead") == "on" for c in seeds) == 4
    assert spec.default_config().config["cute_mma_dag_lookahead"] == "off"
    # The depth rule itself: two slots at two CTAs per SM, three at one
    # (the grid of 128 CTAs below the SM count), the deeper seed kept.
    small = _sizes_of(bound, [64, 64])
    assert tc.tcgen05_lookahead_stages(facts, small, 4, 2, False) == 2
    assert tc.tcgen05_lookahead_stages(facts, small, 4, 1, False) == 2
    assert tc.tcgen05_lookahead_stages(facts, small, 4, 4, False) == 4
    big = _sizes_of(bound, [128, 128])
    assert tc.tcgen05_lookahead_stages(facts, big, 8, 2, True) == 3
    assert tc.tcgen05_lookahead_stages(facts, big, 8, 4, True) == 4


def test_a_k_loop_over_ring_tiles_streams_behind_slot_barriers() -> None:
    # se_block dx under ``pass``: the K loop's body is one batch over ring
    # tiles (the chain's A tile, w's convert tile) accumulating into the
    # TMEM carry, so it streams -- every slot gets an ``md_empty`` barrier
    # (initialized, then arrived once: the first round is free), the
    # iteration waits for the slot's previous reader and its TMA ahead of
    # the passes, never for the previous batch on ``md_cb``; the batch
    # commits to ``md_cb`` and the slot; the refill follows the batch and
    # the issuing thread alone waits for the slot it lands in; the loop
    # exit waits on the last slot (``md_cb`` would alias with several
    # commits outstanding) before anything waits on ``md_cb`` again.  The
    # exchange route keeps a fragment operand in the loop: the chain
    # schedule, no slot barriers.
    bound = bind_se_block("se_block_bwd_dx")
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.streamed_loops == 1
    program = _match(bound)
    assert regions.streamed_loop_candidates(program) == frozenset({0})
    streamed = _kernel_body(
        _source(
            bound, _config(64, 64, 64, warps=4, stages=3, cute_mma_dag_derived="pass")
        )
    )
    assert "md_empty0 = cute.arch.alloc_smem(cutlass.Int64, 3, alignment=8)" in streamed
    for stage in range(3):
        assert f"{P}.mbarrier_init(md_empty0 + {stage}, 1)" in streamed
        assert f"{P}.mbarrier_arrive(md_empty0 + {stage})" in streamed
    prologue, loop = streamed.split("for md_i in cutlass.range(", 1)
    body, after = loop.split("md_rk0 = md_rk0 + 1", 1)
    # The prologue's issues wait for their slots (free: the init arrive).
    assert prologue.count(f"{RT}.mbar_wait(md_empty0 + (md_rk0 + 1) % 3") == 1
    assert f"{RT}.mbar_wait(md_cb" not in body
    _assert_in_order(
        body,
        [
            f"{RT}.mbar_wait(md_empty0 + md_rk0 % 3, md_rk0 // 3 & 1)",
            f"{RT}.mbar_wait(md_full0 + md_st0, md_rd0)",
            f"{RT}.sts_v4_f32(",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            "cute.arch.barrier()",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_cb",
            f"{P}.tcgen05_commit(md_empty0 + md_st0",
            "if md_warp == 0:",
            f"{P}.elect_sync():",
            "if md_i + 2 < 2 - 0:",
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 + 2) % 3, (md_rk0 + 2) // 3 & 1)",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 2) % 3",
        ],
    )
    assert body.count(f"{P}.tcgen05_commit(md_cb") == 1
    _assert_in_order(
        after,
        [
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 - 1) % 3, (md_rk0 - 1) // 3 + 1 & 1)",
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.AFTER_THREAD_SYNC)",
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
        ],
    )
    assert _commits_while_one_is_outstanding(streamed) == []
    exchange = _kernel_body(_source(bound, _config(64, 64, 64, warps=4, stages=3)))
    assert "md_empty" not in exchange
    assert f"{RT}.mbar_wait(md_cb" in _loop(exchange)


def test_root_derived_tiles_are_staged_with_the_root_group() -> None:
    # se_block dx's carry seed ``2 * g * s`` reads two tiles at the root
    # fragment coordinates: aux tiles of the root frame (``root_aux_load``),
    # issued once per CTA on ``md_sfr`` with the root group and read as
    # 16-byte chunks after one wait -- no per-lane global loads anywhere.
    # Its value is computed once in the prologue segment into its TMEM slot,
    # so both tiles overlay the loop frames (segment 0, no bytes of their
    # own); the ``lane`` loads route keeps the per-lane loads.
    bound = bind_se_block("se_block_bwd_dx")
    program = _match(bound)
    roots = [
        (derived, access)
        for derived, access in regions.aux_tile_loads(program)
        if derived.loop < 0
    ]
    assert [access.name for _derived, access in roots] == ["grad_out", "s"]
    items = [
        item
        for item, _payload in regions.region_items(program)
        if item.kind == regions.ITEM_AUX and item.frame < 0
    ]
    assert [(item.copies, item.segment) for item in items] == [(1, 0), (1, 0)]
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    sizes = {0: 64, 1: 64, 2: 64}
    resolved = [facts.block_size(i, sizes) for i in range(len(facts.axes))]
    assert all(isinstance(size, int) for size in resolved)
    body = _kernel_body(
        _source(
            bound, _config(64, 64, 64, warps=4, stages=2, cute_mma_dag_derived="pass")
        )
    )
    assert "ldg_b32(" not in body and "ldg_v2_f32(" not in body
    assert "md_sfr = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)" in body
    prologue = body[: body.index("for md_i in cutlass.range(")]
    assert prologue.count(f"{P}.mbarrier_arrive_expect_tx(md_sfr, 16384)") == 1
    assert prologue.count(", md_sfr)") == 2
    _assert_in_order(
        prologue,
        [
            f"{P}.mbarrier_arrive_expect_tx(md_sfr, 16384)",
            "cute.arch.barrier()",
            "if md_epi:",
            f"{RT}.mbar_wait(md_sfr, 0)",
            "_helion_mma_dag.lds_v4_b32(",
            f"{P}.tcgen05_st(",
            # The reads complete before the ring prologue lands on the frames.
            "cute.arch.barrier()",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + md_rk0 % 2",
        ],
    )
    lane = _kernel_body(
        _source(
            bound,
            _config(
                64,
                64,
                64,
                warps=4,
                stages=2,
                cute_mma_dag_loads="lane",
            ),
        )
    )
    assert "md_sfr" not in lane
    assert "ldg_b32(" in lane[: lane.index("for md_i in cutlass.range(")]


def test_a_root_tile_read_again_after_a_loop_lives_across_it() -> None:
    # kda's state_dwk: ``k_scaled`` (computed once into its TMEM slot ahead
    # of the loop) reads ``kf`` and ``gcf``; the epilogue's ``mul_3`` reads
    # ``gcf`` again after the loop.  The aux tile of ``kf`` overlays the loop
    # frames (segment 0); ``gcf``'s is shared by a reader behind the loop,
    # so it takes bytes of its own (a segment-0 overlay was clobbered by the
    # ring: the kernel's dk output went wrong).
    bound = _bind_dwk()
    program = _match(bound)
    items = {
        access.name: item
        for (item, payload) in regions.region_items(program)
        if item.kind == regions.ITEM_AUX and item.frame < 0
        for access in [cast("tuple[dag.Derived, dag.Access]", payload)[1]]
    }
    assert sorted(items) == ["gcf", "kf"]
    assert (items["kf"].copies, items["kf"].segment) == (1, 0)
    assert (items["gcf"].copies, items["gcf"].segment) == (1, -1)
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    sizes = dict.fromkeys(range(len(facts.axes)), 64)
    sizes[0] = 1
    resolved = [facts.block_size(i, sizes) for i in range(len(facts.axes))]
    assert all(isinstance(size, int) for size in resolved)
    layout = regions.region_layout(
        regions.derived_items(facts.tcgen05.items, "exchange"),
        facts.loops,
        resolved,  # type: ignore[arg-type]
        2,
    )
    aux_offsets = [
        offset
        for item, offset in zip(facts.tcgen05.items, layout.offsets, strict=True)
        if item.kind == regions.ITEM_AUX and item.frame < 0
    ]
    frames = max(layout.ring_base.values()) + 2 * max(layout.ring_bytes.values())
    # One inside the frames' extent, one beyond it.
    assert sorted(offset < frames for offset in aux_offsets) == [False, True]


def test_lane_loads_and_the_lookahead_schedule_never_share_a_subject() -> None:
    # ``cute_mma_dag_loads='lane'`` has a subject only where derived values
    # read tiles that may ride a loop ring (``aux_items``), and
    # ``region_lookahead`` refuses a ring-riding derived load, so the
    # schedule's subject (``lookahead_loop``) and the route's never meet in
    # one program; the planner has no refusal for the pair, and normalization
    # none either.  This pins that as an admission invariant over every
    # region binder: should either admission widen, the failure lands here,
    # and the pair wants a normalization refusal rather than a render-time
    # InvalidConfig.
    binders: dict[str, Callable[[], BoundKernel]] = {
        **_REGION_BINDERS,
        "head_sum": _bind_head_sum,
    }
    subjects: dict[str, tuple[bool, bool]] = {}
    lane_survives = ahead_survives = False
    for name, binder in sorted(binders.items()):
        bound = binder()
        spec = bound.config_spec
        facts = spec.cute_mma_dag_facts
        if (
            spec.cute_mma_dag is None
            or "tcgen05" not in spec.cute_mma_dag.choices
            or facts is None
            or facts.tcgen05 is None
        ):
            continue
        aux = facts.tcgen05.aux_items > 0
        ahead = facts.tcgen05.lookahead_loop >= 0
        assert not (aux and ahead), name
        subjects[name] = (aux, ahead)
        seeds = [
            c.config
            for c in spec.compiler_seed_configs
            if c.config["cute_mma_dag"] == "tcgen05"
        ]
        for seed in (spec.default_config().config, *seeds[:1]):
            values = {
                **seed,
                "cute_mma_dag_loads": "lane",
                "cute_mma_dag_lookahead": "on",
            }
            with bound.env:
                spec.normalize(values, _fix_invalid=True)
            lane = values["cute_mma_dag_loads"] == "lane"
            on = values["cute_mma_dag_lookahead"] == "on"
            assert not (lane and on), (name, values)
            # (A default config in the warp mode: its loads knob has the warp
            # mode's own subjects, the TMA ring and the fixed epilogue tiles.)
            subject = (
                aux
                if values["cute_mma_dag"] == "tcgen05"
                else facts.tma_ring or facts.fixed_derived
            )
            assert not lane or subject, (name, values)
            assert not on or ahead, (name, values)
            lane_survives |= lane
            ahead_survives |= on
    # Both knobs have subjects among the binders, and both survive
    # normalization somewhere: the pin is not vacuous on either side.
    assert any(aux for aux, _ in subjects.values())
    assert any(ahead for _, ahead in subjects.values())
    assert lane_survives and ahead_survives


def _two_products(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    left = a.new_empty([a.size(0), b.size(1)], dtype=torch.float32)
    right = torch.empty_like(left)
    for tile_m, tile_n in hl.tile(left.shape):
        first = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            first = torch.addmm(first, a[tile_m, tile_k], b[tile_k, tile_n])
            second = torch.addmm(second, a[tile_m, tile_k], c[tile_k, tile_n])
        left[tile_m, tile_n] = first
        right[tile_m, tile_n] = second
    return left, right


def test_an_expanded_row_takes_no_tensor_map() -> None:
    # ``b = row.expand(256, -1)`` has strides (0, 1). A map takes the dim with
    # the smallest stride as the contiguous one and would fetch b[1] from the
    # bytes behind ``row``. The lanes load such a tile.
    args = tuple(torch.empty(256, n, dtype=torch.bfloat16) for n in (256, 128, 128))
    maps = {}
    for name in ("plain", "expanded"):
        if name == "expanded":
            args = (args[0], args[1][:1].expand(256, -1), args[2])
        bound = _bind_fn(_two_products, args)
        code = bound.to_code(_config(64, 16, 32, warps=4, stages=2))
        (plan,) = [p for p in wrapper_plans(code) if p["kind"] == "helion_mma_dag_tma"]
        maps[name] = [plan[f"tma{i}_idx"] for i in range(plan["tma_count"])]
    assert maps == {"plain": [0, 1, 2], "expanded": [0, 2]}


def test_a_tf32_tile_read_k_major_and_mn_major_takes_the_32_byte_unit_swizzle() -> None:
    # full_gla's training backward without the gate gradient
    # (``chunk_bwd_dqkg_scalar_helion(diag_anchored=True, compute_dg=False)``):
    # the epilogue's dA (fp32, masked) is the K-major A of the dq dot and,
    # transposed, the MN-major A of the dk dot -- one exchange tile
    # (``tile_key``).  The first reader's layout alone put the tile under the
    # 16-byte-unit swizzle, which the dk dot's MN-major descriptor read as
    # zeros: dk lost its intra-chunk term (relative error 0.997 at every
    # tcgen05 config, the promoted default included, in the examples14
    # campaign at 9534981b9).  The shared 32-bit tile takes the 32-byte-unit
    # swizzle when any reader is MN-major (``tile_mn_major``): the exchange
    # writes it (the rotated packets), both descriptors read it with the
    # slab as the leading offset, and the K-major reader steps 32 bytes per
    # K step within a slab as the ``X @ X`` sharing already did.
    bound = _bind_dqkg(diag=True, compute_dg=False)
    spec = bound.config_spec
    assert spec.cute_mma_dag is not None
    assert "tcgen05" in spec.cute_mma_dag.choices
    program = _program(bound)
    fp32_dots = [dot for dot in program.dots if dot.a.dtype == torch.float32]
    assert len(fp32_dots) == 2
    dq_dot, dk_dot = fp32_dots
    assert not dq_dot.a.trans and dk_dot.a.trans
    # One tile key (the keys hold fake tensors: compare by identity hash).
    keys = {regions.tile_key(program, dq_dot.a), regions.tile_key(program, dk_dot.a)}
    assert len(keys) == 1
    assert regions.operand_geometry(program, dq_dot.a)[2]
    assert not regions.operand_geometry(program, dk_dot.a)[2]
    assert regions.tile_mn_major(program, dq_dot.a)
    assert regions.tile_mn_major(program, dk_dot.a)
    # The loaded bf16 operands of the DV loop are read K-major only.
    assert not any(
        regions.tile_mn_major(program, operand)
        for dot in program.dots
        for operand in (dot.a, dot.b)
        if operand.dtype == torch.bfloat16
    )
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    # The fp32 exchanges: dA (shared, MN-major by the dk dot alone) and the
    # two scaled B operands (MN-major B tiles).
    assert [(x.elem_bytes, x.mn_major) for x in facts.tcgen05.exchanges] == [
        (4, True)
    ] * 3
    body = _kernel_body(_source(bound, _config(1, 32, 64, warps=4, stages=3)))
    descs = {
        line.split(" = ")[0].strip(): line
        for line in body.splitlines()
        if f"{P}.Tcgen05SmemDesc.build(" in line
    }
    # The dq dot's A (K-major, md_idesc3) and the dk dot's A (MN-major,
    # md_idesc4) name the same bytes under the 32-byte-unit swizzle.
    assert "a_major=0, b_major=1" in body.split("md_idesc3 = ", 1)[1].split("\n")[0]
    assert "a_major=1, b_major=1" in body.split("md_idesc4 = ", 1)[1].split("\n")[0]
    (base,) = {
        descs[name].split("build(")[1].split(",")[0] for name in ("md_da3", "md_da4")
    }
    for name in ("md_da3", "md_da4"):
        assert (
            f"leading_byte_offset=8192, stride_byte_offset=512, "
            f"layout={P}.Tcgen05SmemSwizzle.SWIZZLE_128B_ATOM_32B)" in descs[name]
        ), descs[name]
    # The dA exchange is written once, under the 32-byte-unit swizzle (the
    # packet rotation over the row's parity), never the 16-byte-unit one.
    writes = [
        line
        for line in body.splitlines()
        if f"{RT}.sts_v4_f32({base} + md_row64" in line
    ]
    assert len(writes) == 8
    assert all("% 8 ^ md_row64 % 4 * 2) * 16" in line for line in writes)
    assert all("md_rot" in line for line in writes)
    assert not any("^ md_row64 % 8) * 16" in line for line in writes)
    # The K-major reader steps 32 bytes per K step within a slab (four
    # steps), then the slab.
    k_steps = re.findall(r"md_da3\.advance_start_address\((\d+)\)", body)
    assert [int(step) for step in k_steps] == [0, 32, 64, 96, 8192, 8224, 8256, 8288]
    mn_steps = re.findall(r"md_da4\.advance_start_address\((\d+)\)", body)
    assert [int(step) for step in mn_steps] == [1024 * step for step in range(8)]


def _persistent_config(
    *block_sizes: int, warps: int, stages: int, ctas: int, **extra: object
) -> helion.Config:
    return _config(
        *block_sizes,
        warps=warps,
        stages=stages,
        cute_mma_dag_persistent=ctas,
        pid_type="persistent_interleaved",
        num_sm_multiplier=ctas,
        **extra,
    )


def test_a_region_program_runs_as_a_persistent_launch_with_a_cross_tile_prefetch() -> (
    None
):
    # cute_mma_dag_persistent on a tensor-memory region program (dqkg at
    # (8, 8, 1024, 64, 64), chunk 64: one ring loop of one trip over the
    # do / v / h / dh tiles, the q / k root tiles, two root batches): the
    # barriers, the tensor memory, the instruction descriptors and the
    # counters are set up once ahead of the generic persistent_interleaved
    # tile loop; inside it the CTA's first tile issues its own root group
    # and ring prologue (``md_tn == 0``), every later tile's were issued by
    # its predecessor: the ring prologue at the loop's exit (every batch of
    # the loop waited), the root group right after the batch that last
    # reads q / k is waited (ahead of the decay pass and the stores), at the
    # next tile's coordinates; the root barrier's parity alternates with the
    # tile count; no barrier is re-armed (every phase runs on a counter);
    # the dealloc follows the loop once.  The root items (the dA exchange
    # tile, the dq / dk staging) live beside the frames: 65536 + 24576 B.
    bound = _bind_dqkg(diag=False, compute_dg=False, bhn=1024, d=64, dv=64)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and facts.tcgen05.regions
    assert facts.tcgen05.persistent_reason is None
    assert spec.cute_mma_dag_persistent is not None
    flat = _config(1, 64, 64, warps=4, stages=1)
    config = _persistent_config(1, 64, 64, warps=4, stages=1, ctas=2)
    with bound.env:
        normalized = spec.normalized_config(config).config
    assert normalized["cute_mma_dag_persistent"] == 2
    assert normalized["pid_type"] == "persistent_interleaved"
    assert normalized["num_sm_multiplier"] == 2
    body = _kernel_body(bound.to_code(helion.Config(**normalized)))
    loop = body.index("for virtual_pid in range(")
    setup = body[:loop]
    assert "md_smem = cute.arch.alloc_smem(cutlass.Uint8, 90112," in setup
    for name in (
        "tcgen05_alloc(",
        "mbarrier_init(md_sfr, 1)",
        "mbarrier_init(md_full0 + 0, 1)",
    ):
        assert setup.count(f"{P}.{name}") == 1 and f"{P}.{name}" not in body[loop:]
    assert "md_idesc0 = " in setup and "md_cn = cutlass.Int32(0)" in setup
    assert "md_rk0 = cutlass.Int32(0)" in setup and "md_tn = cutlass.Int32(0)" in setup
    tile = body[loop : body.index(f"{P}.tcgen05_dealloc(")]
    assert body.count(f"{P}.tcgen05_dealloc(") == 1
    assert "md_npid = virtual_pid + _NUM_SM * 2" in tile
    # The first tile's own issues, both behind ``md_tn == 0``: the tensor
    # maps ahead of the loop; the ring prologue and, behind it, the root
    # group (``root_group_deferral``: nothing ahead of the loop or in it
    # reads q / k, so the loop's batch is not queued behind them).
    guards = [m.start() for m in re.finditer(r"if md_tn == 0:", tile)]
    assert len(guards) == 2
    loop_top = tile.index("for md_i in cutlass.range(0, 1):")
    first_root = tile.index(", md_sfr)")
    first_ring = tile.index(", md_full0 + md_rk0 % 1)")
    assert guards[0] < guards[1] < first_ring < first_root < loop_top
    assert ", md_sfr)" not in tile[guards[0] : guards[1]]
    # The next tile's ring prologue at the loop's exit, at the next tile's
    # coordinates, ahead of the epilogue's wait on the root group.
    sfr_wait = tile.index(f"{RT}.mbar_wait(md_sfr, md_tn & 1)")
    exit_issue = tile.index("if md_npid < total_pids:")
    assert loop_top < exit_issue < sfr_wait
    ring_next = tile[exit_issue:sfr_wait]
    assert ring_next.count(f"{P}.cp_async_bulk_tensor_shared_cta_global(") == 4
    assert "(virtual_pid + _NUM_SM * 2)" in ring_next
    assert f"{P}.mbarrier_arrive_expect_tx(md_full0 + md_rk0 % 1, 40960)" in ring_next
    # The next tile's root group behind the second batch's wait (its last
    # reader), ahead of the stage-out.
    second_batch = tile.index("md_cn = md_cn + 1", tile.index("md_cn = md_cn + 1") + 1)
    root_next = tile.index(
        f"{P}.mbarrier_arrive_expect_tx(md_sfr, 16384)", second_batch
    )
    staging = tile.index("md_srow = md_s0 + ")
    assert second_batch < root_next < staging
    assert (
        "(virtual_pid + _NUM_SM * 2)"
        in tile[root_next : tile.index("\n", root_next + 200)]
    )
    # The staging tiles and the exchange tile live past the TMA frames.
    staging_offsets = [
        int(m) for m in re.findall(r"md_srow\w* = md_s0 \+ (\d+) \+", tile)
    ]
    assert staging_offsets and min(staging_offsets) >= 65536
    assert tile.count("md_tn = md_tn + 1") == 1
    assert f"{P}.mbarrier_init(" not in tile
    # The previous tile's TMA stores finish reading their staging tiles
    # ahead of this tile's stage-in, not at the tile's end.
    stage_in_wait = tile.index(
        f"{P}.cp_async_bulk_wait_group(0, read=True)", second_batch
    )
    assert stage_in_wait < staging
    tail = tile[tile.rindex(f"{P}.cp_async_bulk_tensor_global_shared_cta(") :]
    assert "cp_async_bulk_wait_group(0, read=True)" not in tail
    # The knob off: the one-tile render, unchanged (no tile loop, no tile
    # count, the root items overlaying the frames).
    with bound.env:
        plain = spec.normalized_config(flat).config
    assert plain["cute_mma_dag_persistent"] == 0
    assert plain.get("pid_type", "flat") == "flat" and "num_sm_multiplier" not in plain
    plain_body = _kernel_body(bound.to_code(helion.Config(**plain)))
    assert "virtual_pid" not in plain_body and "md_tn" not in plain_body
    assert "md_smem = cute.arch.alloc_smem(cutlass.Uint8, 65536," in plain_body
    # Seeds: the top tensor-memory seed's persistent twins (at its stage
    # depth, at one stage, and at one stage over the doubled loop tile).
    from helion._compiler.cute.autotune.heuristics.cute_mma_dag import (
        CuteMmaDagHeuristic,
    )

    with bound.env:
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds is not None
    twins = [
        (s.config["block_sizes"], s.config["cute_mma_dag_stages"])
        for s in seeds
        if s.config.get("cute_mma_dag_persistent")
    ]
    assert twins == [([1, 64, 32], 2), ([1, 64, 32], 1), ([1, 64, 64], 1)]
    with bound.env:
        for seed in seeds:
            if seed.config.get("cute_mma_dag_persistent"):
                launch = spec.normalized_config(seed).config
                assert launch["cute_mma_dag_persistent"] == 2
                assert launch["pid_type"] == "persistent_interleaved"
                assert launch["num_sm_multiplier"] == 2


def test_a_cross_tile_launch_orders_the_seeds_before_a_later_tiles_first_batch() -> (
    None
):
    # matmul + layer norm as a persistent launch that issues the next tile's
    # ring under this tile's epilogue: a CTA's later tiles find their first
    # tile in shared memory, so nothing but a CTA barrier stands between the
    # other epilogue warps' accumulator seeds and warp 0's first MMA (the
    # plain K loop takes no barrier ahead of its batches). The launch of one
    # tile per CTA issues its ring behind the seeds... at the kernel's entry
    # (the hoisted prologue), with the same barrier.
    bound = _bind_mln(2048, 2048, 256)
    for config, cross_tile in (
        (_persistent_config(64, 64, warps=4, stages=3, ctas=2), True),
        (_persistent_config(64, 64, warps=4, stages=1, ctas=2), True),
        (_config(64, 64, warps=4, stages=3), False),
    ):
        with bound.env:
            normalized = bound.config_spec.normalized_config(config)
        body = _kernel_body(bound.to_code(normalized))
        assert ("md_tn" in body) is cross_tile
        lines = body.splitlines()
        first_mma = next(
            index for index, line in enumerate(lines) if f"{P}.tcgen05_mma(" in line
        )
        last_seed = max(
            index
            for index, line in enumerate(lines[:first_mma])
            if f"{P}.tcgen05_st(" in line
        )
        between = lines[last_seed:first_mma]
        assert sum(line.strip() == "cute.arch.barrier()" for line in between) == 1
        # ... behind the seeds' fence, ahead of the loop
        fence = next(
            index
            for index, line in enumerate(between)
            if "Tcgen05Fence.BEFORE_THREAD_SYNC" in line
        )
        barrier = next(
            index
            for index, line in enumerate(between)
            if line.strip() == "cute.arch.barrier()"
        )
        loop = next(
            index
            for index, line in enumerate(between)
            if line.strip().startswith("for md_i in cutlass.range(")
        )
        assert fence < barrier < loop


def _gemm_onto_a_loaded_tile(
    x: torch.Tensor, y: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        acc = b[tile_m, :].to(torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        total = acc.sum(dim=-1, keepdim=True)
        out[tile_m, :] = (acc - total / n).to(out.dtype)
    return out


def test_a_loaded_seed_is_ordered_before_a_plain_streamed_loops_first_batch() -> None:
    # An accumulator seeded from an input tile: every epilogue thread loads
    # its row from global memory and stores it to tensor memory, and warp 0
    # issues the first batch when its tile has landed -- one load each, and
    # the plain K loop takes no barrier ahead of its batches. A CTA barrier
    # stands between the seeds and the loop, as it does behind every seed
    # that is stored to tensor memory, a zero seed's too.
    #
    # Under the pair split the leader's MMAs write the peer's tensor memory
    # as well, which no barrier of the leader's CTA knows of, and its wait
    # for the tiles is CTA-scoped: a barrier of the cluster stands behind
    # both CTAs' seeds and their fences, ahead of the tile requests, and the
    # leader's batch fences behind it, ahead of its first MMA.
    def between_seeds_and_first_mma(lines: list[str]) -> list[str]:
        first_mma = next(
            index for index, line in enumerate(lines) if f"{P}.tcgen05_mma(" in line
        )
        last_seed = max(
            index
            for index, line in enumerate(lines[:first_mma])
            if f"{P}.tcgen05_st(" in line
        )
        return [line.strip() for line in lines[last_seed:first_mma]]

    for n, tile_m, extra in (
        (256, 64, {}),
        (2048, 64, {"cute_mma_dag_cluster": 8, "cute_mma_dag_split": "fixup"}),
        (2048, 64, {"cute_mma_dag_cluster": 8, "cute_mma_dag_split": "cluster"}),
        (2048, 128, {"cute_mma_dag_cluster": 8, "cute_mma_dag_split": "pair"}),
    ):
        args = (
            torch.empty((512, 512), dtype=torch.float16, device=CPU_DEVICE),
            torch.empty((512, n), dtype=torch.float16, device=CPU_DEVICE),
            torch.empty((512, n), dtype=torch.float16, device=CPU_DEVICE),
        )
        bound = _bind_fn(_gemm_onto_a_loaded_tile, args)
        for stages in (1, 3):
            config = _config(tile_m, 64, warps=4, stages=stages, **extra)
            with bound.env:
                normalized = bound.config_spec.normalized_config(config)
            assert normalized.config["cute_mma_dag_split"] == extra.get(
                "cute_mma_dag_split", "cluster"
            )
            between = between_seeds_and_first_mma(
                _kernel_body(bound.to_code(normalized)).splitlines()
            )
            loop = next(
                index
                for index, line in enumerate(between)
                if line.startswith("for md_i in cutlass.range(")
            )
            if extra.get("cute_mma_dag_split") != "pair":
                assert between.count("cute.arch.barrier()") == 1, (n, extra, stages)
                assert between.index("cute.arch.barrier()") < loop
                assert "cute.arch.cluster_wait()" not in between
                continue
            assert "cute.arch.barrier()" not in between
            seeds_fence = between.index(
                f"{P}.tcgen05_fence({P}.Tcgen05Fence.BEFORE_THREAD_SYNC)"
            )
            arrive = between.index("cute.arch.cluster_arrive()")
            assert between[arrive + 1] == "cute.arch.cluster_wait()"
            request = next(
                index
                for index, line in enumerate(between)
                if line.startswith(f"{RT}.mbar_wait(md_empty0 + ")
            )
            batch_fence = between.index(
                f"{P}.tcgen05_fence({P}.Tcgen05Fence.AFTER_THREAD_SYNC)"
            )
            assert seeds_fence < arrive < request < loop < batch_fence
    # A zero seed with no side vector to stage (the causal GEMM, whose
    # loop's bound follows the row tile): the same barrier.
    causal = _bind_fn(
        causal_full_slice_gemm,
        (
            torch.empty((256, 256), dtype=torch.bfloat16, device=CPU_DEVICE),
            torch.empty((256, 1024), dtype=torch.bfloat16, device=CPU_DEVICE),
        ),
    )
    for split in ("cluster", "fixup"):
        config = _config(
            128, 64, warps=4, stages=2, cute_mma_dag_cluster=4, cute_mma_dag_split=split
        )
        with causal.env:
            normalized = causal.config_spec.normalized_config(config)
        assert normalized.config["cute_mma_dag_split"] == split
        body = _kernel_body(causal.to_code(normalized))
        assert "for md_i in cutlass.range(0, md_trips0):" in body
        between = between_seeds_and_first_mma(body.splitlines())
        assert between.count("cute.arch.barrier()") == 1, split


def test_the_region_persistent_launch_fails_closed() -> None:
    # The persistent layout keeps the root items beside the frames: where
    # that overflows the shared memory the one-tile layout fits, the tile
    # stays and the launch goes (strict normalization names the knob); the
    # lookahead schedule and the persistent launch are exclusive (the
    # launch goes); the warp mode has no persistent launch.
    bound = _bind_dqkg(diag=False, compute_dg=False, bhn=1024, d=64, dv=64)
    spec = bound.config_spec
    squeezed = _persistent_config(1, 64, 64, warps=4, stages=4, ctas=1)
    with bound.env:
        assert (
            spec.normalized_config(_config(1, 64, 64, warps=4, stages=4)).config[
                "cute_mma_dag_stages"
            ]
            == 4
        )
        with pytest.raises(InvalidConfig, match="cute_mma_dag_persistent=1: "):
            spec.normalize(dict(squeezed.config))
        fixed = dict(squeezed.config)
        spec.normalize(fixed, _fix_invalid=True)
    assert fixed["cute_mma_dag_persistent"] == 0
    assert fixed["cute_mma_dag_stages"] == 4 and fixed["pid_type"] == "flat"
    warp = dict(
        helion.Config(
            block_sizes=[1, 64, 64],
            cute_mma_dag="warp",
            cute_mma_dag_warps=4,
            cute_mma_dag_stages=2,
            cute_mma_dag_persistent=2,
            pid_type="persistent_interleaved",
            num_sm_multiplier=2,
        ).config
    )
    with bound.env:
        with pytest.raises(InvalidConfig, match="cute_mma_dag_persistent"):
            spec.normalize(dict(warp))
        spec.normalize(warp, _fix_invalid=True)
    assert warp["cute_mma_dag"] == "warp" and warp["cute_mma_dag_persistent"] == 0
    assert warp["pid_type"] == "flat"
    # A lookahead program: the knob pins to one tile per CTA under the
    # schedule and stays otherwise.
    probe = _bind_probe_kk()
    pspec = probe.config_spec
    pfacts = pspec.cute_mma_dag_facts
    assert pfacts is not None and pfacts.tcgen05 is not None
    if pfacts.tcgen05.lookahead_loop >= 0 and pspec.cute_mma_dag_persistent is not None:
        with probe.env:
            ahead = pspec.normalized_config(
                _persistent_config(
                    64, 64, warps=4, stages=2, ctas=2, cute_mma_dag_lookahead="on"
                )
            ).config
        if ahead["cute_mma_dag_lookahead"] == "on":
            assert ahead["cute_mma_dag_persistent"] == 0


def test_the_persistent_layout_keeps_the_top_level_loops_frames_apart() -> None:
    # The one-tile layout lets sibling frames share one extent (a loop's
    # frame is dead while another top-level loop runs).  The persistent
    # launch issues a root ring loop's next-tile prologue at the loop's
    # exit -- while the tile's later top-level loops run and ahead of the
    # next tile's earlier ones -- so its layout lays the top-level frames
    # out one after another.  dqkw at [64, 64, 64], two stages: loop 0's
    # ring (two 16 KB slots) and loop 1's frame (its nested ring, two 40 KB
    # slots, then its staged tiles) share bytes 0.. in the one-tile layout;
    # the persistent layout starts loop 1's frame at 32768.
    bound = _bind_dqkw(False, bhn=2048, d=128, dv=128)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and facts.tcgen05.regions
    assert facts.tcgen05.persistent_reason is None
    assert [loop.parent for loop in facts.loops] == [-1, -1, 1]
    # Axes of dqkw: loop block ids 1, 3, 4, the lead 0, the rdim 2.
    resolved = [64, 64, 64, 1, 64]
    items = facts.tcgen05.items
    flat = regions.region_layout(items, facts.loops, resolved, 2)
    assert flat.ring_base == {0: 0, 2: 0} and flat.total == 147456
    # (The barriers: two slots of two rings, three staged regions, the
    # commit barrier, the TMEM slot: 80 B.)
    assert regions.region_smem_bytes(facts, resolved, 2) == 147456 + 80
    apart = regions.region_layout(items, facts.loops, resolved, 2, persistent=True)
    assert apart.ring_base == {0: 0, 2: 32768} and apart.total == 180224
    assert apart.ring_bytes == flat.ring_bytes == {0: 16384, 2: 40960}
    assert regions.region_smem_bytes(facts, resolved, 2, persistent=True) == 180224 + 80
    # Every item of loop 1's frame moves by loop 0's extent (a ring item's
    # offset is within its slot); the root items stay beside the frames.
    frames = {1} | {index for index, loop in enumerate(facts.loops) if loop.parent == 1}
    assert frames == {1, 2}
    for index, item in enumerate(items):
        if item.frame in frames and item.copies:
            assert apart.offsets[index] == flat.offsets[index] + 32768, (index, item)
    assert all(
        apart.offsets[index] >= 180224 - 32768
        for index, item in enumerate(items)
        if item.frame < 0
    )
    # The render: loop 0's next-tile prologue (at its exit, guarded by the
    # next program id) lands in loop 0's slots; loop 1's nested ring and
    # staged tiles live past them.
    config = _persistent_config(64, 64, 64, warps=4, stages=2, ctas=1)
    with bound.env:
        normalized = spec.normalized_config(config).config
    assert normalized["cute_mma_dag_persistent"] == 1
    body = _kernel_body(bound.to_code(helion.Config(**normalized)))
    assert "md_smem = cute.arch.alloc_smem(cutlass.Uint8, 180224," in body
    tile = body[body.index("for virtual_pid in range(") :]
    exit_issue = tile.index("if md_npid < total_pids:")
    loop1 = tile.index("for md_i1 in cutlass.range(0, 2):")
    assert exit_issue < loop1
    ahead = tile[exit_issue:loop1]
    assert ahead.count("md_smem + (0 + md_rk0 % 2 * 16384 + ") == 2
    assert "(virtual_pid + _NUM_SM)" in ahead
    rest = tile[loop1:]
    assert "md_smem + (32768 + md_rk2 % 2 * 40960 + " in rest
    assert "md_smem + (0 + md_rk2" not in rest
    # Three top-level ring loops (wy_dL): one frame after another.
    wy = _bind_wy_dl(True, torch.bfloat16, torch.bfloat16, bhn=2048, d=128, dv=128)
    wy_facts = wy.config_spec.cute_mma_dag_facts
    assert wy_facts is not None and wy_facts.tcgen05 is not None
    assert [loop.parent for loop in wy_facts.loops] == [-1, -1, -1]
    wy_items = wy_facts.tcgen05.items
    assert regions.region_layout(wy_items, wy_facts.loops, resolved, 2).ring_base == {
        0: 0,
        1: 0,
        2: 0,
    }
    assert regions.region_layout(
        wy_items, wy_facts.loops, resolved, 2, persistent=True
    ).ring_base == {0: 0, 1: 49152, 2: 147456}
    # Where the frames apart overflow the capacity the one-tile layout
    # fits, the tile stays and the launch goes (dqkw at three stages:
    # 237672 B against 232448).
    assert regions.region_smem_bytes(facts, resolved, 3) == 188520
    assert regions.region_smem_bytes(facts, resolved, 3, persistent=True) == 237672
    with bound.env:
        assert (
            spec.normalized_config(_config(64, 64, 64, warps=4, stages=3)).config[
                "cute_mma_dag_stages"
            ]
            == 3
        )
        with pytest.raises(
            InvalidConfig,
            match="cute_mma_dag_persistent=1: 3 tcgen05 stages need 237672 B",
        ):
            spec.normalize(
                dict(_persistent_config(64, 64, 64, warps=4, stages=3, ctas=1).config)
            )
        fixed = dict(_persistent_config(64, 64, 64, warps=4, stages=3, ctas=1).config)
        spec.normalize(fixed, _fix_invalid=True)
    assert fixed["cute_mma_dag_persistent"] == 0 and fixed["cute_mma_dag_stages"] == 3
    # The knob off: the one-tile render keeps the shared frames.
    with bound.env:
        plain = spec.normalized_config(_config(64, 64, 64, warps=4, stages=2)).config
    plain_body = _kernel_body(bound.to_code(helion.Config(**plain)))
    assert "md_smem = cute.arch.alloc_smem(cutlass.Uint8, 147456," in plain_body
    assert "md_smem + (0 + md_rk2 % 2 * 40960 + " in plain_body
    # Seeds: the persistent twins follow the layout's occupancy
    # (``tcgen05_persistent_ctas`` over the frames apart).
    from helion._compiler.cute.autotune.heuristics.cute_mma_dag import (
        CuteMmaDagHeuristic,
    )

    with bound.env:
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds is not None
    twins = [
        (
            s.config["block_sizes"],
            s.config["cute_mma_dag_stages"],
            s.config["cute_mma_dag_persistent"],
        )
        for s in seeds
        if s.config.get("cute_mma_dag_persistent")
    ]
    assert twins == [([128, 64, 32], 2, 1), ([128, 64, 32], 1, 1)]


def test_the_single_loop_persistent_launch_prefetches_the_epilogue_tiles() -> None:
    # dv at (8, 8, 1024, 64, 64): a single-loop program with an epilogue
    # operand tile (``do``, on ``md_efull``).  The cross-tile prefetch now
    # admits it: the next tile's epilogue tile goes out behind the tile's
    # barrier re-init, and the epilogue staging tile lives beside the ring
    # (``tcgen05_persistent_staging``: 40960 + 16384 + 8192 B fit), so the
    # whole next slot -- q, k and the dh box the staging used to hold back
    # -- goes out right after the drain.
    bound = _bind_dv("scalar", bhn=1024, d=64, dv=64)
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None and not facts.tcgen05.regions
    config = _persistent_config(1, 64, 64, warps=4, stages=1, ctas=3)
    with bound.env:
        normalized = spec.normalized_config(config).config
    assert normalized["cute_mma_dag_persistent"] == 3
    body = _kernel_body(bound.to_code(helion.Config(**normalized)))
    assert "md_smem = cute.arch.alloc_smem(cutlass.Uint8, 65536," in body
    loop = body.index("for virtual_pid in range(")
    tile = body[loop : body.index(f"{P}.tcgen05_dealloc(")]
    first = tile.index("if md_ib == 0:")
    first_block = tile[first : tile.index("for md_i in cutlass.range(")]
    assert f"{P}.mbarrier_arrive_expect_tx(md_efull, 8192)" in first_block
    drain = tile.index(f"{RT}.mbar_wait(md_accb, 1 - 0 - 1 & 1)")
    efull_wait = tile.index(f"{RT}.mbar_wait(md_efull, 0)")
    early = tile[drain:efull_wait]
    assert early.count(f"{P}.cp_async_bulk_tensor_shared_cta_global(") == 3
    assert "(virtual_pid + _NUM_SM * 3)" in early
    staging_row = re.search(r"md_srow\w* = md_s0 \+ (\d+) \+", tile)
    assert staging_row is not None
    staging = staging_row.start()
    assert int(staging_row.group(1)) >= 57344
    reinit = tile.index(f"{P}.mbarrier_init(md_efull, 1)")
    assert staging < reinit
    late = tile[reinit:]
    assert late.count(f"{P}.mbarrier_arrive_expect_tx(md_efull, 8192)") == 1
    assert late.count(f"{P}.cp_async_bulk_tensor_shared_cta_global(") == 1
    assert "md_tma3" in late[late.index("md_efull, 8192") :]
    assert "(virtual_pid + _NUM_SM * 3)" in late
    # Seeds: the top seed's persistent twin at three CTAs per SM (the
    # beside-the-ring layout's occupancy).
    from helion._compiler.cute.autotune.heuristics.cute_mma_dag import (
        CuteMmaDagHeuristic,
    )

    with bound.env:
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds is not None
    assert [
        s.config["cute_mma_dag_persistent"]
        for s in seeds
        if s.config.get("cute_mma_dag_persistent")
    ] == [3]


# --------------------------------------------------------------------------
# The MMA warp (``cute_mma_dag_pass_warps='mma'``)
# --------------------------------------------------------------------------


def test_the_mma_warp_specializes_a_streamed_loop_with_passes() -> None:
    # se_block dx under ``pass`` at four warps and three stages with the MMA
    # warp: the launch adds one warp (160 threads); every ring slot gets a
    # ``md_ready`` barrier with one arrival per pass thread (no init arrive:
    # the MMA warp's first wait is for the first pass); the K loop renders
    # as the pass warps' loop (``md_warp < 4``: wait ``md_full``, the passes
    # -- the in-place convert pass's barrier spans the pass warps alone --
    # fence, arrive ``md_ready``) and the MMA warp's (``else``: wait
    # ``md_full`` and ``md_ready``, the MMAs, commit ``md_empty``, the
    # refill two slots ahead behind its ``md_empty`` wait), no CTA barrier,
    # no ``md_empty`` wait ahead of the passes (the refill waited it) and no
    # ``md_cb`` commit (``md_cn`` is untouched: the exit's ``md_empty`` wait
    # drains the loop).  The value-version checker and the commit-chain
    # checker pass the render.
    bound = bind_se_block("se_block_bwd_dx")
    config = _config(
        64,
        64,
        64,
        warps=4,
        stages=3,
        cute_mma_dag_derived="pass",
        cute_mma_dag_pass_warps="mma",
    )
    source = _source(bound, config)
    assert "block=(160, 1, 1)" in source
    body = _kernel_body(source)
    assert "md_ready0 = cute.arch.alloc_smem(cutlass.Int64, 3, alignment=8)" in body
    for stage in range(3):
        assert f"{P}.mbarrier_init(md_ready0 + {stage}, 128)" in body
        assert f"{P}.mbarrier_arrive(md_ready0 + {stage})" not in body
    prologue, rest = body.split("if md_warp < 4:\n", 1)
    passes, rest = rest.split("    else:\n", 1)
    mmas, after = rest.split("md_rk0 = md_rk0 + 1", 1)
    assert "mbarrier_arrive(md_ready" not in prologue
    assert passes.count("for md_i in cutlass.range(0, 2):") == 1
    assert mmas.count("for md_i in cutlass.range(0, 2):") == 1
    _assert_in_order(
        passes,
        [
            f"{RT}.mbar_wait(md_full0 + md_st0, md_rd0)",
            "_helion_mma_dag.lds_v4_b32(",
            "cute.arch.barrier(barrier_id=2, number_of_threads=128)",
            f"{RT}.sts_v4_f32(",
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            f"{P}.mbarrier_arrive(md_ready0 + md_st0)",
            "md_rk0 = md_rk0 + 1",
        ],
    )
    for absent in (
        "cute.arch.barrier()",
        "mbar_wait(md_empty0",
        "tcgen05_mma(",
        "tcgen05_commit(",
        "md_cn",
        "md_warp == 0",
    ):
        assert absent not in passes, absent
    _assert_in_order(
        mmas,
        [
            f"{RT}.mbar_wait(md_full0 + md_st0, md_rd0)",
            f"{RT}.mbar_wait(md_ready0 + md_st0, md_rd0)",
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.AFTER_THREAD_SYNC)",
            f"{P}.tcgen05_mma(",
            f"{P}.tcgen05_commit(md_empty0 + md_st0, group={P}.CTAGroup.CTA_1)",
            f"if {P}.elect_sync():",
            "if md_i + 2 < 2 - 0:",
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 + 2) % 3, (md_rk0 + 2) // 3 & 1)",
            f"{P}.mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 2) % 3",
            f"{P}.cp_async_bulk_tensor_shared_cta_global(",
        ],
    )
    for absent in (
        "cute.arch.barrier",
        "tcgen05_commit(md_cb",
        "lds_v4",
        "sts_v4",
        "md_cn",
        "md_warp == 0",
        "cp_async_bulk_wait_group",
    ):
        assert absent not in mmas, absent
    _assert_in_order(
        after,
        [
            f"{RT}.mbar_wait(md_empty0 + (md_rk0 - 1) % 3, (md_rk0 - 1) // 3 + 1 & 1)",
            f"{P}.tcgen05_fence({P}.Tcgen05Fence.AFTER_THREAD_SYNC)",
            "cute.arch.barrier()",
            f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)",
        ],
    )
    assert "md_cn = md_cn + 1" not in body
    assert _commits_while_one_is_outstanding(body) == []
    assert _version_errors(bound, config) == []
    # The chain schedule's render: the same tile with the CTA barrier in the
    # loop, warp 0 issuing, no ready barriers and no extra warp.
    plain = _source(
        bound, _config(64, 64, 64, warps=4, stages=3, cute_mma_dag_derived="pass")
    )
    assert "block=(128, 1, 1)" in plain and "md_ready" not in plain
    assert (
        "cute.arch.barrier()"
        in _loop(_kernel_body(plain)).split("md_rk0 = md_rk0 + 1")[0]
    )


def test_the_mma_warp_has_a_subject_in_streamed_loops_with_passes_only() -> None:
    # ``Tcgen05Facts.streamed`` names the streamed candidates with their
    # slots, passed load operands and pass chains; ``mma`` has a subject
    # where one streams (a chain under the pass route only) with a pass:
    # elsewhere the normalizer pins the knob off (the warp mode, the
    # single-loop renderer, dx under the exchange route, wy's streamed loop
    # without a pass).  The MMA warp's ``md_ready`` barriers count in the
    # shared memory (eight bytes per slot).
    dx = bind_se_block("se_block_bwd_dx")
    facts = dx.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    (dot,) = _match(dx).dots
    assert facts.tcgen05.streamed == (
        tc.StreamedLoopFacts(loop=0, slots=(dot.slot,), passes=1, chains=1),
    )
    reason = dag.mma_dag_pass_warps_reason
    assert reason(facts, 4, 3, "tcgen05", "mma", "pass") is None
    assert reason(facts, 8, 1, "tcgen05", "mma", "pass") is None
    assert "cute_mma_dag_derived='pass' only" in str(
        reason(facts, 4, 3, "tcgen05", "mma", "exchange")
    )
    assert "warp mode" in str(reason(facts, 4, 3, "warp", "mma", "pass"))
    single = _bind_fwd_h_delta(gated=True).config_spec.cute_mma_dag_facts
    assert single is not None and single.tcgen05 is not None
    assert not single.tcgen05.regions
    assert "region renderer" in str(reason(single, 8, 3, "tcgen05", "mma", "pass"))
    wy = _bind_wy(gated=True)
    wy_facts = wy.config_spec.cute_mma_dag_facts
    assert wy_facts is not None and wy_facts.tcgen05 is not None
    assert [(s.passes, s.chains) for s in wy_facts.tcgen05.streamed] == [(0, 0)]
    assert "needs a pass" in str(reason(wy_facts, 4, 2, "tcgen05", "mma", "exchange"))
    assert (
        regions.region_barrier_bytes(facts.tcgen05, 3, True)
        - regions.region_barrier_bytes(facts.tcgen05, 3)
        == 24
    )
    sizes = _sizes_of(dx, [64, 64, 64])
    assert (
        dag.mma_dag_config_reason(
            facts, sizes, 4, 3, "tcgen05", "pass", pass_warps="mma"
        )
        is None
    )

    def pinned(bound: BoundKernel, **extra: object) -> str:
        with bound.env:
            normalized = bound.config_spec.normalized_config(
                helion.Config(cute_mma_dag_pass_warps="mma", **extra)
            )
        return cast("str", normalized.config["cute_mma_dag_pass_warps"])

    tcgen05 = {
        "cute_mma_dag": "tcgen05",
        "cute_mma_dag_warps": 4,
        "cute_mma_dag_stages": 3,
    }
    assert (
        pinned(dx, block_sizes=[64, 64, 64], cute_mma_dag_derived="pass", **tcgen05)
        == "mma"
    )
    assert (
        pinned(dx, block_sizes=[64, 64, 64], cute_mma_dag_derived="exchange", **tcgen05)
        == "off"
    )
    assert (
        pinned(
            dx,
            block_sizes=[64, 64, 64],
            cute_mma_dag="warp",
            cute_mma_dag_warps=4,
            cute_mma_dag_stages=2,
            cute_mma_dag_derived="pass",
        )
        == "off"
    )
    assert pinned(wy, block_sizes=[1, 64, 64], **tcgen05) == "off"


def test_the_mma_warp_seed_follows_the_streamed_seed() -> None:
    # The first tensor-memory seed's MMA-warp twin sits right behind the seed
    # whose route gives it a subject: dx's streamed pass seed (the pass
    # route leads there), dqkw's first seed under the exchange route (its
    # streamed loop converts a tile, no chain); wy's streamed loop takes no
    # pass, so it has none.  The plain seed stays the promoted default and
    # the twin survives normalization.
    dx = bind_se_block("se_block_bwd_dx")
    seeds = [
        c.config
        for c in dx.config_spec.compiler_seed_configs
        if c.config.get("cute_mma_dag") == "tcgen05"
    ]
    first, twin, third = seeds[:3]
    assert (first["cute_mma_dag_derived"], first["cute_mma_dag_pass_warps"]) == (
        "pass",
        "off",
    )
    assert (twin["cute_mma_dag_derived"], twin["cute_mma_dag_pass_warps"]) == (
        "pass",
        "mma",
    )
    assert (third["cute_mma_dag_derived"], third["cute_mma_dag_pass_warps"]) == (
        "exchange",
        "off",
    )
    key = ("block_sizes", "cute_mma_dag_warps", "cute_mma_dag_stages")
    assert [twin[k] for k in key] == [first[k] for k in key]
    assert sum(c["cute_mma_dag_pass_warps"] == "mma" for c in seeds) == 1
    assert dx.config_spec.default_config().config["cute_mma_dag_pass_warps"] == "off"
    with dx.env:
        normalized = dx.config_spec.normalized_config(helion.Config(**twin)).config
    assert normalized["cute_mma_dag_pass_warps"] == "mma"
    dqkw = _bind_dqkw()
    seeds = [
        c.config
        for c in dqkw.config_spec.compiler_seed_configs
        if c.config.get("cute_mma_dag") == "tcgen05"
    ]
    first, twin = seeds[:2]
    assert (first["cute_mma_dag_derived"], first["cute_mma_dag_pass_warps"]) == (
        "exchange",
        "off",
    )
    assert (twin["cute_mma_dag_derived"], twin["cute_mma_dag_pass_warps"]) == (
        "exchange",
        "mma",
    )
    assert [twin[k] for k in key] == [first[k] for k in key]
    wy = _bind_wy(gated=True)
    assert all(
        c.config.get("cute_mma_dag_pass_warps") != "mma"
        for c in wy.config_spec.compiler_seed_configs
    )


def _enclosing_headers(lines: list[str], index: int) -> tuple[str, ...]:
    """The headers of the blocks line ``index`` of ``lines`` sits in,
    innermost first."""
    indent = len(lines[index]) - len(lines[index].lstrip())
    headers = []
    for line in reversed(lines[:index]):
        if not line.strip():
            continue
        depth = len(line) - len(line.lstrip())
        if depth < indent and line.rstrip().endswith(":"):
            headers.append(line.strip())
            indent = depth
    return tuple(headers)


def _guarded_blocks(lines: list[str], guard: str) -> list[list[str]]:
    """The bodies of every ``guard`` block of ``lines`` (the lines indented
    past the header, up to the next line at its depth)."""
    blocks = []
    for index, line in enumerate(lines):
        if line.strip() != guard:
            continue
        depth = len(line) - len(line.lstrip())
        body = []
        for inner in lines[index + 1 :]:
            if inner.strip() and len(inner) - len(inner.lstrip()) <= depth:
                break
            body.append(inner)
        blocks.append(body)
    return blocks


def _packet_rows_outside(lines: list[str], warps: int) -> list[tuple[str, ...]]:
    """The enclosing headers of every per-thread packet row / lane
    definition (``md_pr_*``, ``md_prow*``, ``md_spr_*``, ``md_lr_*``) outside
    the pass warps' branch of a warp-specialized loop."""
    rows = []
    for index, line in enumerate(lines):
        if re.match(r"\s*(md_pr_|md_prow|md_spr_|md_lr_)", line) is None:
            continue
        headers = _enclosing_headers(lines, index)
        if f"if md_warp < {warps}:" not in headers:
            rows.append(headers)
    return rows


def test_the_mma_warp_owns_no_packet_outside_its_loop() -> None:
    # The MMA warp runs every pass and packet drain the program has beside
    # its warp-specialized loop predicated off (``pass_guard``: the config's
    # threads partition the packets round-robin, so a full round would
    # hand thread ``threads + j`` packet ``count + j`` -- rows past the
    # tile; gated dqkw's seed faulted on its drain).  dqkw (gated) under
    # its seed: the chain-schedule ring loop's in-place pass of loop 2 and
    # the two staged stores drained in packets; the root-pass probe: a root
    # fp32 tile's convert pass behind its staged wait.  Every per-thread
    # packet row defined outside the ``md_warp < warps`` branch sits under
    # ``if md_tidx < threads:``, the TMA waits ahead of the passes and the
    # CTA barriers around them outside it (the warp arrives), and the
    # chain schedule's render (``off``) has no such guard.
    dqkw = _bind_dqkw(gated=True)
    (seed,) = [
        c.config
        for c in dqkw.config_spec.compiler_seed_configs
        if c.config.get("cute_mma_dag_pass_warps") == "mma"
    ]
    warps = seed["cute_mma_dag_warps"]
    threads = 32 * warps
    guard = f"if md_tidx < {threads}:"
    source = _source(dqkw, helion.Config(**seed))
    assert f"block=({threads + 32}, 1, 1)" in source
    lines = _kernel_body(source).splitlines()
    outside = _packet_rows_outside(lines, warps)
    assert outside and all(guard in headers for headers in outside), outside
    blocks = _guarded_blocks(lines, guard)
    assert len(blocks) == 3
    ring, drain_a, drain_b = ["\n".join(block) for block in blocks]
    assert "md_st2" in ring and "lds_v4_b32(" in ring and "sts_v4_b32(" in ring
    for drain in (drain_a, drain_b):
        assert "stg_v4_b32(" in drain and "lds_v4_b32(" in drain
        assert "md_st" not in drain
    for block in blocks:
        assert "cute.arch.barrier" not in "\n".join(block)
        assert block[-1].strip() in (
            "cute.arch.fence_proxy(kind='async.shared', space='cta')",
            *(line.strip() for line in block if "stg_v4_b32(" in line),
        )
    before = lines.index(f"            {guard}") - 1
    assert lines[before].strip() == f"{RT}.mbar_wait(md_full2 + md_st2, md_rd2)"
    assert lines[before + 2 + len(blocks[0])].strip() == "cute.arch.barrier()"
    for index, line in enumerate(lines):
        if line.strip() == "cute.arch.barrier()":
            assert guard not in _enclosing_headers(lines, index)
    plain = _source(dqkw, helion.Config(**{**seed, "cute_mma_dag_pass_warps": "off"}))
    assert guard not in plain and "md_ready" not in plain
    # The root-pass probe: the raw tile's convert pass runs behind the
    # staged wait under the guard, the CTA barrier that publishes it
    # outside; the value-version checker passes the render.
    probe = _bind_probe_root_pass()
    config = _config(
        64,
        warps=4,
        stages=2,
        cute_mma_dag_derived="pass",
        cute_mma_dag_pass_warps="mma",
    )
    source = _source(probe, config)
    assert "block=(160, 1, 1)" in source and "md_ready0" in source
    lines = _kernel_body(source).splitlines()
    outside = _packet_rows_outside(lines, 4)
    assert outside and all("if md_tidx < 128:" in headers for headers in outside)
    (block,) = _guarded_blocks(lines, "if md_tidx < 128:")
    text = "\n".join(block)
    assert "lds_v4_f32(md_s0 + " in text and "sts_v2_b32(" in text
    assert "cute.arch.barrier" not in text
    at = lines.index("    if md_tidx < 128:")
    assert lines[at - 1].strip() == f"{RT}.mbar_wait(md_sfr, 0)"
    assert lines[at + 1 + len(block)].strip() == "cute.arch.barrier()"
    assert _version_errors(probe, config) == []


# Runtime coverage of the ``cute_mma_dag`` tcgen05 compute mode: the
# linear-attention engine's serial state recurrences (``chunk_fwd_h_diag_fused``
# / ``chunk_bwd_dh_diag_fused``) in every decay mode against the Triton
# backend, repeat-launch determinism, and the stage / store / warp knobs being
# pure data movement.  sm100 / sm103 only.


_SM100_GPU = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="tcgen05 needs sm100 / sm103",
)


def _device_config(
    block_sizes: list[int], warps: int, stages: int, **extra: object
) -> helion.Config:
    return helion.Config(
        block_sizes=block_sizes,
        cute_mma_dag="tcgen05",
        cute_mma_dag_warps=warps,
        cute_mma_dag_stages=stages,
        **extra,
    )


def _run_cute(
    fn: Callable[..., object],
    args: tuple[object, ...],
    config: helion.Config,
    launches: int = LAUNCHES,
) -> tuple[str, tuple[torch.Tensor, ...]]:
    return run_cute(fn, args, config, mode="tcgen05", launches=launches)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("bdv", "warps", "stages"), ((64, 4, 2), (32, 8, 4), (16, 4, 1))
)
def test_varlen_state_pass_matches_the_triton_backend(
    bdv: int, warps: int, stages: int
) -> None:
    # The varlen state pass under the tcgen05 mode: the loop bounds are
    # tensor elements (a dynamic trip count), so the TMA prologue, the
    # lookahead issues and the drain are guarded by them.
    chunks = (5, 1, 3)
    t = _inputs_varlen4(h=2, chunks=chunks, d=128, dv=64, dtype=torch.bfloat16)
    args = _fwd_h_delta_varlen_args(t, chunks, 2)
    fn = _kernel_fn("fwd_h_delta_varlen")
    source, out = _run_cute(fn, args, _device_config([bdv], warps, stages))
    assert source.count("_helion_mma_dag.ldg_s64(") == 2
    assert "for md_i in cutlass.range(md_scalar, md_scalar_1):" in source
    assert "if md_scalar_1 > md_scalar:" in source
    assert_close(out, run_triton(fn, args, [bdv]), scaled=True)


# kernel, mode, has_h0, (n, d, dv), dtype, bm, bn, warps, stages: every decay
# mode of both recurrences, with and without an initial state, both 16-bit
# dtypes, 4 / 8 warps, tiles 64 x 16 to 128 x 128, ring depths 1-8 and 8 / 64
# chunks.
_CASES = (
    ("fwd", "vanilla", False, (8, 64, 64), torch.bfloat16, 64, 64, 8, 4),
    ("fwd", "vanilla", False, (8, 64, 64), torch.bfloat16, 64, 64, 4, 2),
    ("fwd", "vanilla", False, (64, 64, 64), torch.bfloat16, 64, 64, 8, 8),
    ("fwd", "vanilla", False, (8, 128, 128), torch.bfloat16, 128, 128, 8, 2),
    ("fwd", "vanilla", False, (8, 128, 128), torch.bfloat16, 64, 128, 8, 3),
    ("fwd", "vanilla", False, (8, 128, 128), torch.bfloat16, 128, 64, 4, 4),
    ("fwd", "vanilla", False, (8, 64, 64), torch.float16, 64, 64, 8, 4),
    ("fwd", "vanilla", True, (8, 64, 64), torch.bfloat16, 64, 64, 8, 2),
    ("fwd", "diag", True, (8, 64, 64), torch.bfloat16, 64, 64, 8, 4),
    ("fwd", "diag", False, (8, 128, 128), torch.bfloat16, 128, 128, 8, 2),
    ("fwd", "diag", True, (64, 128, 128), torch.bfloat16, 64, 64, 8, 8),
    ("fwd", "scalar", True, (8, 64, 64), torch.bfloat16, 64, 64, 8, 4),
    ("fwd", "scalar", True, (8, 128, 128), torch.bfloat16, 128, 64, 8, 4),
    ("fwd", "scalar", False, (8, 64, 64), torch.float16, 64, 32, 4, 2),
    ("fwd", "vanilla", False, (8, 64, 64), torch.bfloat16, 64, 16, 8, 2),
    ("bwd", "vanilla", False, (8, 64, 64), torch.bfloat16, 64, 64, 8, 4),
    ("bwd", "vanilla", False, (64, 128, 128), torch.bfloat16, 64, 64, 8, 8),
    ("bwd", "vanilla", False, (8, 128, 128), torch.bfloat16, 128, 128, 4, 2),
    ("bwd", "diag", False, (8, 64, 64), torch.bfloat16, 64, 64, 8, 1),
    ("bwd", "diag", False, (8, 128, 128), torch.float16, 128, 128, 8, 2),
    ("bwd", "scalar", False, (8, 64, 64), torch.bfloat16, 64, 64, 8, 2),
    ("bwd", "scalar", False, (8, 128, 128), torch.bfloat16, 64, 128, 4, 4),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "mode", "has_h0", "shape", "dtype", "bm", "bn", "warps", "stages"),
    _CASES,
    ids=[
        f"{k}-{m}{'-h0' if h else ''}-n{s[0]}d{s[1]}dv{s[2]}-{str(dt).split('.')[-1]}-{bm}x{bn}w{w}s{st}"
        for k, m, h, s, dt, bm, bn, w, st in _CASES
    ],
)
def test_state_recurrences_match_the_triton_backend(
    kernel: str,
    mode: str,
    has_h0: bool,
    shape: tuple[int, int, int],
    dtype: torch.dtype,
    bm: int,
    bn: int,
    warps: int,
    stages: int,
) -> None:
    n, d, dv = shape
    t = _inputs(bh=2, n=n, d=d, dv=dv, dtype=dtype)
    args = _fwd_args(t, mode, has_h0) if kernel == "fwd" else _bwd_args(t, mode)
    fn = _kernel_fn(kernel)
    source, out = _run_cute(fn, args, _device_config([bm, bn], warps, stages))
    assert f"block=({32 * warps}, 1, 1)" in source
    assert_close(out, run_triton(fn, args, [bm, bn]))


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("kernel", ("fwd", "bwd"))
def test_stage_depth_warps_and_store_path_are_pure_data_movement(
    kernel: str,
) -> None:
    t = _inputs(bh=2, n=16, d=64, dv=64, dtype=torch.bfloat16, seed=3)
    args = _fwd_args(t, "diag", True) if kernel == "fwd" else _bwd_args(t, "scalar")
    fn = _kernel_fn(kernel)
    baseline = _run_cute(fn, args, _device_config([64, 64], 8, 1))[1]
    for stages in (2, 4, 8):
        assert torch.equal(
            _run_cute(fn, args, _device_config([64, 64], 8, stages))[1][0], baseline[0]
        )
    assert torch.equal(
        _run_cute(fn, args, _device_config([64, 64], 4, 4))[1][0], baseline[0]
    )
    source, direct = _run_cute(
        fn, args, _device_config([64, 64], 8, 4, cute_mma_dag_store="direct")
    )
    assert "_helion_mma_dag.stg_v4_b32(" not in source
    assert torch.equal(direct[0], baseline[0])
    staged = _run_cute(
        fn, args, _device_config([64, 64], 8, 4, cute_mma_dag_store="staged")
    )[0]
    assert "_helion_mma_dag.stg_v4_b32(" in staged


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "mode", "has_h0"),
    (("fwd", "vanilla", False), ("fwd", "scalar", True), ("bwd", "vanilla", False)),
)
def test_the_warp_and_tcgen05_modes_agree(kernel: str, mode: str, has_h0: bool) -> None:
    # The operand passes round once per element either way (the warp mode
    # through re-typed leaves, this mode through the final pack), the bf16
    # products are exact and both accumulate the K steps in order in fp32,
    # so the modes agree to the bit.
    t = _inputs(bh=2, n=16, d=64, dv=64, dtype=torch.bfloat16, seed=7)
    args = _fwd_args(t, mode, has_h0) if kernel == "fwd" else _bwd_args(t, mode)
    fn = _kernel_fn(kernel)
    tc = _run_cute(fn, args, _device_config([64, 64], 8, 4))[1][0]
    kernel_obj = helion.kernel(fn, backend="cute", static_shapes=True)
    bound = kernel_obj.bind(args)
    warp = tensors(
        bound.compile_config(
            helion.Config(
                block_sizes=[64, 64],
                cute_mma_dag="warp",
                cute_mma_dag_warps=8,
                cute_mma_dag_stages=4,
            )
        )(*args)
    )[0]
    torch.cuda.synchronize()
    assert torch.equal(tc, warp)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_promoted_default_runs_on_tensor_memory() -> None:
    t = _inputs(bh=2, n=8, d=128, dv=128, dtype=torch.bfloat16)
    for kernel, args in (
        ("fwd", _fwd_args(t, "vanilla", False)),
        ("bwd", _bwd_args(t, "diag")),
    ):
        fn = _kernel_fn(kernel)
        bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
        config = bound.config_spec.default_config()
        assert config.config["cute_mma_dag"] == "tcgen05", kernel
        assert config.config["cute_mma_dag_warps"] == 4
        # Eight stages, or four where eight 128-wide stages exceed shared memory.
        assert config.config["cute_mma_dag_stages"] in (8, 4)
        source = bound.to_code(config)
        assert f"{RT}.prims.tcgen05_mma(" in source
        out = tensors(bound.compile_config(config)(*args))
        assert_close(out, run_triton(fn, args, config.config["block_sizes"]))


# kernel, mode, (d, dv), block_sizes, warps, stages: every decay mode of the
# three K-loop kernels, 4 / 8 warps, root tiles 16-128 with K tiles 16-128
# (a partial K tile included) and ring depths 2-8.
_K_LOOP_CASES = (
    ("fwd_o", "vanilla", (64, 64), [1, 64, 64], 4, 2),
    ("fwd_o", "vanilla", (128, 128), [1, 128, 64], 8, 4),
    ("fwd_o", "vanilla", (128, 128), [1, 64, 32], 4, 8),
    ("fwd_o", "vanilla", (64, 128), [1, 16, 16], 4, 2),
    ("fwd_o", "gated", (128, 128), [1, 128, 64], 4, 4),
    ("fwd_o", "gated", (64, 64), [1, 64, 64], 8, 2),
    ("dqk", "vanilla", (64, 64), [1, 64, 64], 4, 2),
    ("dqk", "vanilla", (128, 128), [1, 128, 32], 4, 2),
    ("dqk", "gated", (64, 64), [1, 64, 64], 4, 2),
    ("dqk", "gated", (128, 64), [1, 64, 64], 8, 2),
    ("dv", "vanilla", (64, 64), [1, 64, 64], 4, 2),
    ("dv", "vanilla", (128, 128), [1, 128, 64], 4, 2),
    ("dv", "diag", (128, 128), [1, 64, 128], 8, 2),
    ("dv", "scalar", (64, 64), [1, 64, 64], 4, 4),
    ("dv", "scalar", (128, 128), [1, 128, 32], 4, 2),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "mode", "shape", "block_sizes", "warps", "stages"),
    _K_LOOP_CASES,
    ids=[
        f"{k}-{m}-d{s[0]}dv{s[1]}-{'x'.join(map(str, b))}w{w}s{st}"
        for k, m, s, b, w, st in _K_LOOP_CASES
    ],
)
def test_k_loop_kernels_match_the_triton_backend(
    kernel: str,
    mode: str,
    shape: tuple[int, int],
    block_sizes: list[int],
    warps: int,
    stages: int,
) -> None:
    d, dv = shape
    t = _inputs3(bhn=6, d=d, dv=dv, dtype=torch.bfloat16)
    args = {"fwd_o": _fwd_o_args, "dqk": _dqk_args, "dv": _dv_args}[kernel](t, mode)
    fn = _kernel_fn(kernel)
    source, out = _run_cute(fn, args, _device_config(block_sizes, warps, stages))
    # The fragment operands of the epilogue dots go through an exchange tile
    # read by the tensor core (no mma.sync repack).
    assert f"{RT}.prims.tcgen05_commit(md_eacc" in source
    assert_close(out, run_triton(fn, args, block_sizes))


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "mode"),
    (("fwd_o", "vanilla"), ("fwd_o", "gated"), ("dqk", "vanilla"), ("dv", "scalar")),
)
def test_k_loop_kernels_agree_with_the_warp_mode(kernel: str, mode: str) -> None:
    # Same K order per dot, same pointwise lowering of the masks / scales /
    # casts (one rounding at the pack) and fp32 accumulation in both modes.
    t = _inputs3(bhn=4, d=64, dv=64, dtype=torch.bfloat16, seed=11)
    args = {"fwd_o": _fwd_o_args, "dqk": _dqk_args, "dv": _dv_args}[kernel](t, mode)
    fn = _kernel_fn(kernel)
    tc = _run_cute(fn, args, _device_config([1, 64, 64], 4, 2))[1]
    bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
    warp = tensors(
        bound.compile_config(
            helion.Config(
                block_sizes=[1, 64, 64],
                cute_mma_dag="warp",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=2,
            )
        )(*args)
    )
    torch.cuda.synchronize()
    for lhs, rhs in zip(tc, warp, strict=True):
        assert torch.equal(lhs, rhs)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_gated_k_loop_epilogues_prefetch_their_decay_rows() -> None:
    # The decay row's per-thread values go out before the accumulator
    # drain (gated fwd_o / dqk, the scalar-decay dv) and the epilogue
    # issues no global load; the hoisted loads move no arithmetic: the
    # outputs stay within the Triton tolerance, bit-equal to the warp
    # mode, and deterministic over eight launches.
    t = _inputs3(bhn=6, d=128, dv=128, dtype=torch.bfloat16, seed=3)
    for kernel, mode, block_sizes, warps in (
        ("fwd_o", "gated", [1, 128, 128], 4),
        ("fwd_o", "gated", [1, 64, 64], 8),
        ("dqk", "gated", [1, 64, 64], 4),
        ("dv", "scalar", [1, 128, 64], 4),
    ):
        args = {"fwd_o": _fwd_o_args, "dqk": _dqk_args, "dv": _dv_args}[kernel](t, mode)
        fn = _kernel_fn(kernel)
        source, out = _run_cute(
            fn,
            args,
            _device_config(block_sizes, warps, 2),
            launches=DETERMINISM_LAUNCHES,
        )
        epilogue = source.rsplit(f"{RT}.mbar_wait(md_accb, ", 1)[1]
        assert "md_ex0 = _helion_mma_dag.ldg_f32(" in source, kernel
        assert "ldg_" not in epilogue, kernel
        assert_close(out, run_triton(fn, args, block_sizes))
    bound = helion.kernel(_kernel_fn("fwd_o"), backend="cute", static_shapes=True).bind(
        _fwd_o_args(t, "gated")
    )
    warp = tensors(
        bound.compile_config(
            helion.Config(
                block_sizes=[1, 128, 128],
                cute_mma_dag="warp",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=2,
            )
        )(*_fwd_o_args(t, "gated"))
    )
    tc = _run_cute(
        _kernel_fn("fwd_o"),
        _fwd_o_args(t, "gated"),
        _device_config([1, 128, 128], 4, 2),
        launches=DETERMINISM_LAUNCHES,
    )[1]
    torch.cuda.synchronize()
    for lhs, rhs in zip(tc, warp, strict=True):
        assert torch.equal(lhs, rhs)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_k_loop_stage_depth_warps_and_store_path_are_pure_data_movement() -> None:
    t = _inputs3(bhn=4, d=128, dv=64, dtype=torch.bfloat16, seed=5)
    args = _dqk_args(t, "gated")
    fn = _kernel_fn("dqk")
    baseline = _run_cute(fn, args, _device_config([1, 64, 64], 4, 1))[1]
    # Two dA exchange tiles (straight and transposed) leave room for three
    # 48 KB stages of the gated dqk at [1, 64, 64].
    for warps, stages in ((4, 2), (8, 2), (4, 3)):
        out = _run_cute(fn, args, _device_config([1, 64, 64], warps, stages))[1]
        for lhs, rhs in zip(out, baseline, strict=True):
            assert torch.equal(lhs, rhs)
    # Without loop snapshots the store knob has no subject: normalize pins
    # it, the epilogue stores stay staged.
    kernel_obj = helion.kernel(fn, backend="cute", static_shapes=True)
    bound = kernel_obj.bind(args)
    with bound.env:
        pinned = bound.config_spec.normalized_config(
            _device_config([1, 64, 64], 4, 2, cute_mma_dag_store="direct")
        )
    assert pinned.config["cute_mma_dag_store"] == "staged"
    assert "_helion_mma_dag.stg_v4_b32(" in bound.to_code(pinned)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("config", "chunk"),
    (
        (None, 256),
        (_device_config([64, 128, 128], warps=4, stages=2), 256),
        (_device_config([64, 64, 64], warps=4, stages=1), 256),
        (_device_config([64, 128, 64], warps=8, stages=4), 256),
        # Persistent launches: every CTA loops over several tiles with an
        # even, a one-trip and a four-trip K loop.
        (
            _device_config(
                [64, 128, 128], warps=4, stages=1, cute_mma_dag_persistent=4
            ),
            256,
        ),
        (
            _device_config(
                [64, 128, 128], warps=4, stages=1, cute_mma_dag_persistent=1
            ),
            128,
        ),
        (
            _device_config([64, 64, 64], warps=4, stages=2, cute_mma_dag_persistent=2),
            256,
        ),
    ),
    ids=[
        "default",
        "64x128x128w4s2",
        "64x64x64w4s1",
        "64x128x64w8s4",
        "persistent4",
        "persistent1-trip1",
        "persistent2-trip4",
    ],
)
def test_the_chunk_state_example_matches_the_reference(
    config: helion.Config | None, chunk: int
) -> None:
    # examples/mamba2_chunk_state.py: the chunk offset of the x / B tiles and
    # the leading tiles' begins as coordinates (4 heads per group).
    _examples_mamba2_chunk_state = import_example("mamba2_chunk_state")
    helion_mamba2_chunk_state_kernel = (
        _examples_mamba2_chunk_state.helion_mamba2_chunk_state_kernel
    )
    ref_chunk_state = _examples_mamba2_chunk_state.ref_chunk_state

    torch.manual_seed(0)
    batch, seqlen, nheads, ngroups = 2, 1024, 8, 2
    nchunks = seqlen // chunk
    x = torch.randn(batch, seqlen, nheads, 64, device=DEVICE, dtype=torch.bfloat16)
    B = torch.randn(batch, seqlen, ngroups, 128, device=DEVICE, dtype=torch.bfloat16)
    dt = torch.rand(batch, nheads, nchunks, chunk, device=DEVICE, dtype=torch.bfloat16)
    dA = -torch.rand_like(dt).cumsum(-1)
    args = (B, x, dt, dA)
    fn = helion_mamba2_chunk_state_kernel.fn
    if config is None:
        bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
        config = bound.config_spec.default_config()
        assert config.config["cute_mma_dag"] == "tcgen05"
        out = bound.compile_config(config)(*args)
    else:
        _source, (out,) = _run_cute(fn, args, config)
    ref = ref_chunk_state(B.float(), x.float(), dt.float(), dA.float())
    torch.testing.assert_close(out.float(), ref, atol=1e-1, rtol=1e-2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_region_renderer_stages_the_chunk_scan_epilogue_tile() -> None:
    # examples/mamba2_chunk_scan.py on tensor memory: the epilogue's
    # ``acc += x * D`` reads a loop-invariant [64, 64] tile of ``x``.  Under
    # the ``tma`` loads mode the region renderer fetches it by TMA into the
    # fixed region with the root's staged tiles and the epilogue reads it
    # from shared memory behind the root's staged barrier; the ``lane`` mode
    # keeps the per-lane global loads.  Both reach the same values (the same
    # bf16 pairs feed the same arithmetic), matching the Triton backend.
    helion_mamba2_chunk_scan_kernel = import_example(
        "mamba2_chunk_scan"
    ).helion_mamba2_chunk_scan_kernel

    fn = helion_mamba2_chunk_scan_kernel.fn
    g = torch.Generator(device=DEVICE).manual_seed(0)
    batch, heads, groups, seq, chunk, d, ds = 2, 8, 2, 512, 64, 64, 64
    chunks = seq // chunk
    bf16 = torch.bfloat16
    dt = torch.rand(batch, heads, chunks, chunk, device=DEVICE, generator=g).to(bf16)
    da = (
        -torch.rand(batch, heads, chunks, chunk, device=DEVICE, generator=g)
        .cumsum(-1)
        .to(bf16)
    )
    args = (
        _randn(g, batch, chunks, groups, chunk, chunk, dtype=bf16),
        _randn(g, batch, seq, heads, d, dtype=bf16),
        dt,
        da,
        _randn(g, batch, seq, groups, ds, dtype=bf16),
        _randn(g, batch, chunks, heads, d, ds, dtype=bf16),
        _randn(g, heads, dtype=bf16),
    )
    refs = run_triton(fn, args, [64, 64, 64])
    outs = {}
    for loads in ("tma", "lane"):
        source, outs[loads] = _run_cute(
            fn, args, _device_config([64, 64, 64], 4, 1, cute_mma_dag_loads=loads)
        )
        epilogue = source[source.rindex("for md_i in cutlass.range(") :]
        assert (f"{RT}.mbar_wait(md_sfr, 0)" in epilogue) == (loads == "tma")
        assert ("_helion_mma_dag.ldg_b32(" in epilogue) == (loads == "lane")
    for lhs, rhs in zip(outs["tma"], outs["lane"], strict=True):
        assert torch.equal(lhs, rhs)
    assert_close(outs["tma"], refs, scaled=True)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_k_loop_defaults_run_on_tensor_memory() -> None:
    t = _inputs3(bhn=4, d=128, dv=128, dtype=torch.bfloat16)
    for kernel, args in (
        ("fwd_o", _fwd_o_args(t, "vanilla")),
        ("dqk", _dqk_args(t, "vanilla")),
        ("dv", _dv_args(t, "vanilla")),
    ):
        fn = _kernel_fn(kernel)
        bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
        config = bound.config_spec.default_config()
        assert config.config["cute_mma_dag"] == "tcgen05", kernel
        source = bound.to_code(config)
        assert f"{RT}.prims.tcgen05_mma(" in source
        out = tensors(bound.compile_config(config)(*args))
        assert_close(out, run_triton(fn, args, config.config["block_sizes"]))


# kernel, gated, (n, d, dv), bdv, warps, stages: both delta-rule recurrences,
# gated and plain, DV tiles 16-64 (whole and partial DV, D == C == 64
# included), 4 / 8 warps, ring depths 1-4 and 8 / 64 chunks.
_DELTA_CASES = (
    ("fwd_h_delta", False, (8, 128, 64), 32, 8, 2),
    ("fwd_h_delta", False, (64, 128, 128), 32, 4, 4),
    ("fwd_h_delta", False, (8, 128, 128), 64, 4, 2),
    ("fwd_h_delta", False, (8, 128, 64), 16, 4, 1),
    ("fwd_h_delta", True, (64, 128, 128), 64, 8, 4),
    ("fwd_h_delta", True, (8, 128, 32), 16, 4, 1),
    ("fwd_h_delta", True, (8, 64, 64), 32, 4, 2),
    ("dstate", False, (64, 128, 128), 32, 8, 3),
    ("dstate", False, (8, 128, 32), 16, 4, 2),
    ("dstate", False, (8, 128, 64), 64, 4, 2),
    ("dstate", False, (8, 128, 64), 32, 4, 1),
    ("dstate", True, (8, 128, 64), 32, 4, 2),
    ("dstate", True, (64, 128, 128), 32, 8, 3),
    ("dstate", True, (8, 128, 128), 64, 4, 1),
    ("dstate", False, (8, 64, 64), 32, 4, 2),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "gated", "shape", "bdv", "warps", "stages"),
    _DELTA_CASES,
    ids=[
        f"{k}{'-gated' if g else ''}-n{s[0]}d{s[1]}dv{s[2]}-{bdv}w{w}s{st}"
        for k, g, s, bdv, w, st in _DELTA_CASES
    ],
)
def test_delta_state_recurrences_match_the_triton_backend(
    kernel: str,
    gated: bool,
    shape: tuple[int, int, int],
    bdv: int,
    warps: int,
    stages: int,
) -> None:
    n, d, dv = shape
    t = _inputs4(bh=2, n=n, d=d, dv=dv, dtype=torch.bfloat16)
    args = (_fwd_h_delta_args if kernel == "fwd_h_delta" else _dstate_args)(t, gated)
    fn = _kernel_fn(kernel)
    source, out = _run_cute(fn, args, _device_config([bdv], warps, stages))
    assert f"block=({32 * warps}, 1, 1)" in source
    # The carry feeds a dot of the same iteration through an exchange tile,
    # the derived values round trip through tensor memory: several commits
    # per iteration.
    assert f"{RT}.prims.tcgen05_commit(md_stepb" in source
    # Triton's dot is tcgen05 on sm100 too, over the same K order, and the
    # pointwise steps share the Inductor lowering: bit-equal, except that
    # Triton contracts the gated dstate's ``dv_i + dv_kh * decay`` into an
    # FMA (one bf16 ulp on a few elements; the warp mode shows the same).
    ref = run_triton(fn, args, [bdv])
    assert_close(out, ref)
    if not (gated and kernel == "dstate"):
        for lhs, rhs in zip(out, ref, strict=True):
            assert torch.equal(lhs, rhs)
    # Same program order, same pointwise lowering, fp32 accumulation over
    # the same K steps as the warp mode at the same tile: bit-equal (the
    # warp mode's register budget may ask for more warps at this tile).
    bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
    warp_config = dict(
        _device_config([bdv], warps, min(stages, 2)).config, cute_mma_dag="warp"
    )
    with bound.env:
        bound.config_spec.normalize(warp_config, _fix_invalid=True)
    assert warp_config["cute_mma_dag"] == "warp", warp_config
    assert warp_config["block_sizes"] == [bdv], warp_config
    warp = tensors(bound.compile_config(helion.Config(**warp_config))(*args))
    torch.cuda.synchronize()
    for lhs, rhs in zip(out, warp, strict=True):
        assert torch.equal(lhs, rhs)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(("warps", "stages"), ((4, 2), (8, 4), (4, 8)))
def test_a_body_store_in_the_first_block_matches_the_triton_backend(
    warps: int, stages: int
) -> None:
    # ``d = h - u`` stored before the iteration's only dot; its staging buffer
    # alternates by parity so a warp still draining it cannot be overrun by the
    # next iteration's stage-in.
    t = _inputs(bh=2, n=64, d=64, dv=64, dtype=torch.bfloat16, seed=3)
    g = torch.Generator(device=DEVICE).manual_seed(13)
    args = (t["k"], t["v"], _randn(g, 2, 64, 64, 64, dtype=torch.bfloat16))
    source, out = _run_cute(_store_first, args, _device_config([64, 64], warps, stages))
    assert "md_parity * 8192 + md_row64 * 128" in source
    assert_close(out, run_triton(_store_first, args, [64, 64]))


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    "name",
    (
        "_acc_frag_stored",
        "_acc_dag_stored",
        "_epi_chain",
        "_cc_store",
        "_chain_collide",
        "_cc_load_operand",
        "_two_dots_same_carry",
        "_loop_chain",
        "_loop_chain_store",
    ),
)
# Every K-loop probe at both warp counts (with their ring depths): with two
# axes the product is their pairwise cover.
@pytest.mark.parametrize(("warps", "stages"), ((4, 2), (8, 1)))
def test_probe_kernels_match_the_triton_backend(
    name: str, warps: int, stages: int
) -> None:
    # The K-loop probe shapes on tensor memory: stored accumulators (fresh
    # slots), chained epilogue dots, [C, C] stores and loads, colliding
    # sharing keys, and the loop chains (two batches per iteration, with
    # and without a body store of the first batch's result).
    import importlib

    fn = getattr(importlib.import_module("test.test_cute_mma_dag"), name)
    if name in ("_two_dots_same_carry", "_loop_chain", "_loop_chain_store"):
        t = _inputs(bh=2, n=8, d=64, dv=64, dtype=torch.bfloat16, seed=7)
        args: tuple[object, ...] = (t["k"], t["v"])
        block_sizes = [64, 64]
    else:
        t3 = _inputs3(bhn=4, d=64, dv=64, dtype=torch.bfloat16, seed=7)
        g = torch.Generator(device=DEVICE).manual_seed(11)
        args = (t3["q"], t3["k"], t3["v"], t3["h"])
        if name == "_epi_chain":
            args = (
                *args,
                _randn(g, 4, 64, 32, dtype=torch.bfloat16),
                _randn(g, 4, 64, 32, dtype=torch.bfloat16),
            )
        elif name == "_chain_collide":
            args = (*args, _randn(g, 4, 64, scale=0.1, dtype=torch.float32))
        elif name == "_cc_load_operand":
            args = (*args, _randn(g, 4, 64, 64, dtype=torch.bfloat16))
        block_sizes = [1, 64, 64]
    _source, out = _run_cute(fn, args, _device_config(block_sizes, warps, stages))
    assert_close(out, run_triton(fn, args, block_sizes))


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_unaligned_operand_sources_take_the_synchronous_pass() -> None:
    # A source whose base is 8-byte aligned has no tensor map: the operand
    # goes through the cooperative pass into the swizzled slot while the
    # other operand still arrives by TMA.
    t = _inputs(bh=2, n=8, d=64, dv=64, dtype=torch.bfloat16, seed=5)
    k_wide = torch.randn((2, 8, 64, 80), device=DEVICE, dtype=torch.bfloat16)
    k = k_wide[..., 4:68]
    assert k.data_ptr() % 16 == 8 and k.stride(2) == 80
    fn = _kernel_fn("fwd")
    args = (k, t["v"], None, None, None, False, False, False, False)
    source, out = _run_cute(fn, args, _device_config([64, 64], 8, 2))
    assert "_helion_mma_dag.ldg_b32(" in source and "_helion_mma_dag.sts_b32(" in source
    assert "'tma_count': 1" in source
    assert_close(out, run_triton(fn, args, [64, 64]))


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_program_order_loop_prefetches_the_epilogue_row_after_the_loop_on_device() -> (
    None
):
    # ``_gen_epi``: the carry is the B operand (a program-order loop), so
    # the decay row goes out after the loop, ahead of the drain, and the
    # epilogue issues no global load.  Within the Triton tolerance,
    # bit-equal to the warp mode, deterministic over the eight launches of
    # ``_run_cute``.
    fn = _gen_epi
    g = torch.Generator(device=DEVICE).manual_seed(19)
    args = (
        _randn(g, 6, 4, 64, 64, scale=0.15, dtype=torch.bfloat16),
        _randn(g, 6, 64, 64, dtype=torch.bfloat16),
        _randn(g, 6, 64, scale=0.1, dtype=torch.float32),
    )
    source, out = _run_cute(
        fn, args, _device_config([], 4, 2), launches=DETERMINISM_LAUNCHES
    )
    loop, epilogue = source.rsplit(f"{RT}.mbar_wait(md_accb, 4 - 0 - 1 & 1)", 1)
    last = loop.rstrip().rsplit("\n", 1)[1]
    assert last.startswith("    md_ex0 = _helion_mma_dag.ldg_f32("), last
    assert "ldg_" not in epilogue
    assert_close(out, run_triton(fn, args, []))
    bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
    warp = tensors(
        bound.compile_config(
            helion.Config(
                block_sizes=[],
                cute_mma_dag="warp",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=2,
            )
        )(*args)
    )
    torch.cuda.synchronize()
    for lhs, rhs in zip(out, warp, strict=True):
        assert torch.equal(lhs, rhs)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_a_wide_epilogue_fragment_prefetches_only_its_row_site() -> None:
    # Gated fwd_o at c = 128: one thread per row of the 128-row attention
    # exchange holds all 128 columns, so only the row site goes out ahead
    # of the drain and the 128 column loads stay in the epilogue.
    g = torch.Generator(device=DEVICE).manual_seed(5)
    bhn, c, d, dv = 4, 128, 128, 128
    args = (
        _randn(g, bhn, c, d, dtype=torch.bfloat16),
        _randn(g, bhn, c, d, dtype=torch.bfloat16),
        _randn(g, bhn, c, dv, dtype=torch.bfloat16),
        _randn(g, bhn, c, scale=0.1, dtype=torch.float32),
        _randn(g, bhn, d, dv, dtype=torch.bfloat16),
        True,
        0.125,
    )
    fn = _kernel_fn("fwd_o")
    source, out = _run_cute(fn, args, _device_config([1, 64, 64], 4, 2))
    epilogue = source.rsplit(f"{RT}.mbar_wait(md_accb, ", 1)[1]
    assert source.count("md_ex0 = _helion_mma_dag.ldg_f32(") == 1
    assert "md_ex1" not in source
    assert epilogue.count("_helion_mma_dag.ldg_f32(") == 128
    assert_close(out, run_triton(fn, args, [1, 64, 64]))


# kernel, gated, block_sizes, warps, stages: every region program the examples
# admit, gated and plain, at 4 / 8 warps, tiles 16-128 and ring depths 1-8.
# (Geometries the persistent, loads-knob and wide-tile tests below run are
# left to them: dqkw gated [64, 32, 64, 128, 32], bwd_o_kda [64, 64, 16],
# wy_dL [.., 64, 128]; state_du_kda renders the same body at 4 and 8 warps.)
_M4_CASES = (
    ("dk", False, [64], 4, 2),
    ("dk", False, [32], 8, 4),
    ("dk", False, [16], 4, 8),
    ("dqkw", False, [64, 64, 64], 4, 2),
    ("dqkw", False, [32, 64, 32], 8, 1),
    ("dqkw", False, [64, 32, 16], 4, 4),
    ("dqkw", True, [64, 64, 64, 64, 64], 4, 2),
    ("dqkw", True, [32, 32, 32, 64, 64], 8, 2),
    ("wy_dL", False, [64, 64, 64], 4, 2),
    ("wy_dL", False, [32, 64, 32], 8, 1),
    ("wy_dL", True, [64, 64, 64], 4, 2),
    ("wy_dL", True, [64, 32, 64], 8, 2),
    ("wy", False, [64, 64, 64], 4, 2),
    ("wy", False, [64, 128, 128], 4, 1),
    ("wy", False, [64, 64, 64], 8, 2),
    ("wy", True, [64, 64, 64], 4, 2),
    ("wy", True, [64, 32, 128], 8, 1),
    # The kda / anchored region programs (a tile-only derived operand in
    # tensor memory, a dots-only batch behind a loop, the outer loop's staging
    # behind a sibling loop's last batch).
    ("bwd_o_kda", False, [64, 64, 64], 4, 2),
    ("bwd_o_kda", False, [32, 64, 32], 8, 1),
    ("state_du_kda", False, [16], 4, 8),
    ("state_du_kda", False, [64], 4, 2),
    ("fwd_o_anch", False, [1, 64, 64], 4, 2),
    ("fwd_o_anch", False, [1, 32, 128], 8, 1),
    # dwk's masked epilogue store reads the column sum of its own fragment
    # (relaid through the scratch into the thread rows); the anchored WY
    # seeds its TMEM carries from pointwise values over the loaded gram.
    ("state_dwk_kda", False, [1, 64, 64], 4, 2),
    ("state_dwk_kda", False, [1, 64, 32], 4, 1),
    ("wy_anch", False, [32, 64], 4, 1),
    ("wy_anch", False, [64, 64], 4, 2),
)


_KDA_KERNELS = ("bwd_o_kda", "state_du_kda", "fwd_o_anch", "state_dwk_kda", "wy_anch")


def _assert_region_outputs(
    kernel: str, out: tuple[torch.Tensor, ...], ref: tuple[torch.Tensor, ...]
) -> None:
    """Fragment outputs bit-equal, vectors by tolerance; state_du_kda's
    serially carried fp32 state as in the warp mode's tests (bf16 operand
    roundings flip where the fp32 op order differs: a few bf16 ulps of the
    large terms)."""
    inexact = _KDA_INEXACT.get(kernel, set())
    for index, (lhs, rhs) in enumerate(zip(out, ref, strict=True)):
        if index in inexact and kernel in _KDA_SCALED:
            atol = 2e-2 * max(1.0, rhs.abs().max().item())
            torch.testing.assert_close(lhs, rhs, atol=atol, rtol=2e-2)
        elif lhs.dim() >= 3 and index not in inexact:
            assert torch.equal(lhs, rhs), index
        else:
            assert_close((lhs,), (rhs,))


def _m4_args(kernel: str, gated: bool, seed: int = 3) -> tuple[object, ...]:
    if kernel in _KDA_KERNELS:
        return _kda_args(kernel, _inputs_kda(bh=2, n=2, d=128, dv=128, seed=seed), 2)
    t = _inputs_m4(bhn=4, d=128, dv=128, dtype=torch.bfloat16, seed=seed)
    return _M4_ARGS[kernel](t, gated)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "gated", "block_sizes", "warps", "stages"),
    _M4_CASES,
    ids=[
        f"{k}{'-gated' if g else ''}-{'x'.join(map(str, b))}w{w}s{st}"
        for k, g, b, w, st in _M4_CASES
    ],
)
def test_region_programs_match_the_triton_backend(
    kernel: str, gated: bool, block_sizes: list[int], warps: int, stages: int
) -> None:
    # The region programs on tensor memory (the region renderer): nested and
    # sequential loops, hoisted tiles, seeded fresh accumulators, carries
    # continued across loops, vector carries with row / column / scalar
    # reductions, and wy's tf32 Neumann chain (fp32 exchange tiles, carries
    # seeded from a pointwise value and copied from the dot's slot, the
    # widen pass into transposed fp32 tiles).  Fragment outputs (3-D) are
    # bit-equal to Triton (same K order per dot, same pointwise lowering,
    # the tensor core's tf32 truncation), and so are the warp mode's to a
    # reference with rounded tf32 operands; the vector outputs differ only
    # in summation order.
    args = _m4_args(kernel, gated)
    fn = _kernel_fn(kernel)
    source, out = _run_cute(fn, args, _device_config(block_sizes, warps, stages))
    assert "md_cb = cute.arch.alloc_smem(cutlass.Int64, 1, alignment=8)" in source
    assert "md_cn = md_cn + 1" in source
    assert f"{RT}.mbar_wait(md_cb, md_cn + 1 & 1)" in source
    if kernel == "wy":
        assert f"{RT}.prims.Tcgen05MMAKind.TF32" in source
        assert "a_dtype=cutlass.Float32, b_dtype=cutlass.Float32" in source
    ref = run_triton(fn, args, block_sizes)
    _assert_region_outputs(kernel, out, ref)
    if kernel == "wy":
        # mma.sync's tf32 m16n8k8 and the UMMA accumulate in different
        # orders inside a K step: no bit-equality with the warp mode.
        return
    bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
    warp_config = dict(
        _device_config(block_sizes, warps, min(stages, 2)).config,
        cute_mma_dag="warp",
        cute_mma_dag_loads="lane",  # (the reference rounds ties as registers do)
    )
    with bound.env:
        bound.config_spec.normalize(warp_config, _fix_invalid=True)
    assert warp_config["cute_mma_dag"] == "warp", warp_config
    warp = tensors(bound.compile_config(helion.Config(**warp_config))(*args))
    torch.cuda.synchronize()
    if f"{RT}.prims.Tcgen05MMAKind.TF32" in source:  # (warps round the operands)
        ref = run_triton(fn, args, block_sizes, rounded_operands=True)
    _assert_region_outputs(kernel, warp, ref)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "gated", "block_sizes", "warps", "stages"),
    (
        ("dk", False, [64], 4, 2),
        ("dk", False, [32], 4, 1),
        ("wy_dL", False, [32, 32, 32], 4, 2),
        ("wy_dL", True, [64, 32, 16], 4, 2),
        ("dqkw", True, [64, 32, 16, 64, 16], 4, 2),
    ),
    ids=["dk-64w4s2", "dk-32w4s1", "wy_dL-32x32x32w4s2", "wy_dL-gated", "dqkw-gated"],
)
def test_the_loads_knob_matches_the_triton_backend(
    kernel: str, gated: bool, block_sizes: list[int], warps: int, stages: int
) -> None:
    # The derived values' tile inputs through the ring (``tma``: dk's seed
    # tiles, wy_dL's reduction operands, gated dqkw's load-only ``hd`` loop)
    # and from global memory per lane (``lane``) are the same numbers:
    # fragment outputs bit-equal to Triton, vectors by tolerance, eight
    # launches each.
    args = _m4_args(kernel, gated)
    fn = _kernel_fn(kernel)
    ref = run_triton(fn, args, block_sizes)
    outs = {}
    for loads in ("tma", "lane"):
        source, out = _run_cute(
            fn,
            args,
            _device_config(block_sizes, warps, stages, cute_mma_dag_loads=loads),
            launches=DETERMINISM_LAUNCHES,
        )
        if kernel == "dk":
            assert (f"{RT}.lds_v4_f32(md_s0 + 0 + md_st0" in source) == (loads == "tma")
        _assert_region_outputs(kernel, out, ref)
        outs[loads] = out
    for lhs, rhs in zip(outs["tma"], outs["lane"], strict=True):
        assert torch.equal(lhs, rhs)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_root_items_overlaying_the_loop_frames_match_the_triton_backend() -> None:
    # The root items placed over the loop frames (a store's staging buffer
    # between two loops drained behind a barrier before the next prologue;
    # a hoisted fp32 operand's raw tile over a narrow ring, converted ahead
    # of the ring prologue) leave the numbers bit-equal to Triton over
    # eight launches.
    from test.test_cute_mma_dag_tcgen05 import _hoisted_raw_over_a_narrow_ring
    from test.test_cute_mma_dag_tcgen05 import _two_loops_store_between

    g = torch.Generator(device=DEVICE).manual_seed(5)
    bf16 = torch.bfloat16
    a = torch.randn((48, 64, 128), device=DEVICE, dtype=torch.float32, generator=g).to(
        bf16
    )
    b = torch.randn((48, 128, 64), device=DEVICE, dtype=torch.float32, generator=g).to(
        bf16
    )
    c = torch.randn((48, 64, 128), device=DEVICE, dtype=torch.float32, generator=g).to(
        bf16
    )
    d = torch.randn((48, 128, 64), device=DEVICE, dtype=torch.float32, generator=g).to(
        bf16
    )
    fn = _two_loops_store_between.fn
    for warps, stages in ((4, 2), (8, 1)):
        source, out = _run_cute(
            fn,
            (a, b, c, d),
            _device_config([64, 64], warps, stages),
            launches=DETERMINISM_LAUNCHES,
        )
        assert (
            "alloc_smem(cutlass.Uint8, 32768, alignment=1024)" in source or stages == 1
        )
        ref = run_triton(fn, (a, b, c, d), [64, 64])
        for lhs, rhs in zip(out, ref, strict=True):
            assert torch.equal(lhs, rhs)
    a32 = torch.randn((48, 64, 64), device=DEVICE, dtype=torch.float32, generator=g)
    b2 = torch.randn((48, 64, 128), device=DEVICE, dtype=torch.float32, generator=g).to(
        bf16
    )
    fn = _hoisted_raw_over_a_narrow_ring.fn
    for sizes, warps, stages in (([16], 4, 2), ([32], 4, 1), ([16], 8, 4)):
        source, out = _run_cute(
            fn,
            (a32, b2),
            _device_config(sizes, warps, stages),
            launches=DETERMINISM_LAUNCHES,
        )
        if sizes == [16] and stages == 2:
            assert source.index(f"{RT}.mbar_wait(md_sfr, 0)") < source.index(
                f"{RT}.prims.mbarrier_arrive_expect_tx(md_full0"
            )
        ref = run_triton(fn, (a32, b2), sizes)
        for lhs, rhs in zip(out, ref, strict=True):
            assert torch.equal(lhs, rhs)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("gated", "block_sizes", "warps", "stages"),
    (
        (False, [64, 32, 128], 4, 2),
        (False, [32, 32, 64], 4, 2),
        (True, [64, 32, 128], 4, 3),
        (True, [32, 32, 64], 8, 2),
    ),
    ids=["64x32x128w4s2", "32x32x64w4s2", "gated-64x32x128w4s3", "gated-32x32x64w8s2"],
)
def test_shared_tmem_columns_match_the_triton_backend(
    gated: bool, block_sizes: list[int], warps: int, stages: int
) -> None:
    # The batch-aware TMEM layout shares columns across wy_dL's root chain
    # (dAinv, dot(T, dAinv), dA and kk: 128 columns instead of 256; gated
    # 128 instead of 512 once dLL stays in registers) with every loop
    # running at least two trips: the
    # sharing happens in the render (two slots at one column) and the
    # numbers stay Triton's over eight launches.
    args = _m4_args("wy_dL", gated)
    fn = _kernel_fn("wy_dL")
    source, out = _run_cute(
        fn,
        args,
        _device_config(block_sizes, warps, stages),
        launches=DETERMINISM_LAUNCHES,
    )
    assert f"{RT}.prims.tcgen05_alloc(md_tslot, 128," in source
    columns = re.findall(r"md_acc(\d+) = cutlass\.inttoptr\(md_tmem \+ (\d+),", source)
    assert len({column for _slot, column in columns}) < len(columns)
    _assert_region_outputs("wy_dL", out, run_triton(fn, args, block_sizes))


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "gated"),
    (("dk", False), ("wy_dL", False), ("wy_dL", True), ("dqkw", False), ("dqkw", True)),
    ids=["dk", "wy_dL", "wy_dL-gated", "dqkw", "dqkw-gated"],
)
def test_flat_streaming_region_programs_run_on_tensor_memory(
    kernel: str, gated: bool
) -> None:
    # The promoted default of the streaming region programs (loops, loop
    # dots over loaded tiles or hoisted root exchanges, no root tile) is a
    # tensor-memory seed; it runs and matches Triton.
    args = _m4_args(kernel, gated)
    fn = _kernel_fn(kernel)
    bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
    spec = bound.config_spec
    default = spec.default_config()
    assert default.config["cute_mma_dag"] == "tcgen05"
    assert default.config["cute_mma_dag_loads"] == "tma"
    with bound.env:
        default = spec.normalized_config(default)
    out = tensors(bound.compile_config(default)(*args))
    _assert_region_outputs(
        kernel, out, run_triton(fn, args, default.config["block_sizes"])
    )


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("kernel", ("bwd_o_kda", "state_du_kda", "fwd_o_anch"))
def test_region_programs_keep_the_warp_default(kernel: str) -> None:
    # The region programs outside the streaming class (a fragment operand
    # exchanged every iteration, a root tile) seed the warp mode first; the
    # tensor-memory seeds follow and compile.
    args = _m4_args(kernel, False)
    fn = _kernel_fn(kernel)
    bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
    spec = bound.config_spec
    assert spec.default_config().config["cute_mma_dag"] == "warp"
    modes = [c.config["cute_mma_dag"] for c in spec.compiler_seed_configs]
    assert "tcgen05" in modes
    seed = next(
        c for c in spec.compiler_seed_configs if c.config["cute_mma_dag"] == "tcgen05"
    )
    with bound.env:
        seed = spec.normalized_config(seed)
    out = tensors(bound.compile_config(seed)(*args))
    _assert_region_outputs(
        kernel, out, run_triton(fn, args, seed.config["block_sizes"])
    )


def _probe_inputs(seed: int = 5) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    bhn, c, d, dv = 4, 64, 128, 64
    bf16, f32 = torch.bfloat16, torch.float32
    return {
        "q": _randn(g, bhn, c, d, dtype=bf16),
        "k": _randn(g, bhn, c, d, dtype=bf16),
        "v": _randn(g, bhn, c, dv, dtype=bf16),
        "do": _randn(g, bhn, c, dv, dtype=bf16),
        "h": _randn(g, bhn, d, dv, dtype=bf16),
        "g": _randn(g, bhn, d, dv, dtype=f32),
        "a32": _randn(g, bhn, c, dv, dtype=f32),
        "b32": _randn(g, bhn, c, dv, dtype=f32),
    }


# Chain probes: (fn, args, block sizes, warps, stages, inexact outputs)
_CHAIN_PROBES = (
    ("h1", _probe_h1, ("q", "k", "v", "do"), [64, 64, 64], 4, 2, set()),
    ("h1", _probe_h1, ("q", "k", "v", "do"), [32, 32, 64], 8, 1, set()),
    ("h3", _probe_h3, ("do", "h", "g"), [64, 64], 4, 2, {1}),
    ("h3", _probe_h3, ("do", "h", "g"), [64, 32], 4, 1, {1}),
    ("h4", _probe_h4, ("a32", "b32", "q", "k"), [64, 64], 4, 2, set()),
    ("h4", _probe_h4, ("a32", "b32", "q", "k"), [32, 32], 8, 1, set()),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("name", "fn", "keys", "block_sizes", "warps", "stages", "inexact"),
    _CHAIN_PROBES,
    ids=[f"{p[0]}-{'x'.join(map(str, p[3]))}w{p[4]}s{p[5]}" for p in _CHAIN_PROBES],
)
def test_chain_probes_match_the_triton_backend(
    name: str,
    fn: Callable[..., object],
    keys: tuple[str, ...],
    block_sizes: list[int],
    warps: int,
    stages: int,
    inexact: set[int],
) -> None:
    # h1 -- a root value read by an inner loop's dot must survive every
    # iteration of the enclosing loop (D / bd = 2 here: the second iteration
    # read the fresh dot that shared its columns); h3 -- a tile-only derived
    # value reduced behind a nested loop takes tensor memory (the render
    # crashed); h4 -- a bf16 tile rewritten in place behind a tf32 dot is
    # unpacked as bf16 (it was unpacked as f16).
    t = _probe_inputs()
    args = tuple(t[key] for key in keys)
    source, out = _run_cute(fn, args, _device_config(block_sizes, warps, stages))
    if name == "h4":
        assert f"{RT}.prims.Tcgen05MMAKind.TF32" in source
        assert "unpack_bf16x2(" in source and "unpack_f16x2(" not in source
    ref = run_triton(fn, args, block_sizes)
    assert_close(out, ref)
    for index, (lhs, rhs) in enumerate(zip(out, ref, strict=True)):
        if index not in inexact:
            assert torch.equal(lhs, rhs), index


def _launches(
    fn: Callable[..., object],
    args: tuple[object, ...],
    config: helion.Config,
    count: int,
) -> tuple[str, list[tuple[torch.Tensor, ...]]]:
    """``count`` launches of the pinned tcgen05 config (every output
    tuple) and the source."""
    bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
    with bound.env:
        normalized = bound.config_spec.normalized_config(config)
    assert normalized.config["cute_mma_dag"] == "tcgen05", normalized
    compiled = bound.compile_config(normalized)
    outputs = [tensors(compiled(*args)) for _ in range(count)]
    torch.cuda.synchronize()
    return bound.to_code(normalized), outputs


def _probe_kv(bh: int, n: int, d: int, dv: int) -> tuple[torch.Tensor, torch.Tensor]:
    g = torch.Generator(device=DEVICE).manual_seed(0)
    return (
        _randn(g, bh, n, 64, d, scale=0.25, dtype=torch.bfloat16),
        _randn(g, bh, n, 64, dv, scale=0.25, dtype=torch.bfloat16),
    )


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_tensors_accessed_after_their_snapshot_see_the_stored_values() -> None:
    # By TMA the snapshot's global writes completed at the kernel end only.
    # The epilogue re-reading the last snapshot (snap_reread) now declines the
    # lowering altogether (a load sharing storage with a store: no dag knob;
    # the cute backend's tile lowering declines the program as well, so nothing
    # silently falls back); the epilogue's own store of the snapshot tile
    # (snap_same_dst, vs Triton) keeps the packet drain.
    args = _probe_kv(128, 8, 64, 64)
    config = _device_config([64, 16], 4, 2)
    bound = helion.kernel(_snap_reread, backend="cute", static_shapes=True).bind(args)
    assert bound.config_spec.cute_mma_dag is None
    assert bound.config_spec.cute_mma_dag_facts is None
    source, outputs = _launches(_snap_same_dst, args, config, 20)
    assert f"{RT}.prims.cp_async_bulk_tensor_global_shared_cta(" not in source
    (ref,) = run_triton(_snap_same_dst, args, [64, 16])
    for (out,) in outputs:
        assert torch.equal(out, ref)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("stages", (1, 2))
def test_trailing_tma_stores_match_the_triton_backend(stages: int) -> None:
    # The trailing block's bulk store now waits for the previous iteration's
    # group in the loop (ordered before the stage-in that reuses its buffer).
    args = _probe_kv(128, 8, 64, 64)
    for cols in (16, 64):
        source, outputs = _launches(
            _store_after, args, _device_config([64, cols], 4, stages), 20
        )
        assert source.count(f"{RT}.prims.cp_async_bulk_wait_group(1, read=True)") == 1
        (ref,) = run_triton(_store_after, args, [64, cols])
        for (out,) in outputs:
            assert torch.equal(out, ref)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("block_sizes", "warps", "stages"),
    (([1, 64, 64], 4, 2), ([1, 64, 32], 4, 1), ([1, 32, 64], 8, 2)),
)
def test_fp32_gla_output_reads_h_mn_major_by_tma(
    block_sizes: list[int], warps: int, stages: int
) -> None:
    # The GLA example over fp32 inputs: ``h[bhn, tile_d, tile_dv]`` is an
    # fp32 source read with K along its rows -- an MN-major tf32 B tile
    # fetched by TMA under the 32-byte-unit swizzle (box of 32 columns per
    # slab) and read with SBO 512.  Bit-equal to Triton (tcgen05 tf32 over
    # the same K order), deterministic over the launches.
    g = torch.Generator(device=DEVICE).manual_seed(11)
    bhn, c, d, dv = 8, 64, 128, 128
    f32 = torch.float32
    gc = -_randn(g, bhn, c, d, scale=0.1, dtype=f32).abs().cumsum(1)
    args = (
        _randn(g, bhn, c, d, dtype=f32),
        _randn(g, bhn, c, dv, dtype=f32),
        gc,
        _randn(g, bhn, d, dv, dtype=f32),
        _randn(g, bhn, c, c, scale=0.3, dtype=f32),
        0.125,
    )
    fn = _kernel_fn("fwd_o_anch")
    source, out = _run_cute(fn, args, _device_config(block_sizes, warps, stages))
    assert "'s128b_atom_32b'" in source
    assert f"{RT}.prims.Tcgen05SmemSwizzle.SWIZZLE_128B_ATOM_32B" in source
    ref = run_triton(fn, args, block_sizes)
    for lhs, rhs in zip(out, ref, strict=True):
        assert torch.equal(lhs, rhs)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("expanded", (0, 1, 2), ids=("a", "b", "c"))
def test_products_of_an_expanded_row_match_torch(expanded: int) -> None:
    args = [
        torch.randint(-2, 3, (256, n), device=DEVICE).bfloat16()
        for n in (256, 128, 128)
    ]
    args[expanded] = args[expanded][:1].expand(256, -1)
    a, b, c = args
    _source, (left, right) = _run_cute(
        _two_products, tuple(args), _device_config([64, 16, 32], 4, 2)
    )
    assert torch.equal(left, a.float() @ b.float())
    assert torch.equal(right, a.float() @ c.float())


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("cols", (16, 32))
def test_snapshot_rereads_through_views_see_the_stores(cols: int) -> None:
    # A host-side view of the snapshot tensor read after the loop, and an
    # epilogue derived value over the snapshot tile: both load a tensor the
    # loop stores, so the matcher declines the lowering in both modes -- no dag
    # knob, no facts.
    args = _probe_kv(128, 8, 64, 64)
    for fn in (_snap_reread_view, _snap_reread2):
        bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
        assert bound.config_spec.cute_mma_dag is None, fn.__name__
        assert bound.config_spec.cute_mma_dag_facts is None, fn.__name__
        with bound.env, pytest.raises(InvalidConfig):
            bound.config_spec.normalize(
                dict(_device_config([64, cols], 4, 2).config), _fix_invalid=False
            )


# kernel, mode, (n, d, dv), bn, stages: every program with a pass chain,
# trips 1, 2 and N, stages 2, 3, 4 and 8, tiles 32 / 64.
_PASS_WARP_CASES = (
    ("fwd_h_delta", True, (8, 128, 64), 32, 4),
    ("fwd_h_delta", True, (2, 128, 128), 64, 3),
    ("dstate", True, (8, 128, 64), 32, 2),
    ("dstate", True, (1, 128, 128), 64, 2),
    ("bwd", "scalar", (1, 64, 64), 64, 2),
    ("bwd", "scalar", (64, 128, 128), 64, 8),
    # The K-loop kernels' fp32 dh convert pass (a raw tile beside the operand).
    ("dqk", "vanilla", (6, 128, 128), 64, 3),
    ("dqk", "gated", (6, 128, 128), 64, 2),
    ("dv", "vanilla", (6, 128, 128), 64, 2),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "mode", "shape", "bn", "stages"),
    _PASS_WARP_CASES,
    ids=[
        f"{k}-{m}-n{s[0]}d{s[1]}dv{s[2]}-{bn}s{st}"
        for k, m, s, bn, st in _PASS_WARP_CASES
    ],
)
def test_pass_warps_match_the_chain_passes(
    kernel: str, mode: object, shape: tuple[int, int, int], bn: int, stages: int
) -> None:
    # ``cute_mma_dag_pass_warps='on'``: warps 4-7 rewrite the operand tiles
    # one tile ahead and hand them over through the pass barriers.  Same
    # bytes written in the same order per tile as the chain's own passes:
    # bit-equal to the eight-warp render without pass warps and to the
    # four-warp one, deterministic over the launches, within the Triton
    # tolerance (bit-equal where the chain is); trips 1, 2 and N, stages
    # 2, 3, 4 and 8.
    n, d, dv = shape
    if kernel == "bwd":
        t = _inputs(bh=2, n=n, d=d, dv=dv, dtype=torch.bfloat16)
        args = _bwd_args(t, cast("str", mode))
        block_sizes = [bn, bn]
    elif kernel in ("dqk", "dv"):
        t = _inputs3(bhn=n, d=d, dv=dv, dtype=torch.bfloat16)
        args = (_dqk_args if kernel == "dqk" else _dv_args)(t, cast("str", mode))
        block_sizes = [1, bn, 128 if kernel == "dv" else bn]
        if kernel == "dv":
            block_sizes = [1, 128, bn]
    else:
        t = _inputs4(bh=2, n=n, d=d, dv=dv, dtype=torch.bfloat16)
        args = (_fwd_h_delta_args if kernel == "fwd_h_delta" else _dstate_args)(
            t, cast("bool", mode)
        )
        block_sizes = [bn]
    fn = _kernel_fn(kernel)
    source, out = _run_cute(
        fn, args, _device_config(block_sizes, 8, stages, cute_mma_dag_pass_warps="on")
    )
    assert "for md_j in cutlass.range(" in source
    assert f"{RT}.prims.mbarrier_arrive(md_pass + md_stage)" in source
    assert "barrier_id=1, number_of_threads=128" in source
    for warps in (8, 4):
        _source, other = _run_cute(fn, args, _device_config(block_sizes, warps, stages))
        for lhs, rhs in zip(out, other, strict=True):
            assert torch.equal(lhs, rhs)
    assert_close(out, run_triton(fn, args, block_sizes))


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_in_loop_vector_stores_run_on_the_warp_mode() -> None:
    # The single-loop tcgen05 emitter dropped an in-loop vector store with its
    # reduction and load (s_out stayed zero); such programs decline the mode
    # now and the warp mode renders them, matching Triton.
    t = _inputs(bh=2, n=8, d=64, dv=64, dtype=torch.bfloat16)
    g = torch.Generator(device=DEVICE).manual_seed(5)
    s_in = _randn(g, 2, 64, dtype=torch.float32)
    args = (
        0.5,
        t["k"],
        t["v"],
        s_in,
        torch.zeros(2, 64, dtype=torch.float32, device=DEVICE),
    )
    bound = helion.kernel(_rmw_scalar_first, backend="cute", static_shapes=True).bind(
        args
    )
    assert bound.config_spec.cute_mma_dag is not None
    assert bound.config_spec.cute_mma_dag.choices == ("off", "warp")
    config = helion.Config(
        block_sizes=[64, 64],
        cute_mma_dag="warp",
        cute_mma_dag_warps=4,
        cute_mma_dag_stages=2,
    )
    with bound.env:
        normalized = bound.config_spec.normalized_config(config)
    assert normalized.config["cute_mma_dag"] == "warp", normalized
    compiled = bound.compile_config(normalized)
    outs = []
    for _ in range(LAUNCHES):
        args[4].zero_()
        h_out = compiled(*args)
        torch.cuda.synchronize()
        outs.append((h_out.clone(), args[4].clone()))
    for h_out, s_out in outs[1:]:
        assert torch.equal(h_out, outs[0][0]) and torch.equal(s_out, outs[0][1])
    ref_args = (
        0.5,
        t["k"],
        t["v"],
        s_in,
        torch.zeros(2, 64, dtype=torch.float32, device=DEVICE),
    )
    tb = helion.kernel(_rmw_scalar_first, backend="triton", static_shapes=True).bind(
        ref_args
    )
    h_ref = tb.compile_config(helion.Config(block_sizes=[64, 64]))(*ref_args)
    torch.cuda.synchronize()
    assert torch.equal(outs[0][0], h_ref)
    # The row sum's fp32 products are fused into FMAs by the cute lowering and
    # rounded first by Triton >= 3.9; over 64 cancelling terms of magnitude
    # ~30 that is a few 1e-6 of absolute difference.
    torch.testing.assert_close(outs[0][1], ref_args[4], atol=1e-4, rtol=1e-4)
    assert outs[0][1].abs().sum() > 0


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(("n", "stages"), ((64, 2), (256, 3)))
def test_sync_route_pass_tiles_are_paced_by_the_free_barrier(
    n: int, stages: int
) -> None:
    # With k and v sliced out of 80-wide rows the scalar forward's passes copy
    # from global memory and never arm the ring barrier; the pass warps ran
    # unpaced (0/10 launches right at trips 64 / stages 2, 6/10 at 256 / 3).
    # Paced by the slot's free barrier they match Triton bit for bit over ten
    # launches.
    t = _inputs(bh=4, n=n, d=64, dv=64, dtype=torch.bfloat16, seed=1)

    def unalign(x: torch.Tensor) -> torch.Tensor:
        wide = torch.zeros((*x.shape[:-1], 80), dtype=x.dtype, device=x.device)
        wide[..., 4:68] = x
        return wide[..., 4:68]

    t["k"], t["v"] = unalign(t["k"]), unalign(t["v"])
    args = _fwd_args(t, "scalar", True)
    fn = _kernel_fn("fwd")
    bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
    with bound.env:
        normalized = bound.config_spec.normalized_config(
            _device_config([64, 64], 8, stages, cute_mma_dag_pass_warps="on")
        )
    assert normalized.config["cute_mma_dag"] == "tcgen05"
    assert normalized.config["cute_mma_dag_pass_warps"] == "on"
    source = bound.to_code(normalized)
    pass_loop = source.split("if md_warp >= 4:", 1)[1].split("\n    else:\n", 1)[0]
    assert f"{RT}.mbar_wait_sleep(md_free + md_stage, md_round)" in pass_loop
    assert "md_full" not in pass_loop and f"{RT}.ldg_" not in pass_loop
    compiled = bound.compile_config(normalized)
    outputs = [tensors(compiled(*args)) for _ in range(10)]
    torch.cuda.synchronize()
    ref = run_triton(fn, args, [64, 64])
    for out in outputs:
        for lhs, rhs in zip(out, ref, strict=True):
            assert torch.equal(lhs, rhs)


def _regions_probe_inputs(seed: int = 6) -> dict[str, torch.Tensor]:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    bhn, c, d, dv = 16, 64, 128, 64
    bf16, f32 = torch.bfloat16, torch.float32
    return {
        "q": _randn(g, bhn, c, d, scale=0.25, dtype=bf16),
        "k": _randn(g, bhn, c, d, scale=0.25, dtype=bf16),
        "q2": _randn(g, bhn, c, d, scale=0.25, dtype=bf16),
        "s": _randn(g, bhn, c, dv, scale=0.25, dtype=bf16),
        "t": _randn(g, bhn, c, dv, scale=0.25, dtype=bf16),
        "u": _randn(g, bhn, d, dv, scale=0.25, dtype=bf16),
        "w": _randn(g, bhn, d, dv, scale=0.25, dtype=bf16),
        "x64": _randn(g, bhn, c, dv, dtype=f32),
        "x64b": _randn(g, bhn, c, dv, dtype=f32),
        "x64c": _randn(g, bhn, c, dv, dtype=f32),
        "x128": _randn(g, bhn, c, d, dtype=f32),
        "x512": _randn(g, bhn, c, 512, dtype=f32),
        "y512": _randn(g, bhn, c, 512, dtype=f32),
    }


# Region probes: (name, fn, arg keys, block sizes, warps, stages) -- every
# probe at the geometry of its bug, the loop-shaped ones at a second tile or
# ring depth (1-3 stages, 4 / 8 warps, 32-128 tiles).
_REGION_PROBES = (
    ("hoist", _probe_hoist, ("q", "k", "s", "x64"), [64, 128], 4, 2),
    ("hoist_loop", _probe_hoist_loop, ("s", "u", "w", "x128"), [32, 64], 4, 2),
    ("rawlate", _probe_rawlate, ("q", "k", "x64", "q2"), [64, 64], 4, 2),
    ("rawlate", _probe_rawlate, ("q", "k", "x64", "q2"), [64, 64], 4, 1),
    ("carry2", _probe_carry2, ("s", "t", "q", "x64"), [64, 64], 4, 2),
    ("kk", _probe_kk, ("q", "k"), [64, 128], 4, 2),
    (
        "recompute",
        _probe_recompute,
        ("q", "k", "s", "t", "x64", "x64b", "x64c", "s"),
        [64, 128],
        4,
        2,
    ),
    ("drainrace", _probe_drainrace, ("q", "k", "s", "t"), [64, 64], 4, 2),
    ("drainrace", _probe_drainrace, ("q", "k", "s", "t"), [32, 128], 4, 3),
    ("dotless_store", _probe_dotless_store, ("q", "k", "x512", "y512"), [64, 64], 4, 2),
    ("register_carry", _probe_register_carry, ("q", "k", "s", "x64"), [64, 64], 4, 2),
    ("register_carry", _probe_register_carry, ("q", "k", "s", "x64"), [32, 64], 8, 2),
    ("register_carry_budget", _probe_register_carry_budget, ("k",), [64], 4, 2),
    ("register_carry_budget", _probe_register_carry_budget, ("k",), [32], 8, 4),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("name", "fn", "keys", "block_sizes", "warps", "stages"),
    _REGION_PROBES,
    ids=[f"{p[0]}-{'x'.join(map(str, p[3]))}w{p[4]}s{p[5]}" for p in _REGION_PROBES],
)
def test_region_probes_match_the_triton_backend(
    name: str,
    fn: Callable[..., object],
    keys: tuple[str, ...],
    block_sizes: list[int],
    warps: int,
    stages: int,
) -> None:
    # hoist / hoist_loop -- a derived value independent of the pending batch is
    # stored to tensor memory ahead of the batch's operand reads, so it must
    # not share the columns of a slot dying at that batch (a was fully wrong);
    # rawlate -- a root raw tile overlaying the loop frames converts before the
    # first loop's body refills its bytes (r was fully wrong); carry2 / kk -- a
    # 128-column tile sharing a 64-column tile's tensor map loads both slabs (f
    # was wrong, kk NaN); recompute -- a derived value whose store is deferred
    # behind a batch takes tensor memory instead of a recomputation from an
    # overwritten slot (d was (s0 * z) * x); drainrace / dotless_store -- the
    # TMA store groups finish reading their staging buffers before a loop's
    # prologue lands on them and before a dot-less loop reuses them (latent
    # races).  Every output is bit-equal to Triton over eight launches, except
    # the register carry's fp32 product, which the cute lowering fuses into
    # an FMA and Triton >= 3.9 rounds first (one fp32 rounding apart).
    t = _regions_probe_inputs()
    args = tuple(t[key] for key in keys)
    _source, out = _run_cute(
        fn,
        args,
        _device_config(block_sizes, warps, stages),
        launches=DETERMINISM_LAUNCHES,
    )
    ref = run_triton(fn, args, block_sizes)
    for index, (lhs, rhs) in enumerate(zip(out, ref, strict=True)):
        if name == "register_carry_budget" and index == 0:
            atol = 1e-6 * rhs.abs().max().item()
            torch.testing.assert_close(lhs, rhs, atol=atol, rtol=1e-5)
        else:
            assert torch.equal(lhs, rhs), (name, index)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "gated", "block_sizes", "warps", "stages", "extra"),
    (
        ("wy_dL", False, [64, 64, 128], 4, 2, {}),
        ("wy_dL", True, [32, 64, 128], 4, 2, {}),
        ("wy_dL", True, [64, 64, 128], 4, 4, {}),
        ("dqkw", True, [128, 64, 64, 64, 128], 4, 3, {"cute_mma_dag_exchange": "smem"}),
    ),
    ids=[
        "wy_dL-64x64x128w4s2",
        "wy_dL-gated-32x64x128w4s2",
        "wy_dL-gated-64x64x128w4s4",
        "dqkw-gated-128x64x64x64x128w4s3",
    ],
)
def test_wide_tiles_sharing_a_tensor_map_match_the_triton_backend(
    kernel: str,
    gated: bool,
    block_sizes: list[int],
    warps: int,
    stages: int,
    extra: dict[str, object],
) -> None:
    # A 128-column tile of a tensor another loop loads in 64-column tiles
    # shares their tensor map (the box is one swizzle atom) and loaded one
    # slab: wy_dL at [.., 64, 128] failed the repeat-launch check (dvni half
    # loaded), and a cold autotune rejected these configs (dqkw's dk_as 3.8 M
    # elements wrong, gated wy_dL's dbeta / dg_wy all NaN).  Fragment outputs
    # bit-equal to Triton, the vectors by tolerance, eight launches each.
    args = _m4_args(kernel, gated)
    fn = _kernel_fn(kernel)
    _source, out = _run_cute(
        fn,
        args,
        _device_config(block_sizes, warps, stages, **extra),
        launches=DETERMINISM_LAUNCHES,
    )
    _assert_region_outputs(kernel, out, run_triton(fn, args, block_sizes))


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("gated", "block_sizes", "warps", "stages", "extra"),
    (
        (False, [64, 64, 64], 4, 2, {}),
        (False, [64, 64, 64], 4, 1, {"cute_mma_dag_exchange": "smem"}),
        (False, [128, 32, 32], 4, 3, {}),
        (False, [128, 32, 32], 4, 2, {}),
        (True, [64, 64, 64], 4, 2, {}),
        (True, [64, 32, 128], 8, 1, {"cute_mma_dag_exchange": "smem"}),
        (True, [128, 32, 32], 4, 3, {}),
        (True, [128, 32, 32], 4, 2, {}),
    ),
    ids=[
        "64x64x64w4s2",
        "64x64x64w4s1-smem",
        "128x32x32w4s3",
        "128x32x32w4s2",
        "gated-64x64x64w4s2",
        "gated-64x32x128w8s1-smem",
        "gated-128x32x32w4s3",
        "gated-128x32x32w4s2",
    ],
)
def test_the_chains_squared_carry_takes_its_own_columns(
    gated: bool,
    block_sizes: list[int],
    warps: int,
    stages: int,
    extra: dict[str, object],
) -> None:
    # wy's Apow = dot(Apow, Apow) writes the carry's own columns (no copy
    # at the iteration's end) and the seed kk shares them: 128 TMEM columns
    # instead of 256, bit-equal to Triton over eight launches in both decay
    # modes and both exchange modes; [128, 32, 32] w4 s2 is the promoted
    # default (four CTAs per SM).
    args = _m4_args("wy", gated)
    fn = _kernel_fn("wy")
    source, out = _run_cute(
        fn,
        args,
        _device_config(block_sizes, warps, stages, **extra),
        launches=DETERMINISM_LAUNCHES,
    )
    assert f"{RT}.prims.tcgen05_alloc(md_tslot, 128," in source
    _assert_region_outputs("wy", out, run_triton(fn, args, block_sizes))


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("block_sizes", "warps", "stages"), (([128, 64], 4, 4), ([128, 32], 8, 2))
)
def test_a_16_bit_matmul_with_a_tile_index_mask_matches_the_triton_backend(
    block_sizes: list[int], warps: int, stages: int
) -> None:
    # The sparse-attention indexer's logits in tensor memory: each head's
    # bf16 score read rounded from TMEM, masked by ``tile_n.index``.
    fn = _head_sum_logits
    args = _head_sum_args()
    _source, out = _run_cute(fn, args, _device_config(block_sizes, warps, stages))
    (ref,) = run_triton(fn, args, block_sizes)
    assert torch.equal(out[0], ref)


# shape, bm, bk, stages, split count, split mode: both split forms over 1-16
# CTAs per row, row tiles 64 / 128, K tiles 64 / 128, ring depths 1-8 and
# grids from one CTA to beyond one wave.
_MLN_CASES = (
    ((128, 256, 256), 64, 64, 2, 1, "cluster"),
    ((256, 512, 2048), 64, 64, 2, 8, "cluster"),
    ((256, 512, 2048), 128, 128, 2, 8, "cluster"),
    ((256, 256, 1024), 128, 64, 4, 4, "cluster"),
    ((64, 128, 512), 64, 128, 1, 2, "cluster"),
    ((512, 1024, 1024), 64, 64, 8, 8, "cluster"),
    # The fixup grid: no cluster, the row sums through the workspace.
    ((256, 512, 2048), 128, 64, 4, 8, "fixup"),
    ((256, 512, 2048), 64, 64, 2, 16, "fixup"),
    ((512, 1024, 1024), 64, 128, 4, 8, "fixup"),
    ((128, 256, 256), 64, 64, 4, 4, "fixup"),
    # More CTAs than one wave holds (1024): the row tiles' CTAs launch in
    # order, so the waits inside a row tile never deadlock.
    ((8192, 256, 1024), 64, 64, 2, 8, "fixup"),
    # The grid of two-CTA pairs (cta_group::2 MMAs over two row tiles): a
    # CTA stages half of the B tile, K tiles 64 / 128, 2 to 16 N tiles, and
    # more pairs than one wave holds.
    ((256, 512, 2048), 128, 64, 6, 8, "pair"),
    ((512, 1024, 1024), 128, 128, 3, 4, "pair"),
    ((256, 256, 2048), 128, 64, 3, 16, "pair"),
    ((8192, 256, 512), 128, 64, 4, 2, "pair"),
)
_MLN_SPLIT_TAGS = {"cluster": "", "fixup": "f", "pair": "p"}


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("shape", "bm", "bk", "stages", "cluster", "split"),
    _MLN_CASES,
    ids=[
        f"m{s[0]}k{s[1]}n{s[2]}-{bm}x{bk}s{st}c{c}{_MLN_SPLIT_TAGS[sp]}"
        for s, bm, bk, st, c, sp in _MLN_CASES
    ],
)
def test_full_slice_gemm_row_epilogue_matches_the_reference(
    shape: tuple[int, int, int],
    bm: int,
    bk: int,
    stages: int,
    cluster: int,
    split: str,
) -> None:
    # A GEMM over the whole ``:`` axis with a layer-norm row epilogue: the
    # axis split over a thread-block cluster, the row sums exchanged
    # through distributed shared memory.
    torch.manual_seed(0)
    m, k, n = shape
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    config = _device_config(
        [bm, bk], 4, stages, cute_mma_dag_cluster=cluster, cute_mma_dag_split=split
    )
    source, (out,) = _run_cute(_matmul_layernorm, (x, y, weight, bias), config)
    if cluster > 1 and split == "pair":
        assert "_helion_cute_cluster_shape = (2, 1, 1)" in source
        assert f"{P}.CTAGroup.CTA_2" in source and "CTA_1" not in source
        assert f"{RT}.st_relaxed_gpu_b64(" in source
        assert f"(({m // bm},)[0] * {cluster},)" in source
    elif cluster > 1 and split == "fixup":
        assert "_helion_cute_cluster_shape" not in source
        assert f"{RT}.st_relaxed_gpu_b64(" in source
        assert f"(({m // bm},)[0] * {cluster},)" in source
    elif cluster > 1:
        assert f"_helion_cute_cluster_shape = (1, {cluster}, 1)" in source
        assert f"{RT}.st_async_remote_f32(" in source
    else:
        assert "cluster" not in source
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_fixup_split_relaunches_fast_on_eager_streams() -> None:
    # A fixup launch owns an exchange workspace, one per (stream, capture).
    # Its relaunch goes through the fast path all the same (a marshalled
    # launch costs the host several times a small kernel's run time): eager
    # launches hit, each stream with a workspace of its own, and a launch
    # on a capturing stream misses, so the graph gets its own workspace from
    # the marshalled path, also on a stream that launched eagerly before.
    torch.manual_seed(0)
    m, k, n = 256, 256, 1024
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    args = (x, y, weight, bias)
    config = _device_config(
        [64, 64], 4, 2, cute_mma_dag_cluster=4, cute_mma_dag_split="fixup"
    )
    bound = helion.kernel(_matmul_layernorm, backend="cute", static_shapes=True).bind(
        args
    )
    fn = bound.compile_config(bound.config_spec.normalized_config(config))
    expected = fn(*args).clone()
    torch.cuda.synchronize()
    kernel = fn.__globals__["_helion__matmul_layernorm"]
    fastpath = kernel._helion_cute_fastpath
    assert isinstance(fastpath, launcher_module._CuteFastRelaunch)
    workspaces = fastpath.workspaces
    assert workspaces is not None
    marshalled: list[bool] = []
    original = launcher_module._launch_cute_marshalled

    def counting(*launch: object) -> object:
        marshalled.append(torch.cuda.is_current_stream_capturing())
        return original(*launch)

    def addresses() -> set[int]:
        return {
            pointer
            for _tensors, pointers in workspaces.streams.values()
            for pointer in pointers
        }

    with patch.object(launcher_module, "_launch_cute_marshalled", counting):
        for _ in range(3):
            assert torch.equal(fn(*args), expected)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                out = fn(*args)
            side.synchronize()
            assert torch.equal(out, expected)
        assert marshalled == []
        (here,) = workspaces.streams[torch.cuda.current_stream().cuda_stream][1]
        (there,) = workspaces.streams[side.cuda_stream][1]
        assert here != there
        # Back on the first stream: its own workspace again.
        assert torch.equal(fn(*args), expected)
        assert marshalled == []
        # A capture on the stream that just launched eagerly.
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=side):
            captured = fn(*args)
        assert marshalled == [True]
        captures = [
            (key, workspace)
            for key, workspace in kernel._helion_mma_dag_fixup_workspace_cache.items()
            if key[-1] is not None
        ]
        assert len(captures) == 1 and captures[0][0][-2] == side.cuda_stream
        assert captures[0][1].data_ptr() not in addresses()
        for _ in range(2):
            captured.zero_()
            graph.replay()
            torch.cuda.synchronize()
            assert torch.equal(captured, expected)
        assert torch.equal(fn(*args), expected)
        assert marshalled == [True]


def _matmul_layernorm_into(
    x: torch.Tensor,
    y: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    m, k = x.size()
    n = hl.specialize(y.size(1))
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        mean = acc.sum(dim=-1, keepdim=True) / n
        centered = acc - mean
        var = (centered * centered).sum(dim=-1, keepdim=True) / n
        normalized = centered * torch.rsqrt(var + 1e-5)
        out[tile_m, :] = (
            normalized * weight[:].to(torch.float32) + bias[:].to(torch.float32)
        ).to(out.dtype)
    return out


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_a_captured_fixup_launch_takes_its_own_workspace() -> None:
    # The same pointers launched eagerly and then under capture on one
    # stream: the capture misses the eager launch's cached arguments and
    # embeds a workspace of its own (per (stream, capture), as split-K's).
    torch.manual_seed(0)
    m, k, n = 256, 256, 1024
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    out = torch.empty((m, n), device=DEVICE, dtype=torch.float16)
    args = (x, y, weight, bias, out)
    config = _device_config(
        [64, 64], 4, 2, cute_mma_dag_cluster=4, cute_mma_dag_split="fixup"
    )
    bound = helion.kernel(
        _matmul_layernorm_into, backend="cute", static_shapes=True
    ).bind(args)
    fn = bound.compile_config(bound.config_spec.normalized_config(config))
    side = torch.cuda.Stream()
    # (the inputs were written on the current stream)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn(*args)
        side.synchronize()
    expected = out.clone()
    kernel = fn.__globals__["_helion__matmul_layernorm_into"]
    cache = kernel._helion_mma_dag_fixup_workspace_cache
    assert [key[-2:] for key in cache] == [(side.cuda_stream, None)]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=side):
        fn(*args)
    assert [key[-2] for key in cache] == [side.cuda_stream] * 2
    assert [key[-1] is None for key in cache] == [True, False]
    assert len({workspace.data_ptr() for workspace in cache.values()}) == 2
    for _ in range(2):
        out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(out, expected)


class _WorkspaceArg:
    """A stand-in for ``ExchangeWorkspaceArg``: the workspace of the launch
    a relaunch state is built from."""

    def __init__(self, nbytes: int = 16) -> None:
        self.tensor = torch.empty(nbytes, dtype=torch.uint8)
        self.zero_from = 0


@pytest.fixture
def made_workspaces(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    """Host tensors for the workspaces a relaunch state makes
    (``new_exchange_workspace``): ``made`` lists their sizes, ``fail`` makes
    the next allocation fail, ``enter`` is called first."""
    made = SimpleNamespace(sizes=[], fail=False, enter=lambda: None)

    def new_exchange_workspace(
        device: torch.device, nbytes: int, zero_from: int
    ) -> torch.Tensor:
        made.enter()
        if made.fail:
            raise torch.OutOfMemoryError("no memory for the workspace")
        made.sizes.append(nbytes)
        return torch.empty(nbytes, dtype=torch.uint8, device=device)

    monkeypatch.setattr(fast_relaunch, "new_exchange_workspace", new_exchange_workspace)
    return made


def _relaunch_workspaces(
    arg: _WorkspaceArg,
    raw: int = 1,
    device_index: int = 0,
    shared: SharedExchangeWorkspaces | None = None,
) -> ExchangeWorkspaces:
    return ExchangeWorkspaces(
        args=(arg,),  # type: ignore[arg-type]
        slots=((0, None),),
        device_index=device_index,
        raw=raw,
        shared=shared,
    )


def test_a_failed_stream_switch_keeps_the_relaunchs_workspaces(
    made_workspaces: SimpleNamespace,
) -> None:
    # The relaunch keeps a workspace per eager stream and starts over at the
    # ninth.  Until the caller has the new stream's addresses, the launch's
    # slots name the last stream's workspace: were the old entries dropped
    # ahead of an allocation that fails, the next launch on that stream
    # would pass the kernel a freed address.
    workspaces = _relaunch_workspaces(_WorkspaceArg())
    for raw in range(2, EXCHANGE_WORKSPACE_STREAM_LIMIT + 1):
        workspaces.pointers(raw)
    held = dict(workspaces.streams)
    assert len(held) == EXCHANGE_WORKSPACE_STREAM_LIMIT
    made_workspaces.fail = True
    with pytest.raises(torch.OutOfMemoryError):
        workspaces.pointers(99)
    assert list(workspaces.streams) == list(held)
    assert all(workspaces.streams[raw] is entry for raw, entry in held.items())
    last = EXCHANGE_WORKSPACE_STREAM_LIMIT
    assert workspaces.pointers(last) == (held[last][0][0].data_ptr(),)
    made_workspaces.fail = False
    pointers = workspaces.pointers(99)
    assert list(workspaces.streams) == [99]
    assert pointers == (workspaces.streams[99][0][0].data_ptr(),)


def test_the_states_of_a_kernel_share_a_streams_workspace_of_one_geometry(
    made_workspaces: SimpleNamespace,
) -> None:
    # A kernel object has a relaunch state per launch metadata, and metadata
    # that differ in a stride or an alignment class have workspaces of one
    # geometry.  Sixty-four such states warmed on one stream and launched on
    # a second held sixty-four workspaces there; they share one, as the
    # marshalled path's cache keeps one per geometry and stream.  A state
    # of another geometry gets its own, and so does another device's stream
    # of the same handle.
    shared = shared_exchange_workspaces(SimpleNamespace())
    first = _WorkspaceArg()
    again = _WorkspaceArg()
    # (the marshalled path gave the two states of one geometry one workspace)
    again.tensor = first.tensor
    states = [
        _relaunch_workspaces(arg, shared=shared)
        for arg in (first, again, _WorkspaceArg(32))
    ]
    assert not any(state.adopted for state in states)
    one, same, other = (state.pointers(2) for state in states)
    assert one == same != other
    assert made_workspaces.sizes == [16, 32]
    elsewhere = _relaunch_workspaces(_WorkspaceArg(), device_index=1, shared=shared)
    assert elsewhere.pointers(2) != one and made_workspaces.sizes == [16, 32, 16]


def test_a_state_built_on_a_stream_takes_the_workspace_the_others_hold_there(
    made_workspaces: SimpleNamespace,
) -> None:
    # A state relaunches on a second stream and makes a workspace there; a
    # launch of another metadata on that stream goes through the marshalled
    # path, which gives it a workspace of its own, and a state is built
    # from that launch.  It takes the workspace the other state holds for
    # the stream and keeps the launch's alive no longer: its slots hold
    # that one's address until the first relaunch writes the addresses
    # (``adopted``, which leaves the relaunch no last stream).  The table
    # holds nothing alive: a workspace goes with the states that name it.
    shared = shared_exchange_workspaces(SimpleNamespace())
    early = _relaunch_workspaces(_WorkspaceArg(), shared=shared)
    (address,) = early.pointers(2)
    marshalled = _WorkspaceArg()
    theirs = weakref.ref(marshalled.tensor)
    late = _relaunch_workspaces(marshalled, raw=2, shared=shared)
    assert late.adopted and late.pointers(2) == (address,)
    assert late.pointers(1) == early.pointers(1) and made_workspaces.sizes == [16]
    del marshalled
    gc.collect()
    assert theirs() is None
    assert sorted(key[1] for key in shared.tensors) == [1, 2]
    del early, late
    gc.collect()
    assert len(shared.tensors) == 0


def test_two_first_states_of_a_kernel_get_one_shared_table(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Two threads that build a kernel's first relaunch states at the same
    # time both find no table on the kernel object.  Each makes one; both
    # get the one that reached the object first, or the first state and
    # every later one would keep workspaces apart.
    kernel = SimpleNamespace()
    both_make_one = threading.Barrier(2, timeout=30)

    def table() -> SharedExchangeWorkspaces:
        both_make_one.wait()
        return SharedExchangeWorkspaces()

    monkeypatch.setattr(fast_relaunch, "SharedExchangeWorkspaces", table)
    got: list[SharedExchangeWorkspaces] = []
    threads = [
        threading.Thread(target=lambda: got.append(shared_exchange_workspaces(kernel)))
        for _ in range(2)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert len(got) == 2 and got[0] is got[1]
    monkeypatch.undo()
    assert shared_exchange_workspaces(kernel) is got[0]


def test_two_states_that_reach_a_stream_together_keep_one_workspace(
    made_workspaces: SimpleNamespace,
) -> None:
    # Each state switches streams under its own lock, so two threads can
    # both find no workspace for the stream and make one: the second to
    # reach the table drops its own for the first's.
    shared = shared_exchange_workspaces(SimpleNamespace())
    states = [_relaunch_workspaces(_WorkspaceArg(), shared=shared) for _ in range(2)]
    both_missed = threading.Barrier(2, timeout=30)
    made_workspaces.enter = both_missed.wait
    threads = [threading.Thread(target=state.pointers, args=(2,)) for state in states]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=30)
    assert made_workspaces.sizes == [16, 16]
    assert states[0].streams[2][0][0] is states[1].streams[2][0][0]


def test_the_relaunch_leaves_the_per_thread_default_stream_alone() -> None:
    # CUDA's per-thread default stream is one handle and a queue of its own
    # in every host thread.  The relaunch starts over at the ninth stream,
    # dropping workspaces whose launches may be in flight; Torch's allocator
    # keeps a dropped block for its handle, so under this handle the block
    # could go to another thread's queue.  A launch on it is the marshalled
    # path's, whose workspaces are keyed by ``stream_queue``.
    class _Workspaces:
        resident = 0

        def __init__(self) -> None:
            self.asked: list[int] = []

        def capturing(self, raw: int) -> bool:
            self.asked.append(raw)
            return True

    state = SimpleNamespace(
        cxx_check=None,
        tensor_guard=lambda args: True,
        scalar_fast=(),
        pointer_indices=(),
        pointer_masks=(),
        pointer_wants=(),
        alias_guard=None,
        device_index=0,
        workspaces=_Workspaces(),
    )
    for raw, asked in ((PER_THREAD_STREAM, []), (7, [7])):
        with patch.object(
            torch._C, "_cuda_getCurrentRawStream", lambda index, raw=raw: raw
        ):
            assert CuteFastRelaunch.launch_general(state, ()) is FASTPATH_MISS  # type: ignore[arg-type]
        assert state.workspaces.asked == asked


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_fixup_tickets_survive_the_wrap() -> None:
    # The ticket counter is never reset: seeded just below 2^32 (and just
    # below 2^31), the next launches wrap it and still read right -- the
    # generation is the unsigned ticket without its low bits, and the tag of
    # a wrapped generation was last stored 2^29 launches ago.
    torch.manual_seed(0)
    m, k, n = 512, 512, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    config = _device_config(
        [64, 64], 4, 2, cute_mma_dag_cluster=8, cute_mma_dag_split="fixup"
    )
    bound = helion.kernel(_matmul_layernorm, backend="cute", static_shapes=True).bind(
        (x, y, weight, bias)
    )
    fn = bound.compile_config(bound.config_spec.normalized_config(config))
    expected = fn(x, y, weight, bias)
    kernel = fn.__globals__["_helion__matmul_layernorm"]
    caches = kernel._helion_mma_dag_fixup_workspace_cache
    (workspace,) = caches.values()
    tiles, rows, row_tiles = 8, 64, m // 64
    # Two slabs of 8-byte records, then one u32 ticket counter per row tile.
    tickets = workspace[tiles * row_tiles * rows * 8 * 2 :][: row_tiles * 4].view(
        torch.int32
    )
    # The compiled module, and with it this workspace, is shared with every
    # earlier compile of this kernel at this shape and config in the process
    # (the deterministic-split test below is one), and each of their launches
    # drew ``tiles`` tickets per row tile.
    launched = tickets[0].item()
    assert launched >= tiles and launched % tiles == 0
    assert tickets.tolist() == [launched] * row_tiles

    def signed(value: int) -> int:
        return value - 2**32 if value >= 2**31 else value

    for seed in (2**31 - tiles, 2**32 - tiles, 2**32 - 2 * tiles):
        tickets.fill_(signed(seed))
        torch.cuda.synchronize()
        for launch in range(3):
            out = fn(x, y, weight, bias)
            torch.cuda.synchronize()
            assert torch.equal(out, expected), (seed, launch)
            value = (seed + (launch + 1) * tiles) % 2**32
            assert tickets.tolist() == [signed(value)] * row_tiles


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_a_launch_whose_root_guard_is_false_draws_no_ticket() -> None:
    # A launch whose root guard is false stores no record, so it draws no
    # ticket either.  Had it moved the generation on, a row tile would keep
    # the records of its last launch that ran while the counter went round,
    # and the launch that the counter brought back to their generation
    # (2^29 launches on, at 8 tiles) would take them for its own.
    torch.manual_seed(0)
    m, k, n = 512, 512, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    live = torch.ones((1,), device=DEVICE, dtype=torch.int32)
    dead = torch.zeros((1,), device=DEVICE, dtype=torch.int32)
    config = _device_config(
        [64, 64], 4, 2, cute_mma_dag_cluster=8, cute_mma_dag_split="fixup"
    )
    bound = helion.kernel(
        _matmul_layernorm_guarded, backend="cute", static_shapes=True
    ).bind((x, y, weight, bias, live))
    fn = bound.compile_config(bound.config_spec.normalized_config(config))
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    out = fn(x, y, weight, bias, live)
    torch.cuda.synchronize()
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    kernel = fn.__globals__["_helion__matmul_layernorm_guarded"]
    (workspace,) = kernel._helion_mma_dag_fixup_workspace_cache.values()
    tiles, rows, row_tiles = 8, 64, m // 64
    # Two slabs of (value, tag) records, then one u32 ticket counter per
    # row tile.
    records = workspace[: tiles * row_tiles * rows * 8 * 2].view(torch.int32)
    tags = records[1::2]
    tickets = workspace[tiles * row_tiles * rows * 8 * 2 :][: row_tiles * 4].view(
        torch.int32
    )
    for _launch in range(3):
        drawn, stored = tickets.clone(), tags.clone()
        assert stored.unique().numel() == 1 and stored[0].item() % 2 == 1
        fn(x, y, weight, bias, dead)
        torch.cuda.synchronize()
        assert torch.equal(tickets, drawn)
        assert torch.equal(tags, stored)
        out = fn(x, y, weight, bias, live)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
        # the launch that ran drew its tickets and stored the next
        # generation's records
        assert torch.equal(tickets, drawn + tiles)
        assert torch.equal(tags, stored + 2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("warps", (4, 8))
def test_the_fixup_records_of_an_earlier_launch_are_not_read(warps: int) -> None:
    # A record says which launch stored it, and nothing else tells a thread
    # when its row's records are there: the first read is speculative.  With
    # every record's value poisoned between the launches (its tag kept: the
    # last launch's), a thread that took a record it found would put a NaN
    # into its row -- the output follows the inputs of every launch.
    #
    # In an eight-warp CTA the round is the four epilogue warps' (the others
    # skip its branch): it runs on their counted barrier, beside the CTA
    # barriers every warp takes.
    torch.manual_seed(0)
    m, k, n = 256, 512, 1024
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    config = _device_config(
        [64, 64], warps, 2, cute_mma_dag_cluster=16, cute_mma_dag_split="fixup"
    )
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    bound = helion.kernel(_matmul_layernorm, backend="cute", static_shapes=True).bind(
        (x, y, weight, bias)
    )
    normalized = bound.config_spec.normalized_config(config)
    body = _kernel_body(bound.to_code(normalized))
    round_ = body[
        body.rindex(f"{RT}.st_relaxed_gpu_b64(") : body.index(f"{RT}.spin_cycles_u32(")
    ]
    epilogue_barrier = "cute.arch.barrier(barrier_id=1, number_of_threads=128)"
    assert (epilogue_barrier in round_) is (warps == 8)
    assert ("cute.arch.barrier()" in round_) is (warps == 4)
    fn = bound.compile_config(normalized)
    fn(x, y, weight, bias)
    kernel = fn.__globals__["_helion__matmul_layernorm"]
    (workspace,) = kernel._helion_mma_dag_fixup_workspace_cache.values()
    tiles, rows, row_tiles = 16, 64, m // 64
    # The records: (value, tag) pairs of 32-bit words, two slabs.
    records = workspace[: tiles * row_tiles * rows * 8 * 2].view(torch.int32)
    values, tags = records[0::2], records[1::2]
    nan = torch.tensor(float("nan"), dtype=torch.float32).view(torch.int32).item()
    for _launch in range(6):
        x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
        before = tags.clone()
        # Every record of the launch before carries one tag, an odd one.
        assert before.unique().numel() == 1 and before[0].item() % 2 == 1
        values.fill_(nan)
        torch.cuda.synchronize()
        out = fn(x, y, weight, bias)
        torch.cuda.synchronize()
        ref = torch.nn.functional.layer_norm(
            (x @ y).float(), [n], weight.float(), bias.float()
        )
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
        # The launch rewrote every record under the next generation's tag.
        assert torch.equal(tags, before + 2)
        assert not torch.isnan(values.view(torch.float32)).any()


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("k", "tiles"),
    # trips of the K loop: 8 (a slab is rewritten three times), 3 (the last
    # round finds its own slab's record of two rounds back), 2 (each slab
    # once a launch: the record ahead of a round is the launch before's)
    ((512, 8), (192, 16), (128, 8)),
)
def test_a_fixup_round_inside_a_loop_matches_the_reference(k: int, tiles: int) -> None:
    # The row sums of the accumulator in every K step, over the fixup grid:
    # every CTA of a row tile needs every peer's partial of that step. The
    # sums grow from step to step, so a partial taken from another step
    # (two back in its slab, or the launch before's) shifts a whole row by
    # 2 and more, on values of the output's last place of 0.25.
    torch.manual_seed(0)
    m, n, bk = 256, 2048, 64
    y = torch.rand((k, n), device=DEVICE, dtype=torch.float16)
    x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
    config = _device_config(
        [64, bk], 4, 2, cute_mma_dag_cluster=tiles, cute_mma_dag_split="fixup"
    )
    bound = helion.kernel(
        _row_sum_in_the_k_loop, backend="cute", static_shapes=True
    ).bind((x, y))
    normalized = bound.config_spec.normalized_config(config)
    assert normalized.config["cute_mma_dag_split"] == "fixup"
    assert normalized.config["cute_mma_dag_cluster"] == tiles
    fn = bound.compile_config(normalized)
    for _launch in range(6):
        x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
        out = fn(x, y)
        torch.cuda.synchronize()
        acc = torch.zeros((m, n), device=DEVICE)
        total = torch.zeros((m, 1), device=DEVICE)
        for start in range(0, k, bk):
            acc = acc + x[:, start : start + bk].float() @ y[start : start + bk].float()
            total = total + acc.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(out.float(), acc - total / n, atol=0.5, rtol=0)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_a_fused_fixup_round_inside_a_loop_matches_the_reference() -> None:
    # The mean and the centered second moment in every K step: one round of
    # two partials an iteration, each on the slab of the count's parity.
    torch.manual_seed(0)
    m, k, n, bk = 256, 192, 2048, 64
    y = torch.rand((k, n), device=DEVICE, dtype=torch.float16)
    x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
    config = _device_config(
        [64, bk], 4, 2, cute_mma_dag_cluster=8, cute_mma_dag_split="fixup"
    )
    bound = helion.kernel(
        _row_moments_in_the_k_loop, backend="cute", static_shapes=True
    ).bind((x, y))
    normalized = bound.config_spec.normalized_config(config)
    assert normalized.config["cute_mma_dag_split"] == "fixup"
    fn = bound.compile_config(normalized)
    for _launch in range(6):
        x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
        out = fn(x, y)
        torch.cuda.synchronize()
        ref = _k_loop_row_stat_reference(x, y, bk, moments=True)
        torch.testing.assert_close(out.float(), ref, atol=0.5, rtol=0)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_a_fixup_round_inside_a_loop_takes_no_record_of_a_launch_of_other_trips() -> (
    None
):
    # A loop of loaded bounds: the launches differ in their trips. A launch
    # of one trip writes the even slab only; without the clear ahead of the
    # loop the odd slab would keep what the last launch of two trips stored,
    # and a launch of two trips whose generation the ticket counter has come
    # round to (2^28 launches on, at 16 tiles) would find its own tag there.
    # The counter is moved by hand so that the third launch of each round
    # draws the first one's generation, with the odd slab's values poisoned
    # between: without the clear 9 of 20 such launches had NaN rows.
    torch.manual_seed(0)
    m, k, n, tiles, rows = 256, 64, 2048, 16, 64
    row_tiles = m // rows
    y = torch.rand((k, n), device=DEVICE, dtype=torch.float16)
    x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
    one = torch.tensor([0, 1], device=DEVICE, dtype=torch.int64)
    two = torch.tensor([0, 2], device=DEVICE, dtype=torch.int64)
    config = _device_config(
        [64], 4, 2, cute_mma_dag_cluster=tiles, cute_mma_dag_split="fixup"
    )
    bound = helion.kernel(
        _row_sum_in_a_bounded_loop, backend="cute", static_shapes=True
    ).bind((x, y, two))
    normalized = bound.config_spec.normalized_config(config)
    assert normalized.config["cute_mma_dag_split"] == "fixup"
    assert normalized.config["cute_mma_dag_cluster"] == tiles
    fn = bound.compile_config(normalized)

    def launch(bounds: torch.Tensor) -> None:
        x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
        out = fn(x, y, bounds)
        torch.cuda.synchronize()
        step = x.float() @ y.float()
        acc = torch.zeros_like(step)
        total = torch.zeros((m, 1), device=DEVICE)
        for _trip in range(int(bounds[1] - bounds[0])):
            acc = acc + step
            total = total + acc.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(out.float(), acc - total / n, atol=0.5, rtol=0)

    launch(two)
    kernel = fn.__globals__["_helion__row_sum_in_a_bounded_loop"]
    (workspace,) = kernel._helion_mma_dag_fixup_workspace_cache.values()
    # Two slabs of (value, tag) records for the one reduce, then one u32
    # ticket counter per row tile.
    slab = row_tiles * tiles * rows
    records = workspace[: 2 * slab * 8].view(torch.int32)
    odd_values, odd_tags = records[0::2][slab:], records[1::2][slab:]
    tickets = workspace[2 * slab * 8 :][: row_tiles * 4].view(torch.int32)
    nan = torch.tensor(float("nan"), dtype=torch.float32).view(torch.int32).item()
    for _round in range(6):
        launch(two)
        generation = tickets[0].item() % 2**32 // tiles - 1
        # every record of the second trip carries the launch's tag and count
        tag = (generation * 2 + 1) ^ (1 << 30)
        assert odd_tags.unique().tolist() == [tag]
        # the next launch draws the generation before, the one behind it
        # this one again
        tickets.fill_((generation - 1) * tiles)
        torch.cuda.synchronize()
        launch(one)
        assert not odd_tags.any()
        odd_values.fill_(nan)
        torch.cuda.synchronize()
        launch(two)
        assert odd_tags.unique().tolist() == [tag]


def _fixup_workspace_pointers(kernel: object) -> set[int]:
    """The addresses of the fixup workspaces the launcher holds for
    ``kernel``, whichever launch path made them."""
    cache = kernel._helion_mma_dag_fixup_workspace_cache  # type: ignore[attr-defined]
    pointers = {int(workspace.data_ptr()) for workspace in cache.values()}
    relaunch = getattr(kernel, "_helion_cute_fastpath", None)
    workspaces = getattr(relaunch, "workspaces", None)
    if workspaces is not None:
        for _tensors, addresses in workspaces.streams.values():
            pointers.update(addresses)
    return pointers


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_per_thread_default_streams_get_their_own_fixup_workspaces() -> None:
    # CUDA's per-thread default stream has one handle (2) and is another
    # stream in every host thread.  A workspace is kept per stream so that
    # the launches that use it run one after the other: named by the handle
    # alone, two threads' launches shared one workspace and could overlap
    # on its counters and partials.  The launcher's ``stream_queue`` names
    # the stream: the handle, with an object of the thread for this one.
    assert stream_queue(0) == 0 and stream_queue(7) == 7
    torch.manual_seed(0)
    m, k, n = 256, 256, 1024
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    args = (x, y, weight, bias)
    config = _device_config(
        [64, 64], 4, 2, cute_mma_dag_cluster=4, cute_mma_dag_split="fixup"
    )
    bound = helion.kernel(_matmul_layernorm, backend="cute", static_shapes=True).bind(
        args
    )
    fn = bound.compile_config(bound.config_spec.normalized_config(config))
    expected = fn(*args).clone()
    torch.cuda.synchronize()
    kernel = fn.__globals__["_helion__matmul_layernorm"]
    seen = [_fixup_workspace_pointers(kernel)]
    keys: list[object] = []
    right: list[bool] = []
    owned: list[tuple[torch.Tensor, ...]] = []

    def launch_on_the_per_thread_stream() -> None:
        # (Tensors of the thread's own, kept so that no two threads get the
        # same addresses: a launch with other pointers is marshalled anew,
        # and takes its stream's workspace.)
        own = tuple(arg.clone() for arg in args)
        owned.append(own)
        # (the clones were written on the thread's current stream, which
        # the per-thread default stream does not follow)
        torch.cuda.current_stream().synchronize()
        with torch.cuda.stream(torch.cuda.ExternalStream(2)):
            keys.append(stream_queue(2))
            for _ in range(LAUNCHES):
                out = fn(*own)
            # The tensors every thread launches with: the relaunch leaves
            # this stream to the marshalled path, whose caches follow the
            # stream's queue.
            shared = fn(*args)
            torch.cuda.current_stream().synchronize()
            right.append(torch.equal(out, expected) and torch.equal(shared, expected))
            assert stream_queue(2) == keys[-1]

    for _ in range(2):
        thread = threading.Thread(target=launch_on_the_per_thread_stream)
        thread.start()
        thread.join()
        seen.append(_fixup_workspace_pointers(kernel))
    assert right == [True, True]
    assert keys[0] != keys[1] and 2 not in keys
    # Each thread's stream got a workspace of its own.
    assert len(seen[1] - seen[0]) == 1 and len(seen[2] - seen[1]) == 1


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("shape", "bm", "bk", "stages", "cluster", "split"),
    (
        # 256 columns per thread through the fixup grid (the fused round).
        ((256, 512, 2048), 128, 64, 4, 8, "fixup"),
        # ... and through a cluster.
        ((256, 512, 2048), 128, 128, 2, 8, "cluster"),
        # The whole axis in one CTA: no round, the two reductions are
        # separate phases (three passes over the chunks).
        ((128, 256, 256), 128, 64, 4, 1, "cluster"),
        # Two chunks (a 128-column slice at two CTAs per SM).
        ((512, 512, 2048), 128, 64, 3, 16, "fixup"),
    ),
    ids=lambda v: str(v).replace(" ", ""),
)
def test_the_streamed_epilogue_matches_the_reference(
    shape: tuple[int, int, int],
    bm: int,
    bk: int,
    stages: int,
    cluster: int,
    split: str,
) -> None:
    # ``cute_mma_dag_epilogue = "streamed"``: the fragment row read from
    # tensor memory a 64-column chunk at a time per phase, the statistics
    # folded chunk by chunk (Chan), the normalize / store phase re-reading
    # the chunks.  Each launch repeats bitwise.
    torch.manual_seed(0)
    m, k, n = shape
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    outs = {}
    for epilogue in ("row", "streamed"):
        config = _device_config(
            [bm, bk],
            4,
            stages,
            cute_mma_dag_cluster=cluster,
            cute_mma_dag_split=split,
            cute_mma_dag_epilogue=epilogue,
        )
        source, (out,) = _run_cute(_matmul_layernorm, (x, y, weight, bias), config)
        chunks = -(-(n // cluster) // 64)
        # Streamed: a pass per phase -- the fused mean / variance round and
        # the store under a split, the two reductions and the store without.
        phases = 2 if cluster > 1 else 3
        loads = source.count(f"{RT}.prims.tcgen05_ld(")
        assert loads == (phases * chunks if epilogue == "streamed" else chunks), (
            epilogue,
            loads,
        )
        # (``_run_cute`` relaunched the compile and compared the launches.)
        outs[epilogue] = out
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    for out in outs.values():
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(
        outs["streamed"].float(), outs["row"].float(), atol=1e-2, rtol=1e-2
    )


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_fixup_split_is_deterministic_and_matches_the_cluster_form() -> None:
    # The same partials in the same tile order through the workspace as
    # through distributed shared memory: the two forms agree bitwise, and a
    # launch repeats bitwise (the counters only grow between launches).
    torch.manual_seed(0)
    m, k, n = 512, 512, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    outs = {}
    for split in ("cluster", "fixup"):
        config = _device_config(
            [64, 64], 4, 2, cute_mma_dag_cluster=8, cute_mma_dag_split=split
        )
        bound = helion.kernel(
            _matmul_layernorm, backend="cute", static_shapes=True
        ).bind((x, y, weight, bias))
        fn = bound.compile_config(bound.config_spec.normalized_config(config))
        first = fn(x, y, weight, bias)
        second = fn(x, y, weight, bias)
        assert torch.equal(first, second)
        outs[split] = first
    assert torch.equal(outs["cluster"], outs["fixup"])
    # The pause ahead of the round's read (``cute_mma_dag_fixup_settle``)
    # moves when the records are read, not which: the other two agree with
    # the default bitwise, launch after launch.
    for settle in (600, 1000):
        config = _device_config(
            [64, 64],
            4,
            2,
            cute_mma_dag_cluster=8,
            cute_mma_dag_split="fixup",
            cute_mma_dag_fixup_settle=settle,
        )
        bound = helion.kernel(
            _matmul_layernorm, backend="cute", static_shapes=True
        ).bind((x, y, weight, bias))
        normalized = bound.config_spec.normalized_config(config)
        assert normalized.config["cute_mma_dag_fixup_settle"] == settle
        fn = bound.compile_config(normalized)
        for _launch in range(DETERMINISM_LAUNCHES):
            assert torch.equal(fn(x, y, weight, bias), outs["fixup"])


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("rows", (128, 64))
def test_the_split_epilogue_keeps_the_fixup_grids_bits(rows: int) -> None:
    # The split epilogue's halves of a 256-column tile are the partials of
    # the row layout's 128-column tiles: the same sums and second moments in
    # the same column order through the round, so sixteen tiles on four
    # warps and eight tiles on eight warps agree bitwise, a launch repeats
    # bitwise, and both match the reference.  (64-row tiles: the lane halves
    # of a warp meet by a shuffle under either layout.)
    torch.manual_seed(0)
    m, k, n = 512, 512, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    outs = {}
    # (The row layout on eight warps: four of them stay out of the epilogue
    # and of its round, whose barriers span the other four.)
    for name, warps, cluster, epilogue in (
        ("row", 4, 16, "row"),
        ("split", 8, 8, "split"),
        ("row8", 8, 16, "row"),
    ):
        config = _device_config(
            [rows, 64],
            warps,
            2,
            cute_mma_dag_cluster=cluster,
            cute_mma_dag_split="fixup",
            cute_mma_dag_epilogue=epilogue,
        )
        bound = helion.kernel(
            _matmul_layernorm, backend="cute", static_shapes=True
        ).bind((x, y, weight, bias))
        config = bound.config_spec.normalized_config(config)
        assert config.config["cute_mma_dag_epilogue"] == epilogue
        assert config.config["cute_mma_dag_warps"] == warps
        fn = bound.compile_config(config)
        first = fn(x, y, weight, bias)
        for _ in range(DETERMINISM_LAUNCHES):
            assert torch.equal(fn(x, y, weight, bias), first)
        outs[name] = first
    assert torch.equal(outs["row"], outs["split"])
    assert torch.equal(outs["row"], outs["row8"])
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    torch.testing.assert_close(outs["split"].float(), ref, atol=2e-2, rtol=2e-2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    "extra",
    (
        {},
        {"cute_mma_dag_epilogue": "split", "cute_mma_dag_ring_prefetch": 2},
    ),
    ids=("rows", "split_prefetch"),
)
def test_a_fixup_round_under_a_root_guard_matches_the_reference(
    extra: dict[str, object],
) -> None:
    # The round of a GEMM under a root guard, in the row layout and under
    # the split epilogue with the ring prefetch (its exchange round and the
    # early store group with it): the kernel compiles, where the DSL
    # refused a ticket of two types at the end of the guard's branch,
    # matches the reference, and a launch repeats bitwise.
    torch.manual_seed(0)
    m, k, n = 256, 512, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    live = torch.ones((1,), device=DEVICE, dtype=torch.int32)
    args = (x, y, weight, bias, live)
    config = _device_config(
        [128, 64], 8, 4, cute_mma_dag_cluster=8, cute_mma_dag_split="fixup", **extra
    )
    bound = helion.kernel(
        _matmul_layernorm_guarded, backend="cute", static_shapes=True
    ).bind(args)
    config = bound.config_spec.normalized_config(config)
    for key, value in extra.items():
        assert config.config[key] == value
    fn = bound.compile_config(config)
    first = fn(*args)
    for _ in range(DETERMINISM_LAUNCHES):
        assert torch.equal(fn(*args), first)
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    torch.testing.assert_close(first.float(), ref, atol=2e-2, rtol=2e-2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("warps", "epilogue", "dtype"),
    (
        (8, "split", torch.float16),
        (4, "row", torch.bfloat16),
        # Four of the eight warps stay out of the epilogue and its round.
        (8, "row", torch.float16),
    ),
)
def test_the_pair_split_keeps_the_fixup_grids_bits(
    warps: int, epilogue: str, dtype: torch.dtype
) -> None:
    # The pair's cta_group::2 MMA over two row tiles accumulates what the
    # two one-CTA MMAs accumulate (the same K steps in the same order into
    # each CTA's own tensor memory), and everything behind the K loop is
    # the one-CTA grid's: the two grids agree bitwise under either epilogue,
    # a launch repeats bitwise (the relaunch path of a clustered launch with
    # a workspace), and both match the reference.
    torch.manual_seed(0)
    m, k, n = 512, 512, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=dtype)
    y = torch.randn((k, n), device=DEVICE, dtype=dtype)
    weight = torch.randn((n,), device=DEVICE, dtype=dtype)
    bias = torch.randn((n,), device=DEVICE, dtype=dtype)
    outs = {}
    for split, stages in (("fixup", 4), ("pair", 6)):
        config = _device_config(
            [128, 64],
            warps,
            stages,
            cute_mma_dag_cluster=8,
            cute_mma_dag_split=split,
            cute_mma_dag_epilogue=epilogue,
        )
        bound = helion.kernel(
            _matmul_layernorm, backend="cute", static_shapes=True
        ).bind((x, y, weight, bias))
        config = bound.config_spec.normalized_config(config)
        assert config.config["cute_mma_dag_split"] == split
        assert config.config["cute_mma_dag_stages"] == stages
        assert config.config["cute_mma_dag_epilogue"] == epilogue
        fn = bound.compile_config(config)
        first = fn(x, y, weight, bias)
        for _ in range(DETERMINISM_LAUNCHES):
            assert torch.equal(fn(x, y, weight, bias), first)
        outs[split] = first
        # The CTAs that wait for each other in the round: a row tile's eight
        # N tiles, each with its cluster's other CTA under the pair.
        kernel = fn.__globals__["_helion__matmul_layernorm"]
        workspaces = kernel._helion_cute_fastpath.workspaces
        assert workspaces.resident == (16 if split == "pair" else 8)
    assert torch.equal(outs["fixup"], outs["pair"])
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    torch.testing.assert_close(outs["pair"].float(), ref, atol=4e-2, rtol=4e-2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_an_exchange_grid_is_refused_where_its_ctas_cannot_be_resident() -> None:
    # The CTAs of a row tile spin until their peers have arrived, so they
    # have to be on SMs together, and the launch is not cooperative: only
    # the stream's SM count vouches for it.  The launcher asks for a regular
    # stream with the device's full SM allocation and one SM per waiting CTA
    # (sixteen N tiles of a pair grid are 32): on every marshalled launch,
    # ahead of its caches, and on the relaunch once per context and stream.
    stream = torch.cuda.current_stream().cuda_stream
    _context, sms = cooperative_residency.stream_resources(stream)
    cooperative_residency.require_waiting_grid_residency(stream, sms)
    with pytest.raises(InvalidConfig, match=f"{sms + 1} CTAs.*device has {sms}"):
        cooperative_residency.require_waiting_grid_residency(stream, sms + 1)
    if sms < 32:
        pytest.skip("the launches below are a 16-way pair's: 32 CTAs")
    torch.manual_seed(0)
    m, k, n = 256, 256, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    out = torch.empty((m, n), device=DEVICE, dtype=torch.float16)
    # (The output is an argument: every launch below has the same pointers.)
    args = (x, y, weight, bias, out)
    config = _device_config(
        [128, 64],
        8,
        3,
        cute_mma_dag_cluster=16,
        cute_mma_dag_split="pair",
        cute_mma_dag_epilogue="split",
    )
    bound = helion.kernel(
        _matmul_layernorm_into, backend="cute", static_shapes=True
    ).bind(args)
    config = bound.config_spec.normalized_config(config)
    assert config.config["cute_mma_dag_split"] == "pair"
    fn = bound.compile_config(config)
    small = patch.object(
        cooperative_residency, "stream_resources", lambda stream, subject: (1, 24)
    )
    refused = pytest.raises(InvalidConfig, match="32 CTAs.*device has 24")
    # The first launch, marshalled: 32 CTAs on a device of 24 SMs.
    with small, refused:
        fn(*args)
    fn(*args)
    expected = out.clone()
    kernel = fn.__globals__["_helion__matmul_layernorm_into"]
    relaunch = kernel._helion_cute_fastpath
    workspaces = relaunch.workspaces
    assert workspaces.resident == 32

    def launches() -> bool:
        out.zero_()
        fn(*args)
        return torch.equal(out, expected)

    # A stream the relaunch has not checked is asked; the ones it has keep
    # launching.
    assert launches()
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with small:
        with torch.cuda.stream(side), refused:
            fn(*args)
        assert launches()
    assert side.cuda_stream not in workspaces.streams
    with torch.cuda.stream(side):
        assert launches()
    side.synchronize()
    assert side.cuda_stream in workspaces.streams
    # What the relaunch has vouched for is a context and a stream, by their
    # identities, not a handle: the default stream's handle is the same
    # under a green context, and a destroyed stream's can come back as
    # another's.  Each launch below follows one on the same handle (the
    # relaunch's stream has not changed), under another identity.
    assert launches()
    context = cooperative_residency.current_context_identity()
    identity = cooperative_residency.stream_identity(stream)
    assert (context, identity) in workspaces.vouched
    # (An id no stream has: above every one vouched for, the side stream's
    # among them.)
    unseen = max(vouched for _context, vouched in workspaces.vouched) + 1
    for name, moved, key in (
        ("current_context_identity", lambda: context + 1, (context + 1, identity)),
        ("stream_identity", lambda handle: unseen, (context, unseen)),
    ):
        elsewhere = patch.object(cooperative_residency, name, moved)
        with elsewhere, small, refused:
            fn(*args)
        assert key not in workspaces.vouched
        with elsewhere:
            assert launches()
        assert key in workspaces.vouched
        assert launches()
    # A marshalled launch is asked every time, also when its caches serve it
    # (the relaunch taken out of play; the same stream and pointers as the
    # launches before, so nothing is built).
    builds = []
    build = launcher_module._build_cute_schema_and_args

    def counting(*build_args: object, **build_kwargs: object) -> object:
        builds.append(build_args)
        return build(*build_args, **build_kwargs)  # type: ignore[arg-type]

    # (The launcher's entry leaves through the state's ``relaunch``.)
    marshalled = patch.object(
        relaunch, "relaunch", lambda self, launch_args: FASTPATH_MISS
    )
    with (
        marshalled,
        patch.object(launcher_module, "_build_cute_schema_and_args", counting),
    ):
        assert launches() and not builds
        with small, refused:
            fn(*args)
        assert launches() and not builds


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_an_exchange_relaunch_leaves_captures_elsewhere_alone() -> None:
    # The relaunch of a kernel with an exchange round asks CUDA for the ids
    # of the current context and stream.  Asked of a capturing stream, the
    # stream's id invalidates the capture; the relaunch never is on one (it
    # leaves such a launch to the marshalled path).  A capture that is open
    # elsewhere is not disturbed: another thread's, in the default capture
    # mode, while this thread relaunches on the default stream and on a side
    # stream, and this thread's own on another stream.
    torch.manual_seed(0)
    m, k, n = 256, 256, 1024
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    args = (x, y, weight, bias)
    config = _device_config(
        [64, 64], 4, 2, cute_mma_dag_cluster=4, cute_mma_dag_split="fixup"
    )
    bound = helion.kernel(_matmul_layernorm, backend="cute", static_shapes=True).bind(
        args
    )
    fn = bound.compile_config(bound.config_spec.normalized_config(config))
    expected = fn(*args).clone()
    side = torch.cuda.Stream()
    capturing = torch.cuda.Stream()
    # (the inputs were written on the current stream)
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        fn(*args)
    side.synchronize()
    torch.cuda.synchronize()
    relaunch = fn.__globals__["_helion__matmul_layernorm"]._helion_cute_fastpath
    assert relaunch.workspaces.resident == 4
    hits: list[bool] = []
    # (The launcher's entry leaves through the state's ``relaunch``.)
    launch = relaunch.relaunch

    def counting(self: object, launch_args: tuple[object, ...]) -> tuple[bool, object]:
        result = launch(self, launch_args)
        hits.append(result[0])
        return result

    def relaunches() -> list[torch.Tensor]:
        # (No synchronizing call: those are refused beside a capture.)
        outs = [fn(*args)]
        with torch.cuda.stream(side):
            outs.append(fn(*args))
        return outs

    ones = torch.ones(8, device=DEVICE)
    with patch.object(relaunch, "relaunch", counting):
        # Another thread's capture.
        outs: list[torch.Tensor] = []
        errors: list[BaseException] = []
        begun, done = threading.Event(), threading.Event()

        def other_thread() -> None:
            try:
                if begun.wait(60):
                    outs.extend(relaunches())
            except BaseException as error:
                errors.append(error)
            done.set()

        thread = threading.Thread(target=other_thread, daemon=True)
        thread.start()
        graph = torch.cuda.CUDAGraph()
        try:
            with torch.cuda.graph(graph, stream=capturing):
                captured = ones * 2 + 1
                begun.set()
                assert done.wait(60)
                captured = captured * 3
        finally:
            begun.set()
            thread.join(60)
        assert not errors and hits == [True, True]
        graph.replay()
        # This thread's own capture, the relaunch on another stream.
        own = torch.cuda.CUDAGraph()
        with torch.cuda.graph(own, stream=capturing):
            again = ones * 2 + 1
            with torch.cuda.stream(side):
                outs.append(fn(*args))
            again = again * 3
        own.replay()
    assert hits == [True, True, True]
    side.synchronize()
    torch.cuda.synchronize()
    assert all(torch.equal(out, expected) for out in outs)
    assert torch.equal(captured, ones * 9) and torch.equal(again, ones * 9)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("split", "warps", "stages", "epilogue", "distance"),
    (("pair", 8, 6, "split", 6), ("fixup", 4, 3, "row", 2)),
)
def test_the_ring_prefetch_changes_no_bits(
    split: str, warps: int, stages: int, epilogue: str, distance: int
) -> None:
    # The K loop's L2 prefetch touches lines and nothing else: the kernel
    # with it agrees bitwise with the kernel without, on both grids (the
    # pair at the farthest distance, the one-CTA grid at the nearest), with
    # two and with six idle warps, and a launch repeats bitwise.  (K = 1024
    # in K64 tiles: the prefetch runs for the iterations that have a tile
    # ``refill lead + distance`` ahead, none past the tensor's end.)
    torch.manual_seed(0)
    m, k, n = 512, 1024, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    outs = {}
    for ahead in (0, distance):
        config = _device_config(
            [128, 64],
            warps,
            stages,
            cute_mma_dag_cluster=8,
            cute_mma_dag_split=split,
            cute_mma_dag_epilogue=epilogue,
            cute_mma_dag_ring_prefetch=ahead,
        )
        bound = helion.kernel(
            _matmul_layernorm, backend="cute", static_shapes=True
        ).bind((x, y, weight, bias))
        config = bound.config_spec.normalized_config(config)
        assert config.config["cute_mma_dag_ring_prefetch"] == ahead
        assert config.config["cute_mma_dag_split"] == split
        code = bound.to_code(config)
        assert (f"{P}.prefetch_l2(" in code) == (ahead > 0)
        fn = bound.compile_config(config)
        first = fn(x, y, weight, bias)
        for _ in range(DETERMINISM_LAUNCHES):
            assert torch.equal(fn(x, y, weight, bias), first)
        outs[ahead] = first
    assert torch.equal(outs[0], outs[distance])
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    torch.testing.assert_close(outs[distance].float(), ref, atol=4e-2, rtol=4e-2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_ring_prefetch_survives_a_k_loop_that_outruns_it() -> None:
    # K16 tiles on 1024 CTAs: an iteration of the K loop is shorter than a
    # prefetch warp's (a wait and its lines), so the prefetch falls more
    # than a ring behind.  Paced by the refill's wait on the slot's barrier
    # it then waited for a phase that had come and gone, and forever once
    # the loop was over (this config hung in a search); paced by the
    # producer's progress word it runs on, skips the tiles the refill has
    # requested, and the kernel ends.
    torch.manual_seed(0)
    m, k, n = 4096, 4096, 1024
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    config = _device_config(
        [64, 16],
        4,
        8,
        cute_mma_dag_cluster=16,
        cute_mma_dag_split="fixup",
        cute_mma_dag_ring_prefetch=4,
        cute_pdl=True,
    )
    bound = helion.kernel(_matmul_layernorm, backend="cute", static_shapes=True).bind(
        (x, y, weight, bias)
    )
    config = bound.config_spec.normalized_config(config)
    assert config.config["block_sizes"] == [64, 16]
    assert config.config["cute_mma_dag_ring_prefetch"] == 4
    fn = bound.compile_config(config)
    first = fn(x, y, weight, bias)
    for _ in range(DETERMINISM_LAUNCHES):
        assert torch.equal(fn(x, y, weight, bias), first)
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    torch.testing.assert_close(first.float(), ref, atol=4e-2, rtol=4e-2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("dtype", (torch.float16, torch.bfloat16))
def test_staged_side_vectors_and_the_early_store_group_keep_the_bits(
    dtype: torch.dtype, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The side vectors widened once per CTA into shared memory are the
    # values every thread converted itself (the widening is exact), and the
    # output's first TMA store group carries the bytes the one group did:
    # the kernel with both agrees bitwise with the kernel without either,
    # a launch repeats bitwise, and both match the reference.
    torch.manual_seed(0)
    m, k, n = 512, 512, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=dtype)
    y = torch.randn((k, n), device=DEVICE, dtype=dtype)
    weight = torch.randn((n,), device=DEVICE, dtype=dtype)
    bias = torch.randn((n,), device=DEVICE, dtype=dtype)
    config = _device_config(
        [128, 64],
        8,
        2,
        cute_mma_dag_cluster=8,
        cute_mma_dag_split="fixup",
        cute_mma_dag_epilogue="split",
    )
    outs = {}
    # (``global``: the config's own form of the kernel without the staged
    # vectors, ``cute_mma_dag_side``; it keeps the early store group.)
    for name in ("staged", "global", "plain"):
        if name == "plain":
            monkeypatch.setattr(
                regions, "side_stage_candidates", lambda program, sizes: ()
            )
            monkeypatch.setattr(
                regions.Tcgen05RegionMmaDagEmitter,
                "staged_columns",
                lambda self, store, parity, slot, done: None,
            )
        bound = helion.kernel(
            _matmul_layernorm, backend="cute", static_shapes=True
        ).bind((x, y, weight, bias))
        named = (
            helion.Config(**{**config.config, "cute_mma_dag_side": "global"})
            if name == "global"
            else config
        )
        normalized = bound.config_spec.normalized_config(named)
        assert normalized.config["cute_mma_dag_side"] == (
            "global" if name == "global" else "staged"
        )
        code = bound.to_code(normalized)
        staged = f"{WARP_RT}.lds_v4_f32(md_sp" in code
        groups = code.count(f"{P}.cp_async_bulk_commit_group()")
        assert (staged, groups) == {
            "staged": (True, 2),
            "global": (False, 2),
            "plain": (False, 1),
        }[name]
        fn = bound.compile_config(normalized)
        first = fn(x, y, weight, bias)
        for _ in range(DETERMINISM_LAUNCHES):
            assert torch.equal(fn(x, y, weight, bias), first)
        outs[name] = first
    assert torch.equal(outs["staged"], outs["plain"])
    assert torch.equal(outs["staged"], outs["global"])
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    torch.testing.assert_close(outs["staged"].float(), ref, atol=3e-2, rtol=3e-2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("split", (None, "fixup", "cluster", "pair"))
def test_a_gemm_onto_a_loaded_tile_matches_the_reference(split: str | None) -> None:
    # The accumulator's seed is a row of ``b`` per thread: the first batch
    # adds onto it, so a batch that overtook a warp's seeds loses that
    # warp's rows of ``b`` (values up to 64 on sums near 16). Under the pair
    # split the batch is the leader's and the rows are the peer's as well.
    torch.manual_seed(0)
    m, k, n = (2048, 64, 256) if split is None else (1024, 64, 2048)
    y = torch.rand((k, n), device=DEVICE, dtype=torch.float16)
    x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
    b = torch.rand((m, n), device=DEVICE, dtype=torch.float16) * 64
    extra: dict[str, object] = (
        {}
        if split is None
        else {"cute_mma_dag_cluster": 8, "cute_mma_dag_split": split}
    )
    bound = helion.kernel(
        _gemm_onto_a_loaded_tile, backend="cute", static_shapes=True
    ).bind((x, y, b))
    normalized = bound.config_spec.normalized_config(
        _device_config([128 if split == "pair" else 64, 64], 4, 1, **extra)
    )
    assert normalized.config["cute_mma_dag"] == "tcgen05"
    if split is not None:
        assert normalized.config["cute_mma_dag_split"] == split
    compiled = bound.compile_config(normalized)
    for _launch in range(40):
        x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
        b = torch.rand((m, n), device=DEVICE, dtype=torch.float16) * 64
        out = compiled(x, y, b)
        torch.cuda.synchronize()
        acc = b.float() + x.float() @ y.float()
        ref = acc - acc.sum(dim=-1, keepdim=True) / n
        torch.testing.assert_close(out.float(), ref, atol=0.5, rtol=0)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("moments", "k", "n", "tiles"),
    (
        # trips of the K loop: 8, and 3 (the last round takes the half of
        # the first again)
        (False, 512, 2048, 8),
        (False, 192, 2048, 8),
        # smaller clusters
        (False, 320, 1024, 4),
        (False, 192, 512, 2),
        # two rounds an iteration
        (True, 192, 2048, 8),
    ),
)
def test_a_cluster_round_inside_a_loop_matches_the_reference(
    moments: bool, k: int, n: int, tiles: int
) -> None:
    # The row sums of the accumulator in every K step, split over a cluster
    # (this kernel's default): every CTA needs every peer's partial of that
    # step. The sums grow from step to step, so a partial of the step before
    # shifts a whole row: with the rounds numbered by their place, rows were
    # off by 18 to 96 in every launch.
    torch.manual_seed(0)
    m, bk = 256, 64
    fn = _row_moments_in_the_k_loop if moments else _row_sum_in_the_k_loop
    y = torch.rand((k, n), device=DEVICE, dtype=torch.float16)
    x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
    config = _device_config(
        [64, bk], 4, 2, cute_mma_dag_cluster=tiles, cute_mma_dag_split="cluster"
    )
    bound = helion.kernel(fn, backend="cute", static_shapes=True).bind((x, y))
    normalized = bound.config_spec.normalized_config(config)
    assert normalized.config["cute_mma_dag_split"] == "cluster"
    assert normalized.config["cute_mma_dag_cluster"] == tiles
    compiled = bound.compile_config(normalized)
    for _launch in range(6):
        x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
        out = compiled(x, y)
        torch.cuda.synchronize()
        ref = _k_loop_row_stat_reference(x, y, bk, moments=moments)
        torch.testing.assert_close(out.float(), ref, atol=0.5, rtol=0)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_a_cluster_round_inside_a_loop_of_loaded_bounds_matches_the_reference() -> None:
    # The trips are the launch's own: the count starts over with every
    # launch, as the barriers do.
    torch.manual_seed(0)
    m, k, n = 256, 64, 2048
    y = torch.rand((k, n), device=DEVICE, dtype=torch.float16)
    x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
    bounds = torch.tensor([0, 2], device=DEVICE, dtype=torch.int64)
    config = _device_config(
        [64], 4, 2, cute_mma_dag_cluster=8, cute_mma_dag_split="cluster"
    )
    bound = helion.kernel(
        _row_sum_in_a_bounded_loop, backend="cute", static_shapes=True
    ).bind((x, y, bounds))
    normalized = bound.config_spec.normalized_config(config)
    assert normalized.config["cute_mma_dag_split"] == "cluster"
    compiled = bound.compile_config(normalized)
    for trips in (2, 1, 5, 0, 3, 1, 4):
        bounds = torch.tensor([1, 1 + trips], device=DEVICE, dtype=torch.int64)
        x = torch.rand((m, k), device=DEVICE, dtype=torch.float16)
        out = compiled(x, y, bounds)
        torch.cuda.synchronize()
        step = x.float() @ y.float()
        acc = torch.zeros_like(step)
        total = torch.zeros((m, 1), device=DEVICE)
        for _trip in range(trips):
            acc = acc + step
            total = total + acc.sum(dim=-1, keepdim=True)
        torch.testing.assert_close(out.float(), acc - total / n, atol=0.5, rtol=0)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_full_slice_gemm_default_runs_on_a_cluster() -> None:
    torch.manual_seed(0)
    m, k, n = 512, 1024, 2048
    x = torch.randn((m, k), device=DEVICE, dtype=torch.float16)
    y = torch.randn((k, n), device=DEVICE, dtype=torch.float16)
    weight = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    bias = torch.randn((n,), device=DEVICE, dtype=torch.float16)
    args = (x, y, weight, bias)
    bound = helion.kernel(_matmul_layernorm, backend="cute", static_shapes=True).bind(
        args
    )
    config = bound.config_spec.default_config()
    assert config.config["cute_mma_dag"] == "tcgen05"
    assert config.config["cute_mma_dag_cluster"] == 8
    out = bound.compile_config(config)(*args)
    ref = torch.nn.functional.layer_norm(
        (x @ y).float(), [n], weight.float(), bias.float()
    )
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_a_non_finite_fill_beside_a_fragment_matches_the_triton_backend() -> None:
    # ``where(mask, acc, hl.full(..., float("-inf")))`` stored from tensor
    # memory: the fill renders as a ``float('-inf')`` call.
    from test.test_cute_mma_dag import _masked_neg_inf_args
    from test.test_cute_mma_dag import _masked_neg_inf_stored

    fn = _masked_neg_inf_stored
    source, (out,) = _run_cute(fn, _masked_neg_inf_args(), _device_config([64], 4, 2))
    assert "cutlass.Float32(float('-inf'))" in source
    (ref,) = run_triton(fn, _masked_neg_inf_args(), [64])
    assert torch.isinf(ref).any() and torch.isfinite(ref).any()
    assert torch.equal(out, ref)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("derived", "warps"), (("exchange", 4), ("pass", 4), ("pass", 8))
)
def test_se_block_dx_derived_operand_routes_match_the_triton_backend(
    derived: str, warps: int
) -> None:
    # se_block dx's tf32 A operand ``2 * g * x * s * (1 - s)`` on the region
    # renderer: computed in the epilogue registers and written to its
    # exchange tile (``exchange``), or written by the derived pass from the
    # chain's aux tiles into a ring tile (``pass``: no derived registers,
    # the A descriptor reads the ring slot).  Neither stores the chain to
    # tensor memory.  Bit-equal to Triton.
    t = se_block_inputs()
    fn = TF32_SE_BLOCK["se_block_bwd_dx"]
    args = (t["grad"], t["x"], t["w"], t["s"])
    source, (out,) = _run_cute(
        fn, args, _device_config([128, 64, 64], warps, 2, cute_mma_dag_derived=derived)
    )
    loop = source[source.index("for md_i in cutlass.range(") :]
    assert f"{RT}.prims.tcgen05_st(" not in loop
    assert ("md_dr_" in loop) == (derived == "exchange")
    (ref,) = run_triton(fn, args, [128, 64, 64])
    assert torch.equal(out, ref)


# --------------------------------------------------------------------------
# The split epilogue (``cute_mma_dag_epilogue='split'``)
# --------------------------------------------------------------------------


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("block_sizes", "stages"),
    (([128, 128], 2), ([64, 128], 2), ([128, 64], 2), ([64, 64], 2), ([64, 32], 2)),
    ids=["128x128", "64x128", "128x64", "64x64", "64x32"],
)
def test_the_split_epilogue_matches_the_triton_backend(
    block_sizes: list[int], stages: int
) -> None:
    # ``cute_mma_dag_epilogue='split'``: eight warps, warp w + 4 over the
    # second half of warp w's rows' columns (the row layout's register budget
    # refuses 128 x 128 and 64 x 128 over this derived carry).  The indexer's
    # logits with integer inputs: bit-equal to Triton over eight launches.
    fn = _head_sum_logits
    args = _head_sum_args()
    source, (out,) = _run_cute(
        fn,
        args,
        _device_config(block_sizes, 8, stages, cute_mma_dag_epilogue="split"),
        launches=DETERMINISM_LAUNCHES,
    )
    assert "md_epi = md_warp < 8" in source and "block=(256, 1, 1)" in source
    (ref,) = run_triton(fn, args, block_sizes)
    assert torch.equal(out, ref)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_split_epilogue_keeps_the_row_layouts_bits() -> None:
    # The example's prefill shape with random bf16 inputs: the per-column
    # carry update runs in the same order under both layouts, so the split
    # renders (128 x 128 at eight warps, the tile the row budget refuses)
    # are bitwise the row render's (the campaign's 64 x 64 at four).
    _examples_sparse_attn_indexer = import_example("sparse_attn_indexer")
    indexer_inputs = _examples_sparse_attn_indexer.indexer_inputs
    mqa_logits = _examples_sparse_attn_indexer.mqa_logits

    torch.manual_seed(20260913)
    args = indexer_inputs(512, 4096)
    _source, (row,) = _run_cute(mqa_logits.fn, args, _device_config([64, 64], 4, 2))
    for block_sizes in ([128, 128], [64, 128]):
        _source, (split,) = _run_cute(
            mqa_logits.fn,
            args,
            _device_config(block_sizes, 8, 2, cute_mma_dag_epilogue="split"),
        )
        assert torch.equal(split, row), block_sizes


_SPLIT_PROBES = (
    ("hoist", _probe_hoist, ("q", "k", "s", "x64"), [64, 128], 2),
    ("hoist_loop", _probe_hoist_loop, ("s", "u", "w", "x128"), [64, 64], 2),
    ("rawlate", _probe_rawlate, ("q", "k", "x64", "q2"), [64, 64], 2),
    ("carry2", _probe_carry2, ("s", "t", "q", "x64"), [64, 64], 2),
    ("kk", _probe_kk, ("q", "k"), [64, 128], 2),
    (
        "recompute",
        _probe_recompute,
        ("q", "k", "s", "t", "x64", "x64b", "x64c", "s"),
        [64, 128],
        2,
    ),
    ("drainrace", _probe_drainrace, ("q", "k", "s", "t"), [64, 64], 2),
    ("dotless_store", _probe_dotless_store, ("q", "k", "x512", "y512"), [64, 64], 2),
    ("register_carry", _probe_register_carry, ("q", "k", "s", "x64"), [64, 64], 2),
    ("register_carry_budget", _probe_register_carry_budget, ("k",), [64], 2),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("name", "fn", "keys", "block_sizes", "stages"),
    _SPLIT_PROBES,
    ids=[f"{p[0]}-{'x'.join(map(str, p[3]))}s{p[4]}" for p in _SPLIT_PROBES],
)
def test_region_probes_match_the_triton_backend_under_the_split(
    name: str,
    fn: Callable[..., object],
    keys: tuple[str, ...],
    block_sizes: list[int],
    stages: int,
) -> None:
    # The region probes without reductions under the split epilogue at eight
    # warps: hoisted and per-iteration exchange tiles written by the warp
    # pair, derived values and register carries over half rows (the budget
    # probe's T turns resident: four 16-column half rows), staged and TMA
    # stores drained from every thread -- bit-equal to Triton (the register
    # carry's fused FMA aside, as in the row layout's test).
    t = _regions_probe_inputs()
    args = tuple(t[key] for key in keys)
    source, out = _run_cute(
        fn, args, _device_config(block_sizes, 8, stages, cute_mma_dag_epilogue="split")
    )
    assert "md_epi = md_warp < 8" in source
    ref = run_triton(fn, args, block_sizes)
    for index, (lhs, rhs) in enumerate(zip(out, ref, strict=True)):
        if name == "register_carry_budget" and index == 0:
            atol = 1e-6 * rhs.abs().max().item()
            torch.testing.assert_close(lhs, rhs, atol=atol, rtol=1e-5)
        else:
            assert torch.equal(lhs, rhs), (name, index)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "gated", "block_sizes", "stages"),
    (
        ("dqkw", False, [64, 64, 64], 2),
        ("wy", False, [64, 64, 64], 2),
        ("wy", True, [64, 32, 128], 1),
        ("bwd_o_kda", False, [64, 64, 64], 2),
        ("state_du_kda", False, [64], 2),
    ),
    ids=[
        "dqkw-64x64x64",
        "wy-64x64x64",
        "wy-gated-64x32x128",
        "bwd_o_kda",
        "state_du_kda",
    ],
)
def test_region_programs_match_the_triton_backend_under_the_split(
    kernel: str, gated: bool, block_sizes: list[int], stages: int
) -> None:
    # The delta-rule / kda region programs under the split epilogue: wy's
    # fp32 exchange tiles (the rotated packet stores) written by the warp
    # pair, carries copied and seeded over half rows, dqkw's register carry.
    # Fragment outputs bit-equal to Triton as under the row layout.
    args = _m4_args(kernel, gated)
    fn = _kernel_fn(kernel)
    source, out = _run_cute(
        fn, args, _device_config(block_sizes, 8, stages, cute_mma_dag_epilogue="split")
    )
    assert "md_epi = md_warp < 8" in source
    _assert_region_outputs(kernel, out, run_triton(fn, args, block_sizes))


# --------------------------------------------------------------------------
# The lookahead schedule (``cute_mma_dag_lookahead='on'``)
# --------------------------------------------------------------------------


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("block_sizes", "warps", "stages", "epilogue", "h"),
    (
        ([64, 64], 4, 2, "row", 4),
        ([64, 64], 4, 4, "row", 32),
        ([128, 64], 8, 2, "split", 32),
        ([128, 128], 8, 2, "split", 3),
        ([128, 128], 8, 3, "split", 32),
        ([64, 128], 8, 3, "split", 1),
    ),
    ids=[
        "64x64w4s2-h4",
        "64x64w4s4-h32",
        "128x64w8s2-h32",
        "128x128w8s2-h3",
        "128x128w8s3-h32",
        "64x128w8s3-h1",
    ],
)
def test_the_lookahead_schedule_matches_the_triton_backend(
    block_sizes: list[int], warps: int, stages: int, epilogue: str, h: int
) -> None:
    # ``cute_mma_dag_lookahead='on'``: head i + 1's dot issued ahead of head
    # i's epilogue into the other half of the dot's slot, two commit
    # barriers by iteration parity, the ring refilled two tiles ahead.  Even
    # and odd head counts (the parities and the loop of one trip) with
    # integer inputs: bit-equal to Triton over eight launches.
    fn = _head_sum_logits
    args = _head_sum_args(h=h)
    source, (out,) = _run_cute(
        fn,
        args,
        _device_config(
            block_sizes,
            warps,
            stages,
            cute_mma_dag_epilogue=epilogue,
            cute_mma_dag_lookahead="on",
        ),
        launches=DETERMINISM_LAUNCHES,
    )
    assert "md_lkb = cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)" in source
    assert source.count(f"{RT}.prims.tcgen05_commit(md_lkb + ") == 2
    (ref,) = run_triton(fn, args, block_sizes)
    assert torch.equal(out, ref)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_lookahead_schedule_keeps_the_program_orders_bits() -> None:
    # The example's prefill shape with random bf16 inputs: the schedule
    # moves the dot, not the carry's per-column update order, so every
    # lookahead render is bitwise the campaign's row render.
    _examples_sparse_attn_indexer = import_example("sparse_attn_indexer")
    indexer_inputs = _examples_sparse_attn_indexer.indexer_inputs
    mqa_logits = _examples_sparse_attn_indexer.mqa_logits

    torch.manual_seed(20260913)
    args = indexer_inputs(512, 4096)
    _source, (row,) = _run_cute(mqa_logits.fn, args, _device_config([64, 64], 4, 2))
    for block_sizes, warps, stages, epilogue in (
        ([64, 64], 4, 2, "row"),
        ([128, 64], 8, 2, "split"),
        ([128, 128], 8, 2, "split"),
        ([128, 128], 8, 3, "split"),
        ([64, 128], 8, 2, "split"),
    ):
        _source, (ahead,) = _run_cute(
            mqa_logits.fn,
            args,
            _device_config(
                block_sizes,
                warps,
                stages,
                cute_mma_dag_epilogue=epilogue,
                cute_mma_dag_lookahead="on",
            ),
        )
        assert torch.equal(ahead, row), (block_sizes, stages)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("block_sizes", "warps", "stages"),
    (
        ([64, 64, 64], 4, 2),
        ([64, 64, 64], 8, 3),
        ([64, 64, 64], 8, 4),
        ([128, 64, 64], 8, 2),
        ([64, 64, 32], 4, 4),
    ),
    ids=lambda v: "x".join(map(str, v)) if isinstance(v, list) else str(v),
)
def test_se_block_dx_streamed_ring_matches_the_triton_backend(
    block_sizes: list[int], warps: int, stages: int
) -> None:
    # The K loop under ``pass`` streams (``streamed_ring_loops``): the slot
    # barriers order the passes and refills against the batches that read
    # the slots, the previous batch is never waited inside the loop, and the
    # carry seed's tiles are staged with the root group.  Bit-equal to
    # Triton at every ring depth, and launch to launch.
    t = se_block_inputs()
    fn = TF32_SE_BLOCK["se_block_bwd_dx"]
    args = (t["grad"], t["x"], t["w"], t["s"])
    source, (out,) = _run_cute(
        fn,
        args,
        _device_config(block_sizes, warps, stages, cute_mma_dag_derived="pass"),
    )
    loop = source[source.index("for md_i in cutlass.range(") :]
    assert (
        f"md_empty0 = cute.arch.alloc_smem(cutlass.Int64, {stages}, alignment=8)"
        in source
    )
    assert f"{RT}.mbar_wait(md_cb" not in loop.split("md_rk0 = md_rk0 + 1")[0]
    assert f"{RT}.prims.tcgen05_commit(md_empty0 + md_st0" in loop
    assert "_helion_mma_dag.ldg_b32(" not in source
    assert ", md_sfr)" in source
    (ref,) = run_triton(fn, args, block_sizes)
    assert torch.equal(out, ref)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("derived", "warps", "stages"),
    (("exchange", 4, 2), ("pass", 4, 2), ("pass", 8, 4)),
)
def test_se_block_dw_mn_major_tf32_a_matches_the_triton_backend(
    derived: str, warps: int, stages: int
) -> None:
    # se_block dw's A operand is ``x[tile_m, tile_n1].to(f32).T``: a half
    # tile widened to tf32 with K along its rows, read MN-major under the
    # 32-byte-unit swizzle (``a_major=1``), the route the fp32 B tiles took
    # already; its B is the chain ``2 * g * x * s * (1 - s)``.  The loop
    # streams.  Bit-equal to Triton.
    t = se_block_inputs()
    fn = TF32_SE_BLOCK["se_block_bwd_dw"]
    args = (t["grad"], t["x"], t["s"])
    source, (out,) = _run_cute(
        fn,
        args,
        _device_config([64, 64, 64], warps, stages, cute_mma_dag_derived=derived),
    )
    assert "a_major=1, b_major=1)" in source
    assert f"{RT}.prims.Tcgen05MMAKind.TF32" in source
    assert "SWIZZLE_128B_ATOM_32B" in source
    if derived == "pass":
        assert "md_empty0 = cute.arch.alloc_smem(cutlass.Int64" in source
    (ref,) = run_triton(fn, args, [64, 64, 64])
    assert torch.equal(out, ref)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("gated", "c", "block_sizes", "warps", "stages"),
    (
        (False, 64, [64, 64, 64], 4, 1),
        (True, 64, [64, 64, 64], 4, 2),
        (False, 128, [64, 64, 64], 4, 1),
        (True, 128, [64, 64, 64], 4, 2),
    ),
    ids=["c64", "gated-c64", "c128", "gated-c128"],
)
def test_tensor_memory_a_operands_are_bit_equal_to_the_exchange_tiles(
    gated: bool, c: int, block_sizes: list[int], warps: int, stages: int
) -> None:
    # ``cute_mma_dag_exchange='auto'`` has wy's accumulate read the squared
    # Apow and the w / u dots read T straight from tensor memory (eight
    # fp32 columns a K step) and the squaring read its one exchange tile
    # K-major and MN-major alike; the MMAs truncate the same fp32 words to
    # tf32 either way, so the outputs are bit-equal to the exchange
    # schedule (``smem``) and to Triton at the 64- and the 128-row
    # accumulator layouts (C = 64 / 128).
    g = torch.Generator(device=DEVICE).manual_seed(5)
    bhn, d = 4, 64
    scale = 0.3 if c == 64 else 0.1
    k = _randn(g, bhn, c, d, scale=scale, dtype=torch.bfloat16)
    v = _randn(g, bhn, c, d, dtype=torch.bfloat16)
    beta = _randn(g, bhn, c, scale=0.5, dtype=torch.bfloat16)
    gcs = -_randn(g, bhn, c, scale=0.1, dtype=torch.float32).abs() if gated else None
    args = (k, v, beta, gcs, None, None, gated, False)
    fn = _kernel_fn("wy")
    sources = {}
    outs = {}
    for mode in ("auto", "smem"):
        sources[mode], outs[mode] = _run_cute(
            fn,
            args,
            _device_config(block_sizes, warps, stages, cute_mma_dag_exchange=mode),
        )
    tmem_a = f"{RT}.prims.CTAGroup.CTA_1, md_acc"
    pattern = re.compile(rf"{re.escape(tmem_a)}\d, cutlass\.inttoptr\(md_tmem \+ \d+,")
    assert len(pattern.findall(sources["auto"])) == 3 * (c // 8)
    assert not pattern.findall(sources["smem"])
    assert (
        sources["auto"].count("SWIZZLE_128B_ATOM_32B")
        == sources["smem"].count("SWIZZLE_128B_ATOM_32B") + 1
    )
    for lhs, rhs in zip(outs["auto"], outs["smem"], strict=True):
        assert torch.equal(lhs, rhs)
        assert torch.isfinite(lhs).all()
    _assert_region_outputs("wy", outs["auto"], run_triton(fn, args, block_sizes))


_STATE_READ_PROBES = {
    "batch_rewrite": _probe_batch_rewrite,
    "batch_rescale": _probe_batch_rescale,
    "update_first": _probe_update_first,
}


def _state_read_reference(
    probe: str,
    q: torch.Tensor,
    k: torch.Tensor,
    w: torch.Tensor,
    p: torch.Tensor,
    r: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    q32, k32, w32, p32, r32 = (t.float() for t in (q, k, w, p, r))
    s = p32 @ r32.transpose(-2, -1)
    outs = []
    for d0 in range(0, q.size(2), 64):
        qk = q32[:, :, d0 : d0 + 64] @ k32[:, :, d0 : d0 + 64].transpose(-2, -1)
        if probe == "update_first":
            s = s + qk
            outs.append(s @ w32[:, :, d0 : d0 + 64])
        else:
            outs.append(s @ w32[:, :, d0 : d0 + 64])
            s = (s * 0.5 if probe == "batch_rescale" else s) + qk
    return torch.cat(outs, dim=-1), s


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize("probe", sorted(_STATE_READ_PROBES))
def test_a_state_rewritten_behind_its_read_keeps_the_exchange_tile(probe: str) -> None:
    # ``o = dot(s, w); s = dot(q, k^T, acc=s)`` (plain, and ``acc=s * 0.5``):
    # the two dots share one MMA batch and the second rewrites ``s`` --
    # read from tensor memory, the first dot would see the rescaled words
    # (the epilogue store lands ahead of the batch) or race the in-place
    # accumulate.  ``tmem_a_candidates`` refuses the operand, so ``auto``
    # renders the exchange schedule (bit-equal to ``smem``, tf32-close to
    # the fp32 reference).  Updated ahead of the read (``update_first``)
    # the state is read from tensor memory: same words, same result.
    g = torch.Generator(device=DEVICE).manual_seed(7)
    bhn, c, d, e = 4, 64, 256, 128
    q = _randn(g, bhn, c, d, scale=0.5, dtype=torch.bfloat16)
    k = _randn(g, bhn, c, d, scale=0.5, dtype=torch.bfloat16)
    w = _randn(g, bhn, c, d, scale=0.5, dtype=torch.float32)
    p = _randn(g, bhn, c, e, scale=0.5, dtype=torch.bfloat16)
    r = _randn(g, bhn, c, e, scale=0.5, dtype=torch.bfloat16)
    args = (q, k, w, p, r)
    fn = _STATE_READ_PROBES[probe]
    sources = {}
    outs = {}
    for mode in ("auto", "smem"):
        sources[mode], outs[mode] = _run_cute(
            fn, args, _device_config([64, 64], 4, 2, cute_mma_dag_exchange=mode)
        )
    pattern = re.compile(
        rf"tcgen05_mma\([^\n]*cutlass\.inttoptr\(md_tmem \+ \d+, {RT}\.TMEM_SPACE"
    )
    assert len(pattern.findall(sources["auto"])) == (
        8 if probe == "update_first" else 0
    )
    assert not pattern.findall(sources["smem"])
    assert (sources["auto"] == sources["smem"]) == (probe != "update_first")
    for lhs, rhs in zip(outs["auto"], outs["smem"], strict=True):
        assert torch.equal(lhs, rhs)
        assert torch.isfinite(lhs).all()
    ref_o, ref_s = _state_read_reference(probe, *args)
    out_o, out_s = outs["auto"]
    # ``o``: tf32 products of fp32 operands; ``s``: exact bf16 products
    # summed in fp32.
    assert (out_o - ref_o).abs().max() <= 4e-3 * ref_o.abs().max()
    torch.testing.assert_close(
        out_s, ref_s, atol=1e-4 * ref_s.abs().max().item(), rtol=1e-5
    )


# (d, dv), block sizes (lead, tile_d, tile_dv), warps, stages, derived route
_DQKG_ANCHORED_CASES = (
    ((128, 128), [1, 32, 64], 4, 3, "exchange"),
    ((128, 128), [1, 32, 64], 4, 2, "exchange"),
    ((128, 128), [1, 64, 64], 8, 4, "pass"),
    ((64, 64), [1, 32, 64], 4, 3, "exchange"),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("shape", "block_sizes", "warps", "stages", "derived"),
    _DQKG_ANCHORED_CASES,
    ids=[
        f"d{s[0]}dv{s[1]}-{'x'.join(map(str, bs))}w{w}s{st}-{dr}"
        for s, bs, w, st, dr in _DQKG_ANCHORED_CASES
    ],
)
def test_dqkg_anchored_dk_reads_the_shared_da_tile_mn_major(
    shape: tuple[int, int],
    block_sizes: list[int],
    warps: int,
    stages: int,
    derived: str,
) -> None:
    # full_gla's training backward without the gate gradient
    # (``chunk_bwd_dqkg_scalar_helion(diag_anchored=True, compute_dg=False)``):
    # the fp32 dA tile is the K-major A of the dq dot and, transposed, the
    # MN-major A of the dk dot.  Under the first reader's 16-byte-unit
    # swizzle the dk dot read zeros (the examples14 campaign's wrong dk at
    # 9534981b9: relative error 0.997 at this very config, the autotuner's
    # promoted default included); the shared tile now takes the 32-byte-unit
    # swizzle (``tile_mn_major``).  dq is bit-equal to Triton; dk differs by
    # one bf16 ulp on a few elements at d=128 (``dot * scale + dk_state`` is
    # one FMA there) and is bit-equal at d=64.
    d, dv = shape
    t = _inputs3(bhn=6, d=d, dv=dv, dtype=torch.bfloat16)
    args = _dqkg_args(t, diag=True, compute_dg=False)
    fn = _kernel_fn("dqkg")
    source, (dq, dk, dg) = _run_cute(
        fn,
        args,
        _device_config(block_sizes, warps, stages, cute_mma_dag_derived=derived),
    )
    assert "a_major=1, b_major=1)" in source
    # The two TF32 dots' A descriptors (the loop's bf16 dots keep their own)
    # name the same bytes under the 32-byte-unit swizzle.
    tf32 = re.findall(r"md_idesc(\d+) = [^\n]*a_dtype=cutlass\.Float32", source)
    assert len(tf32) == 2, tf32
    descs = []
    for index in tf32:
        match = re.search(rf"md_da{index} = ([^\n]*)", source)
        assert match is not None, index
        descs.append(match.group(1))
    assert len({desc.split("build(")[1].split(",")[0] for desc in descs}) == 1
    assert all("SWIZZLE_128B_ATOM_32B" in desc for desc in descs), descs
    rq, rk, rg = run_triton(fn, args, block_sizes)
    assert torch.equal(dq, rq)
    assert torch.equal(dg, rg)
    relative_l2 = (dk.float() - rk.float()).norm() / rk.float().norm()
    assert relative_l2 <= 1e-2, relative_l2
    if d == 64:
        assert torch.equal(dk, rk)
    else:
        assert_close((dk,), (rk,), scaled=True)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("d", "warps", "stages", "block"),
    (
        (64, 4, 2, 64),
        (128, 4, 1, 64),
        (128, 8, 2, 32),
        (128, 4, 2, 128),
    ),
)
def test_varlen_window_tiles_match_the_triton_backend(
    d: int, warps: int, stages: int, block: int
) -> None:
    # The varlen wy kernel's k / v windows (rows at token_base[j], live
    # below valid_len[j]) on the tcgen05 region renderer: the TMA boxes land
    # at the runtime row offset and the convert passes zero the rows at and
    # past the limit.  Sequences of 200, 64 and 150 tokens: ragged last
    # chunks of 8, 64 and 22 live rows, and a last chunk reaching past the
    # tensor's end through its masked rows (TMA zero-fills them).
    import functools

    engine = _engine()
    t = _inputs_varlen_tokens(
        h=2, lens=(200, 64, 150), d=d, dv=64, dtype=torch.bfloat16
    )
    hnt = cast("int", t["hnt"])
    e = functools.partial(torch.empty, dtype=torch.bfloat16, device=DEVICE)
    args = (
        t["k"],
        t["v"],
        t["beta"],
        t["g_cs"],
        t["Akk"],
        t["token_base"],
        t["valid_len"],
        e((hnt, 64, d)),
        e((hnt, 64, 64)),
        e((hnt, 64, d)),
    )
    outputs = (7, 8, 9)
    # (D == DV rides the value loop on the key loop; else two loops, the
    # value loop's block within DV = 64.)
    block_sizes = [block] if d == 64 else [block, min(block, 64)]
    source, outs = _run_backend(
        engine.chunk_fwd_wy_delta_varlen_helion.fn,
        "cute",
        args,
        outputs,
        _device_config(block_sizes, warps, stages),
    )
    assert f"{RT}.prims.tcgen05_mma(" in source
    assert "cutlass.Int32(md_scalar_1)]" in source  # the window's box row
    assert re.search(
        r"if md_pr\w+ < md_scalar and md_scalar_1 \+ md_pr\w+ < 414 else", source
    )
    _source, refs = _run_backend(
        engine.chunk_fwd_wy_delta_varlen_helion.fn,
        "triton",
        args,
        outputs,
        helion.Config(block_sizes=block_sizes),
    )
    assert_close(outs, refs, scaled=True)


# kernel, decay mode, (bhn, d, dv), block sizes, warps, stages, CTAs per SM,
# extra knobs: the region programs (dqkg) and the single-loop program (dv)
# as persistent launches against their flat launches.
_PERSISTENT_CASES = (
    ("dqkg", "scalar", (1024, 64, 64), [1, 64, 64], 4, 1, 2, {}),
    (
        "dqkg",
        "scalar",
        (1024, 64, 64),
        [1, 64, 64],
        8,
        1,
        2,
        {"cute_mma_dag_epilogue": "split"},
    ),
    ("dqkg", "anchored", (1024, 64, 64), [1, 32, 32], 4, 2, 2, {}),
    # A four-trip ring loop (two slots; the next tile's prologue is one
    # slot) and a grid below the CTA count (every next-tile issue guarded).
    ("dqkg", "scalar", (512, 64, 256), [1, 64, 64], 4, 2, 2, {}),
    ("dqkg", "scalar", (16, 64, 64), [1, 64, 64], 4, 1, 2, {}),
    ("dv", "scalar", (1024, 64, 64), [1, 64, 64], 4, 1, 3, {}),
    ("dv", "diag", (1024, 64, 64), [1, 64, 64], 4, 1, 2, {}),
    ("dv", "scalar", (16, 64, 64), [1, 64, 64], 4, 1, 1, {}),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "mode", "shape", "block_sizes", "warps", "stages", "ctas", "extra"),
    _PERSISTENT_CASES,
    ids=[
        f"{k}-{m}-bhn{s[0]}d{s[1]}dv{s[2]}-{'x'.join(map(str, bs))}w{w}s{st}-p{c}"
        + ("-split" if e else "")
        for k, m, s, bs, w, st, c, e in _PERSISTENT_CASES
    ],
)
def test_persistent_launches_match_the_flat_launch_bitwise(
    kernel: str,
    mode: str,
    shape: tuple[int, int, int],
    block_sizes: list[int],
    warps: int,
    stages: int,
    ctas: int,
    extra: dict[str, object],
) -> None:
    # cute_mma_dag_persistent on the tensor-memory region programs (dqkg):
    # the CTA walks the tiles of the generic persistent_interleaved program
    # ids with its ring / commit counters running on, issues the next
    # tile's ring prologue at each root loop's exit and its root group
    # once this tile's last reader of the root tiles is done; the
    # single-loop program (dv) issues the next tile's epilogue tiles too
    # and keeps its staging tile beside the ring.  Same per-tile
    # arithmetic: bitwise equal to the flat launch.
    bhn, d, dv = shape
    t = _inputs3(bhn=bhn, d=d, dv=dv, dtype=torch.bfloat16)
    if kernel == "dqkg":
        args = _dqkg_args(t, diag=mode == "anchored", compute_dg=False)
    else:
        args = _dv_args(t, mode)
    fn = _kernel_fn(kernel)
    _flat_source, base = _run_cute(
        fn, args, _device_config(block_sizes, warps, stages, **extra)
    )
    source, out = _run_cute(
        fn,
        args,
        _device_config(
            block_sizes,
            warps,
            stages,
            cute_mma_dag_persistent=ctas,
            pid_type="persistent_interleaved",
            num_sm_multiplier=ctas,
            **extra,
        ),
    )
    assert "for virtual_pid in range(" in source
    assert source.count(f"{RT}.prims.tcgen05_alloc(") == 1
    assert source.count(f"{RT}.prims.tcgen05_dealloc(") == 1
    assert "if md_npid < total_pids:" in source
    if kernel == "dqkg":
        assert "md_tn = md_tn + 1" in source
        assert "if md_tn == 0:" in source
    else:
        assert "md_ib = md_ib + " in source
    for lhs, rhs in zip(out, base, strict=True):
        assert torch.equal(lhs, rhs)
        assert torch.isfinite(lhs.float()).all()


# kernel, gated, block sizes, warps, stages, CTAs per SM: region programs
# with several top-level loops (dqkw: a ring loop, then a loop over a nested
# ring; wy_dL: three ring loops; wy: four top-level loops; bwd_o_kda and
# wy_anch: the kda family's) as persistent launches against their flat
# launches.
# The module's long relaunch sweep: a persistent launch of five loops (a
# nested ring among them) at two CTAs per SM and one stage, the most barrier
# phases per launch.
_SIBLING_PERSISTENT_LONG_SWEEP = ("dqkw", True, [64, 32, 64, 128, 32], 4, 1, 2)
_SIBLING_PERSISTENT_CASES = (
    ("dqkw", False, [64, 64, 64], 4, 2, 1),
    _SIBLING_PERSISTENT_LONG_SWEEP,
    ("wy_dL", False, [64, 64, 64], 4, 2, 1),
    ("wy", False, [64, 64, 64], 4, 2, 1),
    ("bwd_o_kda", False, [64, 64, 16], 4, 4, 2),
    ("wy_anch", False, [32, 64], 4, 1, 2),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "gated", "block_sizes", "warps", "stages", "ctas"),
    _SIBLING_PERSISTENT_CASES,
    ids=[
        f"{k}{'-gated' if g else ''}-{'x'.join(map(str, bs))}w{w}s{st}-p{c}"
        for k, g, bs, w, st, c in _SIBLING_PERSISTENT_CASES
    ],
)
def test_persistent_launches_with_sibling_root_loops_match_the_flat_launch_bitwise(
    kernel: str,
    gated: bool,
    block_sizes: list[int],
    warps: int,
    stages: int,
    ctas: int,
) -> None:
    # The one-tile layout lets the top-level loops share one frame extent
    # (each is dead while another runs).  The persistent launch issues a
    # root ring loop's next-tile prologue at the loop's exit -- while the
    # tile's later loops run and ahead of the next tile's earlier ones --
    # so its layout keeps the top-level frames apart
    # (``region_layout(persistent=True)``): every ring's slots start at a
    # base of their own, and the outputs are bitwise the flat launch's.
    if kernel in ("bwd_o_kda", "wy_anch"):
        bh = 8
        args = _kda_args(kernel, _inputs_kda(bh=bh, n=64, d=128, dv=128, seed=3), bh)
    else:
        t = _inputs_m4(bhn=512, d=128, dv=128, dtype=torch.bfloat16, seed=3)
        args = _M4_ARGS[kernel](t, gated)
    fn = _kernel_fn(kernel)
    launches = (
        DETERMINISM_LAUNCHES
        if (kernel, gated, block_sizes, warps, stages, ctas)
        == _SIBLING_PERSISTENT_LONG_SWEEP
        else LAUNCHES
    )
    _flat_source, base = _run_cute(
        fn, args, _device_config(block_sizes, warps, stages), launches
    )
    source, out = _run_cute(
        fn,
        args,
        _device_config(
            block_sizes,
            warps,
            stages,
            cute_mma_dag_persistent=ctas,
            pid_type="persistent_interleaved",
            num_sm_multiplier=ctas,
        ),
        launches,
    )
    assert "for virtual_pid in range(" in source
    assert "if md_npid < total_pids:" in source
    assert "md_tn = md_tn + 1" in source
    rings = {
        loop: int(start)
        for start, loop in re.findall(
            r"cp_async_bulk_tensor_shared_cta_global\(md_smem \+ \((\d+) \+ "
            r"md_rk(\d+) % \d+ \* \d+",
            source,
        )
    }
    assert len(rings) >= 2 and len(set(rings.values())) == len(rings), rings
    for lhs, rhs in zip(out, base, strict=True):
        assert torch.equal(lhs, rhs)
        assert torch.isfinite(lhs.float()).all()


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
def test_the_streamed_ring_runs_as_a_persistent_launch_bitwise() -> None:
    # A streamed region loop (se_block dx under ``pass``): its slot
    # barriers' phases run on the loop counter like the ring's, so the
    # persistent tile loop needs no re-arm there either; the next tile's
    # prologue waits for the slots it refills.
    t = se_block_inputs()
    fn = TF32_SE_BLOCK["se_block_bwd_dx"]
    args = (t["grad"], t["x"], t["w"], t["s"])
    _source, (base,) = _run_cute(
        fn, args, _device_config([64, 64, 64], 4, 2, cute_mma_dag_derived="pass")
    )
    source, (out,) = _run_cute(
        fn,
        args,
        _device_config(
            [64, 64, 64],
            4,
            2,
            cute_mma_dag_derived="pass",
            cute_mma_dag_persistent=2,
            pid_type="persistent_interleaved",
            num_sm_multiplier=2,
        ),
    )
    assert "md_empty0 = cute.arch.alloc_smem(cutlass.Int64, 2, alignment=8)" in source
    assert "for virtual_pid in range(" in source
    assert "md_tn = md_tn + 1" in source
    assert torch.equal(out, base)


# --------------------------------------------------------------------------
# The MMA warp (``cute_mma_dag_pass_warps='mma'``)
# --------------------------------------------------------------------------

# kernel, block sizes, warps, stages, extra knobs
_MMA_WARP_CASES = (
    ("se_block_bwd_dx", [64, 64, 64], 4, 3, {}),
    ("se_block_bwd_dx", [64, 64, 64], 8, 4, {}),
    ("se_block_bwd_dx", [64, 64, 64], 4, 1, {}),
    ("se_block_bwd_dx", [128, 64, 64], 8, 2, {"cute_mma_dag_epilogue": "split"}),
    ("se_block_bwd_dw", [64, 64, 64], 4, 2, {}),
    ("se_block_bwd_dw", [64, 64, 64], 8, 4, {}),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "block_sizes", "warps", "stages", "extra"),
    _MMA_WARP_CASES,
    ids=[
        f"{k[-2:]}-{'x'.join(map(str, bs))}w{w}s{st}{'-split' if ex else ''}"
        for k, bs, w, st, ex in _MMA_WARP_CASES
    ],
)
def test_the_mma_warp_matches_the_pass_schedule_and_the_triton_backend(
    kernel: str,
    block_sizes: list[int],
    warps: int,
    stages: int,
    extra: dict[str, object],
) -> None:
    # se_block dx / dw under ``pass`` with the MMA warp
    # (``cute_mma_dag_pass_warps='mma'``): the launch adds one warp, the
    # pass warps hand every slot over through ``md_ready`` (no CTA barrier
    # in their loop), the MMA warp issues the batches and commits the slots
    # (no ``md_cb`` commit).  Bit-equal to the chain schedule's render of
    # the same tile (``off``), to Triton, and launch to launch -- at four
    # and eight warps, one stage (no overlap, no barrier either) and under
    # the split epilogue.
    t = se_block_inputs()
    fn = TF32_SE_BLOCK[kernel]
    args = (
        (t["grad"], t["x"], t["w"], t["s"])
        if kernel == "se_block_bwd_dx"
        else (t["grad"], t["x"], t["s"])
    )
    source, (out,) = _run_cute(
        fn,
        args,
        _device_config(
            block_sizes,
            warps,
            stages,
            cute_mma_dag_derived="pass",
            cute_mma_dag_pass_warps="mma",
            **extra,
        ),
    )
    assert f"block=({32 * (warps + 1)}, 1, 1)" in source
    assert (
        f"md_ready0 = cute.arch.alloc_smem(cutlass.Int64, {stages}, alignment=8)"
        in source
    )
    passes, mmas = source[source.index(f"if md_warp < {warps}:") :].split(
        "    else:\n", 1
    )
    assert "cute.arch.barrier()" not in passes
    assert f"{RT}.prims.mbarrier_arrive(md_ready0 + md_st0)" in passes
    loop = mmas.split("md_rk0 = md_rk0 + 1", 1)[0]
    assert f"{RT}.mbar_wait(md_ready0 + md_st0, md_rd0)" in loop
    assert f"{RT}.prims.tcgen05_commit(md_empty0 + md_st0" in loop
    assert "tcgen05_commit(md_cb" not in loop and "cute.arch.barrier" not in loop
    _plain, (base,) = _run_cute(
        fn,
        args,
        _device_config(
            block_sizes, warps, stages, cute_mma_dag_derived="pass", **extra
        ),
    )
    assert torch.equal(out, base)
    (ref,) = run_triton(fn, args, block_sizes)
    assert torch.equal(out, ref)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("stages", "persistent"), ((2, 0), (1, 2)), ids=["s2", "s1-persistent2"]
)
def test_full_gla_dv_under_the_mma_warp_matches_the_pass_schedule(
    stages: int, persistent: int
) -> None:
    # full_gla's training backward dv (``chunk_bwd_dv_helion(diag_anchored=
    # True)``): the K loop over tile_d accumulates ``kg @ dh`` with ``kg = k
    # * exp2(gc_last - gc)`` a pass chain over the staged k and g_cs tiles
    # -- a streamed loop with a pass, the MMA warp's subject under the pass
    # route.  The campaign's winner at (8, 8, 1024, 64, 64) is [1, 64, 64]
    # at eight warps, one stage, two persistent CTAs per SM.  Bit-equal to
    # the chain schedule at two stages and at the winner's one-stage
    # persistent config (the slot barriers' phases run on the loop counter
    # across the CTA's tiles).
    t = _inputs3(bhn=24, d=64, dv=64, dtype=torch.bfloat16)
    g = torch.Generator(device=DEVICE).manual_seed(5)
    bhn, c, d = t["q"].shape
    gcs = _randn(g, bhn, c, d, scale=0.1, dtype=torch.float32)
    a = _randn(g, bhn, c, c, dtype=torch.bfloat16)
    args = (
        t["q"],
        t["k"],
        t["k"],
        gcs,
        t["do"],
        t["dh"],
        None,
        a,
        True,
        False,
        True,
        0.125,
    )
    fn = _kernel_fn("dv")
    extra: dict[str, object] = (
        {
            "cute_mma_dag_persistent": persistent,
            "pid_type": "persistent_interleaved",
            "num_sm_multiplier": persistent,
        }
        if persistent
        else {}
    )
    source, (out,) = _run_cute(
        fn,
        args,
        _device_config(
            [1, 64, 64],
            8,
            stages,
            cute_mma_dag_derived="pass",
            cute_mma_dag_pass_warps="mma",
            **extra,
        ),
    )
    assert "block=(288, 1, 1)" in source
    assert (
        f"md_ready0 = cute.arch.alloc_smem(cutlass.Int64, {stages}, alignment=8)"
        in source
    )
    assert ("for virtual_pid in range(" in source) == bool(persistent)
    _plain, (base,) = _run_cute(
        fn,
        args,
        _device_config([1, 64, 64], 8, stages, cute_mma_dag_derived="pass", **extra),
    )
    assert torch.equal(out, base)


# kernel, gated, block sizes (None: the kernel's ``mma`` seed), warps, stages
_MMA_WARP_REGION_CASES = (
    ("dqkw", False, None, 0, 0),
    ("dqkw", True, None, 0, 0),
    ("dqkw", False, [64, 64, 64], 8, 2),
    ("root_pass", False, [64], 4, 2),
    ("root_pass", False, [64], 8, 2),
)


@_COMPILED_PATH
@_SM100_GPU
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("kernel", "gated", "block_sizes", "warps", "stages"),
    _MMA_WARP_REGION_CASES,
    ids=[
        f"{k}{'-gated' if g else ''}-"
        + ("seed" if bs is None else f"{'x'.join(map(str, bs))}w{w}s{st}")
        for k, g, bs, w, st in _MMA_WARP_REGION_CASES
    ],
)
def test_the_mma_warp_owns_no_packet_outside_its_loop_on_device(
    kernel: str, gated: bool, block_sizes: list[int] | None, warps: int, stages: int
) -> None:
    # Programs with passes and packet drains beside the warp-specialized
    # loop: dqkw (plain and gated, at its ``mma`` seed and at eight warps)
    # -- a chain-schedule ring loop's in-place pass and two staged stores
    # drained in packets -- and the root-pass probe (a root fp32 tile's
    # convert pass behind the staged wait, at four and eight warps).  The
    # MMA warp runs them under ``if md_tidx < threads:`` (it owns no
    # packet; without the guard the seed's drain wrote rows past the tile:
    # an illegal address on the first launch).  Bit-equal to the chain
    # schedule's render (``off``), launch to launch, and to Triton.
    if kernel == "root_pass":
        t = _regions_probe_inputs()
        args: tuple[object, ...] = (t["q"], t["k"], t["x64"], t["q2"])
        fn: Callable[..., object] = _probe_root_pass
        extra: dict[str, object] = {"cute_mma_dag_derived": "pass"}
    else:
        args = _m4_args(kernel, gated)
        fn = _kernel_fn(kernel)
        extra = {}
    if block_sizes is None:
        bound = helion.kernel(fn, backend="cute", static_shapes=True).bind(args)
        (seed,) = [
            c.config
            for c in bound.config_spec.compiler_seed_configs
            if c.config.get("cute_mma_dag_pass_warps") == "mma"
        ]
        config = helion.Config(**seed)
        warps = seed["cute_mma_dag_warps"]
    else:
        config = _device_config(
            block_sizes, warps, stages, cute_mma_dag_pass_warps="mma", **extra
        )
    source, out = _run_cute(fn, args, config)
    assert f"block=({32 * (warps + 1)}, 1, 1)" in source
    assert "md_ready" in source
    assert f"if md_tidx < {32 * warps}:" in source
    plain, base = _run_cute(
        fn, args, helion.Config(**{**config.config, "cute_mma_dag_pass_warps": "off"})
    )
    assert "md_ready" not in plain and f"if md_tidx < {32 * warps}:" not in plain
    for lhs, rhs in zip(out, base, strict=True):
        assert torch.equal(lhs, rhs)
    ref = run_triton(fn, args, config.config["block_sizes"])
    if kernel == "dqkw":
        _assert_region_outputs(kernel, out, ref)
    else:
        for lhs, rhs in zip(out, ref, strict=True):
            assert torch.equal(lhs, rhs)


def test_same_batch_exchange_ragged_seeds_and_no_invalid_register_chain() -> None:
    bf = torch.bfloat16
    # 1. Two derived A operands feeding two in-place addmms in one batch
    #    must get distinct SMEM exchange addresses under tcgen05 exchange,
    #    and must emit zero cute_register_chain=True seeds.
    q = torch.empty((1, 256, 4, 128), dtype=bf)
    # Column-major cos keeps this test on cute_mma_dag now that K-major
    # rope_pair_qk lowers through tcgen05 paired-K operand_prologue.
    cos = torch.empty((64, 256), dtype=bf).t()
    sin = torch.empty((256, 64), dtype=bf)
    kt = torch.empty((4, 128, 256), dtype=bf)
    bk = helion.kernel(rope_pair_qk, backend="cute", static_shapes=True)._bind_isolated(
        (q, cos, sin, kt)
    )
    seeds = bk.config_spec.compiler_seed_configs
    assert not any(s.config.get("cute_register_chain") for s in seeds)
    ex_seed = next(
        s
        for s in seeds
        if s.config.get("cute_mma_dag") == "tcgen05"
        and s.config.get("cute_mma_dag_derived") == "exchange"
    )
    code = bk.to_code(ex_seed)
    m0 = re.search(r"md_da0 = .*?Tcgen05SmemDesc\.build\((md_s0(?:\s*\+\s*\d+)?)", code)
    m1 = re.search(r"md_da1 = .*?Tcgen05SmemDesc\.build\((md_s0(?:\s*\+\s*\d+)?)", code)
    assert m0 is not None and m1 is not None
    assert m0.group(1) != m1.group(1), (
        f"same-batch exchange operands aliased at {m0.group(1)}"
    )

    # 2. Ragged extent > 128 with no divisor in {16, 32, 64, 128} (e.g. 200)
    #    still seeds legal cute_mma_dag="warp" configs and zero register-chain seeds.
    qr = torch.empty((1, 200, 4, 64), dtype=bf)
    cos_r = torch.empty((32, 200), dtype=bf).t()
    sin_r = torch.empty((200, 32), dtype=bf)
    kt_r = torch.empty((4, 64, 200), dtype=bf)
    bk_r = helion.kernel(
        rope_pair_qk, backend="cute", static_shapes=True
    )._bind_isolated((qr, cos_r, sin_r, kt_r))
    seeds_r = bk_r.config_spec.compiler_seed_configs
    assert any(s.config.get("cute_mma_dag") == "warp" for s in seeds_r)
    assert not any(s.config.get("cute_register_chain") for s in seeds_r)
    assert bk_r.config_spec.default_config().config.get("cute_mma_dag") == "warp"

    # 3. Deferred store + pass-chain derived operand P feeding dot2, followed
    #    by dot3 accumulating in place onto dot2 while reading dot1's fragment:
    #    dot2 and dot3 share one batch under derived="exchange", so P's tile
    #    and dot1's tile must stay disjoint in exchange_phases.
    def _deferred_pass_chain_inplace_kernel(
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        f: torch.Tensor,
        d: torch.Tensor,
        e: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, k = a.size()
        n = d.size(1)
        tmp = torch.empty((m, n), dtype=torch.float32, device=a.device)
        out = torch.empty((m, n), dtype=torch.float32, device=a.device)
        for tm, tn in hl.tile([m, n]):
            for tk in hl.tile(k):
                x = hl.dot(a[tm, tk], b[tk, :])
                tmp[tm, :] = x
                p = c[tm, tk] + f[tm, tk]
                y = hl.dot(p, d[tk, tn])
                out[tm, tn] = hl.dot(x, e[:, tn], acc=y)
        return out, tmp

    fp = torch.float32
    bk_c = helion.kernel(
        _deferred_pass_chain_inplace_kernel, backend="cute", static_shapes=True
    )._bind_isolated(
        (
            torch.empty((64, 128), dtype=fp),
            torch.empty((128, 64), dtype=fp),
            torch.empty((64, 128), dtype=fp),
            torch.empty((64, 128), dtype=fp),
            torch.empty((128, 64), dtype=fp),
            torch.empty((64, 64), dtype=fp),
        )
    )
    cfg_c = helion.Config(
        block_sizes=[64, 64, 64],
        cute_mma_dag="tcgen05",
        cute_mma_dag_stages=2,
        cute_mma_dag_derived="exchange",
        cute_mma_dag_exchange="smem",
    )
    code_c = bk_c.to_code(cfg_c)
    da_addrs = re.findall(
        r"md_da\d+ = .*?Tcgen05SmemDesc\.build\((md_s0(?:\s*\+\s*\d+)?)", code_c
    )
    assert len(da_addrs) >= 2
    assert len(set(da_addrs)) == len(da_addrs), (
        f"same-batch exchange operands aliased: {da_addrs}"
    )


def test_mma_dag_tcgen05_zero_init_skip_and_wide_n_seed() -> None:
    """Single-step zero-initialized TMEM carries skip ``tcgen05_st(0.0)`` in
    favor of ``accumulate=False`` on step 0, and non-region tcgen05 seeds
    include the 256-wide N tile; multi-step K loops keep TMEM zero-seeding
    and fragment-seeded carries decline the single-loop tcgen05 renderer."""
    bf = torch.bfloat16
    q = torch.empty((16, 512, 8, 64), dtype=bf)
    # Non-K-major k keeps this test on cute_mma_dag now that K-major
    # scale_qk_bmm lowers through tcgen05 dual-AB operand_prologue.
    k = torch.empty((16, 8, 64, 512), dtype=bf).permute(0, 3, 1, 2)
    bk = helion.kernel(scale_qk_bmm, backend="cute", static_shapes=True)._bind_isolated(
        (q, k)
    )
    seeds = bk.config_spec.compiler_seed_configs
    wide = [
        s
        for s in seeds
        if s.config.get("cute_mma_dag") == "tcgen05"
        and s.config.get("block_sizes") == [128, 256, 64]
    ]
    assert wide, f"expected 256-wide N tcgen05 seed, got {seeds}"
    code_single = bk.to_code(wide[0])
    assert "tcgen05_st(" not in code_single
    assert ", False)" in code_single

    # Multi-step K loop (d=128 with bk=64 -> trip_static=2) keeps TMEM zero init.
    q2 = torch.empty((16, 512, 8, 128), dtype=bf)
    k2 = torch.empty((16, 8, 128, 512), dtype=bf).permute(0, 3, 1, 2)
    bk2 = helion.kernel(
        scale_qk_bmm, backend="cute", static_shapes=True
    )._bind_isolated((q2, k2))
    cfg2 = helion.Config(
        block_sizes=[128, 256, 64],
        cute_mma_dag="tcgen05",
        cute_mma_dag_stages=2,
    )
    code_multi = bk2.to_code(cfg2)
    assert "tcgen05_st(" in code_multi


def test_mma_dag_tcgen05_seeded_carry_routes_to_regions() -> None:
    """Carries seeded by an earlier dot's fragment (init_frag != None) route
    to the region renderer (tcgen05.regions=True) so the pre-loop dot is
    preserved rather than zero-skipped by the single-loop emitter."""
    bf = torch.bfloat16
    bk_seed = helion.kernel(
        seeded_carry_dot, backend="cute", static_shapes=True
    )._bind_isolated(
        (
            torch.empty((2, 64, 128), dtype=bf),
            torch.empty((2, 64, 128), dtype=bf),
            torch.empty((2, 1, 64, 128), dtype=bf),
            torch.empty((2, 1, 64, 128), dtype=bf),
        )
    )
    facts_seed = bk_seed.config_spec.cute_mma_dag_facts
    assert facts_seed is not None and facts_seed.tcgen05 is not None
    assert facts_seed.tcgen05.regions is True
    cfg_seed = next(
        s
        for s in bk_seed.config_spec.compiler_seed_configs
        if s.config.get("cute_mma_dag") == "tcgen05"
    )
    code_seed = bk_seed.to_code(cfg_seed)
    assert code_seed.count("tcgen05_mma(") >= 2
