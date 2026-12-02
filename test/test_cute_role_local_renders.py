"""CPU render pins for the tcgen05 role-local persistent-loop families of a
plain GEMM (the grouped families are in ``test_cute_role_local_grouped_renders``).

Each family test binds one kernel on the fake sm100 target the
DeepGEMM-selected tests use, renders one explicit ``helion.Config``, checks
the marker that proves the render reached its builder in
``helion/_compiler/cute/tcgen05/scheduler_pids.py``, and journals the whole
render in ``test_cute_role_local_renders.expected_cute`` (the refusal of a
kernel with products in two K loops, and the order of the TMEM permit
calls, journal nothing):

* F1 ``_build_role_local_while``: per-role ``StaticPersistentTileScheduler``
  (cluster_m 1 / 2, without the PDL wait) and the one-shot form.
* F2 ``_build_role_local_while_with_scheduler`` + P1
  ``_build_scheduler_warp_role_local_while``: the static scheduler warp and
  its mailbox consumers; the store-warp aux merge; the full/edge split.
* F6 ``_build_c_input_warp_role_local_while``: the C-input warp with the
  SIMT and the TMA aux producer.
* P3 ``_build_scheduler_warp_role_local_while_clc``: CLC at cluster_m 1,
  cluster_m 2 (peer broadcast) and cluster_n 2 (four peers).
"""

from __future__ import annotations

import ast
import functools
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from test.cute_population_contracts import tcgen05_mma_support

import helion
from helion import exc
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_C_ACQUIRE_PLACEMENT_FIRST_IN_LOOP,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_EDGE_K_TAIL_C_STAGES
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import matchesBackends
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_dense_tcgen05 import make_bias_residual_gelu_kernel
from helion._testing.cute_dense_tcgen05 import make_tcgen05_persistent_config
import helion.language as hl

# Renders on a CPU target: the CPU lane runs them without a GPU.
pytestmark = pytest.mark.cpu_only

if matchesBackends(["cute"]):
    pytest.importorskip("cutlass")
    pytest.importorskip("cutlass.cute")

# Family markers: the variable or call only that builder emits.
F1_TILE_SCHEDULER = (
    "tcgen05_role_local_0_tile_sched = cutlass.utils.StaticPersistentTileScheduler"
)
MAILBOX_VALID = "tcgen05_role_local_0_valid"
SCHEDULER_WARP_TILE_SCHEDULER = "tcgen05_scheduler_warp_tile_sched"
CLC_BIDX = "tcgen05_clc_bidx"
CLC_PEER_BROADCAST = "_cute_store_shared_remote_x4"
CLC_PEER_N = "tcgen05_clc_sched_peer_n"
C_INPUT_WARP_VALID = "tcgen05_c_input_warp_valid"
FULL_VALID = "_full_valid"
EDGE_VALID = "_edge_valid"
SCHEDULER_WARP_FULL_TILE = "tcgen05_scheduler_warp_full_tile"
ROLE_LOCAL_WHILE = "while tcgen05_role_local"
PDL_WAIT = "cute.arch.griddepcontrol_wait()"
STORE_WARP_AUX_PRODUCER = "tcgen05_aux_pipeline.producer_acquire"
STORE_WARP_C_STORE_EDGE = "tcgen05_c_store_edge.consumer_wait"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_matmul(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = (acc + residual[tile_m, tile_n]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_k_loop_matmuls(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two plain products in two K loops over one registered block."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    other = torch.empty((m, n), dtype=a.dtype, device=a.device)
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            second = torch.addmm(second, c[tile_m, tile_k], d[tile_k, tile_n])
        other[tile_m, tile_n] = second.to(other.dtype)
    return out, other


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _one_k_loop_matmuls(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two plain products in one K loop."""
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    other = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            second = torch.addmm(second, c[tile_m, tile_k], d[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        other[tile_m, tile_n] = second.to(other.dtype)
    return out, other


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeated_matmul(
    a: torch.Tensor, b: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    """One plain product, run again while a counter on the device asks."""
    m, k = a.shape
    _, n = b.shape
    out = torch.zeros((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        i = hl.zeros([], dtype=torch.int32)
        while i < count[0]:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = out[tile_m, tile_n] + acc.to(out.dtype)
            i = i + 1
    return out


def _tmem_permit_calls(tree: ast.AST) -> list[str]:
    """The TMEM ``allocate`` and ``relinquish_alloc_permit`` calls under
    ``tree``, in the order of the source."""
    calls = [
        (node.lineno, node.col_offset, node.func.attr)
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("allocate", "relinquish_alloc_permit")
        and "tmem_allocator" in ast.unparse(node.func.value)
    ]
    return [name for _line, _column, name in sorted(calls)]


def _gemm_args(m: int, n: int, k: int) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
    )


def _residual_gemm_args(m: int, n: int, k: int) -> tuple[torch.Tensor, ...]:
    return (*_gemm_args(m, n, k), torch.empty((m, n), dtype=torch.bfloat16))


def _config(**overrides: object) -> helion.Config:
    values: dict[str, object] = {
        "block_sizes": [128, 128, 64],
        "l2_groupings": [1],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 2,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": 2,
        "tcgen05_num_epi_warps": 4,
    }
    return helion.Config(**(values | overrides))


_SCHEDULER_WARP: dict[str, object] = {
    "tcgen05_strategy": "role_local_with_scheduler",
    "tcgen05_warp_spec_scheduler_warps": 1,
}
_TWO_CTA: dict[str, object] = {"block_sizes": [256, 256, 128], "tcgen05_cluster_m": 2}


@functools.cache
def _flat_two_k_loop_render() -> str:
    """The flat render of ``_two_k_loop_matmuls``, which two tests read."""
    args = (*_gemm_args(128, 128, 64), *_gemm_args(128, 128, 64))
    return _render(_two_k_loop_matmuls, args, _config(pid_type="flat"))


def _render(
    kernel: object, args: tuple[torch.Tensor, ...], config: helion.Config
) -> str:
    # ``args`` stays referenced here through ``to_code``: the worklist
    # alignment proofs replay the real bound tensors.
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = cpu_bind(kernel, args)
        return bound.to_code(config, output_origin_lines=False)


class RenderPins(TestCase):
    """Marker checks ahead of the journal; the grouped module shares it."""

    def _pin(self, code: str, *present: str, absent: tuple[str, ...] = ()) -> None:
        for marker in present:
            self.assertIn(marker, code)
        for marker in absent:
            self.assertNotIn(marker, code)
        self.assertExpectedJournal(code)


@onlyBackends(["cute"])
class TestRoleLocalRenders(RenderPins):
    # F1: monolithic static persistent, one StaticPersistentTileScheduler per role.
    def test_f1_static_persistent_cluster_m1(self) -> None:
        code = _render(_matmul, _gemm_args(4096, 4096, 1024), _config())
        self._pin(
            code,
            F1_TILE_SCHEDULER,
            ROLE_LOCAL_WHILE,
            PDL_WAIT,
            absent=(MAILBOX_VALID, SCHEDULER_WARP_TILE_SCHEDULER),
        )

    def test_f1_static_persistent_cluster_m2(self) -> None:
        code = _render(_matmul, _gemm_args(4096, 4096, 1024), _config(**_TWO_CTA))
        self._pin(code, F1_TILE_SCHEDULER, ROLE_LOCAL_WHILE, "(2, 1, 1)")

    def test_f1_cluster_m1_without_pdl(self) -> None:
        # ``cute_pdl`` defaults on for tcgen05 kernels; the knob off removes the
        # dependency wait from the role-local prelude.
        code = _render(_matmul, _gemm_args(4096, 4096, 1024), _config(cute_pdl=False))
        self._pin(code, F1_TILE_SCHEDULER, ROLE_LOCAL_WHILE, absent=(PDL_WAIT,))

    def test_f1_one_shot_role_scheduler(self) -> None:
        # 64 full tiles on 148 SMs: one tile per CTA, the body runs once and
        # the role-local loop is omitted.
        code = _render(_matmul, _gemm_args(1024, 1024, 512), _config())
        self._pin(
            code,
            F1_TILE_SCHEDULER,
            absent=(ROLE_LOCAL_WHILE, "advance_to_next_work"),
        )

    # F2 consumers + P1 static scheduler warp.
    def test_f2_p1_scheduler_warp_one_cta(self) -> None:
        code = _render(
            _matmul, _gemm_args(4096, 4096, 1024), _config(**_SCHEDULER_WARP)
        )
        self._pin(
            code,
            MAILBOX_VALID,
            SCHEDULER_WARP_TILE_SCHEDULER,
            absent=(F1_TILE_SCHEDULER, C_INPUT_WARP_VALID, CLC_BIDX),
        )

    def test_f2_store_warp_aux_merge(self) -> None:
        # store_warps=1 without a C-input warp and a TMA aux ring: the store
        # warp's aux producer body is injected into the epilogue role-local
        # while and the C-store drain rides the same warp.
        code = _render(
            _residual_matmul,
            _residual_gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_c_stages=4,
                tcgen05_warp_spec_c_input_warps=0,
                tcgen05_warp_spec_store_warps=1,
                tcgen05_aux_load_mode="tma",
            ),
        )
        self._pin(
            code,
            MAILBOX_VALID,
            STORE_WARP_AUX_PRODUCER,
            STORE_WARP_C_STORE_EDGE,
            absent=(C_INPUT_WARP_VALID,),
        )

    # F6: standalone C-input warp.
    def test_f6_c_input_warp_simt_aux(self) -> None:
        code = _render(
            _residual_matmul,
            _residual_gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_warp_spec_c_input_warps=1,
                tcgen05_aux_load_mode="simt",
            ),
        )
        self._pin(
            code,
            C_INPUT_WARP_VALID,
            MAILBOX_VALID,
            "tcgen05_aux_pipeline = cutlass.pipeline.PipelineAsync.create(",
        )

    def test_f6_c_input_warp_tma_aux(self) -> None:
        code = _render(
            _residual_matmul,
            _residual_gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_warp_spec_c_input_warps=1,
                tcgen05_aux_load_mode="tma",
            ),
        )
        self._pin(
            code,
            C_INPUT_WARP_VALID,
            MAILBOX_VALID,
            "tcgen05_aux_pipeline = cutlass.pipeline.PipelineTmaAsync.create(",
        )

    def test_scheduler_group_product_can_exceed_int32_on_a_small_grid(self) -> None:
        # On this 20-by-20 grid, multiplying the requested group by 20 (10
        # packed) N tiles overflows even Int64. The reached group has 20 rows.
        kernel = make_bias_residual_gelu_kernel()
        with torch.device("meta"):
            args = tuple(
                torch.empty(shape, dtype=torch.bfloat16)
                for shape in ((5000, 5000), (5000, 5000), (5000,), (5000, 5000))
            )
        with (
            cpu_render_target(
                fake_device_sm_count=148,
                smem_budget_bytes=232448,
                reduction_smem_budget_bytes=232448,
            ),
            patch_cute_mma_support(),
        ):
            bound = cpu_bind(kernel, args)
            for cluster_n in (1, 2):
                cfg = make_tcgen05_persistent_config(
                    block_sizes=[256, 256, 128],
                    l2_groupings=[2**62],
                    pid_type="persistent_interleaved",
                    num_warps=4,
                    tcgen05_cluster_m=2,
                    tcgen05_cluster_n=cluster_n,
                    tcgen05_ab_stages=2,
                    tcgen05_acc_stages=1,
                    tcgen05_c_stages=TCGEN05_TWO_CTA_EDGE_K_TAIL_C_STAGES,
                    tcgen05_l2_swizzle_size=1,
                    tcgen05_acc_wait_placement=TCGEN05_ACC_WAIT_PLACEMENT_BEFORE_SUBTILE_LOOP,
                    tcgen05_c_acquire_placement=TCGEN05_C_ACQUIRE_PLACEMENT_FIRST_IN_LOOP,
                    tcgen05_strategy="role_local_with_scheduler",
                    tcgen05_warp_spec_scheduler_warps=1,
                    tcgen05_warp_spec_c_input_warps=1,
                    indexing=["tensor_descriptor"] * bound.config_spec.indexing.length,
                )
                program = ast.parse(bound.to_code(cfg))
                decision = next(
                    line.value
                    for line in ast.walk(program)
                    if isinstance(line, ast.Assign)
                    and isinstance(line.targets[0], ast.Name)
                    and line.targets[0].id == "tcgen05_scheduler_warp_full_tile"
                )
                check = compile(ast.Expression(decision), "<scheduler-vote>", "eval")
                work = SimpleNamespace(tile_idx=[])
                scope = {
                    "_BLOCK_SIZE_0": 256,
                    "_BLOCK_SIZE_1": 256,
                    "cutlass": SimpleNamespace(Int32=np.int32, Int64=np.int64),
                    "tcgen05_scheduler_warp_work_tile": work,
                    "min": min,
                }
                with np.errstate(over="raise", divide="raise"):
                    for m in range(20):
                        for n in range(20):
                            work.tile_idx = [np.int32(2 * m), np.int32(n), np.int32(0)]
                            self.assertEqual(
                                eval(check, {"__builtins__": {}}, scope),
                                (m + 1) * 256 <= 5000 and (n + 1) * 256 <= 5000,
                            )

    def test_scheduler_and_mailbox_use_the_same_wide_pid(self) -> None:
        # The hardware cluster ID fits Int32; flattening its M/N tile can
        # still overflow. All tensors are metadata-only even at these sizes.
        cases = (
            (32768 * 256 - 1, 65538 * 256, 2, 2),
            (32768 * 256 - 1, 65538 * 256, 1, 2),
            (2**31 - 1, 512, 1, 1),
        )
        types = SimpleNamespace(Int32=np.int32, Int64=np.int64)
        for m, n, group, cluster_n in cases:
            with torch.device("meta"):
                args = _residual_gemm_args(m, n, 128)
            code = _render(
                _residual_matmul,
                args,
                _config(
                    **_SCHEDULER_WARP,
                    **_TWO_CTA,
                    tcgen05_cluster_n=cluster_n,
                    tcgen05_acc_stages=1,
                    tcgen05_warp_spec_c_input_warps=1,
                    l2_groupings=[group],
                ),
            )
            values = {
                line.targets[0].id: line.value
                for line in ast.walk(ast.parse(code))
                if isinstance(line, ast.Assign)
                and isinstance(line.targets[0], ast.Name)
                and line.targets[0].id in ("virtual_pid", SCHEDULER_WARP_FULL_TILE)
            }
            mailbox = compile(
                ast.Expression(values["virtual_pid"]), "<mailbox>", "eval"
            )
            full = compile(
                ast.Expression(values[SCHEDULER_WARP_FULL_TILE]), "<full-tile>", "eval"
            )
            if cluster_n == 2:
                probes = ((0, 65536, 2**31, True),)
            else:
                last = m // 256
                probes = ((last - 1, 0, last - 1, True), (last, 0, last, False))
            for row, col, pid, is_full in probes:
                slots = tuple(map(np.int32, (2 * row, col, 0)))
                scope = {
                    "cutlass": types,
                    "_BLOCK_SIZE_0": 256,
                    "_BLOCK_SIZE_1": 256,
                    "tcgen05_work_tile_smem": slots,
                    "tcgen05_scheduler_warp_work_tile": SimpleNamespace(tile_idx=slots),
                    "min": min,
                }
                with (
                    self.subTest(m=m, n=n, group=group, coord=slots),
                    np.errstate(over="raise", divide="raise"),
                ):
                    self.assertEqual(eval(mailbox, {"__builtins__": {}}, scope), pid)
                    self.assertEqual(eval(full, {"__builtins__": {}}, scope), is_full)

    def test_full_edge_scheduler_split(self) -> None:
        # Output edges with a TMA store for full tiles only: the scheduler warp
        # publishes the full-tile stream, a sentinel, then the edge stream; the
        # epilogue role gets one loop per phase.
        code = _render(
            _residual_matmul,
            _residual_gemm_args(5000, 5000, 512),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_acc_stages=1,
                tcgen05_warp_spec_c_input_warps=1,
            ),
        )
        self._pin(
            code,
            SCHEDULER_WARP_FULL_TILE,
            FULL_VALID,
            EDGE_VALID,
            C_INPUT_WARP_VALID,
        )

    # P3: CLC scheduler warp.
    def test_p3_clc_cluster_m1(self) -> None:
        code = _render(
            _matmul,
            _gemm_args(4096, 4096, 1024),
            _config(**_SCHEDULER_WARP, tcgen05_persistence_model="clc_persistent"),
        )
        self._pin(code, CLC_BIDX, MAILBOX_VALID, absent=(CLC_PEER_BROADCAST,))

    def test_p3_clc_cluster_m2(self) -> None:
        code = _render(
            _matmul,
            _gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_persistence_model="clc_persistent",
            ),
        )
        self._pin(code, CLC_BIDX, CLC_PEER_BROADCAST, absent=(CLC_PEER_N,))

    def test_p3_clc_cluster_n2(self) -> None:
        code = _render(
            _matmul,
            _gemm_args(4096, 4096, 1024),
            _config(
                **_SCHEDULER_WARP,
                **_TWO_CTA,
                tcgen05_cluster_n=2,
                tcgen05_persistence_model="clc_persistent",
            ),
        )
        self._pin(code, CLC_BIDX, CLC_PEER_BROADCAST, CLC_PEER_N)

    def test_products_of_two_k_loops_take_no_role_local_body(self) -> None:
        # The warp roles walk the tiles of one K loop. A second loop's
        # products asserted in codegen under a TMA store and hung on the
        # device under a direct one; both are refused by name. A flat
        # config runs both products on tcgen05.
        args = (*_gemm_args(128, 128, 64), *_gemm_args(128, 128, 64))
        for store in ({}, {"tcgen05_c_store_mode": "direct"}):
            with self.assertRaisesRegex(
                exc.BackendUnsupported, "runs the products of one K loop"
            ):
                _render(_two_k_loop_matmuls, args, _config(**store))
        code = _flat_two_k_loop_render()
        self.assertIn("nvgpu.tcgen05", code)
        self.assertEqual(code.count("cute.gemm("), 2)
        self.assertNotIn(F1_TILE_SCHEDULER, code)
        # Two products of one K loop take no tcgen05 (the loop is no MMA
        # candidate) and still compile under the persistent config; a
        # second registration from one loop is test_cute_device_state.py's.
        code = _render(_one_k_loop_matmuls, args, _config())
        self.assertNotIn("nvgpu.tcgen05", code)

    def test_tmem_allocations_after_the_permit_is_given_up(self) -> None:
        # KNOWN_GAPS.md, cute-tcgen05-allocation-after-relinquish: the plain
        # path gives up the TMEM allocation permit right after each
        # allocation. The flat products of two K loops allocate again after
        # it, and so does one product in a loop the CTA runs again.
        self.assertEqual(
            _tmem_permit_calls(ast.parse(_flat_two_k_loop_render())),
            ["allocate", "relinquish_alloc_permit"] * 2,
        )
        tree = ast.parse(
            _render(
                _repeated_matmul,
                (*_gemm_args(128, 128, 64), torch.full([1], 2, dtype=torch.int32)),
                _config(pid_type="flat"),
            )
        )
        # The device counter's loop is the render's one `while`; both calls
        # are in its body.
        (loop,) = [node for node in ast.walk(tree) if isinstance(node, ast.While)]
        self.assertEqual(
            _tmem_permit_calls(ast.Module(body=loop.body, type_ignores=[])),
            ["allocate", "relinquish_alloc_permit"],
        )
        self.assertEqual(
            _tmem_permit_calls(tree), ["allocate", "relinquish_alloc_permit"]
        )
