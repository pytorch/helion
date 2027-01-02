"""The gluon backend on CPU: its analyses as plain functions (the ring's
register budgets, tensor-memory ledger, waits and paced fills, the layout
semantic's operand copies, the pipeliner's load arguments, the native kernels'
compile options and the names its ``tl`` resolves), and whole kernels'
generated Gluon source (``gluon_cpu_codegen``)."""

from __future__ import annotations

import ast
import contextlib
import functools
import io
import itertools
import os
from pathlib import Path
import re
from types import MethodType
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
import unittest
from unittest import mock
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache
import torch.distributed as dist

import helion
from helion._compat import gluon_api_available
from helion._testing import TestCase
from helion._testing import skipIfRefEager
from helion._testing.distributed_kernels import TAGGED_RING
from helion._testing.distributed_kernels import fake_group as fake_group
from helion._testing.distributed_kernels import remote_views
from helion._testing.distributed_kernels import scatter_ring_kernel
from helion._testing.distributed_kernels import tagged_ring_exchange_kernel
from helion._testing.gluon_kernels import chained_state
from helion._testing.gluon_kernels import chunked_gathered_attention
from helion._testing.gluon_kernels import crossed_parts
from helion._testing.gluon_kernels import decayed_state
from helion._testing.gluon_kernels import dot_mm
from helion._testing.gluon_kernels import filled_mm_then_paired_attention
from helion._testing.gluon_kernels import gated_state
from helion._testing.gluon_kernels import gated_state_total
from helion._testing.gluon_kernels import gated_wy_beside_scaled_vx
from helion._testing.gluon_kernels import gated_wy_then_scaled_vx
from helion._testing.gluon_kernels import gather_wrapping_columns
from helion._testing.gluon_kernels import gathered_attention
from helion._testing.gluon_kernels import live_mm_scale_mm
from helion._testing.gluon_kernels import mm_then_mm
from helion._testing.gluon_kernels import mm_then_scaled_mm
from helion._testing.gluon_kernels import nvfp4_mm
from helion._testing.gluon_kernels import paged_logits
from helion._testing.gluon_kernels import paired_attention
from helion._testing.gluon_kernels import running_max_dots
from helion._testing.gluon_kernels import scale_then_chunked_wx
from helion._testing.gluon_kernels import scale_then_nested_wx
from helion._testing.gluon_kernels import scale_then_two_wx
from helion._testing.gluon_kernels import scale_then_wx
from helion._testing.gluon_kernels import scale_then_wx_and_f16_vx
from helion._testing.gluon_kernels import scale_then_wx_and_nvfp4
from helion._testing.gluon_kernels import scaled_keys_running_max
from helion._testing.gluon_kernels import scaled_panel_mm
from helion._testing.gluon_kernels import scaled_state
from helion._testing.gluon_kernels import split_k_gemv
from helion._testing.gluon_kernels import split_k_halves
from helion._testing.gluon_kernels import split_k_mm
from helion._testing.gluon_kernels import split_k_parts
from helion._testing.gluon_kernels import stacked_page_runs
from helion._testing.gluon_kernels import stacked_page_scores
from helion._testing.gluon_kernels import step_scaled_mm
from helion._testing.gluon_kernels import summed_mm_then_ranged_attention
from helion._testing.gluon_kernels import wide_mm_then_paired_attention
from helion._testing.gluon_kernels import wide_mm_then_ranged_attention
from helion._testing.gluon_kernels import wx_then_scaled_vx
from helion._testing.triton_codegen import GLUON_RING_CONFIG as _RING
from helion._testing.triton_codegen import body_issued_dots
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import gluon_cpu_codegen
from helion._testing.triton_codegen import gluon_tail_ring_config
import helion.language as hl
from helion.runtime.settings import _get_backend

if _get_backend() != "triton" or not gluon_api_available():
    raise unittest.SkipTest(
        "the gluon backend's units run in the triton lane on Triton >= 3.8"
    )

from helion._compiler import cross_loop_dsmem
from helion._compiler import loop_dependency_checker
from helion._compiler.cross_loop_codegen import _allocation
from helion._compiler.cross_loop_codegen import _argument_allocations
from helion._compiler.cross_loop_timeline import PART_NAMES
from helion._compiler.device_function import SyncRole
from helion._compiler.triton import gluon_layout
from helion._compiler.triton import gluon_ops
from helion._compiler.triton import gluon_pipeline
from helion._compiler.triton import gluon_ring
from helion._compiler.triton.backend import GluonBackend
from helion._compiler.triton.gluon_ops import tl_namespace
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import DsmemSlabFacts

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(static_shapes=True, backend="gluon")
def _keys_against_two_queries(
    k: torch.Tensor, qa: torch.Tensor, qb: torch.Tensor
) -> torch.Tensor:
    """Each step's keys read by two dots fresh at each step (one TMA load, two
    readers: a shared slot), their products summed over the steps."""
    batches, steps, n, d = k.size()
    m = qa.size(1)
    out = torch.empty([batches, m, n], dtype=torch.float32, device=k.device)
    for tile_b in hl.tile(batches, block_size=1):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for tile_s in hl.tile(steps, block_size=1):
            keys = k[tile_b.begin, tile_s.begin, :, :]
            a = hl.dot(qa[tile_b.begin, :, :], keys.T, out_dtype=torch.float32)
            b = hl.dot(qb[tile_b.begin, :, :], keys.T, out_dtype=torch.float32)
            acc = acc + a * b
        out[tile_b.begin, :, :] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _scale_then_wtx(x: torch.Tensor, wt: torch.Tensor) -> torch.Tensor:
    """``scale_then_wx`` with the weight stored transposed ([k, n])."""
    m, k = x.size()
    n = wt.size(1)
    y = torch.empty_like(x)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(wt[tile_k, tile_n].T, y[tile_m, tile_k].T, acc=acc)
        out[tile_n, tile_m] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _scale_then_selected_wx(
    x: torch.Tensor, w: torch.Tensor, sel: torch.Tensor
) -> torch.Tensor:
    """``scale_then_wx`` with the weight one of a stack, picked by an index the
    first root writes (as a MoE's expert id)."""
    m, k = x.size()
    n = w.size(1)
    y = torch.empty_like(x)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
        sel[0] = 1
    for tile_n, tile_m in hl.tile([n, m]):
        e = sel[0]
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w[e, tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out[tile_n, tile_m] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _scale_then_guarded_wx(
    x: torch.Tensor, w: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """``scale_then_wx`` with each task's product behind a loaded bound (a
    worker's first task waits for the first root as a whole, ahead of the
    bound)."""
    m, k = x.size()
    n = w.size(0)
    y = torch.empty_like(x)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        if tile_n.begin < rows[0]:
            acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = hl.dot(w[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
            out[tile_n, tile_m] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _w1x_then_w3x(
    x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``scale_then_wx`` with a second weight's K loop after the first's, in
    the same task (tiles of one shape)."""
    m, k = x.size()
    n = w1.size(0)
    y = torch.empty_like(x)
    out1 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    out3 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w1[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out1[tile_n, tile_m] = acc
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w3[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out3[tile_n, tile_m] = acc
    return out1, out3


@helion.kernel(static_shapes=True, backend="gluon")
def _w13x(
    x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two weights of one shape read in one K loop (a gate/up pair)."""
    m, k = x.size()
    n = w1.size(0)
    out1 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    out3 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc3 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc1 = hl.dot(w1[tile_n, tile_k], x[tile_m, tile_k].T, acc=acc1)
            acc3 = hl.dot(w3[tile_n, tile_k], x[tile_m, tile_k].T, acc=acc3)
        out1[tile_n, tile_m] = acc1
        out3[tile_n, tile_m] = acc3
    return out1, out3


@helion.kernel(static_shapes=True, backend="gluon")
def _resident_and_step(
    x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A K loop's resident accumulator beside a dot of the same shape fresh at
    each step (stored per step): the two accumulators are live together."""
    m, k = x.size()
    n = w1.size(0)
    out1 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    side = torch.empty([k // 64, n, m], dtype=torch.float32, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=64):
            s = hl.dot(w3[tile_n, tile_k], x[tile_m, tile_k].T, out_dtype=torch.float32)
            side[tile_k.id, tile_n, tile_m] = s
            acc1 = hl.dot(w1[tile_n, tile_k], x[tile_m, tile_k].T, acc=acc1)
        out1[tile_n, tile_m] = acc1
    return out1, side


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _scaled_q_attention(
    x: torch.Tensor, w: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``wide_mm_then_paired_attention`` on queries a root before scales: the
    attention root waits on that one (a megakernel, which a timeline stamps)."""
    m, kk = x.size()
    n = w.size(0)
    rows, d = q.size()
    y = torch.empty([n, m], dtype=torch.float32, device=x.device)
    q2 = torch.empty_like(q)
    out = torch.empty([rows, d], dtype=torch.float32, device=q.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = hl.dot(w[tile_n, tile_k], x[tile_m, tile_k].T, acc=acc)
        y[tile_n, tile_m] = acc
    for tile_q in hl.tile(rows, block_size=64):
        q2[tile_q, :] = q[tile_q, :] * 2
    for tile_r in hl.tile(rows, block_size=64):
        q_tile = q2[tile_r, :]
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        o = hl.zeros([tile_r, d], dtype=torch.float32)
        for pair in hl.grid(k.size(0)):
            s_a = hl.dot(q_tile, k[pair, 0, :, :].T, out_dtype=torch.float32)
            s_b = hl.dot(q_tile, k[pair, 1, :, :].T, out_dtype=torch.float32)
            new_max = torch.maximum(
                run_max, torch.maximum(torch.amax(s_a, dim=1), torch.amax(s_b, dim=1))
            )
            correction = torch.exp2(run_max - new_max)
            p_a = torch.exp2(s_a - new_max[:, None])
            p_b = torch.exp2(s_b - new_max[:, None])
            o = hl.dot(
                p_a.to(q.dtype),
                v[pair, 0, :, :],
                acc=o * correction[:, None],
                out_dtype=torch.float32,
            )
            o = hl.dot(
                p_b.to(q.dtype), v[pair, 1, :, :], acc=o, out_dtype=torch.float32
            )
            run_sum = (
                run_sum * correction + torch.sum(p_a, dim=1) + torch.sum(p_b, dim=1)
            )
            run_max = new_max
        out[tile_r, :] = o / run_sum[:, None]
    return y, out


@helion.kernel(static_shapes=True, backend="gluon")
def _two_pairs(x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor) -> torch.Tensor:
    """A task with two K loops, one after the other, each reading two weights
    of one shape (two same-shape dots each)."""
    m, k = x.size()
    n = w1.size(0)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        a1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        a3 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a1 = hl.dot(w1[tile_n, tile_k], x[tile_m, tile_k].T, acc=a1)
            a3 = hl.dot(w3[tile_n, tile_k], x[tile_m, tile_k].T, acc=a3)
        b1 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        b3 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            b1 = hl.dot(w3[tile_n, tile_k], x[tile_m, tile_k].T, acc=b1)
            b3 = hl.dot(w1[tile_n, tile_k], x[tile_m, tile_k].T, acc=b3)
        out[tile_n, tile_m] = a1 + a3 - b1 * b3
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def scale_prefetch_wx(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    y = torch.empty_like(x)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    hl.prefetch_code()
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out[tile_n, tile_m] = acc
    return out


def _compile_gluon_fill(
    kernel: helion.Kernel, args: tuple[object, ...], path: Path
) -> str:
    if not compiles_for_nvidia():
        pytest.skip("offline Gluon compilation needs the NVIDIA backend and ptxas")
    with gluon_cpu_codegen():
        bound = kernel.bind(args)
        code = bound.to_code(bound.config_spec.default_config())
        ir, _ = compile_ttgir(code, args, path)
    return ir


@skipIfRefEager("compiles Gluon offline")
@pytest.mark.parametrize("fill", [0, 1.75])
@pytest.mark.parametrize("dtype", [torch.int16, torch.int32])
def test_filled_integer_indices_take_their_users_layout(
    tmp_path: Path, fill: float, dtype: torch.dtype
) -> None:
    @helion.kernel(static_shapes=True, backend="gluon")
    def update(x: torch.Tensor, value: hl.constexpr, dt: hl.constexpr) -> torch.Tensor:
        out = torch.empty(x.size(0), dtype=torch.int32, device=x.device)
        for row in hl.grid(x.size(0)):
            i = hl.full([2, 1], value, dtype=dt).int()
            old = hl.atomic_add(x, [row, i, i], 1)
            out[row] = old.sum(0).sum(0)
        return out

    args = (torch.zeros(4, 2, 2, dtype=torch.int32), fill, dtype)
    ir = _compile_gluon_fill(update, args, tmp_path / "index.py")
    assert "tt.atomic_rmw" in ir
    # Both indices truncate to one for 1.75, giving row offset 2 * 1 + 1.
    assert ("arith.constant 3 : i32" in ir) == (fill == 1.75)


@skipIfRefEager("compiles Gluon offline")
def test_gluon_integer_fill_conversions(tmp_path: Path) -> None:
    @helion.kernel(static_shapes=True, backend="gluon")
    def fill(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        big = torch.empty_like(x, dtype=torch.int64)
        flag = torch.empty_like(x, dtype=torch.bool)
        runtime = torch.empty_like(x, dtype=torch.int32)
        for tile in hl.tile(x.size(0), block_size=16):
            big[tile] = hl.full([tile], 2**54 + 1, dtype=torch.int64)
            flag[tile] = hl.full([tile], 0.25, dtype=torch.bool)
            runtime[tile] = hl.full([tile], x[0], dtype=torch.int32)
        return big, flag, runtime

    ir = _compile_gluon_fill(fill, (torch.ones(16),), tmp_path / "fill.py")
    assert f"arith.constant dense<{2**54 + 1}> : tensor<16xi64" in ir
    # A nonzero fraction is true, stored as a byte.
    assert "arith.constant dense<1> : tensor<16xi8" in ir
    assert "arith.fptosi" in ir


@skipIfRefEager("compiles Gluon offline")
@pytest.mark.parametrize("check", [False, True])
def test_gluon_helper_after_a_shadowing_snippet(tmp_path: Path, check: bool) -> None:
    @helion.kernel(static_shapes=True, backend="gluon", fast_math=False)
    def reduce_rows(x):
        out = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
        for t in hl.tile(x.size(0)):
            v = hl.inline_triton(
                "helion_triton_helpers = {0}\nhelion_triton_helpers",
                args=(x[t, :],),
                output_like=x[t, :],
            )
            out[t] = torch.amax(v, dim=1) + torch.amin(v, dim=1)
        return out

    @helion.kernel(static_shapes=True, backend="gluon")
    def scale(x):
        out = torch.empty_like(x)
        for t in hl.tile(x.size(0), block_size=128):
            v = hl.inline_triton(
                "helion_triton_helpers = {0}\nhelion_triton_helpers",
                args=(x[t],),
                output_like=x[t],
            )
            out[t] = torch.add(v, x[t], alpha=t.begin)
        return out

    x = torch.ones(256, dtype=torch.int8) if check else torch.ones(32, 128)
    ir = _compile_gluon_fill(
        scale if check else reduce_rows, (x,), tmp_path / "helpers.py"
    )
    assert ("tt.assert" if check else "tt.reduce") in ir


@skipIfRefEager("compiles Gluon offline")
@pytest.mark.parametrize("snippet", [False, True])
def test_gluon_scalar_integer_fill_keeps_the_previous_iteration(
    tmp_path: Path, snippet: bool
) -> None:
    @helion.kernel(static_shapes=True, backend="gluon")
    def previous(x: torch.Tensor, with_snippet: hl.constexpr) -> torch.Tensor:
        out = torch.empty_like(x)
        for row in hl.grid(x.size(0)):
            a = x[row]
            if with_snippet:
                # A local can take the name of the usual JIT helper module.
                a = hl.inline_triton(
                    "helion_triton_helpers = {0}\nhelion_triton_helpers",
                    args=(a,),
                    output_like=a,
                )
            last = hl.full([], a, dtype=torch.int32)
            for _ in range(3):
                last = a
                a = a + 1
            out[row] = last
        return out

    args = (torch.arange(4, dtype=torch.int32), snippet)
    ir = _compile_gluon_fill(previous, args, tmp_path / "previous.py")
    # If the fill returns a's handle, Triton omits last from the carries
    # and the entire loop disappears, storing x[row] instead of x[row] + 2.
    assert re.search(r"scf\.for .* -> \(i32, i32\)", ir)


class TestMovedCodePrefetch(TestCase):
    @skipIfRefEager("inspects generated code")
    def test_ring_source_imports_the_module_of_the_hook_it_compiles_under(
        self,
    ) -> None:
        # The ring moves the code prefetch into its MMA partition as inline
        # assembly that calls a function only the compiler hook of
        # ``prefetch_code`` defines. A process that loads the source without
        # rendering it (a benchmark worker, a saved source) gets the hook
        # from the source's own import.
        imported = (
            "from helion.runtime.triton import prefetch_code as helion_prefetch_code"
        )
        bf16 = torch.bfloat16
        args = (torch.empty(64, 1024, dtype=bf16), torch.empty(1024, 1024, dtype=bf16))
        with gluon_cpu_codegen():
            bound = scale_prefetch_wx.bind(args)
            code = bound.to_triton_code(helion.Config(**gluon_tail_ring_config(bound)))
            plain = scale_then_wx.bind(args)
            without = plain.to_triton_code(
                helion.Config(**gluon_tail_ring_config(plain))
            )
        self.assertIn("call.uni helion_prefetch_code_fn_", code)
        self.assertNotIn("helion_prefetch_code.prefetch_code(", code)
        self.assertEqual(code.splitlines().count(imported), 1)
        # A ring without a code prefetch compiles without the hook.
        self.assertNotIn("prefetch_code", without)


class TestDependencyFreeExport(TestCase):
    @skipIfRefEager("generates code")
    def test_export_without_helion_is_refused(self) -> None:
        # Triton's dependency-free module drops Helion's imports, which a
        # Gluon source traces through: refused before any code is
        # generated, where it used to give a module that does not load.
        args = (
            torch.empty(256, 256, dtype=torch.bfloat16),
            torch.empty(256, 256, dtype=torch.bfloat16),
        )
        with gluon_cpu_codegen():
            bound = dot_mm.bind(args)
            config = bound.config_spec.default_config()
            with (
                patch("helion.runtime.kernel.generate_ast") as generate_ast,
                self.assertRaisesRegex(
                    NotImplementedError, "'gluon' backend does not support"
                ),
            ):
                bound.to_code(
                    config, options=helion.OutputCodeOptions(allow_helion_deps=False)
                )
            generate_ast.assert_not_called()
            self.assertIn("_helion_gluon", bound.to_code(config))


class TestAccumulatorRings(TestCase):
    @skipIfRefEager("inspects generated code")
    def test_ring_helper_does_not_replace_a_kernel_named_ring(self) -> None:
        args = (
            torch.empty(64, 1024, dtype=torch.bfloat16),
            torch.empty(1024, 1024, dtype=torch.bfloat16),
        )
        with gluon_cpu_codegen():
            bound = scale_then_wx._bind_isolated(args)
            assert bound.host_function is not None
            with (
                patch.object(bound.host_function.definition, "name", "ring"),
                patch.object(bound.kernel, "name", "ring"),
            ):
                code = bound.to_code(helion.Config(**gluon_tail_ring_config(bound)))
        self.assertIn("def _helion_ring(", code)
        self.assertIn("_launcher(_helion_ring,", code)
        self.assertIn("gluon_ring as _helion_ring_helper", code)
        self.assertIn("_helion_ring_helper.ring_descriptor(", code)
        self.assertIn("_helion_ring_helper.ring_acquire(", code)
        self.assertNotIn("_helion_ring.", code)

    @skipIfRefEager("inspects the ring producer's generated coordinates")
    def test_nested_k_tile_keeps_its_ring(self) -> None:
        x = torch.empty(64, 1024, dtype=torch.bfloat16)
        y = torch.empty(1024, 64, dtype=torch.bfloat16)
        config = helion.Config(**_RING, block_sizes=[32, 32, 64])
        with gluon_cpu_codegen():
            for offset, sites in ((0, 2), (64, 2), (1, 0), (-8, 0)):
                with self.subTest(offset=offset):
                    code = split_k_mm.bind((x, y, offset)).to_triton_code(config)
                    self.assertEqual(code.count("ring_put("), sites)

    @skipIfRefEager("inspects the ring producer's generated coordinates")
    def test_ring_descriptor_coordinates(self) -> None:
        @helion.kernel(static_shapes=True, backend="gluon")
        def mm(
            x: torch.Tensor, w: torch.Tensor, rows: torch.Tensor, shift: hl.constexpr
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for row, col in hl.tile(x.shape, block_size=[128, 128]):
                start = rows[row.id] * 128
                acc = hl.zeros([row, col], dtype=torch.float32)
                for k in hl.tile(128, block_size=64):
                    acc = hl.dot(
                        x[start + hl.arange(128), k.index + shift], w[k, col], acc=acc
                    )
                out[row, col] = acc
            return out

        x = torch.empty(256, 256, dtype=torch.float16)
        rows = torch.empty(2, dtype=torch.int64)
        config = helion.Config(**_RING, num_warps=4)
        with gluon_cpu_codegen():
            aligned, shifted = (
                mm.bind((x, torch.empty_like(x), rows, shift)).to_triton_code(config)
                for shift in (0, 1)
            )
        # Aligned rows stage. An out-of-range row becomes a true OOB coordinate
        # before int32 narrowing, including a negative or much wider row id.
        self.assertRegex(
            aligned,
            r"ring_put\(.*x_ring_desc, \(tl.cast\(tl.where\(box_live\w*, \w+, 256\)",
        )
        self.assertNotIn("x_ring_desc", shifted)
        # Both K tiles fit in the 256-row weight; the guarded X load does not
        # disqualify the independent, aligned W subrange from staging.
        self.assertIn("w_ring_desc", shifted)
        self.assertIn("% 8 == 0", shifted)
        self.assertIn("tl.load(x +", shifted)

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_a_dot_takes_a_ring_without_a_live_accumulator(self) -> None:
        """Two K loops of a task, one after the other, with two same-shape dots
        each, when tensor memory holds only two rings: the rings merge into one
        (``_acc_plan``), each loop's second dot, live with its first, claiming
        the tile after the first's."""
        x = torch.empty([256, 1024], dtype=torch.bfloat16)
        w1 = torch.empty([256, 1024], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            code = _two_pairs.bind((x, w1, torch.empty_like(w1))).to_triton_code(
                helion.Config(
                    **_RING,
                    # Two 128x128 accumulator rings take all 512 columns.
                    block_sizes=[128, 128, 64, 64],
                    range_warp_specializes=[True, None, None],
                )
            )
        self.assertIn("warp_specialize", code)
        self.assertEqual(code.count("= _helion_gluon.acc_buffers(128, 128, 2)"), 1)
        claims = re.findall(r"acc_claim\(_helion_acc0, \w+, ([^)]*)\)", code)
        tile = "_helion_acc_tile0"
        self.assertEqual(claims, [tile, f"{tile} + 1", tile, f"{tile} + 1"])

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_dots_of_one_loop_share_no_accumulator_ring(self) -> None:
        """Two dots of one K loop whose accumulator rings tensor memory cannot
        both hold take the two tiles of one merged ring in turn (both
        accumulators are live through the loop)."""
        x = torch.empty([256, 1024], dtype=torch.bfloat16)
        w1 = torch.empty([256, 1024], dtype=torch.bfloat16)
        config = helion.Config(
            **_RING,
            # A 128x256 accumulator ring takes all 512 columns.
            block_sizes=[128, 256, 64],
            range_warp_specializes=[True, None],
        )
        with gluon_cpu_codegen():
            bound = _w13x.bind((x, w1, torch.empty_like(w1)))
            with self.assertLogs("helion._compiler.triton.gluon_ring", "INFO") as logs:
                code = bound.to_triton_code(config)
        self.assertIn("accumulator rings merged per row class", "\n".join(logs.output))
        self.assertEqual(code.count("= _helion_gluon.acc_buffers(128, 256, 2)"), 1)
        self.assertIn(
            "acc_claim(_helion_acc0, _helion_acc_empty0, _helion_acc_tile0 + 1)", code
        )

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_a_step_dot_live_in_a_resident_loop(self) -> None:
        """A per-step dot inside the loop of a resident accumulator of its
        shape, when tensor memory holds one of their rings: the two are live
        together, so they take no turns on a merged ring.  The per-step dot
        moves to the body, whose tensor memory with the resident ring's still
        overfills: the ring falls back."""
        x = torch.empty([256, 1024], dtype=torch.bfloat16)
        w = torch.empty([256, 1024], dtype=torch.bfloat16)
        config = {
            **_RING,
            "block_sizes": [128, 256],
            "range_warp_specializes": [True, None],
        }
        with gluon_cpu_codegen():
            bound = _resident_and_step.bind((x, w, torch.empty_like(w)))
            with self.assertLogs("helion._compiler.triton.gluon_ring", "INFO") as logs:
                code = bound.to_triton_code(helion.Config(**config))
        self.assertIn("gluon ring disabled", "\n".join(logs.output))
        self.assertNotIn("acc_claim(", code)

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_single_task_root_takes_one_accumulator(self) -> None:
        """A ring one dot fills, in the K loop of a root whose tasks the
        workers each run at most one of a launch (one static wave: 148 tasks on
        148 SMs), takes one accumulator: depth past a worker's fills buys no
        overlap.  With a task more, a worker runs two: the ring keeps two
        accumulators; so does a K loop inside another loop of its task (filled
        once per outer step)."""
        x = torch.empty([32, 1024], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            w = torch.empty([256, 1024], dtype=torch.bfloat16)
            nested = scale_then_nested_wx.bind((x, w, torch.empty_like(w)))
            code = nested.to_triton_code(
                helion.Config(**gluon_tail_ring_config(nested, task_loop=1))
            )
            self.assertEqual(
                re.findall(r"acc_buffers\(([^)]*)\)", code),
                ["128, 32, 1", "128, 32, 2"],
            )
            for tasks, depth in ((148, 1), (149, 2)):
                with self.subTest(tasks=tasks):
                    w = torch.empty([tasks * 128, 1024], dtype=torch.bfloat16)
                    bound = scale_then_wx.bind((x, w))
                    code = bound.to_triton_code(
                        helion.Config(**gluon_tail_ring_config(bound))
                    )
                    self.assertEqual(
                        re.findall(r"acc_buffers\(([^)]*)\)", code),
                        [f"128, 32, {depth}"],
                    )

    def test_tensor_memory_live_at_once(self) -> None:
        """Tensor memory the dots allocate in their roots' code takes columns
        only while live, as Triton's allocator gives them: the tails get what
        the accumulator rings, the block-scale buffers and the most allocations
        live at once leave."""
        Nested = gluon_ring._Nested
        d1, d2, d3, d4, d5, d6, d7 = (object() for _ in range(7))
        ring = SimpleNamespace(
            acc_rings={((128, 64), 1): 0},  # 2 x 64 columns
            nested=[
                # Root 1 (graph 10): an accumulator around its loop (graph 11).
                Nested((128, 128), d1, (11, 10), 11),
                # Root 2 (graph 20): a dot's accumulator and block scales.
                Nested((128, 64), d2, (20,), None),
                Nested((128, 64), d2, (20,), None),
            ],
            scale_slots={},
            scale_buffers=0,
            _carry_tiles=[],
            carried={},
            _tmem_share=lambda: 512,
            _acc_depth=lambda key: gluon_ring._ACC_DEPTH,
        )
        tmem_left = gluon_ring.RingLowering._tmem_left
        # Roots run one after another: root 1's 128 or root 2's 64 + 64.
        self.assertEqual(tmem_left(ring), 512 - 128 - 128)
        # A ring of one accumulator (``_acc_depth``) takes its columns once.
        ring._acc_depth = lambda key: 1
        self.assertEqual(tmem_left(ring), 512 - 64 - 128)
        ring._acc_depth = lambda key: gluon_ring._ACC_DEPTH
        # Root 3 (graph 30): three dots one after another (none around a loop)
        # are never live together: 64 columns, not 96.
        ring.nested += [
            Nested((128, 16), d3, (30,), None),
            Nested((128, 16), d4, (30,), None),
            Nested((512, 16), d5, (30,), None),
        ]
        self.assertEqual(tmem_left(ring), 512 - 128 - 128)
        # An accumulator around root 3's loop (graph 31) is live with a dot's
        # in that loop (and with nothing outside it): 160 + 64.
        ring.nested += [
            Nested((128, 160), d6, (31, 30), 31),
            Nested((128, 64), d7, (31, 30), None),
        ]
        self.assertEqual(tmem_left(ring), 512 - 128 - 224)
        # The MMA partition's (block scales without buffers) are live beside the
        # body's whatever runs where: its 32 more.
        ring.nested.append(Nested((128, 32), d1, (11, 10), None, mma=True))
        self.assertEqual(tmem_left(ring), 512 - 128 - 256)
        # A channel's block-scale buffers live for the whole kernel,
        # ``scale_buffers`` each: a [128, 16] buffer of 8-bit scales takes 16
        # columns, a [32, 32] one 16 too.
        e4m3 = torch.float8_e4m3fn
        ring.scale_slots = {
            (True, 0, e4m3, 2048): gluon_ring._ScaleSlots(
                "_helion_scales0", 128, 16, "S"
            ),
            (True, 1, e4m3, 2048): gluon_ring._ScaleSlots(
                "_helion_scales1", 32, 32, "S"
            ),
        }
        ring.scale_buffers = 4
        self.assertEqual(tmem_left(ring), 512 - 128 - 128 - 256)
        # Two CTAs a SM: each has half.
        ring._tmem_share = lambda: 256
        self.assertEqual(tmem_left(ring), 256 - 128 - 128 - 256)
        # A 64-row allocation takes half the lanes (row offset 0 or 16), first
        # fit: one beside a 64-row one, or in the half a 128-row one left.
        columns = gluon_ring._tmem_columns
        self.assertEqual(columns([(64, 16), (64, 64)]), 64)
        self.assertEqual(columns([(64, 32), (128, 32), (64, 16)]), 64)


@helion.kernel(static_shapes=True, backend="gluon")
def _split_k_parts_variant(
    x: torch.Tensor,
    w4: torch.Tensor,
    part: torch.Tensor,
    each_step: hl.constexpr,
    masked: hl.constexpr,
) -> torch.Tensor:
    """``split_k_parts`` storing its parts at every K step (``each_step``) or
    under an extra mask (``masked``); with neither, ``split_k_parts``."""
    t, k = x.size()
    blocks, steps, rows, block_k = w4.size()
    splits = part.size(0)
    out = torch.empty([t, blocks * rows], dtype=torch.float32, device=x.device)
    out3 = out.view(t, blocks, rows)
    part4 = part.view(splits, t, blocks, rows)
    x3 = x.view(t, steps, block_k)
    k_len = k // splits
    for tile_s, tile_b in hl.tile([splits, blocks], block_size=[1, 1]):
        acc = hl.zeros([rows, t], dtype=torch.float32)
        for tile_k in hl.tile(k_len, block_size=block_k):
            kb = (tile_s.begin * k_len + tile_k.begin) // block_k
            w_k = hl.load(
                w4,
                [
                    tile_b.id + hl.zeros([], dtype=torch.int32),
                    kb + hl.zeros([], dtype=torch.int32),
                    slice(None),
                    slice(None),
                ],
            )
            acc = hl.dot(w_k, x3[:, kb, :].permute(1, 0), acc=acc)
            if each_step:
                part4[tile_s.begin, :, tile_b.begin, :] = acc.permute(1, 0)
        if masked:
            hl.store(
                part4,
                [tile_s.begin, slice(None), tile_b.begin, slice(None)],
                acc.permute(1, 0),
                extra_mask=hl.zeros([t, rows], dtype=torch.int32) == 0,
            )
        elif not each_step:
            part4[tile_s.begin, :, tile_b.begin, :] = acc.permute(1, 0)
    for tile_c in hl.tile(blocks, block_size=1):
        out3[:, tile_c.begin, :] = torch.sum(part4[:, :, tile_c.begin, :], dim=0)
    return out


@helion.kernel(static_shapes=False, backend="gluon")
def _split_k_parts_dynamic(
    x: torch.Tensor, w4: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    """``split_k_parts`` with dynamic shapes, its sizes specialized (the
    static pipeline's fixed task capacity) and its strides not."""
    t, k = hl.specialize(x.size(0)), hl.specialize(x.size(1))
    blocks, steps = hl.specialize(w4.size(0)), hl.specialize(w4.size(1))
    rows, block_k = hl.specialize(w4.size(2)), hl.specialize(w4.size(3))
    splits = hl.specialize(part.size(0))
    out = torch.empty([t, blocks * rows], dtype=torch.float32, device=x.device)
    out3 = out.view(t, blocks, rows)
    part4 = part.view(splits, t, blocks, rows)
    x3 = x.view(t, steps, block_k)
    k_len = k // splits
    for tile_s, tile_b in hl.tile([splits, blocks], block_size=[1, 1]):
        acc = hl.zeros([rows, t], dtype=torch.float32)
        for tile_k in hl.tile(k_len, block_size=block_k):
            kb = (tile_s.begin * k_len + tile_k.begin) // block_k
            w_k = hl.load(
                w4,
                [
                    tile_b.id + hl.zeros([], dtype=torch.int32),
                    kb + hl.zeros([], dtype=torch.int32),
                    slice(None),
                    slice(None),
                ],
            )
            acc = hl.dot(w_k, x3[:, kb, :].permute(1, 0), acc=acc)
        part4[tile_s.begin, :, tile_b.begin, :] = acc.permute(1, 0)
    for tile_c in hl.tile(blocks, block_size=1):
        out3[:, tile_c.begin, :] = torch.sum(part4[:, :, tile_c.begin, :], dim=0)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _two_split_k_pairs(
    x: torch.Tensor, w4: torch.Tensor, part: torch.Tensor, part2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two ``split_k_parts`` pairs, of ``part.size(0)`` and
    ``part2.size(0)`` splits."""
    t, k = x.size()
    blocks, steps, rows, block_k = w4.size()
    out = torch.empty([t, blocks * rows], dtype=torch.float32, device=x.device)
    out2 = torch.empty([t, blocks * rows], dtype=torch.float32, device=x.device)
    splits, splits2 = part.size(0), part2.size(0)
    out3, out23 = out.view(t, blocks, rows), out2.view(t, blocks, rows)
    part4 = part.view(splits, t, blocks, rows)
    part24 = part2.view(splits2, t, blocks, rows)
    x3 = x.view(t, steps, block_k)
    k_len, k_len2 = k // splits, k // splits2
    for tile_s, tile_b in hl.tile([splits, blocks], block_size=[1, 1]):
        acc = hl.zeros([rows, t], dtype=torch.float32)
        for tile_k in hl.tile(k_len, block_size=block_k):
            kb = (tile_s.begin * k_len + tile_k.begin) // block_k
            w_k = hl.load(
                w4,
                [
                    tile_b.id + hl.zeros([], dtype=torch.int32),
                    kb + hl.zeros([], dtype=torch.int32),
                    slice(None),
                    slice(None),
                ],
            )
            acc = hl.dot(w_k, x3[:, kb, :].permute(1, 0), acc=acc)
        part4[tile_s.begin, :, tile_b.begin, :] = acc.permute(1, 0)
    for tile_c in hl.tile(blocks, block_size=1):
        out3[:, tile_c.begin, :] = torch.sum(part4[:, :, tile_c.begin, :], dim=0)
    for tile_s, tile_b in hl.tile([splits2, blocks], block_size=[1, 1]):
        acc = hl.zeros([rows, t], dtype=torch.float32)
        for tile_k in hl.tile(k_len2, block_size=block_k):
            kb = (tile_s.begin * k_len2 + tile_k.begin) // block_k
            w_k = hl.load(
                w4,
                [
                    tile_b.id + hl.zeros([], dtype=torch.int32),
                    kb + hl.zeros([], dtype=torch.int32),
                    slice(None),
                    slice(None),
                ],
            )
            acc = hl.dot(w_k, x3[:, kb, :].permute(1, 0), acc=acc)
        part24[tile_s.begin, :, tile_b.begin, :] = acc.permute(1, 0)
    for tile_c in hl.tile(blocks, block_size=1):
        out23[:, tile_c.begin, :] = torch.sum(part24[:, :, tile_c.begin, :], dim=0)
    return out, out2


@helion.kernel(static_shapes=True, backend="gluon")
def _scaled_gather_variant(
    x: torch.Tensor,
    weight: torch.Tensor,
    rows_in: torch.Tensor,
    table: torch.Tensor,
    sums: torch.Tensor,
    partial: torch.Tensor,
    gathered: torch.Tensor,
    variant: hl.constexpr,
) -> torch.Tensor:
    """``scaled_gather_rms_norm`` breaking a rule of the table's replicated
    slab, by ``variant``: the table root stores a row sum twice ("twice") or
    in a loop ("loop"), stores two ``weight`` elements by indices that name
    one ("wrapped": 1023 and -1), adds to ``weight`` atomically ("atomic") or
    reads the table it writes ("reads"); the partial root overwrites what
    the table root reads ("overwritten"), or writes the table beside its
    other slabs ("beside", ``table``: [rows, parts]).  "apart" keeps the
    rules: two ``weight`` elements, ``2 * e`` and ``2 * e + 1``."""
    rows, hidden = x.size()
    out = torch.empty_like(x)
    for tile_e in hl.tile(sums.size(0), block_size=1):
        if variant != "beside":
            table[tile_e.begin, :] = rows_in[tile_e.begin, :] * 0.5
        if variant == "twice":
            sums[tile_e] = hl.zeros([1], dtype=torch.float32)
        if variant == "atomic":
            hl.atomic_add(weight, [tile_e.begin], 1.0)
        if variant in ("wrapped", "apart"):
            first, second = (
                (1023, -1)
                if variant == "wrapped"
                else (2 * tile_e.begin, 2 * tile_e.begin + 1)
            )
            weight[first] = torch.sum(rows_in[tile_e.begin, :])
            weight[second] = torch.sum(rows_in[tile_e.begin, :])
        if variant == "loop":
            for tile_k in hl.tile(rows_in.size(1), block_size=8):
                sums[tile_e] = torch.sum(rows_in[tile_e.begin, tile_k])[None]
        elif variant == "reads":
            sums[tile_e] = torch.sum(table[tile_e.begin, :])[None]
        else:
            sums[tile_e] = torch.sum(rows_in[tile_e.begin, :])[None]
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        values = x[tile_t.begin, tile_n] * 2.0
        partial[tile_t.begin, tile_n.id] = torch.sum(values * values)
        gathered[tile_t.begin, tile_n] = values
        if variant == "overwritten":
            rows_in[0, :] = hl.zeros([rows_in.size(1)], dtype=torch.float32)
        if variant == "beside":
            table[tile_t.begin, tile_n.id] = torch.sum(values)
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        scale = torch.rsqrt(torch.sum(partial[tile_t.begin, :]) / hidden + 1e-6)
        total = torch.sum(torch.sum(table[:, :], dim=1)) + sums[tile_t.begin % 8]
        out[tile_t.begin, tile_n] = (
            gathered[tile_t.begin, tile_n] * scale * weight[tile_n]
        ) * total
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _crossed_gather(
    x: torch.Tensor, p: torch.Tensor, q: torch.Tensor, pinned: hl.constexpr
) -> torch.Tensor:
    """``crossed_parts`` read by every task of a root of two axes: task
    ``(i, j)`` reads ``p[:, j]`` and ``q[:, i]`` whole (per-rank slabs split
    on different axes), or (``pinned``) ``p[:, 0]``, on neither axis."""
    a_n, b_n, n = x.size()
    out = torch.empty_like(x)
    for tile_a, tile_b in hl.tile([a_n, b_n], block_size=[1, 1]):
        v = x[tile_a.begin, tile_b.begin, :]
        p[tile_a.begin, tile_b.begin, :] = v
        q[tile_b.begin, tile_a.begin, :] = v * 2
    for tile_i, tile_j in hl.tile([a_n, b_n], block_size=[1, 1]):
        if pinned:
            parts = p[:, 0, :]
        else:
            parts = p[:, tile_j.begin, :]
        out[tile_i.begin, tile_j.begin, :] = parts.sum(0) + q[:, tile_i.begin, :].sum(0)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _row_gather(x: torch.Tensor, gathered: torch.Tensor) -> torch.Tensor:
    """Each part's task of a row stores its part's values (``gathered``), and
    each part's task of the next root reads the whole row: a per-rank slab of
    tiles over a dimension the load reads whole."""
    rows, hidden = x.size()
    out = torch.empty_like(x)
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        gathered[tile_t.begin, tile_n] = x[tile_t.begin, tile_n] * 2.0
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        row = gathered[tile_t.begin, :]
        out[tile_t.begin, tile_n] = x[tile_t.begin, tile_n] * torch.sum(row)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _rotated_row_gather(
    x: torch.Tensor, gathered: torch.Tensor, rotate: hl.constexpr
) -> torch.Tensor:
    """``_row_gather`` in parts of 256 whose producer's lanes take its part's
    columns rotated by one (``rotate``): the same elements a task, in another
    lane order."""
    rows, hidden = x.size()
    out = torch.empty_like(x)
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, 256]):
        if rotate:
            cols = tile_n.begin + (hl.arange(256) + 1) % 256
            gathered[tile_t.begin, cols] = x[tile_t.begin, cols] * 2.0
        else:
            gathered[tile_t.begin, tile_n] = x[tile_t.begin, tile_n] * 2.0
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, 256]):
        row = gathered[tile_t.begin, :]
        out[tile_t.begin, tile_n] = x[tile_t.begin, tile_n] * torch.sum(row)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _split_k_parts_every_other(
    x: torch.Tensor, w4: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    """``split_k_parts`` whose reducing root sums every other block's parts
    (at the first block of each tile of two): a scalar index two blocks a
    task."""
    t, k = x.size()
    blocks, steps, rows, block_k = w4.size()
    splits = part.size(0)
    out = torch.zeros([t, blocks * rows], dtype=torch.float32, device=x.device)
    out3 = out.view(t, blocks, rows)
    part4 = part.view(splits, t, blocks, rows)
    x3 = x.view(t, steps, block_k)
    k_len = k // splits
    for tile_s, tile_b in hl.tile([splits, blocks], block_size=[1, 1]):
        acc = hl.zeros([rows, t], dtype=torch.float32)
        for tile_k in hl.tile(k_len, block_size=block_k):
            kb = (tile_s.begin * k_len + tile_k.begin) // block_k
            acc = hl.dot(w4[tile_b.begin, kb, :, :], x3[:, kb, :].T, acc=acc)
        part4[tile_s.begin, :, tile_b.begin, :] = acc.T
    for tile_c in hl.tile(blocks, block_size=2):
        out3[:, tile_c.begin, :] = torch.sum(part4[:, :, tile_c.begin, :], dim=0)
    return out


def _split_k_inputs(
    t: int = 16, splits: int = 2, part_dtype: torch.dtype = torch.float32
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``split_k_parts``' inputs: ``t`` rows, 1024 outputs in blocks of 64, K
    in ``splits`` splits of 1024 (steps of 128)."""
    k = 1024 * splits
    x = torch.empty([t, k], dtype=torch.bfloat16)
    w4 = torch.empty([16, k // 128, 64, 128], dtype=torch.bfloat16)
    return x, w4, torch.empty([splits, t, 1024], dtype=part_dtype)


def _gemv_inputs(
    splits: int = 2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``split_k_gemv``'s inputs: 16 rows, 1024 outputs, K 4096."""
    return (
        torch.empty([16, 4096], dtype=torch.bfloat16),
        torch.empty([1024, 4096], dtype=torch.bfloat16),
        torch.empty([splits, 16, 1024]),
    )


@helion.kernel(static_shapes=True, backend="gluon")
def _add_one_gluon(x: torch.Tensor) -> torch.Tensor:
    """A kernel without dsmem candidates."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = x[tile] + 1.0
    return out


_DSMEM_RING = {
    **_RING,
    "num_warps": 4,
    "cross_loop_pipeline": "static",
    "cross_loop_dsmem": [True],
}


@functools.cache
def _dsmem_gemv_code() -> str:
    """``split_k_gemv``'s code under ``_DSMEM_RING`` with parts 64 wide,
    rendered once for the tests that read it (``test_configs_share_one_binding``
    renders its own, on fresh bindings)."""
    with gluon_cpu_codegen():
        return split_k_gemv.bind(_gemv_inputs()).to_triton_code(
            helion.Config(**_DSMEM_RING, block_sizes=[64, 256, 64])
        )


@skipIfRefEager("reads compiler state, which ref mode does not build")
class TestDsmem(TestCase):
    def _refusal(self, kernel: object, args: tuple[object, ...], config: dict) -> str:
        """The refusal (``exc.InvalidConfig``) the kernel's code under
        ``config`` raises."""
        with gluon_cpu_codegen(), self.assertRaises(helion.exc.InvalidConfig) as caught:
            kernel.bind(args).to_triton_code(helion.Config(**config))
        return str(caught.exception)

    def test_dsmem_codegen(self) -> None:
        """An entry the rules accept: one send and one receive in the body, the
        launch in clusters of two, the slab after the header, and the flag
        raised once, after the body reads the launch's epoch."""
        with gluon_cpu_codegen():
            code = split_k_parts.bind(_split_k_inputs()).to_triton_code(
                helion.Config(**_DSMEM_RING)
            )
        self.assertIn("_cluster_size=2", code)
        # The host counts the SMs clusters of two keep resident.
        self.assertIn("get_num_sm(x.device, cluster_size=2)", code)
        self.assertEqual(code.count("cluster_send("), 1)
        self.assertEqual(code.count("cluster_recv("), 1)
        # One slab of 2 x 16 x 64 fp32 parts after the 128-byte header.
        self.assertIn("cluster_entry(9216, '8192')", code)
        flag = f"{cross_loop_dsmem.CLUSTER_FLAG} = _helion_gluon.cluster_flag("
        self.assertEqual(code.count(flag), 1)
        read = "tile_dependency_epoch, = _helion_split_k_parts_launch("
        self.assertLess(code.index(read), code.index(flag))
        # Every CTA clears its flag last, after the partitions and the
        # launch state's rewrite.
        self.assertEqual(code.count("cluster_exit('')"), 1)
        shell = code[code.index("\ndef _helion_split_k_parts(") :]
        shell = shell[: shell.index("\ndef split_k_parts(")].strip().splitlines()
        self.assertEqual(shell[-1].strip(), "_helion_gluon.cluster_exit('')")
        self.assertIn("_helion_split_k_parts_finish(", shell[-2])

    def test_normalize_refuses(self) -> None:
        """Parts stored at every K step (each task's slab sent more than once),
        under a mask, or of 16 bits break a C1 rule under every config, and
        phase loops (``cross_loop_pipeline`` barrier) have no task lanes (C2):
        normalize refuses the config, naming the entry and the rule."""
        args = _split_k_inputs()
        for kernel, kernel_args, rule in (
            (_split_k_parts_variant, (*args, True, False), "C1: an access in a loop"),
            (_split_k_parts_variant, (*args, False, True), "C1: a masked access"),
            (
                split_k_parts,
                _split_k_inputs(part_dtype=torch.float16),
                "C1: not 32-bit elements",
            ),
        ):
            with self.subTest(rule=rule), gluon_cpu_codegen():
                bound = kernel.bind(kernel_args)
                with self.assertRaisesRegex(
                    helion.exc.InvalidConfig, rf"cross_loop_dsmem\[0\]: .*{rule}"
                ):
                    bound.config_spec.normalize(helion.Config(**_DSMEM_RING))
        with gluon_cpu_codegen():
            bound = split_k_parts.bind(args)
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig, "cross_loop_pipeline='barrier'"
            ):
                bound.config_spec.normalize(
                    helion.Config(num_warps=4, cross_loop_dsmem=[True])
                )

    def test_slab_rules_refuse(self) -> None:
        """C1: parts whose rows overlap (a row stride of 32 under 64-element
        blocks) and dynamic strides refuse the config."""
        x, w4, part = _split_k_inputs()
        overlapping = torch.empty(part.numel()).as_strided(
            part.shape, (part.stride(0), 32, 1)
        )
        for kernel, args, reason in (
            (
                split_k_parts,
                (x, w4, overlapping),
                "C1: the load's region overlaps itself",
            ),
            (
                _split_k_parts_dynamic,
                (x, w4, torch.empty([2, 16, 1088])[:, :, :1024]),
                "C1: a dynamic shape or stride",
            ),
        ):
            with self.subTest(reason=reason):
                self.assertIn(reason, self._refusal(kernel, args, _DSMEM_RING))

    def test_refusal_names_the_entry(self) -> None:
        """A refused entry, whether codegen (overlapping rows) or normalize (a
        rule broken under every config) finds the rule, names its entry, its
        load and the rule."""
        x, w4, part = _split_k_inputs()
        overlapping = torch.empty(part.numel()).as_strided(
            part.shape, (part.stride(0), 32, 1)
        )
        for kernel, args, reason in (
            (split_k_parts, (x, w4, overlapping), "the load's region overlaps itself"),
            (_split_k_parts_variant, (x, w4, part, False, True), "a masked access"),
        ):
            with self.subTest(reason=reason):
                self.assertEqual(
                    self._refusal(kernel, args, _DSMEM_RING).splitlines()[0],
                    f"cross_loop_dsmem[0]: part4: C1: {reason}",
                )

    def test_codegen_rules_refuse(self) -> None:
        """The C1 and C2 rules codegen checks refuse their entries: a
        replicated slab's producer root storing an element twice in a task
        (the zero then the sum: a later cluster's zero could land after
        cluster 0 arrives; or elements 1023 and -1 of 1024), storing in a
        loop, adding atomically, reading what it stores or read before a later
        root's write, or carrying other slabs (with no cluster transport
        beside it); per-rank slabs of one consumer root on different axes; a
        load that indexes neither of two consumer axes.  Without the refused
        entries the config compiles.  Stores a constant apart
        (``2 * e`` and ``2 * e + 1``) keep the replicated slab, and a row's
        tiles that every task of the next root reads whole their per-rank
        slab."""
        rows = 32
        x = torch.empty([rows, 1024])
        head = (x, torch.empty([1024]), torch.empty([8, 16]))
        tail = (torch.empty([8]), torch.empty([rows, 4]), torch.empty_like(x))
        crossed = tuple(torch.empty([2, 2, 512]) for _ in range(3))
        slabs = ("table", "partial", "gathered")
        root = "C2: a replicated slab's producer root"
        config = {
            "pid_type": "persistent_blocked",
            "num_sm_multiplier": 1,
            "num_warps": 4,
            "cross_loop_pipeline": "static",
            "block_sizes": [256, 256],
        }
        # One case a rule, no grid: (kernel, args, config, the loads carried,
        # those refused, the refusal's reason; None: none)
        cases = [
            (
                _scaled_gather_variant,
                (*head, torch.empty([8, 16]), *tail, variant),
                config,
                slabs,
                ("table",),
                f"table: {reason}",
            )
            for variant, reason in (
                ("twice", f"{root} may store an element twice"),
                ("wrapped", f"{root} may store an element twice"),
                ("loop", f"{root} stores in a loop"),
                ("atomic", "C2: an atomic or cross-rank access"),
                ("reads", f"{root} reads what it stores"),
                ("overwritten", "C2: a later root's write"),
            )
        ]
        cases += [
            (
                _scaled_gather_variant,
                (*head, torch.empty([8, 16]), *tail, "apart"),
                config,
                slabs,
                ("table",),
                None,
            ),
            (
                _row_gather,
                (x, torch.empty_like(x)),
                config,
                ("gathered",),
                ("gathered",),
                None,
            ),
            (
                _scaled_gather_variant,
                (*head, torch.empty([rows, 4]), *tail, "beside"),
                config,
                slabs,
                slabs,
                "partial: C2: a producer root of replicated and other slabs",
            ),
            (
                _crossed_gather,
                (*crossed, False),
                _DSMEM_RING,
                ("p", "q"),
                ("q",),
                "q: C2: per-rank slabs of one consumer root on different axes",
            ),
            (
                _crossed_gather,
                (*crossed, True),
                _DSMEM_RING,
                ("p",),
                ("p",),
                "p: C1: consumer root axes the load does not index",
            ),
        ]
        for kernel, args, run, on, off, reason in cases:
            with self.subTest(reason=reason), gluon_cpu_codegen():
                bound = kernel.bind(args)
                graph = bound.host_function.device_ir.tile_dependency_graph
                names = [load.tensor_name for _, load in graph.dsmem_candidates]
                carried, kept = (
                    helion.Config(
                        **{**run, "cross_loop_dsmem": [n in enabled for n in names]}
                    )
                    for enabled in (on, [n for n in on if n not in off])
                )
                if reason is None:
                    code = bound.to_triton_code(carried)
                    self.assertNotEqual(code, bound.to_triton_code(kept))
                    continue
                with self.assertRaises(helion.exc.InvalidConfig) as caught:
                    bound.to_triton_code(carried)
                self.assertIn(reason, str(caught.exception))
                bound.to_triton_code(kept)

    def test_normalize_holds_slab_limits(self) -> None:
        """Normalize refuses the configs whose entries' slabs break a limit of
        the config alone, naming the first such entry in candidate order:
        clusters of 16 (more than 8), slabs past ``MAX_CLUSTER_SLAB`` (2 x 256
        x 64 fp32 parts, or 2 x 2 x 128 x 64 halves from two stores), and of
        two pairs of 4 and 2 splits the second (a launch has one cluster size;
        the first alone is carried).  A whole table that a root of two axes of
        several tasks reads is replicated (clusters of 1); with one axis, of
        the table's 8 producer tasks, per-rank (clusters of 8)."""
        x, w4, part = _split_k_inputs(splits=4)
        pairs = (x, w4, part, torch.empty([2, *part.shape[1:]]))
        halves = (*_split_k_inputs(t=128)[:2], torch.empty([2, 2, 128, 1024]))
        for kernel, args, flags, refused in (
            (split_k_parts, _split_k_inputs(), [True], None),
            (split_k_parts, _split_k_inputs(splits=16), [True], 0),
            (split_k_parts, _split_k_inputs(t=256), [True], 0),
            (split_k_halves, halves, [True], 0),
            (_two_split_k_pairs, pairs, [True, True], 1),
            (_two_split_k_pairs, pairs, [True, False], None),
            (_two_split_k_pairs, pairs, [False, True], None),
        ):
            with self.subTest(args=[a.shape for a in args], flags=flags):
                config = helion.Config(**{**_DSMEM_RING, "cross_loop_dsmem": flags})
                with gluon_cpu_codegen():
                    bound = kernel.bind(args)
                    if refused is not None:
                        with self.assertRaisesRegex(
                            helion.exc.InvalidConfig,
                            rf"^cross_loop_dsmem\[{refused}\]: \w+: C1: ",
                        ):
                            bound.config_spec.normalize(config)
                        continue
                    bound.config_spec.normalize(config)
                    self.assertEqual(config["cross_loop_dsmem"], flags)
                    if flags == [True, False]:
                        code = bound.to_triton_code(config)
                        self.assertIn("_cluster_size=4", code)
                        self.assertEqual(code.count("cluster_send("), 1)
        table = DsmemSlabFacts(numel=(8, 16), tiles=((1, 16),), axes=((8, 1), (4, 1)))
        self.assertEqual(table.evaluate({}), (1, 512))
        self.assertEqual(table._replace(axes=((8, 1),)).evaluate({}), (8, 512))

    def test_normalize_counts_entries_without_slab_facts(self) -> None:
        """An entry whose slab normalize cannot evaluate still takes one of the
        15 entries, so a 16th entry is refused with or without slab facts."""
        facts = DsmemSlabFacts(numel=(2048,), tiles=((1024,),))
        spec = SimpleNamespace(cross_loop_dsmem_slabs=(None,) * 16 + (facts,))
        for flags, refused in (
            ([True] * 15 + [False, True], 16),
            ([True] * 16 + [False], 15),
        ):
            with (
                self.subTest(refused=refused),
                self.assertRaisesRegex(
                    helion.exc.InvalidConfig,
                    rf"^cross_loop_dsmem\[{refused}\]: C1: more than 15 entries",
                ),
            ):
                ConfigSpec._normalize_dsmem(
                    cast("ConfigSpec", spec), {"cross_loop_dsmem": flags}
                )
        config = {"cross_loop_dsmem": [True] * 15 + [False] * 2}
        ConfigSpec._normalize_dsmem(cast("ConfigSpec", spec), config)
        self.assertEqual(config["cross_loop_dsmem"], [True] * 15 + [False] * 2)

    def test_two_entries_carried(self) -> None:
        """Two pairs of 2 splits carried at once: one launch in clusters of
        two, rank 0 arming two barriers (bytes 8 and 16) for two 8 KB slabs."""
        x, w4, part = _split_k_inputs()
        config = {**_DSMEM_RING, "cross_loop_dsmem": [True, True]}
        with gluon_cpu_codegen():
            bound = _two_split_k_pairs.bind((x, w4, part, torch.empty_like(part)))
            code = bound.to_triton_code(helion.Config(**config))
        self.assertIn("cluster_entry(17408, '8192,8192')", code)
        self.assertIn("_cluster_size=2", code)
        for barrier in (8, 16):
            self.assertEqual(
                code.count(f"helion_cluster_ready, {barrier}, 4, 0, 1)"), 1
            )
            self.assertEqual(code.count(f"tl.float32, {barrier}, 4)"), 1)

    def test_config_wide_refusal_names_every_entry(self) -> None:
        """A reason of the whole config (the cluster occupancy query fails)
        refuses it, naming every enabled entry."""
        x, w4, part = _split_k_inputs()
        with mock.patch(
            "helion._testing.triton_codegen._cluster_capacity",
            side_effect=RuntimeError("CUDA cluster occupancy query failed"),
        ):
            reason = self._refusal(
                _two_split_k_pairs,
                (x, w4, part, torch.empty_like(part)),
                {**_DSMEM_RING, "cross_loop_dsmem": [True, True]},
            )
        self.assertTrue(
            reason.startswith(
                "cross_loop_dsmem[0], cross_loop_dsmem[1]: C2: CUDA cluster "
                "occupancy query failed"
            ),
            reason,
        )

    def test_small_tiles_send_copies(self) -> None:
        """C3 lays out the tile of this config's block sizes, never their
        size hints: parts of 16 x 16 (``block_sizes`` 16) have fewer elements
        than the 512 threads of 16 warps, so two threads hold each element, of
        which one sends it; 16 x 64 parts lie on one thread each."""
        args = _gemv_inputs()
        config = {**_DSMEM_RING, "block_sizes": [16, 256, 16], "num_warps": 16}
        with gluon_cpu_codegen():
            bound = split_k_gemv.bind(args)
            small = bound.to_triton_code(helion.Config(**config))
            wide = bound.to_triton_code(
                helion.Config(**{**config, "block_sizes": [64, 256, 64]})
            )
        self.assertIn("cluster_entry(3072, '2048')", small)
        self.assertRegex(small, r"(?m)cluster_send\(.*, 0, 2\)$")
        self.assertIn("cluster_entry(9216, '8192')", wide)

    def test_each_access_takes_the_widest_width(self) -> None:
        """A send or receive moves the most elements a thread (of 4, 2 and
        1) at which no element of its tile lands on two threads: 16 x 16
        parts over 128 threads send two, and the consumer's read of both
        parts (2 x 16 x 16) takes four."""
        config = {**_DSMEM_RING, "block_sizes": [16, 256, 16]}
        with gluon_cpu_codegen():
            code = split_k_gemv.bind(_gemv_inputs()).to_triton_code(
                helion.Config(**config)
            )
        self.assertRegex(code, r"(?m)cluster_send\(.*, 2, 0, 1\)$")
        self.assertRegex(code, r"(?m)cluster_recv\(.*, 4\)$")

    def test_a_send_packs_only_lanes_in_order(self) -> None:
        """A producer whose lanes take its tile's columns out of order sends
        one element a thread (a wider send packs neighboring lanes at the
        first one's offset); in order, two."""
        x = torch.empty([32, 1024])
        config = {
            "pid_type": "persistent_blocked",
            "num_sm_multiplier": 1,
            "num_warps": 4,
            "cross_loop_pipeline": "static",
            "cross_loop_dsmem": [True],
        }
        for rotate, vec in ((True, 1), (False, 2)):
            _rotated_row_gather.reset()
            with gluon_cpu_codegen():
                bound = _rotated_row_gather.bind((x, torch.empty_like(x), rotate))
                code = bound.to_triton_code(helion.Config(**config))
            self.assertRegex(code, rf"(?m)cluster_send\(.*, 8, {vec}, 0, 1\)$")

    def test_a_scalar_index_is_one_element(self) -> None:
        """A scalar index is one element of its dimension whatever its value
        (a tile's begin two blocks a task): the slab normalize evaluates is
        ``split_k_parts``' (C1 reads no position of a single element)."""
        args = _split_k_inputs()
        with gluon_cpu_codegen():
            slabs = _split_k_parts_every_other.bind(args).config_spec
            expected = split_k_parts.bind(args).config_spec
        self.assertIsNotNone(slabs.cross_loop_dsmem_slabs[0])
        self.assertEqual(slabs.cross_loop_dsmem_slabs, expected.cross_loop_dsmem_slabs)

    def test_kernel_keys_its_compile(self) -> None:
        """Triton keys each compile by the kernel's code and the functions it
        reaches, which must be jit or constexpr functions: a dsmem kernel's
        key (every compile takes one) reaches the cluster ops'."""
        code = _dsmem_gemv_code()
        self.assertIn("cluster_entry(", code)
        self.assertTrue(PyCodeCache.load(code)._helion_split_k_gemv.cache_key)

    def test_launch_checks_the_built_worker_count(self) -> None:
        """The static schedule takes the compile device's cluster workers; a
        launch on a device that keeps another count raises."""
        code = _dsmem_gemv_code()
        self.assertIn(
            "_NUM_SM = helion.runtime.get_num_sm(x.device, cluster_size=2)", code
        )
        self.assertIn("if _NUM_SM != 148:", code)

    def test_entry_and_exit_bracket_a_kernel_without_a_ring(self) -> None:
        """Without a ring, the entry is the kernel's first statement, before a
        CTA barrier, the flag follows the epoch load, and the exit follows the
        launch-state store, last."""
        config = {
            "num_warps": 4,
            "pid_type": "persistent_blocked",
            "cross_loop_pipeline": "static",
            "cross_loop_dsmem": [True],
            "block_sizes": [64, 256, 64],
        }
        with gluon_cpu_codegen():
            code = split_k_gemv.bind(_gemv_inputs()).to_triton_code(
                helion.Config(**config)
            )
        start = code.index("def _helion_split_k_gemv")
        kernel = code[start : code.index("\ndef ", start)]
        statements = [
            line.strip()
            for line in kernel.splitlines()[1:]
            if line.strip() and not line.lstrip().startswith("#")
        ]
        self.assertTrue(statements[0].startswith("_helion_gluon.cluster_entry("))
        self.assertEqual(statements[1], "tl.debug_barrier()")
        epoch = next(
            i
            for i, line in enumerate(statements)
            if line.startswith("tile_dependency_epoch = tl.load(")
        )
        self.assertTrue(statements[epoch + 1].startswith("helion_cluster_flag = "))
        self.assertTrue(statements[-2].startswith("tl.store(tile_dependency_state"))
        self.assertEqual(statements[-1], "_helion_gluon.cluster_exit('')")

    def test_even_parts_take_two_elements(self) -> None:
        """A slab two elements wide keeps 8 bytes aligned: its 128 x 2 parts
        over 128 threads move two elements a thread, not one."""
        args = (
            torch.empty([128, 4096], dtype=torch.bfloat16),
            torch.empty([64, 4096], dtype=torch.bfloat16),
            torch.empty([2, 128, 64]),
        )
        config = {**_DSMEM_RING, "block_sizes": [2, 256, 2]}
        with gluon_cpu_codegen():
            code = split_k_gemv.bind(args).to_triton_code(helion.Config(**config))
        self.assertRegex(code, r"(?m)cluster_send\(.*, 2, 0, 1\)$")
        self.assertRegex(code, r"(?m)cluster_recv\(.*, 2\)$")

    def test_split_on_any_task_axis(self) -> None:
        """The split axis's place in the producer root's task order does not
        matter (C2 finds it): split slower (the default order of ``hl.tile([n,
        splits])``), a key's parts are 16 tasks apart; split first
        (``loop_orders``), consecutive tasks, the lane as before."""
        config = {**_DSMEM_RING, "block_sizes": [64, 256, 64]}
        slow = _dsmem_gemv_code()
        with gluon_cpu_codegen():
            bound = split_k_gemv.bind(_gemv_inputs())
            fast = bound.to_triton_code(helion.Config(**config, loop_orders=[[1, 0]]))
        lane = "tl.program_id(0) // 2 * 2 // 2"
        self.assertIn(
            f"{lane} % 16 + {lane} // 16 * 32 + tl.program_id(0) % 2 * 16", slow
        )
        self.assertIn(f"{lane} * 2 + tl.program_id(0) % 2", fast)

    def test_split_axes_of_one_root_agree(self) -> None:
        """Two entries from one root whose keys split on different task axes
        (``crossed_parts``): one dispatch of the root serves one axis, so the
        pair is refused; alone, each takes its own axis."""
        args = tuple(torch.empty([2, 2, 512]) for _ in range(3))
        lane = "tl.program_id(0) // 2 * 2 // 2"
        codes = {}
        with gluon_cpu_codegen():
            bound = crossed_parts.bind(args)
            for entries in ([True, False], [False, True]):
                config = {**_DSMEM_RING, "cross_loop_dsmem": entries}
                codes[entries.index(True)] = bound.to_triton_code(
                    helion.Config(**config)
                )
            with self.assertRaises(helion.exc.InvalidConfig) as caught:
                config = {**_DSMEM_RING, "cross_loop_dsmem": [True, True]}
                bound.to_triton_code(helion.Config(**config))
        self.assertIn(f"{lane} * 2 + tl.program_id(0) % 2", codes[0])
        self.assertIn(
            f"{lane} % 2 + {lane} // 2 * 4 + tl.program_id(0) % 2 * 2", codes[1]
        )
        self.assertIn(
            "q: C2: allocations of one producer root split on different axes",
            str(caught.exception),
        )

    def test_narrow_tiles_send_words(self) -> None:
        """Parts of 64 rows by 2 columns spread one element a thread, so the
        send moves single 32-bit words (VEC 1); the receive of both parts
        moves two."""
        args = (
            torch.empty([64, 4096], dtype=torch.bfloat16),
            torch.empty([64, 4096], dtype=torch.bfloat16),
            torch.empty([2, 64, 64]),
        )
        config = {**_DSMEM_RING, "block_sizes": [2, 256, 2]}
        with gluon_cpu_codegen():
            code = split_k_gemv.bind(args).to_triton_code(helion.Config(**config))
        sends = [line for line in code.splitlines() if "cluster_send(" in line]
        receives = [line for line in code.splitlines() if "cluster_recv(" in line]
        self.assertEqual(len(sends), 1)
        self.assertEqual(len(receives), 1)
        self.assertTrue(sends[0].rstrip().endswith(", 8, 1, 0, 1)"))
        self.assertTrue(receives[0].rstrip().endswith("tl.float32, 8, 2)"))

    def test_configs_share_one_binding(self) -> None:
        """The rules read each config's sizes, so configs compiled one after
        another on one binding (as the autotuner does), in either order, give
        the code each gives alone."""
        args = _gemv_inputs()
        # 16 x 16 parts over 16 warps lie on two threads each (C3).
        configs = [
            helion.Config(**{**_DSMEM_RING, "block_sizes": [bn, 256, bn], **extra})
            for bn, extra in ((16, {"num_warps": 16}), (64, {}), (128, {}))
        ]
        with gluon_cpu_codegen():
            alone = [split_k_gemv.bind(args).to_triton_code(c) for c in configs]
            split_k_gemv.reset()
            for order in (configs, configs[::-1]):
                bound = split_k_gemv.bind(args)
                codes = {id(c): bound.to_triton_code(c) for c in order}
                self.assertEqual([codes[id(c)] for c in configs], alone)
                split_k_gemv.reset()
        self.assertIn("'2048')", alone[0])
        self.assertIn("'8192')", alone[1])

    def test_workers_fit_whole_clusters(self) -> None:
        """With an entry on, the launch takes the SMs whole clusters keep
        resident (132 of 148 in clusters of 4), host and device alike, with
        no ``persistent_reserved_sms``; a capacity of 4 SMs leaves a producer
        root of more than one wave, and of none no whole cluster: both are
        refused."""
        args = _split_k_inputs(splits=4)
        with (
            mock.patch(
                "helion._testing.triton_codegen._cluster_capacity", return_value=132
            ),
            gluon_cpu_codegen(),
        ):
            code = split_k_parts.bind(args).to_triton_code(helion.Config(**_DSMEM_RING))
        self.assertIn("get_num_sm(x.device, cluster_size=4)", code)
        self.assertIn("_cluster_size=4", code)
        self.assertIn(", 132)", code)
        self.assertNotIn(", 148)", code)
        for capacity, reason in (
            (4, "C2: a producer root of more than one wave"),
            (0, "C2: clusters of 4 keep 0 SMs resident"),
        ):
            with mock.patch(
                "helion._testing.triton_codegen._cluster_capacity",
                return_value=capacity,
            ):
                self.assertIn(reason, self._refusal(split_k_parts, args, _DSMEM_RING))

    def test_odd_clusters_keep_the_next_even_count(self) -> None:
        """Clusters of odd size keep the next even size's count resident
        (GB300's driver table: 3 -> 36 x 3, 5 -> 23 x 5, 7 -> 15 x 7), even
        sizes the driver's own, and reserved SMs come off it."""
        from helion.runtime.triton import launcher

        clusters = {1: 152, 2: 76, 3: 46, 4: 36, 5: 28, 6: 23, 7: 15, 8: 15}
        device = torch.device("cuda", 0)
        properties = SimpleNamespace(multi_processor_count=152, major=10, minor=0)
        with (
            patch.object(
                launcher,
                "_cluster_capacity",
                side_effect=lambda index, size: clusters[size] * size,
            ),
            patch("torch.cuda.get_device_properties", return_value=properties),
            patch("torch.version.hip", None),
        ):
            capacities = {
                size: launcher.get_cluster_capacity(device, size) for size in clusters
            }
            self.assertEqual(
                capacities,
                {1: 152, 2: 152, 3: 108, 4: 144, 5: 115, 6: 138, 7: 105, 8: 120},
            )
            self.assertEqual(
                helion.runtime.get_num_sm(device, reserved_sms=6, cluster_size=3),
                102,
            )

    def test_odd_cluster_schedule_takes_the_paired_count(self) -> None:
        """The static schedule and the host's check take the paired count:
        111 SMs in clusters of 3 and 120 in clusters of 5 under the 148-SM
        model, not 147 and 145."""
        for splits, workers in ((3, 111), (5, 120)):
            with gluon_cpu_codegen():
                code = split_k_parts.bind(
                    _split_k_inputs(splits=splits)
                ).to_triton_code(helion.Config(**_DSMEM_RING))
            self.assertIn(
                f"built for {workers} SMs in clusters of {splits}", code, splits
            )

    def test_search_never_proposes_entries(self) -> None:
        """``cross_loop_dsmem`` is a hand override: the search's random configs
        never set an entry (a refused entry would make most of them invalid),
        so all of them are valid; a pinned config keeps its entries."""
        from helion.autotuner.config_generation import ConfigGeneration

        with gluon_cpu_codegen():
            bound = split_k_parts.bind(_split_k_inputs())
            spec = bound.config_spec
            self.assertEqual(spec.cross_loop_dsmem.length, 1)
            generation = ConfigGeneration(spec)
            self.assertNotIn("cross_loop_dsmem", spec._flat_fields())
            for _ in range(50):
                config = generation.unflatten(generation.random_flat())
                self.assertFalse(any(config.config.get("cross_loop_dsmem") or []))
            self.assertEqual(len(generation.random_population(20)), 20)
            pinned = helion.Config(**_DSMEM_RING)
            spec.normalize(pinned)
            self.assertEqual(pinned["cross_loop_dsmem"], [True])

    def test_entry_without_a_candidate_refused(self) -> None:
        """An entry set on a kernel with no cluster candidate refuses the
        config, as does a value that is no list (a bare True)."""
        x = torch.empty([64, 64])
        with gluon_cpu_codegen():
            bound = _add_one_gluon.bind((x,))
            self.assertEqual(bound.config_spec.cross_loop_dsmem.length, 0)
            for value in ([True], True):
                with (
                    self.subTest(value=value),
                    self.assertRaisesRegex(
                        helion.exc.InvalidConfig,
                        "this kernel has no cluster candidate",
                    ),
                ):
                    bound.to_triton_code(
                        helion.Config(block_sizes=[32, 32], cross_loop_dsmem=value)
                    )

    def test_check_runs_on_the_host(self) -> None:
        """C2's element check builds host tensors whatever the default device
        (meta here, where comparing tensors cannot run)."""
        with gluon_cpu_codegen():
            bound = split_k_parts.bind(_split_k_inputs())
            with torch.device("meta"):
                code = bound.to_triton_code(helion.Config(**_DSMEM_RING))
        self.assertIn("cluster_send", code)

    def test_multi_wave_producer_refused_on_counts(self) -> None:
        """C2: a producer root of more than one wave (2 x 160 tasks on 148
        workers) is refused on its task count, before the elements are
        enumerated."""
        x = torch.empty([16, 2048], dtype=torch.bfloat16)
        w4 = torch.empty([160, 16, 64, 128], dtype=torch.bfloat16)
        part = torch.empty([2, 16, 160 * 64])
        with mock.patch.object(
            cross_loop_dsmem, "_task_elements", side_effect=AssertionError
        ):
            self.assertIn(
                "C2: a producer root of more than one wave",
                self._refusal(split_k_parts, (x, w4, part), _DSMEM_RING),
            )


def _worker_budgets(code: str) -> dict[str, tuple[int, int]]:
    """Each ring worker's (warps, registers) in ``gl.warp_specialize``, by
    function name, in the order the kernel passes them."""
    call = next(
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Call) and ast.unparse(node.func) == "gl.warp_specialize"
    )
    warps, regs = (ast.literal_eval(arg) for arg in call.args[1:])
    tasks = cast("ast.List", call.args[0]).elts[1:]  # the body's first
    names = [ast.unparse(cast("ast.Tuple", task).elts[0]) for task in tasks]
    return dict(zip(names, zip(warps, regs, strict=True), strict=True))


class TestTmemPrefetch(TestCase):
    """``cross_loop_tmem_prefetch``'s candidates, search and generated code (its
    outputs: test_gluon_ring's test_cross_loop_tmem_prefetch)."""

    _LOG = "helion._compiler.triton.gluon_ring"

    @staticmethod
    def _ring(bound: BoundKernel, **extra: object) -> helion.Config:
        return helion.Config(**gluon_tail_ring_config(bound, **extra))

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_a_tail_streams_a_k_loops_last_steps(self) -> None:
        """The K loop behind its task's gate, its weight (operand A) streamed
        ungated, is a candidate; the key is a hand-set override (no search
        dimension, no default entry, an all-off entry dropped: 0, None or
        False; True a deprecated alias that warns), a tile count a loop. With
        15, its last 15 of 16 steps (480
        columns beside the accumulator ring's 32: one accumulator, each worker
        running at most one of the root's tasks; all there are; 3 with three
        CTAs an SM, 128 columns each) read A from tensor memory: the MMA
        partition copies them in a fill loop, the gated producer skips the fill
        steps ahead of its dependency wait, and only the producer's put of a
        step past the fill takes ``HEAD`` (paced or not). A count the tensor
        memory or the loop cannot hold is an invalid config: the compiler takes
        exactly the count."""
        x = torch.empty([32, 1024], dtype=torch.bfloat16)
        w = torch.empty([256, 1024], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            bound = scale_then_wx.bind((x, w))
            spec = bound.config_spec
            self.assertEqual(len(spec.cross_loop_tmem_prefetch), 1)
            self.assertNotIn(
                "cross_loop_tmem_prefetch",
                {d.name for d in spec.iter_search_dimensions()},
            )
            self.assertNotIn("cross_loop_tmem_prefetch", spec.default_config().config)
            for entry, kept in (
                ([15], True),
                ([0], False),
                ([None], False),
                ([False], False),
            ):
                config = self._ring(bound, cross_loop_tmem_prefetch=entry).config
                spec.normalize(config)
                self.assertEqual("cross_loop_tmem_prefetch" in config, kept)
            with self.assertRaisesRegex(helion.exc.InvalidConfig, "tile count"):
                spec.normalize(self._ring(bound, cross_loop_tmem_prefetch=[-1]).config)
            # True, the pre-count form, still loads: a deprecated alias for as many
            # as fit (a saved config keeps working; nothing shipped states it).
            config = self._ring(bound, cross_loop_tmem_prefetch=[True]).config
            with self.assertWarnsRegex(FutureWarning, "deprecated"):
                spec.normalize(config)
            self.assertEqual(config["cross_loop_tmem_prefetch"], [True])
            plain = bound.to_triton_code(self._ring(bound))
            code = bound.to_triton_code(
                self._ring(bound, cross_loop_tmem_prefetch=[15])
            )
            shared = bound.to_triton_code(
                self._ring(bound, num_sm_multiplier=3, cross_loop_tmem_prefetch=[3])
            )
            for extra, error in (
                ({"cross_loop_tmem_prefetch": [16]}, "512 tensor-memory columns, 480"),
                (
                    {"num_sm_multiplier": 3, "cross_loop_tmem_prefetch": [4]},
                    "128 tensor-memory columns, 96",
                ),
                ({"cross_loop_tmem_prefetch": [17]}, "loop 4 has 16 steps"),
            ):
                with (
                    self.subTest(**extra),
                    self.assertRaisesRegex(helion.exc.InvalidConfig, error),
                ):
                    bound.to_triton_code(self._ring(bound, **extra))
            # The first root loading x by pointer: the weight producer paces its
            # first fill (``ring_put_paced``).
            paced = bound.to_triton_code(
                self._ring(
                    bound,
                    indexing=["pointer", *["tensor_descriptor"] * 4],
                    cross_loop_tmem_prefetch=[15],
                )
            )
        self.assertNotIn("tail_fill(", plain)
        functions = _bodies(code)
        mma = functions["_helion_scale_then_wx_mma"]
        self.assertEqual(mma.count("tail_fill("), 1)
        self.assertIn("TAIL=_helion_ring_tail0", mma)
        self.assertNotIn("HEAD=", mma)
        self.assertIn("HEAD=", functions["_helion_scale_then_wx_producer0"])
        self.assertIn("tail_buffers(w_ring_desc, 15, 128, 64)", code)
        self.assertIn("tail_buffers(w_ring_desc, 3, 128, 64)", shared)
        gated = functions["_helion_scale_then_wx_producer1"]
        self.assertLess(gated.index("ring_skip("), gated.index("ld.acquire"))
        # Paced, the K loop's put still passes over the tail steps.
        weights = paced.split("def _helion_scale_then_wx_producer0")[1]
        puts = [line for line in weights.splitlines() if "ring_put_paced(" in line]
        self.assertTrue(puts)
        self.assertTrue(any("HEAD=" in line for line in puts))

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_a_chunked_views_box_takes_a_tail(self) -> None:
        """A chunked view's weight box ([128, 1, 64]: unit dims dropped, a
        [128, 64] tile) takes a tail: all 8 steps of a chunk's K loop."""
        x = torch.empty([32, 1024], dtype=torch.bfloat16)
        w = torch.empty([256, 2, 512], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            bound = scale_then_chunked_wx.bind((x, w))
            code = bound.to_triton_code(self._ring(bound, cross_loop_tmem_prefetch=[8]))
        self.assertEqual(code.count("tail_fill("), 1)
        self.assertIn("tail_buffers(w_ring_desc, 8, 128, 64)", code)

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_a_tile_count_takes_exactly_that_many(self) -> None:
        """A tile count takes exactly that many steps (0: none, dropped as an
        all-off entry); the count True resolves to (15 of 16 steps here: one
        accumulator, a single-task root) emits True's code. A count past what
        fits (16) or the loop's steps (17), a negative one or a non-integer is an
        invalid config."""
        x = torch.empty([32, 1024], dtype=torch.bfloat16)
        w = torch.empty([256, 1024], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            bound = scale_then_wx.bind((x, w))
            spec = bound.config_spec
            for entry, kept in (([5], True), ([0], False)):
                config = self._ring(bound, cross_loop_tmem_prefetch=entry).config
                spec.normalize(config)
                self.assertEqual("cross_loop_tmem_prefetch" in config, kept)
            with self.assertWarnsRegex(FutureWarning, "deprecated"):
                code = bound.to_triton_code(
                    self._ring(bound, cross_loop_tmem_prefetch=[True])
                )
            self.assertEqual(
                bound.to_triton_code(self._ring(bound, cross_loop_tmem_prefetch=[15])),
                code,
            )
            five = bound.to_triton_code(self._ring(bound, cross_loop_tmem_prefetch=[5]))
            for entry in ([16], [17]):
                with self.assertRaises(helion.exc.InvalidConfig):
                    bound.to_triton_code(
                        self._ring(bound, cross_loop_tmem_prefetch=entry)
                    )
            for entry in ([-1], [1.5]):
                with self.assertRaises(helion.exc.InvalidConfig):
                    spec.normalize(
                        self._ring(bound, cross_loop_tmem_prefetch=entry).config
                    )
        self.assertIn("tail_buffers(w_ring_desc, 5, 128, 64)", five)
        self.assertEqual(five.count("tail_fill("), 1)

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_a_fully_tailed_operand_takes_no_slot_bytes(self) -> None:
        """A K loop reading A from tensor memory at every step (a chunk's 8)
        loads no A into a slot: A takes no bytes and names its fill's slot (the
        16 KB weight lane), which the activation box (4 KB) views: a 16 KB slot,
        not 20.  With a step left to stream (15 of 16 tailed), A keeps its lane
        beside the activation's.  Where leaving A out saves no bytes (a fully
        tailed bf16 loop beside a partly tailed fp16 one, whose activation needs
        a lane of its own anyway), the channel keeps its packing."""
        x = torch.empty([32, 1024], dtype=torch.bfloat16)
        bf16, fp16 = torch.bfloat16, torch.float16
        with gluon_cpu_codegen():
            chunked = scale_then_chunked_wx.bind(
                (x, torch.empty([256, 2, 512], dtype=bf16))
            )
            full = chunked.to_triton_code(
                self._ring(chunked, cross_loop_tmem_prefetch=[8])
            )
            wx = scale_then_wx.bind((x, torch.empty([256, 1024], dtype=bf16)))
            part = wx.to_triton_code(self._ring(wx, cross_loop_tmem_prefetch=[15]))
            mixed = scale_then_wx_and_f16_vx.bind(
                (
                    x[:, :256],
                    torch.empty([256, 256], dtype=bf16),
                    torch.empty([32, 1024], dtype=fp16),
                    torch.empty([256, 1024], dtype=fp16),
                )
            )
            tie = mixed.to_triton_code(
                self._ring(
                    mixed,
                    task_loop=2,
                    block_sizes=[32, 64, 32, 64, 128, 32, 64, 64],
                    cross_loop_tmem_prefetch=[4, 10],
                )
            )
        lanes = r"(\w+) = _helion_ring\.ring_buffer\((\w+), _helion_ring_S1 \* 1\)"
        self.assertEqual(
            re.findall(lanes, full), [("_helion_ring_buf1", "w_ring_desc")]
        )
        self.assertIn(
            "ring_view(_helion_ring_buf1, y_chunks_ring_desc, _helion_ring_S1 * 4)",
            full,
        )
        tailed = [
            line
            for line in full.splitlines()
            if "ring_put(" in line and "HEAD=" in line
        ]
        self.assertTrue(tailed)
        self.assertTrue(all("ring_put(_helion_ring_buf1," in line for line in tailed))
        two_lanes = [
            ("_helion_ring_buf1", "w_ring_desc"),
            ("_helion_ring_buf2", "y_ring_desc"),
        ]
        self.assertEqual(re.findall(lanes, part), two_lanes)
        self.assertEqual(re.findall(lanes, tie), two_lanes)
        self.assertIn("tail_buffers(w_ring_desc, 4, 128, 64)", tie)

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_loops_that_take_no_tail(self) -> None:
        """A 64-row weight tile and one of 256-byte rows (two swizzle units a
        row) take no tail, nor a loop under cross_loop_pipeline="barrier" (its
        phase loops share the fill's statements), a dot reading no ring slot
        (both operands loaded by pointer), a K loop inside another loop of its
        task, the second of two loops of a task sharing a buffer, a loop whose
        task loop follows a root barrier's wait (each one's fill would go
        behind the task's waits), or one whose A coordinates read what another
        root writes (an expert id: the fill would load ahead of the wait for
        it), and each warns (ConfigRequestDropped); a view of a load (the
        weight stored transposed) is no candidate; a config that lowers no ring
        (one stage) rejects an enabled tail. The loops not turned away keep
        their tails."""
        x = torch.empty([32, 1024], dtype=torch.bfloat16)
        w = torch.empty([256, 1024], dtype=torch.bfloat16)
        # Fresh bindings: a warning prints once a binding.
        for kernel in (
            scale_then_wx,
            _w1x_then_w3x,
            _scale_then_guarded_wx,
            _scale_then_selected_wx,
            scale_then_nested_wx,
        ):
            kernel.reset()
        with gluon_cpu_codegen():
            bound = scale_then_wx.bind((x, w))
            rows = "tensor memory takes 128 rows of 128 bytes"
            pointers = ["tensor_descriptor"] * 2 + ["pointer"] * 2
            for extra, reason in (
                ({"block_sizes": [32, 64, 64, 32, 64]}, rows),
                ({"block_sizes": [32, 64, 128, 32, 128]}, rows),
                (
                    {"indexing": [*pointers, "tensor_descriptor"]},
                    "loop 4: its dot reads no ring slot",
                ),
                (
                    {"cross_loop_pipeline": "barrier"},
                    "loop 4: cross_loop_pipeline is 'barrier'",
                ),
            ):
                config = self._ring(bound, **extra, cross_loop_tmem_prefetch=[4])
                with (
                    self.subTest(**extra),
                    contextlib.redirect_stderr(io.StringIO()) as logs,
                ):
                    code = bound.to_triton_code(config)
                    self.assertNotIn("tail_fill(", code)
                    self.assertIn(reason, logs.getvalue())
            pair = _w1x_then_w3x.bind((x, w, torch.empty_like(w)))
            config = self._ring(pair, task_loop=1, cross_loop_tmem_prefetch=[4] * 2)
            with contextlib.redirect_stderr(io.StringIO()) as logs:
                code = pair.to_triton_code(config)
            self.assertIn(
                "loop 5: an earlier loop reading its tensor-memory buffer follows a "
                "dependency wait",
                logs.getvalue(),
            )
            self.assertEqual(code.count("tail_fill("), 1)
            guarded = _scale_then_guarded_wx.bind(
                (x, w, torch.empty([1], dtype=torch.int32))
            )
            # The bound loaded by pointer: the ring streams the rest.
            config = self._ring(
                guarded,
                indexing=[*pointers[:2], "pointer", *["tensor_descriptor"] * 3],
                cross_loop_tmem_prefetch=[4],
            )
            with contextlib.redirect_stderr(io.StringIO()) as logs:
                code = guarded.to_triton_code(config)
            self.assertIn(
                "loop 4: a dependency wait precedes the loop's block",
                logs.getvalue(),
            )
            self.assertNotIn("tail_fill(", code)
            selected = _scale_then_selected_wx.bind(
                (x, w.view(2, 128, 1024), torch.empty([1], dtype=torch.int32))
            )
            with contextlib.redirect_stderr(io.StringIO()) as logs:
                code = selected.to_triton_code(
                    self._ring(selected, cross_loop_tmem_prefetch=[4])
                )
            self.assertIn(
                "loop 4: A's coordinates follow a dependency wait",
                logs.getvalue(),
            )
            self.assertNotIn("tail_fill(", code)
            nested = scale_then_nested_wx.bind((x, w, torch.empty_like(w)))
            # One entry per loop in block-id order (the outer loop first, as
            # in the range_* keys); both enabled, the outer one takes a tail,
            # the inner alone none.
            self.assertEqual(
                [s.block_ids for s in nested.config_spec.cross_loop_tmem_prefetch],
                [[4], [5]],
            )
            with contextlib.redirect_stderr(io.StringIO()) as logs:
                for entry, fills in (([4, 4], 1), ([0, 4], 0)):
                    config = self._ring(
                        nested, task_loop=1, cross_loop_tmem_prefetch=entry
                    )
                    with self.subTest(entry=entry):
                        code = nested.to_triton_code(config)
                        self.assertEqual(code.count("tail_fill("), fills)
            # Once a kernel: both configs turn the inner loop away.
            self.assertEqual(
                logs.getvalue().count(
                    "cross_loop_tmem_prefetch[1]=4, which this kernel drops: "
                    "loop 5: inside another loop of its task."
                ),
                1,
            )
            with self.assertLogs(self._LOG, "INFO") as logs:
                transposed = _scale_then_wtx.bind((x, w.T.contiguous()))
            self.assertEqual(len(transposed.config_spec.cross_loop_tmem_prefetch), 0)
            self.assertIn("operand A is no load", "\n".join(logs.output))
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                "cross_loop_tmem_prefetch sets a Gluon ring's K loops' tails, but "
                "this kernel lowers no ring for this config",
            ):
                bound.to_triton_code(
                    self._ring(bound, num_stages=1, cross_loop_tmem_prefetch=[4])
                )

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_block_scales_take_from_the_tails_budget(self) -> None:
        """An nvfp4 dot in the K loop's task keeps its block scales in tensor
        memory beside the two accumulator rings (2 x 32 columns: one
        accumulator each, a worker running at most one task of each root): a
        buffer per ring slot of each (``slot_scales``), 96 columns (four slots
        of a_scale's [128, 16] of 16 and b_scale's [32, 16] of 8: Triton spreads
        each over all 128 lanes), leave 352: 11 tiles of 32 fit, 12 do not (14
        would without them)."""
        x = torch.empty([32, 1024], dtype=torch.bfloat16)
        w = torch.empty([256, 1024], dtype=torch.bfloat16)
        a = torch.empty([256, 256], dtype=torch.uint8)
        b = torch.empty([256, 32], dtype=torch.uint8)
        a_scale, b_scale = (
            torch.empty([rows, 32], dtype=torch.float8_e4m3fn) for rows in (256, 32)
        )
        with gluon_cpu_codegen():
            bound = scale_then_wx_and_nvfp4.bind((x, w, a, a_scale, b, b_scale))
            code = bound.to_triton_code(
                self._ring(bound, task_loop=1, cross_loop_tmem_prefetch=[11])
            )
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig, "384 tensor-memory columns, 352 left"
            ):
                bound.to_triton_code(
                    self._ring(bound, task_loop=1, cross_loop_tmem_prefetch=[12])
                )
        self.assertIn("_helion_gluon.tmem_dot_scaled(", code)
        self.assertEqual(code.count("tail_fill("), 1)
        self.assertEqual(code.count("slot_scales("), 2)
        self.assertIn("tail_buffers(w_ring_desc, 11, 128, 64)", code)

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_tails_share_a_buffer_per_tile_shape(self) -> None:
        """Two tasks' K loops of one tile shape fill one buffer (14 of 16 steps
        each, beside the accumulator ring they share, of two accumulators: both
        roots fill it), with more tasks than
        workers (every worker runs both roots' tasks: the first root's waits,
        ahead of the second's task loop, are not the second's); an fp16 loop
        after a bf16 one in a task takes a buffer of its own, ahead of the
        task's waits too, from the columns the first leaves (4 of 4 steps, then
        10 of 16: each root's ring one accumulator, a worker running at most
        one of its tasks)."""
        x = torch.empty([32, 1024], dtype=torch.bfloat16)
        w = torch.empty([256, 1024], dtype=torch.bfloat16)
        many = torch.empty([152 * 128, 1024], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            tasks = scale_then_two_wx.bind((x, many, torch.empty_like(many)))
            shared = tasks.to_triton_code(
                self._ring(
                    tasks,
                    block_sizes=[32, 64, *[128, 32, 64] * 2],
                    range_warp_specializes=[None, True, None, True, None],
                    cross_loop_tmem_prefetch=[14, 14],
                )
            )
            mixed = scale_then_wx_and_f16_vx.bind(
                (
                    x[:, :256],
                    w[:, :256],
                    torch.empty([32, 1024], dtype=torch.float16),
                    torch.empty([256, 1024], dtype=torch.float16),
                )
            )
            split = mixed.to_triton_code(
                self._ring(
                    mixed,
                    task_loop=2,
                    block_sizes=[32, 64, 32, 64, 128, 32, 64, 64],
                    cross_loop_tmem_prefetch=[4, 10],
                )
            )
        fills = re.findall(r"tail_fill\(.*", shared)
        self.assertEqual(len(fills), 2)
        self.assertTrue(all("_helion_ring_tail0" in fill for fill in fills))
        self.assertIn("tail_buffers(w1_ring_desc, 14, 128, 64)", shared)
        self.assertIn("acc_buffers(128, 32, 2)", shared)
        self.assertNotIn("_helion_ring_tail1", shared)
        self.assertEqual(split.count("tail_fill("), 2)
        self.assertIn("tail_buffers(w_ring_desc, 4, 128, 64)", split)
        self.assertIn("tail_buffers(v_ring_desc, 10, 128, 64)", split)
        self.assertIn("TAIL=_helion_ring_tail1", split)
        # Both fills' steps: the gated producer skips them all before its wait.
        gated = split.split("def _helion_scale_then_wx_and_f16_vx_producer1")[1]
        gated = gated.split("\ndef ")[0]
        self.assertLess(gated.rindex("ring_skip("), gated.index("ld.acquire"))


@pytest.mark.usefixtures("fake_group")
class TestRingTimeline(TestCase):
    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_an_explicit_transport_survives_a_merge(self) -> None:
        """A transport a config spells out stays when the config is merged into
        one with a ring, even where it was the rule pick (z on counters
        without a ring); the default config spells none, so the merge takes
        the ring config's pick (z's mirror)."""
        world, m, k, n = 4, 128, 64, 128
        bf16 = torch.bfloat16
        args = (
            torch.zeros(m, world * k, dtype=bf16),
            torch.zeros(256),
            torch.ones(m, k, dtype=bf16),
            torch.ones(world * k, n, dtype=bf16),
            torch.zeros(256),
            dist.group.WORLD.group_name,
            0,
        )
        kernel = helion.kernel(
            tagged_ring_exchange_kernel.fn,
            autotune_effort="none",
            static_shapes=True,
            backend="gluon",
        )
        with gluon_cpu_codegen():
            bound = kernel.bind(args)
            spec = bound.config_spec
            config = spec.default_config().config
            config.pop("range_warp_specializes")
            self.assertNotIn("cross_loop_transport", config)
            names = [entry.name for entry in spec.cross_loop_transport_entries]
            self.assertEqual(names, ["z/z_peers", "peers/symm"])
            explicit = {**config, "cross_loop_transport": ["counter", "tagged"]}
            spec.normalize(explicit)
            ruled = bound.to_triton_code(helion.Config(**{**config, **TAGGED_RING}))
            kept = bound.to_triton_code(helion.Config(**{**explicit, **TAGGED_RING}))
        self.assertEqual(ruled.count("_helion_ring.tagged_load("), 2)
        self.assertNotIn("_helion_ring.tagged_load(", kept)

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_the_compiler_picks_counters_where_pollers_do_not_fit(self) -> None:
        """Without ``cross_loop_transport`` the compiler decides, codegen's facts
        included: at 8 warps the body leaves the tagged pollers less than their
        register floor, so z's mirror takes keyed peer counters (a debug log
        says why). A spelled tagged z is honored or refused: refused."""
        world, m, k, n = 4, 128, 64, 128
        bf16 = torch.bfloat16
        args = (
            torch.zeros(m, world * k, dtype=bf16),
            torch.zeros(256),
            torch.ones(m, k, dtype=bf16),
            torch.ones(world * k, n, dtype=bf16),
            torch.zeros(256),
            dist.group.WORLD.group_name,
            0,
        )
        kernel = helion.kernel(
            tagged_ring_exchange_kernel.fn,
            autotune_effort="none",
            static_shapes=True,
            backend="gluon",
        )
        with gluon_cpu_codegen():
            bound = kernel.bind(args)
            config = bound.config_spec.default_config().config
            config.pop("range_warp_specializes")
            wide = {**config, **TAGGED_RING, "num_warps": 8}
            with self.assertLogs("helion._compiler.triton.gluon_ring", "DEBUG") as logs:
                code = bound.to_triton_code(helion.Config(**wide))
            spelled = {**wide, "cross_loop_transport": ["tagged", "tagged"]}
            with self.assertRaisesRegex(helion.exc.InvalidConfig, "tagged pollers"):
                bound.to_triton_code(helion.Config(**spelled))
        self.assertNotIn("_helion_ring.tagged_load(", code)
        self.assertIn("mirrors on keyed peer counters", "\n".join(logs.output))

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_entry_clock_joins_the_launch_state(self) -> None:
        """A timeline keeps a ring megakernel with peer launch state: only its
        entry clock joins the launch state's function, ahead of every epoch
        read (the peer launch state's too); the entry stamps stay in the body,
        and the in-band poll's spin ends a wait (its ready stamp follows)."""
        world, m, k, n = 4, 128, 64, 128
        bf16 = torch.bfloat16
        args = (
            torch.zeros(m, world * k, dtype=bf16),
            torch.zeros(256),
            torch.ones(m, k, dtype=bf16),
            torch.ones(world * k, n, dtype=bf16),
            torch.zeros(256),
            dist.group.WORLD.group_name,
            0,
        )
        kernel = helion.kernel(
            tagged_ring_exchange_kernel.fn,
            autotune_effort="none",
            static_shapes=True,
            backend="gluon",
            megakernel_timeline=os.path.join(os.getcwd(), "unused"),
        )
        with (
            gluon_cpu_codegen(),
            self.assertLogs("helion.megakernel", "INFO") as logs,
        ):
            bound = kernel.bind(args)
            config = bound.config_spec.default_config().config
            config.pop("range_warp_specializes")
            code = bound.to_triton_code(helion.Config(**{**config, **TAGGED_RING}))
        log = "\n".join(logs.output)
        self.assertIn("]: 2 tasks\n", log)
        # 148 workers' 3 words and 12 tasks' 4, 3936 bytes: rounded up.
        self.assertIn("148 workers, 12 tasks, 4 KiB a launch", log)
        self.assertEqual(code.count("_helion_ring.tagged_load("), 2)
        name = "_helion_tagged_ring_exchange_kernel"
        launch = code.split(f"def {name}_launch(")[1].split("\n@")[0]
        clock = launch.index("%globaltimer")
        self.assertLess(clock, launch.index("tile_dependency_epoch ="))
        self.assertLess(clock, launch.index("tile_dependency_peer_epoch ="))
        self.assertNotIn("atomic_max", launch)
        lines = [line for line in code.splitlines() if "# src[" not in line]
        (ready,) = [i for i, line in enumerate(lines) if "* 4 + 2)" in line]
        self.assertRegex(lines[ready - 1], r"inband_word\w*, .* = tl\.inline_asm")

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_stamps_are_stores_but_shared_words(self) -> None:
        """A timeline word one partition stamps is a plain store (an atomic on
        the task path waits behind the memory operations ahead of it); only the
        gated group's readiness word, which each of its pollers stamps, keeps
        a relaxed atomic max."""
        world, m, k, n = 4, 128, 64, 128
        bf16 = torch.bfloat16
        args = (
            torch.zeros(m, world * k, dtype=bf16),
            torch.zeros(256),
            torch.ones(m, k, dtype=bf16),
            torch.ones(world * k, n, dtype=bf16),
            torch.zeros(256),
            dist.group.WORLD.group_name,
            0,
        )
        kernel = helion.kernel(
            tagged_ring_exchange_kernel.fn,
            autotune_effort="none",
            static_shapes=True,
            backend="gluon",
            megakernel_timeline=os.path.join(os.getcwd(), "unused"),
            megakernel_timeline_steps=4,
        )
        with gluon_cpu_codegen():
            bound = kernel.bind(args)
            config = bound.config_spec.default_config().config
            config.pop("range_warp_specializes")
            code = bound.to_triton_code(helion.Config(**{**config, **TAGGED_RING}))
        name = "_helion_tagged_ring_exchange_kernel"
        functions = {
            part.split("(")[0]: part.split("\n@")[0]
            for part in code.split(f"def {name}_")[1:]
        }
        gwait = f"tile_dependency_timeline_task + {PART_NAMES.index('gwait1')})"
        pollers = [f for f in functions if f.startswith("producer1")]
        self.assertGreater(len(pollers), 1)
        for function, text in functions.items():
            stamps = [
                line.strip()
                for line in text.splitlines()
                if "= tl.atomic_max(tile_dependency_timeline" in line
            ]
            with self.subTest(function=function):
                self.assertTrue(all(gwait in line for line in stamps), stamps)
                self.assertEqual(bool(stamps), function in pollers)
        self.assertIn("= tl.store(tile_dependency_timeline_base + (", functions["body"])


@helion.kernel(autotune_effort="none", static_shapes=True, backend="gluon")
def _tagged_literal_runs_kernel(
    z: torch.Tensor,
    symm: torch.Tensor,
    x: torch.Tensor,
    w: torch.Tensor,
    s: torch.Tensor,
    group_name: hl.ProcessGroupName,
    rank: hl.constexpr,
    rotate: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``tagged_ring_exchange_kernel`` whose consumer reads its K steps as
    runs of a literal 64 from each tile's begin (its block a config's); with
    ``rotate``, the push to rank 1 takes the same columns in another lane
    order."""
    z_peers = remote_views(z, group_name)
    peers = remote_views(symm, group_name)
    out = torch.empty([z.size(0), w.size(1)], dtype=torch.float32, device=z.device)
    total = torch.empty_like(s)
    k = x.size(1)
    for tile_m in hl.tile(x.size(0)):
        rows = x[tile_m, :]
        for peer, z_peer in enumerate(z_peers):
            if rotate and peer == 1:
                cols = (hl.arange(k) + 1) % k
                # pyrefly: ignore [unsupported-operation]
                z_peer[tile_m, rank * k + cols] = x[tile_m, cols]
            else:
                # pyrefly: ignore [unsupported-operation]
                z_peer[tile_m, rank * k + hl.arange(k)] = rows
    for tile in hl.tile(s.size(0)):
        symm[tile] = s[tile]
    for tile in hl.tile(s.size(0)):
        acc = hl.zeros([tile], dtype=s.dtype)
        for peer in peers:
            acc = acc + peer[tile]
        total[tile] = acc
    for tile_m, tile_n in hl.tile([z.size(0), w.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(z.size(1)):
            run = z[tile_m, tile_k.begin + hl.arange(64)]
            acc = hl.dot(run, w[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out, total


@pytest.mark.usefixtures("fake_group")
class TestTaggedRuns(TestCase):
    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_a_run_tiles_its_dim_at_the_config_block(self) -> None:
        """T6 reads each task's runs at the config's block sizes: runs of 64
        from tile begins 64 apart tile z's columns, so the consumer polls its
        copy of z through the ring (two tagged loads)."""
        world, m, k, n = 4, 128, 64, 128
        bf16 = torch.bfloat16
        args = (
            torch.zeros(m, world * k, dtype=bf16),
            torch.zeros(256),
            torch.ones(m, k, dtype=bf16),
            torch.ones(world * k, n, dtype=bf16),
            torch.zeros(256),
            dist.group.WORLD.group_name,
            0,
            False,
        )
        _tagged_literal_runs_kernel.reset()
        with gluon_cpu_codegen():
            bound = _tagged_literal_runs_kernel.bind(args)
            config = bound.config_spec.default_config().config
            config.pop("range_warp_specializes", None)
            ring = {**config, **TAGGED_RING}
            ring["block_sizes"] = TAGGED_RING["block_sizes"][
                : len(config["block_sizes"])
            ]
            code = bound.to_triton_code(helion.Config(**ring))
        self.assertEqual(code.count("_helion_ring.tagged_load("), 2)

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_every_push_takes_one_lane_order(self) -> None:
        """Mirror words pack the lanes of rank 0's push (T7): a push to
        another rank whose lanes take the same columns in another order is no
        push of the same tile (T1)."""
        world, m, k, n = 4, 128, 64, 128
        bf16 = torch.bfloat16
        for rotate, tagged in ((False, 1), (True, 0)):
            args = (
                torch.zeros(m, world * k, dtype=bf16),
                torch.zeros(256),
                torch.ones(m, k, dtype=bf16),
                torch.ones(world * k, n, dtype=bf16),
                torch.zeros(256),
                dist.group.WORLD.group_name,
                0,
                rotate,
            )
            _tagged_literal_runs_kernel.reset()
            with self.subTest(rotate=rotate), gluon_cpu_codegen():
                bound = _tagged_literal_runs_kernel.bind(args)
                graph = bound.host_function.device_ir.tile_dependency_graph
                self.assertEqual(len(graph.tagged_candidate_ids), tagged)


class TestPartitionStamps(TestCase):
    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_partition_stamps_only_add_statements(self) -> None:
        """megakernel_timeline_steps: off, no partition stamps (the timeline's
        own code); on, each producer stamps its puts, the MMA partition its
        dots (a scaled dot from within) and accumulator commits, the body its
        accumulator takes, and dropping the timeline's statements leaves the
        code as off."""
        x = torch.empty([32, 1024], dtype=torch.bfloat16)
        w = torch.empty([256, 1024], dtype=torch.bfloat16)
        a = torch.empty([256, 256], dtype=torch.uint8)
        b = torch.empty([256, 32], dtype=torch.uint8)
        scales = [torch.empty([n, 32], dtype=torch.float8_e4m3fn) for n in (256, 32)]
        cases = (
            (scale_then_wx, (x, w), -1, "_helion_gluon.stamp_dot("),
            (scale_then_wx_and_nvfp4, (x, w, a, scales[0], b, scales[1]), 1, "stamp=("),
        )
        for source, args, task_loop, dot in cases:
            codes = []
            for steps in (0, 4):
                kernel = helion.kernel(
                    source.fn,
                    static_shapes=True,
                    backend="gluon",
                    megakernel_timeline=os.path.join(os.getcwd(), "unused"),
                    megakernel_timeline_steps=steps,
                )
                with gluon_cpu_codegen():
                    bound = kernel.bind(args)
                    config = gluon_tail_ring_config(bound, task_loop=task_loop)
                    codes.append(bound.to_triton_code(helion.Config(**config)))
            off, on = codes
            self.assertNotIn("stamp_put(", off)
            self.assertNotIn("'parts'", off)
            name = f"_helion_{source.name}"
            functions = {
                role: on.split(f"def {name}_{role}(")[1].split("\n@")[0]
                for role in ("producer0", "producer1", "mma", "body")
            }
            for role in ("producer0", "producer1"):
                self.assertIn("_helion_gluon.stamp_put(", functions[role])
            self.assertIn(dot, functions["mma"])
            commit, acc = (f"tile_dependency_timeline_task + {i})" for i in (4, 5))
            self.assertIn(commit, functions["mma"])
            self.assertIn(acc, functions["body"])

            def code(text: str) -> list[str]:
                return [
                    re.sub(r", stamp=\(.*\)\)$", ")", line)
                    for line in text.splitlines()
                    if "tile_dependency_timeline" not in line.split("stamp=")[0]
                    and "_timeline=" not in line
                    and not line.lstrip().startswith("#")
                ]

            self.assertEqual(code(on), code(off))


@pytest.mark.usefixtures("fake_group")
class TestInbandHold(TestCase):
    """Where the in-band scatter hold runs in a ring megakernel: the wait for
    every rank to start this launch before a scatter may overwrite rows the
    last launch read unwritten (test_cross_loop_scheduler has the static
    case)."""

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_hold_waits_in_the_storing_partition(self) -> None:
        """In a ring megakernel only the partition that issues the scatter
        stores waits for the hold; the gated producer of the scattered rows'
        operand waits only for that operand."""
        args = (
            torch.zeros(512, 128, dtype=torch.bfloat16),
            torch.zeros(4, 128, 256, dtype=torch.bfloat16),
            torch.zeros(256, 128, dtype=torch.bfloat16),
            torch.zeros(4, 128, dtype=torch.int32),
            torch.zeros(1, dtype=torch.int32),
            dist.group.WORLD.group_name,
        )
        scatter_ring_kernel.reset()
        with gluon_cpu_codegen():
            bound = scatter_ring_kernel.bind(args)
            config = bound.config_spec.default_config().config
            config.pop("range_warp_specializes")
            code = bound.to_triton_code(
                helion.Config(**{**config, **TAGGED_RING, "block_sizes": [64, 64]})
            )
        name = "_helion_scatter_ring_kernel"
        holds = {
            function.group(1): function.group(2).count("_hold_after_fallback(")
            for function in re.finditer(
                rf"^def {name}(_\w+)?\((.*?)(?=^def |\Z)",
                code,
                re.MULTILINE | re.DOTALL,
            )
        }
        self.assertIn("_producer1", holds)
        self.assertEqual({part for part, n in holds.items() if n}, {"_body"}, holds)
        self.assertEqual(holds["_body"], 1)


def _bodies(code: str) -> dict[str, str]:
    """Each generated function's body (its signature dropped), by name."""
    return {
        fn.name: "\n".join(ast.unparse(st) for st in fn.body)
        for fn in ast.parse(code).body
        if isinstance(fn, ast.FunctionDef)
    }


@skipIfRefEager("reads compiler state, which ref mode does not build")
class TestFilledOperand(TestCase):
    def test_a_filled_group_without_a_producer(self) -> None:
        """A filled operand whose gating group no producer streams (every other
        operand is ungated) takes no producer for it: on the channel's steps
        without a fill (the first K loop's, which a fill follows), the body
        arrives for that group (``ring_pass``) and the weight producer only
        waits for the slot."""
        x = torch.empty([64, 512], dtype=torch.bfloat16)
        w = torch.empty([256, 512], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            bound = wx_then_scaled_vx.bind((x, w, w))
            slots = len(bound.config_spec.range_warp_specialize)
            code = bound.to_triton_code(
                helion.Config(
                    **_RING,
                    block_sizes=[128, 32, 64, 64],
                    range_warp_specializes=[True] * slots,
                )
            )
        functions = _bodies(code)
        prefix = "_helion_wx_then_scaled_vx"
        self.assertNotIn(f"{prefix}_producer1", functions)
        fill = re.search(
            r"_helion_ring\.ring_fill\(\w+, (\w+), ", functions[f"{prefix}_body"]
        )
        assert fill is not None
        (full,) = fill.groups()
        producer = functions[f"{prefix}_producer0"]
        self.assertRegex(producer, rf"ring_skip\({full}, \w+, \w+, \w+, \w+, False\)")
        self.assertRegex(
            functions[f"{prefix}_body"], rf"ring_pass\({full}, \w+, \w+, \w+, 1\)"
        )
        self.assertRegex(
            functions[prefix], rf"{full} = _helion_ring\.ring_barriers\(\w+, 2\)"
        )
        self.assertIn("def _helion_wx_then_scaled_vx_mma(", code)
        self.assertNotIn("_helion_gluon.stage(", code)

    def test_a_filled_group_streamed_on_the_channel(self) -> None:
        """A computed operand whose gating group another dot of the channel
        streams (the first root's output through a projection, gated) is not
        filled: the body could not arrive for that group at the steps it
        passes.  The kernel is generated again with the ring but no fills
        (``RingFallback`` "fills"), that dot issuing from the body, whether the
        two dots are roots of their own or share a K loop."""
        x = torch.empty([64, 1024], dtype=torch.bfloat16)
        g = torch.empty([1024], dtype=torch.bfloat16)
        w = torch.empty([256, 1024], dtype=torch.bfloat16)
        for kernel, block_sizes in (
            (gated_wy_then_scaled_vx, [64, 64, 128, 32, 64, 128, 32, 64]),
            (gated_wy_beside_scaled_vx, [64, 64, 128, 32, 64]),
        ):
            with self.subTest(kernel=kernel.name), gluon_cpu_codegen():
                bound = kernel.bind((x, g, w, w))
                slots = len(bound.config_spec.range_warp_specialize)
                with self.assertLogs(
                    "helion._compiler.triton.gluon_ring", level="INFO"
                ) as logs:
                    code = bound.to_triton_code(
                        helion.Config(
                            **_RING,
                            block_sizes=block_sizes,
                            num_warps=4,
                            range_warp_specializes=[True] * slots,
                            cross_loop_pipeline="static",
                        )
                    )
                self.assertTrue(
                    any("gluon ring fills disabled" in line for line in logs.output)
                )
                self.assertFalse(
                    any("gluon ring disabled" in line for line in logs.output)
                )
                self.assertNotIn("_helion_ring.ring_fill(", code)
                self.assertIn(f"def _helion_{kernel.name}_mma(", code)
                self.assertIn("_helion_gluon.stage(", code)

    def test_barrier_mode_skips_once_a_step(self) -> None:
        """Under barrier mode (phase loops sharing the roots' statements) a
        filled operand of the second root (the first root's output, a plain
        load there, doubled) gets the weight producer's arrival once on each
        of the first root's steps."""
        x = torch.empty([128, 1024], dtype=torch.bfloat16)
        w = torch.empty([1024, 128], dtype=torch.bfloat16)
        v = torch.empty([128, 128], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            bound = mm_then_scaled_mm.bind((x, w, v))
            slots = len(bound.config_spec.range_warp_specialize)
            code = bound.to_triton_code(
                helion.Config(
                    **_RING,
                    block_sizes=[128, 128, 64, 128, 64, 64],
                    num_warps=4,
                    range_warp_specializes=[True] * slots,
                    cross_loop_pipeline="barrier",
                )
            )
        self.assertIn("_helion_ring.ring_fill(", code)
        self.assertNotIn("def _helion_mm_then_scaled_mm_producer1(", code)
        self.assertIn("ring_skip(", code)
        self.assertNotRegex(code, r"ring_skip\([^\n]*\n *_helion_ring\.ring_skip\(")


@helion.kernel(static_shapes=True, backend="gluon")
def _mm_prefetch_scale(
    x: torch.Tensor, y: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """``live_mm_scale_mm``'s first two roots, a code prefetch between them:
    guarded roots, the second waiting on the first key by key."""
    m, k = x.size()
    _, n = y.size()
    h = torch.zeros([m, n], dtype=torch.float32, device=x.device)
    h_sum = torch.zeros([n // 128, m], dtype=torch.float32, device=x.device)
    scaled = torch.zeros([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_n, tile_m in hl.tile([n, m], block_size=[128, None]):
        if tile_m.begin < rows[0]:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
            h[tile_m, tile_n] = acc
            h_sum[tile_n.id, tile_m] = torch.sum(acc, dim=1)
    hl.prefetch_code()
    for tile_c, tile_r in hl.tile([n, m], block_size=[64, None]):
        if tile_r.begin < rows[1]:
            total = torch.sum(h_sum[:, tile_r], dim=0)
            scaled[tile_r, tile_c] = (h[tile_r, tile_c] * total[:, None]).to(
                torch.bfloat16
            )
    return scaled


def _claimed_live_mm_scale_mm() -> tuple[BoundKernel, dict[str, Any]]:
    """``live_mm_scale_mm`` over 64 row tiles, bound on CPU, and a claimed ring
    config of it."""
    args = (
        torch.empty([128 * 64, 128], dtype=torch.bfloat16),
        torch.empty([128, 512], dtype=torch.bfloat16),
        torch.empty([512, 512], dtype=torch.bfloat16),
        torch.empty([2], dtype=torch.int32),
    )
    with gluon_cpu_codegen():
        bound = live_mm_scale_mm.bind(args)
    return bound, {
        **_RING,
        "block_sizes": [128, 64, 128, 128, 64],
        "cross_loop_pipeline": "dynamic",
    }


@skipIfRefEager("reads compiler state, which ref mode does not build")
class TestClaimGroups(TestCase):
    def test_claim_groups_by_hand(self) -> None:
        """``cross_loop_claim_groups`` is a hand override the search never
        proposes: a bool whatever the pipeline, False no entry, kept only for
        dynamic workers under a ring; on a ring that falls back at codegen it is
        an error, as the other hand-set ring overrides are."""
        bound, ring = _claimed_live_mm_scale_mm()
        spec = bound.config_spec
        self.assertNotIn(
            "cross_loop_claim_groups", {d.name for d in spec.iter_search_dimensions()}
        )
        config = {**ring, "cross_loop_claim_groups": True}
        spec.normalize(config)
        self.assertIs(config["cross_loop_claim_groups"], True)
        for off in (
            {"cross_loop_claim_groups": False},
            {"cross_loop_claim_groups": True, "cross_loop_pipeline": "static"},
            {"cross_loop_claim_groups": True, "num_stages": 1},  # no ring
        ):
            config = {**ring, **off}
            spec.normalize(config)
            self.assertNotIn("cross_loop_claim_groups", config)
        for wrong, pipeline in itertools.product((1, "yes"), ("dynamic", "static")):
            with (
                self.subTest(cross_loop_claim_groups=wrong, pipeline=pipeline),
                self.assertRaises(helion.exc.InvalidConfig),
            ):
                spec.normalize(
                    {
                        **ring,
                        "cross_loop_claim_groups": wrong,
                        "cross_loop_pipeline": pipeline,
                    }
                )
        # Tensor descriptors for stores only: a ring by the config, none at
        # codegen (no load streams through it), so the key is an error there.
        indexing = ["pointer"] * len(ring["indexing"])
        for fact in spec.memory_op_facts:
            if fact.kind == "store":
                indexing[fact.indexing_index] = "tensor_descriptor"
        ring["indexing"] = indexing
        with (
            gluon_cpu_codegen(),
            self.assertRaisesRegex(helion.exc.InvalidConfig, "cross_loop_claim_groups"),
        ):
            bound.to_triton_code(helion.Config(**ring, cross_loop_claim_groups=True))

    def test_a_light_ticket_paces_the_next_claim(self) -> None:
        """A group root reading only through plain loads (``live_mm_scale_mm``'s
        scaling root, its ``h_sum`` and ``h`` reads pointers) has no step on the
        claiming producer's channel: after its ticket the producer's step count
        is still the mark, so ``task_pace`` waits until its worker took it.
        The roots with a dot on the ring (the matmuls, roots 0 and 2) are its
        streaming roots: the second matmul's keys follow the first's 64."""
        bound, ring = _claimed_live_mm_scale_mm()
        ring["indexing"] = ["tensor_descriptor"] * 13
        ring["indexing"][6:8] = ["pointer", "pointer"]  # h_sum and h
        with (
            gluon_cpu_codegen(),
            self.assertLogs("helion._compiler.cross_loop_codegen", "INFO") as logs,
        ):
            code = bound.to_triton_code(
                helion.Config(**ring, cross_loop_claim_groups=True)
            )
        match = re.search(r"_group_claim\([^,]+, (\d+),", code)  # the workers
        assert match is not None
        wave = -(-int(match[1]) // 4)  # the scaling root: a wave of 4-task keys
        self.assertIn(f"(key lags [0, {wave}, 64] rounds)", "\n".join(logs.output))
        claimer = _bodies(code)["_helion_live_mm_scale_mm_producer0"]
        loop = claimer.split("while tile_dependency_claim >> 32 < 3:", 1)[1]
        # Steps for the matmuls' tickets (roots 0 and 2), none for root 1's.
        self.assertEqual(loop.count("_helion_ring_step0 = _helion_ring_step0 + 1"), 2)
        self.assertNotIn("tile_dependency_claim >> 32 == 1", loop)
        self.assertIn(
            "_helion_ring.task_pace(_helion_task_empty, _helion_task_step, "
            "_helion_task_S, _helion_ring_step0 == _helion_task_mark)",
            loop,
        )

    def test_a_group_ends_before_a_code_prefetch(self) -> None:
        """A claim group ends before the root a code prefetch precedes, as before
        a trigger's, so that the prefetch runs between the roots' tasks: these
        roots would otherwise claim one stream."""
        x = torch.empty([128 * 64, 128], dtype=torch.bfloat16)
        y = torch.empty([128, 512], dtype=torch.bfloat16)
        rows = torch.empty([2], dtype=torch.int32)
        config = helion.Config(
            **_RING,
            block_sizes=[128, 64, 64],
            cross_loop_pipeline="dynamic",
            cross_loop_claim_groups=True,
        )
        with gluon_cpu_codegen():
            code = _mm_prefetch_scale.bind((x, y, rows)).to_triton_code(config)
        self.assertNotIn("_group_claim(", code)
        self.assertEqual(code.count("helion_dist_utils._claim("), 2)
        # Claimed dispatch's resident workers count readers from the last.
        rank = "tl.num_programs(0) - 1 - tl.program_id(0)"
        self.assertEqual(code.count(f"helion_prefetch_code.prefetch_code({rank})"), 1)


class TestWorkerRegisters(TestCase):
    def test_floors_then_the_lowest_warpgroup_takes_the_surplus(self) -> None:
        """Every warpgroup starts at its workers' highest floor; while the body
        keeps the cap, the lowest-budget warpgroup grows by 8.  (A worker of
        two warps or more holds tensors, by the warp rule.)"""

        def rule(body_warps: int, workers: list, ctas: int = 1) -> tuple:
            floors = [gluon_ring._floor(s, False, w > 1) for w, s in workers]
            n = len(workers)
            return gluon_ring._allocate(body_warps, workers, floors, [False] * n, ctas)

        ring = [(2, False), (2, False), (4, True)]
        self.assertEqual(
            [gluon_ring._floor(s, False, w > 1) for w, s in ring], [40, 40, 48]
        )
        # A 4-warp body past the cap: the warpgroups grow, lowest first.
        self.assertEqual(rule(4, ring), ([2, 0, 1], [128, 120, 120], 256))
        # A one-warp claimer (at setmaxnreg's minimum) grows with them.
        self.assertEqual(
            rule(4, [*ring, (1, False)]), ([2, 0, 1, 3], [88, 88, 88, 80], 256)
        )
        # An 8-warp body below the cap keeps the floors' leftover: 208.
        self.assertEqual(rule(8, ring), ([2, 0, 1], [48, 40, 40], 208))
        # Two CTAs a SM halve each one's register file: 152 left.
        self.assertEqual(rule(4, ring, 2), ([2, 0, 1], [48, 40, 40], 152))
        # Scalar (one-warp) partitions start at 24.
        scalar = [(1, False), (1, False), (1, False)]
        self.assertEqual(rule(8, scalar), ([0, 1, 2], [24, 24, 24], 240))

    def test_unswizzled_slot_keeps_whole_rows(self) -> None:
        """A tcgen05.cp scale slot keeps its contiguous rows as the TMA box
        (16-byte rows stream slower) in an explicit swizzle-free layout."""

        scales = torch.zeros([4, 2, 64, 256], dtype=torch.uint8)
        desc = gluon_ring.ring_descriptor(
            scales, [4, 2, 64, 256], [32768, 16384, 256, 1], [1, 2, 8, 256], False
        )
        self.assertEqual(list(desc.block_shape), [1, 2, 8, 256])
        self.assertEqual(desc.layout.swizzle_byte_width, 0)

    def test_tagged_pollers_take_only_what_the_body_leaves(self) -> None:
        """Tagged pollers start at their floor; the ring keeps them only beside
        a body they leave its cap (``_Region.registers``)."""

        # Two pollers (the gated producer and one added) beside the weights
        # producer and the MMA side; a 4-warp body stays at the cap.
        ring = [(2, False), (2, False), (2, False), (4, True)]
        polls = [False, True, True, False]
        floors = [
            gluon_ring._floor(s, p, w > 1)
            for (w, s), p in zip(ring, polls, strict=True)
        ]
        self.assertEqual(floors, [40, 104, 104, 48])
        self.assertEqual(
            gluon_ring._allocate(4, ring, floors, [False] * 4),
            ([3, 1, 2, 0], [80, 104, 104, 72], 256),
        )
        # An 8-warp body would drop below the cap: no tagging.
        self.assertLess(gluon_ring._allocate(8, ring, floors, [False] * 4)[2], 256)

    def test_worker_registers_by_hand(self) -> None:

        # normalize: an empty list is the rule's; budgets outside setmaxnreg's
        # range (multiples of 8 in [24, 256]) are rejected.
        spec = ConfigSpec(backend=GluonBackend())
        config = {"worker_registers": []}
        spec.normalize(config)
        self.assertNotIn("worker_registers", config)
        # A hand override only: the search never proposes it.
        self.assertNotIn(
            "worker_registers", {d.name for d in spec.iter_search_dimensions()}
        )
        self.assertNotIn("worker_registers", spec.default_config().config)
        for wrong in ([20, 72], [60, 72], 64):
            with (
                self.subTest(worker_registers=wrong),
                self.assertRaises(helion.exc.InvalidConfig),
            ):
                spec.normalize({"worker_registers": wrong})

    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_worker_registers_reach_their_partitions(self) -> None:
        """``worker_registers`` sets the workers' budgets, one per worker in the
        order the ring makes them (producers, then the MMA side), packed into
        warpgroups, each at its highest (setmaxnreg is a warpgroup's); an empty
        list is the rule's, another count or budgets that leave the body too
        few are rejected. A multi-warp worker (a partition that computes
        tensors) grows into what the capped body cannot take."""
        x = torch.empty([256, 512], dtype=torch.bfloat16)
        y = torch.empty([512, 128], dtype=torch.bfloat16)
        config = {
            **_RING,
            "block_sizes": [128, 64, 64],
            "range_warp_specializes": [None, True],  # a producer and the MMA side
        }
        with gluon_cpu_codegen():
            bound = dot_mm.bind((x, y))
            default = bound.to_triton_code(helion.Config(**config))
            producer, mma = sorted(_worker_budgets(default), key=lambda n: "mma" in n)
            self.assertTrue(producer.endswith("producer0") and mma.endswith("mma"))
            code = bound.to_triton_code(
                helion.Config(**config, worker_registers=[56, 72])
            )
            budgets = _worker_budgets(code)
            # One warpgroup: both at its highest, the higher budget first.
            self.assertEqual((budgets[producer][1], budgets[mma][1]), (72, 72))
            self.assertEqual(list(budgets), [mma, producer])
            self.assertEqual(
                bound.to_triton_code(helion.Config(**config, worker_registers=[])),
                default,
            )
            with self.assertRaisesRegex(helion.exc.InvalidConfig, "3 values for 2"):
                bound.to_triton_code(
                    helion.Config(**config, worker_registers=[56, 72, 32])
                )
            # Two CTAs a SM: budgets the body cannot keep setmaxnreg's minimum beside.
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig, "leave the body 24 registers a thread short"
            ):
                bound.to_triton_code(
                    helion.Config(
                        **{**config, "num_sm_multiplier": 2},
                        worker_registers=[256, 256],
                    )
                )
            # One stage lowers no ring: the budgets would name no workers.
            with self.assertRaisesRegex(helion.exc.InvalidConfig, "lowers no ring"):
                bound.to_triton_code(
                    helion.Config(
                        **{**config, "num_stages": 1}, worker_registers=[56, 72]
                    )
                )
            self.assertNotIn(
                "warp_specialize",
                bound.to_triton_code(
                    helion.Config(**{**config, "num_stages": 1}, worker_registers=[])
                ),
            )
            # A block-scaled dot whose scales reach tensor memory through
            # registers gives the MMA side 4 warps: it and the one-warp producer
            # grow into the body's surplus, the lowest first.
            x = torch.empty([256, 256], dtype=torch.uint8)
            y = torch.empty([256, 128], dtype=torch.uint8)
            x_scale, y_scale = (
                torch.empty([rows, 32], dtype=torch.float8_e4m3fn)
                for rows in (256, 128)
            )
            nvfp4 = nvfp4_mm.bind((x, x_scale, y, y_scale))
            nvfp4_config = {**config, "block_sizes": [128, 64], "num_stages": 3}
            code = nvfp4.to_triton_code(helion.Config(**nvfp4_config))
            # Hand-set budgets are reordered, never grown.
            manual = nvfp4.to_triton_code(
                helion.Config(**nvfp4_config, worker_registers=[24, 88])
            )
            # A ring that falls back names its reason.
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                "lowers no ring for this config \\(its ring fell back: no TMA load",
            ):
                bound.to_triton_code(
                    helion.Config(
                        **{
                            **config,
                            "indexing": ["pointer", "pointer", "tensor_descriptor"],
                        },
                        worker_registers=[56, 72],
                    )
                )
        self.assertEqual(list(_worker_budgets(code).values()), [(4, 128), (1, 120)])
        self.assertEqual(list(_worker_budgets(manual).values()), [(4, 88), (1, 24)])

    def test_pins_pack_for_the_body(self) -> None:
        """Pinned budgets keep their values and pack, within each warp count,
        in the order that leaves the body the most; warpgroups without pins
        still grow."""

        ring = [(2, False), (2, False), (2, False), (4, True)]
        # Given in this order the pins would leave the body 16 (below
        # setmaxnreg's minimum); packed, 24.
        manual = [24, 32, 208, 256]
        self.assertEqual(gluon_ring._body_registers(4, ring, manual), 16)
        order, regs, body = gluon_ring._allocate(4, ring, manual, [True] * 4)
        self.assertEqual((sorted(regs), body), ([24, 208, 208, 256], 24))
        # The high-budget one-warp claimer (240) shares the padding's warpgroup
        # with the highest two-warp budget (48), so the two 24s share a cheap
        # one (highest budget first would pair a 24 with the claimer: body 8).
        claimed = [*ring, (1, False)]
        pins = [24, 24, 48, 216, 240]
        self.assertEqual(gluon_ring._allocate(4, claimed, pins, [True] * 5)[2], 32)
        # A warpgroup without pins beside pinned ones grows into the surplus.
        _, regs, body = gluon_ring._allocate(
            4, [*ring, (4, False)], [40, 40, 40, 48, 24], [True] * 4 + [False]
        )
        self.assertEqual((regs, body), ([48, 96, 40, 40, 40], 256))

    def test_a_step_waits_once_per_block(self) -> None:
        """Every operand of a step shares the slot's full barrier: only the
        block's first acquire of the step waits; one after the step counter
        moves, in a nested block or after it waits again."""

        def acquire(slot: str) -> str:
            return f"{slot} = _helion_ring.ring_acquire(r, full, e, step, S, d, (), True, B, X)"

        body = ast.parse(
            "\n".join(
                [
                    acquire("a"),
                    acquire("b"),
                    "step = step + 1",
                    acquire("c"),
                    "for k in range(n):",
                    f"    {acquire('d')}",
                    f"    {acquire('f')}",
                    acquire("g"),
                ]
            )
        ).body
        gluon_ring._first_waits(body)
        skipped = {
            ast.unparse(statement.targets[0])
            for statement in ast.walk(ast.Module(body=body, type_ignores=[]))
            if isinstance(statement, ast.Assign)
            and "WAIT=False" in ast.unparse(statement)
        }
        self.assertEqual(skipped, {"b", "f"})


@helion.kernel(static_shapes=True, backend="gluon")
def _two_reads_then_publish(
    x: torch.Tensor, z: torch.Tensor, part: torch.Tensor, aux: torch.Tensor
) -> torch.Tensor:
    """A task reading two ring slots into registers (``z``'s row and that of
    ``part``, which the first root writes), then storing what the last root
    reads (its publication) and ``aux``, which nothing in the launch reads."""
    rows, _ = x.size()
    mid = torch.empty_like(part)
    out = torch.empty_like(part)
    for tile_r in hl.tile(rows, block_size=1):
        part[tile_r.begin, :] = x[tile_r.begin, :] * 2.0
    for tile_r in hl.tile(rows, block_size=1):
        a = z[tile_r.begin, :]
        b = part[tile_r.begin, :]
        aux[tile_r.begin, :] = a * b
        mid[tile_r.begin, :] = a + b
    for tile_r in hl.tile(rows, block_size=1):
        out[tile_r.begin, :] = mid[tile_r.begin, :] * 3.0
    return out


@skipIfRefEager("reads generated code")
class TestRingSteps(TestCase):
    def test_reads_keep_their_steps_past_the_publication(self) -> None:
        """The task publishes ahead of its store of ``aux``, which trails, but
        not its first read's step: the reads' step counters are one channel
        counter once the ring kernel names them, so the second read's acquire
        follows the first read's increment.  Each partition takes one ring
        step per read (the second root's two, between each root's one)."""
        args = tuple(torch.empty([8, 128]) for _ in range(4))
        with gluon_cpu_codegen():
            code = _two_reads_then_publish.bind(args).to_triton_code(
                helion.Config(**_RING, cross_loop_pipeline="dynamic")
            )
        functions = {
            fn.name: ast.unparse(fn)
            for fn in ast.parse(code).body
            if isinstance(fn, ast.FunctionDef)
        }
        prefix = "_helion__two_reads_then_publish"
        body = functions[f"{prefix}_body"]
        mid, aux = (body.index(f"descriptor({t}_desc") for t in ("mid", "aux"))
        self.assertLess(body.index("atomic_add", mid), aux)
        for name in ("body", "producer0", "producer1"):
            steps = re.findall(
                r"ring_(?:acquire|put|skip)\(|_helion_ring_step0 \+ 1",
                functions[f"{prefix}_{name}"],
            )
            self.assertEqual(
                ["+" if s.endswith("+ 1") else "S" for s in steps], ["S", "+"] * 4, name
            )


@helion.kernel(static_shapes=True, backend="gluon")
def _rereads_last_iteration(x: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            # The first 16 columns, which the first iteration stores.
            first = scratch[tile_m, 0:16].sum(-1, keepdim=True)
            out[tile_m, tile_n] = first + x[tile_m, tile_n]
            scratch[tile_m, tile_n] = x[tile_m, tile_n]
    return out


class TestPartitionWaits(TestCase):
    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_a_first_access_barrier_fence_covers_what_it_orders(self) -> None:
        """The barrier before a loop's first access of ``scratch`` (a load the
        previous iteration's later store reaches) is emitted before any access
        registers ``scratch``'s or ``x``'s argument; its fence still orders
        reads of ``scratch`` only, so a partition reading ``x`` alone drops
        it."""
        x, scratch = torch.randn(32, 64), torch.zeros(32, 64)
        emitted: list[tuple[object, str]] = []
        emit = loop_dependency_checker.emit_intra_loop_raw_barrier

        def spy(state: object, *args: object, **kwargs: object) -> None:
            roles = state.device_function.sync_roles  # pyrefly: ignore
            before = set(roles)
            emit(state, *args, **kwargs)  # pyrefly: ignore
            # The load's barrier (the store's orders what other threads read).
            if state.fx_node.target is hl.load:  # pyrefly: ignore
                emitted.extend((state.device_function, n) for n in set(roles) - before)  # pyrefly: ignore

        with gluon_cpu_codegen():
            bound = _rereads_last_iteration.bind((x, scratch))
            config = bound.config_spec.default_config()
            config.config.update(block_sizes=[16, 16], indexing="tensor_descriptor")
            with patch.object(
                loop_dependency_checker, "emit_intra_loop_raw_barrier", spy
            ):
                bound.to_triton_code(config)
        ((function, fence),) = [
            (function, name)
            for function, name in emitted
            if function.sync_roles[name].kind == "wait"  # pyrefly: ignore
        ]
        wait = ast.parse(f"{fence} = 0").body[0]
        host = bound.host_function
        fakes = {
            origin.host_str(): fake for fake, origin in host.tensor_to_origin.items()
        }
        with bound.env, host:
            named = frozenset(_argument_allocations(function).values())  # pyrefly: ignore
            scratch_reads = frozenset([_allocation(fakes["scratch"])])
            x_reads = frozenset([_allocation(fakes["x"])])
            self.assertTrue(gluon_ring._orders(function, wait, scratch_reads, named))  # pyrefly: ignore
            self.assertFalse(gluon_ring._orders(function, wait, x_reads, named))  # pyrefly: ignore

    def test_body_drops_waits_its_ring_acquires_cover(self) -> None:
        """A consumer's ``ring_acquire`` repeats the producer's ``ring_put``
        arguments (the slot's descriptor and coordinates) but reads shared memory
        only: a wait ordering nothing else the body reads is dropped (the producer
        loading the slot keeps it); a wait also ordering the root's barrier
        publication, or a plain load of the same allocation, keeps it."""

        class Function:
            def __init__(self) -> None:
                self.sync_roles = {
                    "reads": SyncRole("wait", covers=frozenset([1])),
                    "publishes": SyncRole(
                        "wait", covers=frozenset([1]), publication=True
                    ),
                }

            def sync_names(self, *kinds: str) -> set[str]:
                return {n for n, r in self.sync_roles.items() if r.kind in kinds}

        def kept(wait: str, plain_load: bool = False) -> bool:
            body = ast.parse(
                f"{wait} = 0\n"
                "slot = _helion_ring.ring_acquire(buf, full, empty, step, S, "
                "c_ring_desc, (tl.cast(o, tl.int32),), True, nbytes, box)\n"
                "v = _helion_ring.ring_read(slot, empty, step, S, True)\n"
                + ("u = tl.load(c + o)\n" if plain_load else "")
                + "tl.store(out + o, v)\n"
            ).body
            # c_ring_desc and c name allocation 1, out allocation 2.
            names = {"c_ring_desc": 1, "c": 1, "out": 2}
            with patch.object(gluon_ring, "_argument_allocations", return_value=names):
                result = gluon_ring._without_waits(body, Function(), frozenset())  # pyrefly: ignore
            return any(
                isinstance(st, ast.Assign) and wait in gluon_ring._stored_names([st])
                for st in result
            )

        self.assertFalse(kept("reads"))
        self.assertTrue(kept("publishes"))
        self.assertTrue(kept("reads", plain_load=True))

    def test_partitions_keep_only_waits_ordering_their_reads(self) -> None:
        """A partition keeps a wait only if it orders a read the partition makes;
        a wait also ordering its root's barrier publication stays in the body,
        which makes every publication; an unannotated wait, or one covering an
        allocation no tensor argument names, orders everything."""

        class Function:
            def __init__(self) -> None:
                self.sync_roles = {
                    "reads": SyncRole("wait", covers=frozenset([1])),
                    "publishes": SyncRole(
                        "wait", covers=frozenset([1]), publication=True
                    ),
                    "unknown": SyncRole("wait"),
                    "unnamed": SyncRole("wait", covers=frozenset([3])),
                }

            def sync_names(self, *kinds: str) -> set[str]:
                return {n for n, r in self.sync_roles.items() if r.kind in kinds}

        def orders(name: str, reads: frozenset[int], publishes: bool) -> bool:
            wait = ast.parse(f"{name} = 0").body[0]
            # The tensor arguments name allocations 1 and 2.
            named = frozenset([1, 2])
            return gluon_ring._orders(Function(), wait, reads, named, publishes)  # pyrefly: ignore

        # The weight producer (reads 2) drops both covered waits ...
        self.assertFalse(orders("reads", frozenset([2]), False))
        self.assertFalse(orders("publishes", frozenset([2]), False))
        # ... the gated producer (reads 1) keeps them ...
        self.assertTrue(orders("reads", frozenset([1, 2]), False))
        self.assertTrue(orders("publishes", frozenset([1]), False))
        # ... and the body keeps the publication's even with no read after it.
        self.assertFalse(orders("reads", frozenset(), True))
        self.assertTrue(orders("publishes", frozenset(), True))
        self.assertTrue(orders("unknown", frozenset([2]), False))
        self.assertTrue(orders("unnamed", frozenset([2]), False))


class TestBarrierMode(TestCase):
    @skipIfRefEager("reads compiler state, which ref mode does not build")
    def test_other_roots_writes_stay_plain_loads(self) -> None:
        """Barrier mode orders the roots by a grid barrier only the body runs,
        with no dependency waits a producer could keep: the first root's
        output, which the second dot reads, stays a plain load in the body
        (no gated producer, so no skips), where the static pipeline streams it
        from the gated producer, which skips the first root's steps."""
        x = torch.empty([128, 8192], dtype=torch.bfloat16)
        w = torch.empty([8192, 128], dtype=torch.bfloat16)
        v = torch.empty([128, 128], dtype=torch.bfloat16)
        codes = {}
        with gluon_cpu_codegen():
            bound = mm_then_mm.bind((x, w, v))
            slots = len(bound.config_spec.range_warp_specialize)
            for pipeline in ("barrier", "static"):
                codes[pipeline] = bound.to_triton_code(
                    helion.Config(
                        **_RING,
                        block_sizes=[128, 128, 64, 128, 64, 64],
                        num_warps=4,
                        range_warp_specializes=[True] * slots,
                        cross_loop_pipeline=pipeline,
                    )
                )
        gated = "def _helion_mm_then_mm_producer1("
        barrier, static = codes["barrier"], codes["static"]
        self.assertIn("warp_specialize", barrier)
        self.assertIn("x_grid_barrier(", barrier)
        self.assertNotIn(gated, barrier)
        self.assertNotIn("ring_skip(", barrier)
        self.assertIn(gated, static)
        self.assertEqual(static.count("ring_skip("), 1)


class TestGluonWithoutSlp(TestCase):
    def test_a_helion_gluon_llvm_stage_runs_without_slp(self) -> None:
        """Chained with the TMA cache policy pass, the stage hook runs a Helion
        Gluon kernel's LLVM stage on sm_100 and later with optimize_module's
        ``disable_slp_vectorizer`` forced (the switch Triton sets for sm_80) and
        its PTX stage through the TMA pass; a Triton kernel's, another Gluon
        kernel's, or one before sm_100 keeps make_llir's choice."""
        import triton
        from triton._C.libtriton import llvm
        from triton.backends.compiler import Language

        from helion.runtime.triton import gluon_slp
        from helion.runtime.triton import tma_cache_policy
        from helion.runtime.triton.stage_hooks import install

        def make_llir(src: object, metadata: object) -> str:
            llvm.optimize_module(src, metadata, disable_slp_vectorizer=False)
            return "llir"

        seen: list[bool] = []
        with (
            mock.patch.object(triton.knobs.runtime, "add_stages_inspection_hook", None),
            mock.patch.object(
                gluon_slp._optimize_module,
                "wrapped",
                lambda mod, opt, **kwargs: seen.append(
                    kwargs["disable_slp_vectorizer"]
                ),
            ),
            mock.patch.object(tma_cache_policy, "tma_cache_policy_ptx", str.upper),
        ):
            for module in (tma_cache_policy, gluon_slp):
                install(module.__name__, module._KEY, module._wrap_stages)
            hook = triton.knobs.runtime.add_stages_inspection_hook
            for language, capability, entry, off in (
                (Language.GLUON, 100, "_helion_mm", True),
                (Language.GLUON, 103, "_helion_mm", True),
                (Language.GLUON, 103, "mm", False),
                (Language.GLUON, 90, "_helion_mm", False),
                (Language.TRITON, 100, "_helion_mm", False),
            ):
                stages = {"llir": make_llir, "ptx": lambda src, metadata: src}
                hook(None, stages, None, language, capability)  # pyrefly: ignore[not-callable]
                src = mock.Mock(get_entry_func_name=lambda entry=entry: entry)
                self.assertEqual(stages["llir"](src, None), "llir")
                self.assertEqual(seen.pop(), off)
                self.assertEqual(stages["ptx"]("ptx", None), "PTX")

    def test_a_make_llir_that_skips_the_binding_fails_loudly(self) -> None:
        """A make_llir that no longer optimizes through
        ``triton._C.libtriton.llvm.optimize_module`` fails the compile rather
        than keep SLP silently."""
        from triton.backends.compiler import Language

        from helion.runtime.triton import gluon_slp

        stages: dict[str, object] = {"llir": lambda src, metadata: "llir"}
        gluon_slp._wrap_stages(stages, Language.GLUON, 100)
        src = mock.Mock(get_entry_func_name=lambda: "_helion_mm")
        with self.assertRaisesRegex(RuntimeError, "no longer calls"):
            stages["llir"](src, None)  # pyrefly: ignore[not-callable]


class TestPacedFill(TestCase):
    def test_paced_fill_stops_at_a_kept_wait(self) -> None:
        """A weight producer's first fill is a paced run up to the first
        statement keeping a dependency wait after (or among) its paced puts:
        the owed arrivals flush ahead of it, and later steps are plain."""

        put = "_helion_ring.ring_put(r, _helion_ring_full0, e, s, 2, d, c, True, 8, b)"
        skip = "_helion_ring.ring_skip(_helion_ring_full0, e, s, 2, 8)"

        def run(source: str) -> list[str]:
            body = ast.parse(source).body
            out = gluon_ring._paced_fill(body, [0], 1, {"w"}, ast.Constant(True))
            return [ast.unparse(st) for st in out]

        # A wait before any put leaves the fill paced (the counters start at
        # zero); a put is flushed after it, a skip flushes before it.
        out = run(f"w = 0\n{put}\n{skip}")
        self.assertEqual(
            out[:2],
            [f"_helion_ring_{n}0 = tl.full([], 0, tl.int32)" for n in ("paced", "run")],
        )
        self.assertEqual(out[2], "w = 0")
        self.assertIn(
            "_helion_ring_paced0, _helion_ring_run0 = _helion_ring.ring_put_paced(r, "
            "_helion_ring_full0, _helion_ring_pace0, e, s, 2, d, c, True, 8, b, "
            "_helion_ring_paced0, _helion_ring_run0, True, 1)",
            out[3],
        )
        # The flush after the put leaves the one before the skip nothing to do.
        self.assertIn("ring_pace_flush", out[4])
        self.assertIn("ring_skip", out[5])
        self.assertEqual(len(out), 6)
        # A wait past a put: flush ahead of it, then plain puts and skips.
        out = run(f"{put}\nw = 0\n{put}\nfor j in y:\n    {skip}")
        self.assertIn("ring_put_paced", out[2])
        self.assertIn("ring_pace_flush", out[3])
        self.assertEqual(out[4], "w = 0")
        self.assertEqual(out[5], put)
        self.assertEqual(out[6], f"for j in y:\n    {skip}")
        self.assertEqual(len(out), 7)
        # A wait among the first puts (one loop): nothing paced at all.
        body = f"for i in x:\n    w = 0\n    {put}"
        self.assertEqual(run(body), [body])
        # No put (a claimer): unchanged.
        self.assertEqual(run("w = 0"), ["w = 0"])

    def test_a_channel_without_a_paced_put_owes_nothing(self) -> None:
        """A channel whose puts all follow the kept wait (or that only skips in
        the paced run) gets no flush and no counters: its pace barrier, which
        nothing would then wait on or arrive at, is not declared.  Declared, its
        one use was its init: Triton's allocator gave those bytes, an mbarrier
        never invalidated, to slot 0 of a ring buffer, whose row 0 then read
        back as barrier words (the ring row-0 NaN)."""

        def put(c: int) -> str:
            return f"_helion_ring.ring_put(r, _helion_ring_full{c}, e, s, 2, d, c, True, 8, b)"

        skip1 = "_helion_ring.ring_skip(_helion_ring_full1, e, s, 2, 8)"
        body = ast.parse(
            f"{put(0)}\nfor j in y:\n    {skip1}\n{put(0)}\nw = 0\n{put(1)}"
        ).body
        out = gluon_ring._paced_fill(body, [0, 1], 1, {"w"}, ast.Constant(True))
        code = "\n".join(ast.unparse(st) for st in out)
        self.assertEqual(code.count("ring_put_paced("), 2)
        self.assertIn("_helion_ring_full0, _helion_ring_pace0", code)
        for name in ("_helion_ring_pace1", "_helion_ring_paced1", "_helion_ring_run1"):
            self.assertNotIn(name, code)
        # The skip stays (a flush of channel 0 ahead of it would forward a step);
        # the plain put after the wait is channel 1's only put.
        self.assertIn(f"for j in y:\n    {skip1}", code)
        self.assertTrue(code.endswith(f"w = 0\n{put(1)}"))


class TestLayoutSemantic(TestCase):
    def test_an_op_consumes_its_operands_once(self) -> None:
        """An override consuming an operand ``_wrap`` gave its op gets it back
        unchanged (consumed again, one that cannot replay would leave its layout
        to a copy); a re-emitted op (``_call``) is another consumer and takes a
        copy, as does any op of a value another op consumed."""

        class Auto:
            def __init__(self, i: int) -> None:
                self.handle = SimpleNamespace(id=lambda: i)

        copies: list[object] = []

        def again(x: object) -> Auto:
            copies.append(x)
            return Auto(100 + len(copies))

        semantic = gluon_layout.HelionGluonSemantic
        sem = SimpleNamespace(meta={}, operands=frozenset([1]), _again=again)
        sem._m = MethodType(semantic._m, sem)
        consume = MethodType(semantic._consume, sem)
        own, other = Auto(1), Auto(2)
        for x in (own, other):
            sem._m(x).consumed = True
        with patch.object(gluon_layout, "_is_auto", lambda x: isinstance(x, Auto)):
            self.assertIs(consume([own])[0], own)
            self.assertEqual(copies, [])
            self.assertIsNot(consume([own], fresh=True)[0], own)
            self.assertIsNot(consume([other])[0], other)
        self.assertEqual(copies, [own, other])

    def test_product_with_zero_is_constant(self) -> None:
        """As Triton's axis info (``MulIOp``'s constant value), a product with a
        zero is the constant 0 over its whole shape: ``h + cols[None, :] * 0`` (a
        scalar index spread over a row) stays constant along the row, so an
        address adding ``cols`` keeps the row's contiguous run."""
        ai, binary = gluon_layout._AI, gluon_layout._binary_ai
        shape = [1, 256]
        cols = ai((1, 256), (1, 1 << 62), (1, 1))  # cols[None, :]
        spread = binary("mul", cols, ai.constant(0, shape), 1, shape)
        self.assertEqual(spread, ai.constant(0, shape))
        index = binary("add", spread, ai.unknown([]).splat(shape), 1, shape)
        self.assertEqual(index.const, (1, 256))
        self.assertEqual(binary("add", index, cols, 1, shape).contig, (1, 256))

    def test_reduction_takes_lane_rows_into_registers(self) -> None:
        """A [128, 16] tensor-memory tile (a row per thread, warps along the
        rows) reduced over its rows: four row lane bases trade places with the
        columns' registers (80 shuffles and 16 partial stores -> 1 and 1, for
        32 moves).  Not for a whole-warp ``redux`` combine (16 + 16 -> 1 + 1),
        over its columns (registers already), or a [16, 512] row reduction in
        the default layout (20 -> 3 shuffles, for 128 moves)."""
        regs = [[0, 1], [0, 2], [0, 4], [0, 8]]
        lanes = [[1, 0], [2, 0], [4, 0], [8, 0], [16, 0]]
        self.assertEqual(
            gluon_layout._reduce_bases(regs, lanes, 0, False, True),
            (
                [[1, 0], [2, 0], [4, 0], [8, 0]],
                [[0, 1], [0, 2], [0, 4], [0, 8], [16, 0]],
            ),
        )
        self.assertIsNone(gluon_layout._reduce_bases(regs, lanes, 0, True, True))
        self.assertIsNone(gluon_layout._reduce_bases(regs, lanes, 1, False, False))
        regs = [[0, 32], [0, 64], [0, 128], [0, 256], [4, 0], [8, 0]]
        lanes = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]]
        self.assertIsNone(gluon_layout._reduce_bases(regs, lanes, 1, False, False))

    def test_access_keeps_layouts_that_write_whole_sectors(self) -> None:
        """A store or atomic keeps an operand's layout where a warp access from it
        writes whole 32-byte sectors (``_writes_sectors``): f32 or bf16 a row a
        lane along the rows (128 / 64 bytes), an f32 mma accumulator's quads
        (32), also with lanes holding copies.  Not 32 bytes a thread whose
        vector, capped at 16, the lanes do not continue, a run the pointers'
        alignment leaves off sector starts, nor lanes across the run.  A scatter
        (one contiguous element) keeps a layout running as far as the coalesced
        one."""
        ai, semantic = gluon_layout._AI, gluon_layout.HelionGluonSemantic
        rows = [[0, 1], [0, 2], [0, 4], [0, 8], [0, 16]]
        cols = [[1, 0], [2, 0], [4, 0], [8, 0]]
        # Triton's coalesced layouts here: 4 elements (16 bytes) a thread.
        coalesced = ([[0, 1], [0, 2]], [[0, 4], [0, 8], [0, 16], [0, 32], [0, 64]])

        def case(shape, regs, lanes, bits, contig, div=64):
            ptr = SimpleNamespace(
                shape=shape,
                type=SimpleNamespace(
                    element_ty=SimpleNamespace(
                        element_ty=SimpleNamespace(primitive_bitwidth=bits)
                    )
                ),
            )
            bases = {"value": (regs, lanes), "coalesced": coalesced}
            sem = SimpleNamespace(
                _ai=lambda p: ai((1, contig), (16, div), (1, 1)),
                _coalesced=lambda p, max_bits: "coalesced",
                _start_div=lambda p, dim: div,
                _linear_bases=lambda layout, shape: (
                    [list(b) for b in bases[layout][0]],
                    [list(b) for b in bases[layout][1]],
                    [],
                    [],
                ),
            )
            sem._warp_run = functools.partial(semantic._warp_run, sem)
            with patch.object(gluon_layout, "_shape", lambda x: list(x.shape)):
                return semantic._writes_sectors(sem, "value", ptr, 128)

        self.assertTrue(case([16, 128], cols, rows, 32, 128))
        self.assertTrue(case([16, 128], cols, rows, 16, 128))
        quads = ([[0, 1]], [[0, 2], [0, 4], [1, 0], [2, 0], [4, 0]])
        self.assertTrue(case([8, 128], *quads, 32, 128))
        wide = ([[0, 1], [0, 2], [0, 4], [1, 0]], [[0, 8], [0, 16], [0, 32], [0, 64]])
        self.assertFalse(case([2, 128], *wide, 32, 128))
        self.assertFalse(case([16, 128], cols, rows, 32, 128, div=16))
        self.assertFalse(case([16, 128], rows[:4], [*cols, [0, 16]], 32, 128))
        self.assertTrue(case([16, 128], cols, rows, 32, 1, div=4))
        self.assertTrue(case([16, 128], cols, [*rows[:4], [0, 0]], 32, 128))


class TestTlNamespace(TestCase):
    def test_every_emitted_name_resolves(self) -> None:
        """Every ``tl.X`` the Triton lowering emits resolves in a gluon kernel's
        ``tl``, but the block pointers and device-side descriptors gluon never
        emits (its descriptors are host ones) and a name only Triton < 3.4 has."""

        root = Path(helion.__file__).parent
        skip = {"cute", "pallas", "metal", "flydsl"}
        files = [
            p
            for p in (root / "_compiler").rglob("*.py")
            if not skip & set(p.parts) and not p.name.startswith("gluon_")
        ]
        files += [*(root / "language").glob("*.py"), *(root / "runtime").glob("*.py")]
        names = {
            name
            for p in files
            for name in re.findall(
                r"(?<![\w.])tl\.([A-Za-z_]\w*)(?![\w{])", p.read_text()
            )
        }
        unresolved = {n for n in names if not hasattr(tl_namespace, n)}
        self.assertEqual(
            unresolved,
            {
                "make_block_ptr",
                "make_tensor_descriptor",
                "_experimental_make_tensor_descriptor",
            },
        )


@helion.kernel(static_shapes=True, backend="gluon")
def _gather_few_rows(cache: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    out = torch.empty([*rows.shape, 64], dtype=cache.dtype, device=cache.device)
    for tile_b in hl.tile(rows.size(0), block_size=1):
        out[tile_b.begin, :, :] = cache[rows[tile_b.begin, :], :64]
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _gather_misaligned(cache: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    out = torch.empty([*rows.shape, 64], dtype=cache.dtype, device=cache.device)
    for tile_b in hl.tile(rows.size(0), block_size=1):
        out[tile_b.begin, :, :] = cache[rows[tile_b.begin, :], 4:68]
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _gather_partial_tile(cache: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    out = torch.empty([rows.size(0), 64], dtype=cache.dtype, device=cache.device)
    for tile_r in hl.tile(rows.size(0), block_size=128):
        out[tile_r, :] = cache[rows[tile_r], :64]
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _gather_columns(cache: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    out = torch.empty([rows.size(0), 64, 128], dtype=cache.dtype, device=cache.device)
    for tile_b in hl.tile(rows.size(0), block_size=1):
        out[tile_b.begin, :, :] = cache[:64, rows[tile_b.begin, :]]
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _scores_of_wrapping_columns(
    cache: torch.Tensor, rows: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([*rows.shape, q.size(1)], dtype=torch.float32, device=q.device)
    for tile_b in hl.tile(rows.size(0), block_size=1):
        block = tile_b.begin
        picked = rows[block, :]
        columns = (hl.arange(64, dtype=torch.int32) + 2147483640).to(torch.int64)
        rope = cache[picked, columns - 2147483640]
        scores = hl.dot(cache[picked, :128], q[block, :, :128].T, out_dtype=out.dtype)
        out[block, :, :] = hl.dot(
            rope, q[block, :, 128:].T, acc=scores, out_dtype=out.dtype
        )
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _gather_masked_columns(cache: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    out = torch.empty(rows.shape, dtype=torch.float32, device=cache.device)
    for tile_b in hl.tile(rows.size(0), block_size=1):
        total = hl.zeros([rows.size(1)], dtype=torch.float32)
        # The second tile of 96 columns is partial: its last 32 lanes are
        # masked, and the sum reads them.
        for tile_c in hl.tile(96, block_size=64):
            columns = tile_c.begin + hl.arange(tile_c.block_size)
            block = cache[rows[tile_b.begin, :], columns]
            total = total + block.to(torch.float32).sum(1)
        out[tile_b.begin, :] = total
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _matmul_through_runs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, n = x.size(0), y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        # 96 of the operands' K: a 64-wide tile's second box holds 32 lanes
        # past the loop.
        for tile_k in hl.tile(96):
            ks = tile_k.begin + hl.arange(tile_k.block_size)
            acc = torch.addmm(acc, x[tile_m, ks], y[ks, tile_n])
        out[tile_m, tile_n] = acc
    return out


class TestMaskedRuns(TestCase):
    @skipIfRefEager("generates code")
    def test_a_run_of_a_partial_tile_takes_a_ring_slot_at_the_tensors_end(
        self,
    ) -> None:
        """A ring slot holds a whole box. A dot operand through ``tile.begin +
        hl.arange(tile.block_size)`` has masked lanes in a partial last K
        tile, which the dot reads as 0. Where the loop ends with the
        operands' K they lie past the tensor, and TMA fills them with zeros:
        the operands take their slots. Where the operands are longer the
        lanes hold their data: they are loaded under the tile's mask,
        outside the ring."""
        for k, acquires in ((96, 2), (128, 0)):
            args = (
                torch.empty([256, k], dtype=torch.bfloat16),
                torch.empty([k, 256], dtype=torch.bfloat16),
            )
            with self.subTest(k=k), gluon_cpu_codegen():
                bound = _matmul_through_runs.bind(args)
                code = bound.to_triton_code(
                    helion.Config(
                        **{
                            **_RING,
                            "block_sizes": [128, 128, 64],
                            "range_warp_specializes": [True],
                            "num_warps": 4,
                            "num_stages": 4,
                        }
                    )
                )
                self.assertEqual(code.count("ring_acquire("), acquires, code)
                self.assertEqual("mask_" in code, not acquires, code)


class TestLoopDots(TestCase):
    @skipIfRefEager("generates code")
    def test_flash_loop_dots(self) -> None:
        """Flash attention's loop dots (``paired_attention``) issue
        asynchronously: each score is read (waiting on its MMA's barrier, its
        restaged operands live until then) at its first use; the rescaled
        accumulator is read at the next step's rescale and after the loop (only
        that read waits: in the loop the score reads already did, as the step's
        score MMAs issue after the previous step's P V products, and so did the
        P restages' waits); the second P V product accumulates onto the first's
        tensor memory (no read or put between them); and both score MMAs read
        one staged Q."""
        args = (
            torch.empty([128, 128], dtype=torch.bfloat16),
            torch.empty([5, 2, 64, 128], dtype=torch.bfloat16),
            torch.empty([5, 2, 64, 128], dtype=torch.bfloat16),
        )
        config = helion.Config(block_sizes=[], num_warps=4, indexing="pointer")
        with gluon_cpu_codegen():
            code = paired_attention.bind(args).to_triton_code(config)
        mmas = re.findall(r"tmem_dot\((.*), (\w+)\)\n", code)
        self.assertEqual([sync for _, sync in mmas], ["False"] * 4)
        self.assertEqual(code.count("acc_alloc(64, 128)"), 1)
        self.assertRegex(code, r"acc_put\(tmem_acc\w*, acc\)\n(\s*#.*\n)*\s*for ")
        reads = re.findall(
            r"(\w+) = _helion_gluon\.acc_get\((\w+)(?:, (\w+), (\w+))?(?:, (\w+))?\)",
            code,
        )
        self.assertEqual([r[0] for r in reads], ["s_a", "s_b", "acc_copy_0", "acc"])
        # Each read waits on the barrier and count its MMA arrives on (the last
        # two: the second P V product's), after the second score MMA issues.
        for (call, _), (_, tm, done, count, ops) in zip(
            mmas[:2], reads[:2], strict=True
        ):
            self.assertIn(f", {tm}, 1, {done}, {count}, 1", call)
            self.assertIn(f"{ops} = _helion_gluon.tmem_dot({call}", code)
            self.assertNotIn(done, call.split(tm)[0])
        self.assertEqual(reads[2][2:], ("", "", ""))
        self.assertEqual(reads[3][4], "")
        self.assertIn(f", {reads[3][2]}, {reads[3][3]}, 1", mmas[3][0])
        self.assertEqual([m.count(", 0, 1)") for m, _ in mmas[2:]], [2, 2])
        self.assertEqual(code.count("stage(q_tile"), 1)
        self.assertLess(code.index(mmas[1][0]), code.index("s_a = _helion_gluon"))
        pv = code[code.index(mmas[2][0]) : code.index(mmas[3][0])]
        self.assertNotIn("acc_get(", pv)
        self.assertNotIn("acc_put(", pv)


class TestRowGathers(TestCase):
    _LOG = "helion._compiler.indexing_strategy"

    @staticmethod
    def _code(kernel: object, args: tuple[object, ...], indexing: str) -> str:
        bound = cast("helion.Kernel", kernel).bind(args)
        config = helion.Config(
            block_sizes=[],
            num_warps=4,
            indexing=[
                indexing if f.tensor_name == "cache" else "pointer"
                for f in bound.config_spec.memory_op_facts
            ],
        )
        return bound.to_triton_code(config)

    @skipIfRefEager("generates code")
    def test_rows_lower_to_tma_gathers(self) -> None:
        """``t[rows, columns]`` and ``t[rows[:, None], columns[None, :]]`` under
        tensor-descriptor indexing: one TMA gather each, on a descriptor of one
        row's column box laid out for the gathered rows; read in place by MMAs
        in both orders (tcgen05 reads bf16 and fp8 either way), each waited
        for before its first read.  Pointer indexing keeps pointer gathers."""
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            args = (
                torch.empty([4096, 192], dtype=dtype),
                torch.empty([6, 128], dtype=torch.int32),
                torch.empty([6, 16, 192], dtype=dtype),
            )
            with self.subTest(dtype=dtype), gluon_cpu_codegen():
                code = self._code(gathered_attention, args, "tensor_descriptor")
                self.assertEqual(code.count("tl.gather_tensor_descriptor("), 2)
                self.assertIn("(cache_desc_gather, picked, ", code)
                self.assertIn(
                    "(cache_desc_gather_1, tl.reshape(subscript, [128]), ", code
                )
                self.assertEqual(code.count("TRANSPOSED=False, DEFER=True)"), 2)
                self.assertIn("keys = _helion_gluon.copy_wait(keys, False)", code)
                self.assertRegex(code, r"\[1, _RDIM_SIZE_\d\], gather_rows=128\)")
                self.assertIn("[1, 64], gather_rows=128)", code)
                code = self._code(gathered_attention, args, "pointer")
                self.assertNotIn("gather_tensor_descriptor", code)

    @skipIfRefEager("generates code")
    def test_rows_a_tma_gather_cannot_read_stay_pointer_gathers(self) -> None:
        """Fewer than 8 rows, a column start off 16 bytes, a partial tile of row
        indices (a masked row would read the row its index names, not 0),
        gathered columns, columns whose index wraps inside of the box, or a
        partial tile of columns whose masked lanes a sum reads: a pointer
        gather, the reason logged."""
        cache = torch.empty([4096, 128], dtype=torch.bfloat16)
        for kernel, rows, reason in (
            (_gather_few_rows, [6, 4], "at least 8 rows"),
            (_gather_misaligned, [6, 128], "not provably 16-byte aligned"),
            (_gather_partial_tile, [200], "a partial tile"),
            (_gather_columns, [6, 128], "no t[rows, columns]"),
            (_gather_masked_columns, [6, 128], "the column index has masked lanes"),
            (gather_wrapping_columns, [6, 128], "can wrap inside of its box"),
        ):
            args = (cache, torch.empty(rows, dtype=torch.int32))
            with (
                self.subTest(kernel=kernel.name),
                gluon_cpu_codegen(),
                self.assertLogs(self._LOG, "INFO") as logs,
            ):
                code = self._code(kernel, args, "tensor_descriptor")
                self.assertNotIn("gather_tensor_descriptor", code)
                self.assertIn(reason, "\n".join(logs.output))
                if kernel is gather_wrapping_columns:
                    self._assert_bounded_gather(code, 4096, 128, stride=128)

    def _assert_bounded_gather(
        self, code: str, rows: int, columns: int, stride: int
    ) -> None:
        """One pointer load of ``cache`` that reads zero outside of it, as a TMA gather
        does, with offsets that are int64 before a stride multiplies them."""
        (load,) = re.findall(r"tl\.load\(cache \+ .*", code)
        self.assertRegex(load, rf"\((\w+) >= 0\) & \(\1 < {rows}\)")
        self.assertRegex(load, rf">= 0\) & .* < {columns}\).*other=0\)")
        self.assertRegex(load, rf"tl\.cast\([^*]*, tl\.int64\) \* {stride} \+")

    @skipIfRefEager("generates code")
    def test_a_bounded_gather_takes_a_wide_stride_with_an_int32_index(self) -> None:
        """A descriptor's coordinates are int32 there, where row 7's offset is not."""
        kernel = helion.kernel(
            gather_wrapping_columns.fn,
            static_shapes=True,
            backend="gluon",
            index_dtype=torch.int32,
        )
        meta = torch.device("meta")
        cache = torch.empty_strided(
            (8, 128), (2**29, 1), dtype=torch.bfloat16, device=meta
        )
        args = (cache, torch.empty([6, 128], dtype=torch.int32, device=meta))
        with gluon_cpu_codegen():
            code = self._code(kernel, args, "tensor_descriptor")
        self._assert_bounded_gather(code, 8, 128, stride=2**29)

    @skipIfRefEager("generates code")
    def test_a_ring_leaves_gathered_columns_that_wrap_to_the_body(self) -> None:
        """A slot holds the whole box, whose lanes from 8 on are columns 8 to 63 of the
        cache.  Those of the index are 2**32 lower, and read zero."""
        args = (
            torch.empty([4096, 192], dtype=torch.bfloat16),
            torch.empty([300, 128], dtype=torch.int32),
            torch.empty([300, 16, 192], dtype=torch.bfloat16),
        )
        with gluon_cpu_codegen():
            code = self._ring_code(
                _scores_of_wrapping_columns, args, 3, "tensor_descriptor"
            )
        self.assertEqual(code["producer0"].count("GATHER=True)"), 1)
        self._assert_bounded_gather(code["body"], 4096, 192, stride=192)

    @skipIfRefEager("generates code")
    def test_a_tma_gather_takes_int64_rows_as_int32(self) -> None:
        """Its coordinates are int32, in the body and in a ring's producer."""
        args = (
            torch.empty([4096, 192], dtype=torch.bfloat16),
            torch.empty([300, 128], dtype=torch.int64),
            torch.empty([300, 16, 192], dtype=torch.bfloat16),
        )
        with gluon_cpu_codegen():
            body = self._code(gathered_attention, args, "tensor_descriptor")
            ring = self._ring_code(gathered_attention, args, 3, "tensor_descriptor")
        rows = "tl.cast(picked, tl.int32), "
        self.assertIn(f"(cache_desc_gather, {rows}", body)
        self.assertIn(f", cache_ring_desc_gather, ({rows}", ring["producer0"])

    @staticmethod
    def _ring_code(
        kernel: object,
        args: tuple[object, ...],
        stages: int,
        query: str,
        specialize: bool | None = True,
    ) -> dict[str, str]:
        """``kernel``'s code under the ring (its ``cache`` loads tensor
        descriptors, its ``q`` loads ``query``, its loop warp-specialized by
        ``specialize``), by function: the body, the producer, the host
        (``""``)."""
        bound = cast("helion.Kernel", kernel).bind(args)
        indexing = {"cache": "tensor_descriptor", "q": query}
        config = helion.Config(
            **{
                **_RING,
                "block_sizes": [],
                "num_warps": 4,
                "num_stages": stages,
                "range_warp_specializes": [specialize],
                "indexing": [
                    indexing.get(f.tensor_name, "pointer")
                    for f in bound.config_spec.memory_op_facts
                ],
            }
        )
        code = bound.to_triton_code(config)
        parts = re.split(r"\ndef _helion_\w+?_(body|producer0)\(", code)
        functions = {"": parts[0]}
        for name, text in zip(parts[1::2], parts[2::2], strict=True):
            functions[name], _, rest = text.partition("\n@")
            functions[""] += rest
        return functions

    @skipIfRefEager("generates code")
    def test_rows_of_a_loaded_index_are_ring_loads(self) -> None:
        """Under the ring a row gather whose rows a loaded index names is a ring
        load: the producer loads the index itself and gathers into the step's
        slot (``GATHER``) of a gather lane.  With the queries ring loads too,
        the keys' two MMAs share one put of them (the scores dot ``KEEP``s the
        slot, the P V dot frees it by the step it took); a query staged from
        registers leaves the chained scores dot waiting for its MMA, so each
        reader takes a slot of its own (the keys put twice).  The producer
        loads the next task's index row at the top of each task (the first
        ahead of its loop, masked past the loop's end) and takes the one it
        loaded a task earlier."""
        args = (
            torch.empty([4096, 192], dtype=torch.bfloat16),
            torch.empty([300, 128], dtype=torch.int32),
            torch.empty([300, 16, 192], dtype=torch.bfloat16),
        )
        for query, puts, gathers in (("tensor_descriptor", 4, 2), ("pointer", 3, 3)):
            with self.subTest(query=query), gluon_cpu_codegen():
                code = self._ring_code(gathered_attention, args, 3, query)
                producer = code["producer0"]
                # (Only the loaded row is carried: the first task's copy of its
                # address names its own temporaries.)
                head, loop = producer.split("for virtual_pid in ")
                self.assertIn(
                    "picked_ahead0 = tl.load(rows + (offset_0_first0 * 128 + "
                    "(0 + indices_1_first0) * 1), virtual_pid_first0 < end_pid)",
                    head,
                )
                self.assertIn(
                    "picked_ahead0 = tl.load(rows + (offset_0_ahead0 * 128 + "
                    "(0 + indices_1_ahead0) * 1), virtual_pid_ahead0 < end_pid)",
                    loop,
                )
                self.assertNotIn("_ahead0 =", head.replace("picked_ahead0 =", ""))
                self.assertIn("virtual_pid_ahead0 = virtual_pid + 1\n", loop)
                self.assertLess(
                    loop.index("picked_taken0 = picked_ahead0"),
                    loop.index("picked_ahead0 = tl.load("),
                )
                self.assertIn("picked = picked_taken0\n", loop)
                self.assertEqual(producer.count("_helion_ring.ring_put("), puts)
                self.assertEqual(producer.count("GATHER=True)"), gathers)
                self.assertIn("gather_buffer(cache_ring_desc_gather, 128, ", code[""])
                self.assertIn("gather_view(_helion_ring_buf0, ", code[""])
                self.assertIn("gather_rows=128)", code[""])
                shared = query == "tensor_descriptor"
                self.assertEqual(code["body"].count("KEEP=True"), shared)
                self.assertEqual(
                    bool(re.search(r"tmem_dot\([^\n]*, ring_taken, ", code["body"])),
                    shared,
                )

    @skipIfRefEager("generates code")
    def test_task_dots_on_ring_slots_issue_asynchronously(self) -> None:
        """A sparse MLA split's chunks (``chunked_gathered_attention``), its dots
        at the task's statements: each issues asynchronously, the scores chain
        waited for once (its last dot's barrier, the others none) before the
        softmax reads it, the four P V products back to back, each read
        waiting where it is stored and then freeing its barrier.  At depth 5
        each chunk is put once, its scores dot keeping the slot and its P V dot
        freeing it; at depth 4 its four later steps would open under the first
        chunk's slot, more than the ring's other slots: a slot a reader."""
        args = (
            torch.empty([4096, 576], dtype=torch.float8_e4m3fn),
            torch.empty([300, 128], dtype=torch.int32),
            torch.empty([300, 16, 576], dtype=torch.float8_e4m3fn),
        )
        sync = gluon_ops.tmem_dot.arg_names.index("SYNC")  # pyrefly: ignore [missing-attribute]
        for stages, puts, keeps in ((5, 10, 4), (6, 10, 4), (4, 14, 0)):
            with self.subTest(num_stages=stages), gluon_cpu_codegen():
                code = self._ring_code(
                    chunked_gathered_attention, args, stages, "tensor_descriptor"
                )
                body = code["body"]
                self.assertEqual(code["producer0"].count("ring_put("), puts)
                self.assertEqual(body.count("KEEP=True"), keeps)
                lines = body.splitlines()
                dots = [i for i, line in enumerate(lines) if ".tmem_dot(" in line]
                reads = [i for i, line in enumerate(lines) if ".acc_get(" in line]
                self.assertEqual((len(dots), len(reads)), (9, 5))
                for i in dots:
                    call = ast.parse(lines[i].strip()).body[0]
                    call = getattr(call, "value", call)
                    call = getattr(call, "value", call)
                    assert isinstance(call, ast.Call)
                    self.assertEqual(ast.unparse(call.args[sync]), "False")
                # The chain's one wait, after its five dots; the P V reads after
                # all four P V dots.
                self.assertLess(dots[4], reads[0])
                self.assertLess(reads[0], dots[5])
                self.assertLess(dots[8], reads[1])
                # Each read frees its barrier itself (``FREE``), wherever it
                # waits.
                for i in reads:
                    self.assertIn(", FREE=True)", lines[i])
                self.assertNotIn(".acc_free(", body)
                self.assertEqual(body.count("mma_barrier()"), 1)

    @skipIfRefEager("generates code")
    def test_rows_outside_a_warp_specialized_loop_stay_body_gathers(self) -> None:
        """A row gather in a loop its config does not warp-specialize stays the
        body's TMA gather (no producer issues for its root, as
        ``ring_config_fields``' gathers ask); the queries' boxes still ride the
        ring."""
        args = (
            torch.empty([4096, 192], dtype=torch.bfloat16),
            torch.empty([300, 128], dtype=torch.int32),
            torch.empty([300, 16, 192], dtype=torch.bfloat16),
        )
        with gluon_cpu_codegen():
            code = self._ring_code(
                gathered_attention, args, 3, "tensor_descriptor", specialize=None
            )
        self.assertNotIn("GATHER=True", "".join(code.values()))
        self.assertEqual(code["body"].count("tl.gather_tensor_descriptor("), 2)
        self.assertEqual(code["producer0"].count("ring_put("), 2)

    def test_copies_wait_before_their_first_read(self) -> None:
        """A TMA copy issues where it stands and waits before the first statement
        of its block reading it (another copy's wait reads none: both land
        together) or writing what it copies; one read right away keeps its own
        wait."""
        module = ast.parse(
            "a = tl.gather_tensor_descriptor(d, r, 0, TRANSPOSED=False)\n"
            "b = tl.load_tensor_descriptor(e, [0, 0])\n"
            "tl.store(o + x, y)\n"
            "c = a + b\n"
            "for i in tl.range(4):\n"
            "    f = tl.load_tensor_descriptor(e, [i, 0])\n"
            "    g = i * 2\n"
            "    h = f + g\n"
            "k = tl.load_tensor_descriptor(e, [0, 0])\n"
            "m = k\n"
            "n = tl.load_tensor_descriptor(e, [1, 0])\n"
            "q = x + 1\n"
            "tl.store(e + x, y)\n"
            "p = n\n"
        )
        gluon_pipeline.sink_waits(module.body, {"d": 0, "e": 1, "o": 2})
        self.assertEqual(
            ast.unparse(module).splitlines(),
            [
                "a = tl.gather_tensor_descriptor(d, r, 0, TRANSPOSED=False, DEFER=True)",
                "b = tl.load_tensor_descriptor(e, [0, 0], DEFER=True)",
                "tl.store(o + x, y)",
                "a = _helion_gluon.copy_wait(a, False)",
                "b = _helion_gluon.copy_wait(b, None)",
                "c = a + b",
                "for i in tl.range(4):",
                "    f = tl.load_tensor_descriptor(e, [i, 0], DEFER=True)",
                "    g = i * 2",
                "    f = _helion_gluon.copy_wait(f, None)",
                "    h = f + g",
                "k = tl.load_tensor_descriptor(e, [0, 0])",
                "m = k",
                "n = tl.load_tensor_descriptor(e, [1, 0], DEFER=True)",
                "q = x + 1",
                "n = _helion_gluon.copy_wait(n, None)",
                "tl.store(e + x, y)",
                "p = n",
            ],
        )

    def test_takes_wait_past_work_that_waits_for_nothing(self) -> None:
        """An accumulator ring's take (a blocking wait, with its count's step)
        moves past the statements after it that wait for nothing (pure values,
        plain loads, on-chip writes) to the first that reads its result or the
        ring's names (another take of the ring: takes keep their order) or
        might wait (a volatile load, a global store).  Only waits their
        emitters recorded move (``gluon_ops.WaitRecord``)."""
        take = "_helion_gluon.acc_take(acc{}, full{}, empty{}, t{})"
        a, b = take.format(*"0000"), take.format(*"1111")
        module = ast.parse(
            f"s = {a}\n"
            "t0 = t0 + 1\n"
            "x = tl.load(p + i)\n"
            "y = x * 2\n"
            "_helion_gluon.acc_put(c, y)\n"
            "z = s + y\n"
            "for j in tl.range(4):\n"
            f"    u = {b}\n"
            "    t1 = t1 + 1\n"
            "    v = tl.load(p + j, volatile=True)\n"
            "    w = u + v\n"
            f"    r = {a}\n"
            "    t0 = t0 + 1\n"
            "    q = j + 1\n"
            f"    h = {a}\n"
            "    t0 = t0 + 1\n"
            "    k = q * 3\n"
            "    tl.store(o + j, r + h + k)\n"
        )
        for call in ast.walk(module):
            if isinstance(call, ast.Call) and ast.unparse(call.func).endswith("take"):
                call._plan = gluon_ops.WaitRecord(blocking=True, counter=3)  # pyrefly: ignore [missing-attribute]
        gluon_pipeline.sink_waits(module.body, {})
        self.assertEqual(
            ast.unparse(module).splitlines(),
            [
                "x = tl.load(p + i)",
                "y = x * 2",
                "_helion_gluon.acc_put(c, y)",
                f"s = {a}",
                "t0 = t0 + 1",
                "z = s + y",
                "for j in tl.range(4):",
                f"    u = {b}",
                "    t1 = t1 + 1",
                "    v = tl.load(p + j, volatile=True)",
                "    w = u + v",
                "    q = j + 1",
                "    k = q * 3",
                f"    r = {a}",
                "    t0 = t0 + 1",
                f"    h = {a}",
                "    t0 = t0 + 1",
                "    tl.store(o + j, r + h + k)",
            ],
        )

    @skipIfRefEager("checks generated code")
    def test_profiled_takes_wait_where_served_ones_do(self) -> None:
        """Timeline stamps stop no wait, and a take moves with its stamp
        (megakernel_timeline_steps): the profiled body's served statements
        are the unprofiled body's, the take past the bias computed after its
        loop."""
        x = torch.empty([512, 256], dtype=torch.bfloat16)
        w = torch.empty([256, 256], dtype=torch.bfloat16)
        b = torch.empty([256], dtype=torch.float32)
        codes = []
        for steps in (0, 4):
            kernel = helion.kernel(
                _scale_then_mm_bias.fn,
                static_shapes=True,
                backend="gluon",
                megakernel_timeline=os.path.join(os.getcwd(), "unused"),
                megakernel_timeline_steps=steps,
            )
            with gluon_cpu_codegen():
                bound = kernel.bind((x, w, b))
                slots = len(bound.config_spec.range_warp_specialize)
                config = {
                    **_RING,
                    "block_sizes": [32, 128, 128, 64],
                    "range_warp_specializes": [None] * (slots - 1) + [True],
                    "cross_loop_pipeline": "dynamic",
                }
                codes.append(bound.to_triton_code(helion.Config(**config)))

        def served(text: str) -> list[str]:
            return [
                line
                for line in text.splitlines()
                if "timeline" not in line and not line.lstrip().startswith("#")
            ]

        off, on = codes
        self.assertIn("acc_take(", off)
        self.assertNotEqual(on, off)
        self.assertEqual(served(on), served(off))
        take = next(i for i, line in enumerate(served(off)) if "acc_take(" in line)
        self.assertIn("tl.load(b + ", "\n".join(served(off)[take - 4 : take]))


@helion.kernel(static_shapes=True, backend="gluon")
def _scale_then_mm_bias(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """A root, then a dot whose result its body takes after computing a bias
    (a megakernel: profiled with stamps)."""
    m, k = x.size()
    _, n = w.size()
    xs = torch.empty_like(x)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile in hl.tile(m):
        xs[tile, :] = x[tile, :] * 2
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(xs[tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        bias = b[tile_n] * 3.0
        out[tile_m, tile_n] = acc + bias[None, :]
    return out


class TestStackedOperands(TestCase):
    @staticmethod
    def _code(groups: int, indexing: str, stages: int = 3, width: int = 64) -> str:
        args = (
            torch.empty([64, 64, width], dtype=torch.bfloat16),
            torch.empty([16, 2], dtype=torch.int32),
            torch.empty([16, groups, 32, width], dtype=torch.bfloat16),
        )
        lanes = {"cache": indexing, "q": "tensor_descriptor"}
        with gluon_cpu_codegen():
            bound = stacked_page_scores.bind(args)
            config = helion.Config(
                **{
                    **_RING,
                    "block_sizes": [],
                    "num_warps": 4,
                    "num_stages": stages,
                    "range_warp_specializes": [True],
                    "indexing": [
                        lanes.get(f.tensor_name, "pointer")
                        for f in bound.config_spec.memory_op_facts
                    ],
                }
            )
            return bound.to_triton_code(config)

    @skipIfRefEager("generates code")
    def test_stacked_boxes_take_one_slot(self) -> None:
        """A dot reading torch.cat of two loaded pages reads them from one ring
        slot: two consecutive boxes of one lane (its slot two boxes wide), one
        step for both (the second box's acquire waits for nothing), one stacked
        view of the lane, and one stacked slot a step, which each row group's
        dot reads (F28: the step freed once, after the last).  No register
        join."""
        for groups in (1, 3):
            with self.subTest(groups=groups):
                code = self._code(groups, "tensor_descriptor")
                self.assertNotIn("tl.join", code)
                self.assertIn("ring_buffer(cache_ring_desc, _helion_ring_S0 * 2)", code)
                self.assertEqual(code.count("_helion_ring.stack_view("), 1)
                self.assertEqual(code.count("_helion_ring.ring_stack("), 1)
                acquires = re.findall(
                    r"ring_acquire\([^\n]*cache_ring_desc[^\n]*", code
                )
                self.assertEqual(len(acquires), 2)
                self.assertIn("WAIT=False", acquires[1])
                self.assertEqual(
                    code.count("_helion_gluon.tmem_dot(ring_stacked"), groups
                )
                self.assertEqual(code.count("ring_commit("), int(groups > 1))

    @skipIfRefEager("generates code")
    def test_stacked_dot_from_mma_partition_waits_for_its_slot(self) -> None:
        """Issued from the MMA partition (its loop warp-specialized), the stacked dot
        still waits for its step's slot: with the queries held (read once a
        task), the step opens with the stacked operand's first box, whose
        acquire is the step's wait; the stacked view reads that box's slot, so
        the MMA partition keeps the acquire (its consumer side: the wait) ahead
        of the view, and the body keeps neither."""
        args = (
            torch.empty([64, 64, 64], dtype=torch.bfloat16),
            torch.empty([16, 8], dtype=torch.int32),
            torch.empty([16, 3, 32, 64], dtype=torch.bfloat16),
        )
        with gluon_cpu_codegen():
            bound = stacked_page_runs.bind(args)
            lanes = {"cache": "tensor_descriptor", "q": "pointer"}
            config = helion.Config(
                **{
                    **_RING,
                    "block_sizes": [],
                    "num_warps": 4,
                    "num_stages": 3,
                    "range_warp_specializes": [
                        True for _ in bound.config_spec.range_warp_specialize
                    ],
                    "indexing": [
                        lanes.get(f.tensor_name, "pointer")
                        for f in bound.config_spec.memory_op_facts
                    ],
                }
            )
            code = bound.to_triton_code(config)

        def partition(role: str) -> str:
            start = code.index(f"def _helion_stacked_page_runs_{role}(")
            return code[start : code.index("\n@", start)]

        mma, body = partition("mma"), partition("body")
        stack = re.search(r"(\w+) = _helion_ring\.ring_stack\([^\n]*, (\w+)\)", mma)
        assert stack is not None, mma
        acquire = re.search(
            rf"{stack.group(2)} = _helion_ring\.ring_acquire\(([^\n]*)\)", mma
        )
        assert acquire is not None, mma
        self.assertLess(acquire.start(), stack.start())
        self.assertIn("None, None, True", acquire.group(1))
        self.assertNotIn("ring_stack(", body)
        self.assertNotIn("ring_acquire(", body)

    @skipIfRefEager("generates code")
    def test_cat_joins_registers_where_boxes_do_not_stack(self) -> None:
        """Without tensor descriptors the pages load to registers, and rows of
        256 bytes (two column chunks of a 128-byte swizzle each, which two
        boxes would interleave) do not stack: the cat joins them in registers
        (a tl.join, its axis merged ahead of the rows) and the dot stages the
        result; no stacked view."""
        for indexing, width in (("pointer", 64), ("tensor_descriptor", 128)):
            with self.subTest(indexing=indexing, width=width):
                code = self._code(1, indexing, width=width)
                self.assertIn("tl.join(", code)
                self.assertNotIn("stack_view", code)


class TestPipelinedLoads(TestCase):
    def test_conditional_load_stays_in_its_branch(self) -> None:
        loop = cast(
            "ast.For",
            ast.parse(
                "for k in tl.range(0, 128, 64, num_stages=2):\n"
                "    x = tl.load_tensor_descriptor(desc, [k, 0]) if native else tl.load(p + k)\n"
                "    y = tl.load(q + k)"
            ).body[0],
        )
        body = gluon_pipeline._pipelined(loop, 2, 0, {"p": 0, "q": 1})
        assert body is not None
        code = ast.unparse(ast.Module(body=body, type_ignores=[]))
        self.assertIn("if native else tl.load(p + k)", code)
        self.assertEqual(code.count("pipe_alloc("), 1)
        self.assertIn("pipe_alloc(q +", code)

    def test_load_arguments_by_keyword(self) -> None:
        """A pipelined ``tl.load`` keeps its mask and other given by keyword."""
        for source in ("tl.load(p, mask=m, other=0.0)", "tl.load(p, m, 0.0)"):
            load = cast("ast.Call", cast("ast.Expr", ast.parse(source).body[0]).value)
            self.assertEqual(
                [ast.unparse(a) for a in gluon_pipeline._load_args(load)],
                ["p", "m", "0.0"],
            )
        load = cast("ast.Call", cast("ast.Expr", ast.parse("tl.load(p)").body[0]).value)
        self.assertEqual(
            [ast.unparse(a) for a in gluon_pipeline._load_args(load)],
            ["p", "None", "None"],
        )


class TestNativeKernel(TestCase):
    def test_compile_options_carry_maxnreg(self) -> None:
        """Launches and the autotuner's precompiler pack the same options: the
        kernel's ``maxnreg`` among them."""

        @gluon_ops.native_kernel(maxnreg=128)
        def kernel(x):
            pass

        options: dict[str, object] = {}

        def parse_options(kwargs: dict[str, object]) -> SimpleNamespace:
            options.update(kwargs)
            return SimpleNamespace(**kwargs)

        backend = SimpleNamespace(parse_options=parse_options, parse_attr=str)
        kernel._pack_args(backend, {"num_warps": 4}, {"x": 1}, [("i32", "")], None)
        self.assertEqual(options, {"maxnreg": 128, "num_warps": 4})


@helion.kernel(static_shapes=True, backend="gluon")
def _gathered_rows(
    x: torch.Tensor, g: torch.Tensor, ids: torch.Tensor, written: hl.constexpr
) -> torch.Tensor:
    """The second root's loop pipelines ``ids`` and ``g`` (read-only), and
    with ``written`` also ``mid`` (the first root's); ``mid[tile_t, cols]``
    takes a loaded index, so it stays a plain load, which waits for the
    first root."""
    rows, hidden = x.size()
    mid = torch.empty([rows, hidden], dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        mid[tile_t, tile_n] = x[tile_t, tile_n].to(torch.float32) * 2.0
    for tile_t in hl.tile(rows, block_size=1):
        acc = hl.zeros([tile_t, 64], dtype=torch.float32)
        for tile_k in hl.tile(hidden, block_size=64):
            cols = ids[tile_k]
            term = mid[tile_t, cols] * g[None, tile_k].to(torch.float32)
            if written:
                term = term + mid[tile_t, tile_k]
            acc = acc + term
        out[tile_t, :64] = acc.to(x.dtype)
    return out


class TestReadOnlyPrologues(TestCase):
    @skipIfRefEager("checks generated code")
    def test_read_only_rings_fill_before_the_wait(self) -> None:
        """A pipeline whose rings all hold read-only memory issues its prologue
        before the compiler wait the loop needs (``_hoist_read_only``); one
        with a ring of memory the kernel writes keeps it after the wait."""
        x = torch.empty([8, 512], dtype=torch.bfloat16)
        g = torch.empty([512], dtype=torch.bfloat16)
        ids = torch.zeros([512], dtype=torch.int32)
        config = helion.Config(
            block_sizes=[128],
            num_warps=4,
            num_stages=2,
            cross_loop_pipeline="static",
            pid_type="persistent_blocked",
            range_num_stages=[0, 0, 2],
        )
        for written in (False, True):
            with gluon_cpu_codegen():
                code = _gathered_rows.bind((x, g, ids, written)).to_triton_code(config)
            root = code[code.index("def tile_dependency_root_1(") :]
            wait = root.index("while tile_dependency_")
            fill = root.index("_helion_gluon.pipe_alloc(ids")
            self.assertEqual(fill > wait, written, code)


@helion.kernel(static_shapes=True, backend="gluon")
def _snippet_then_mm(
    x: torch.Tensor, w: torch.Tensor, write: hl.constexpr
) -> torch.Tensor:
    """With ``write``, an ``hl.inline_triton`` snippet stores into ``w`` (given
    its pointer) ahead of the K loop whose dot reads ``w``."""
    m, k = x.size()
    n = w.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        if write:
            hl.inline_triton(
                "tl.store({0} + {1}, {2})",
                args=(w, tile_n.index, x[tile_m.begin, tile_n]),
                output_like=None,
            )
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def _snippet_in_root(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor, writer: hl.constexpr
) -> torch.Tensor:
    """Two roots of K-loop dots, the second's over ``w``; the root ``writer``
    (0 or 1, else neither) first stores into ``w`` by an ``hl.inline_triton``
    snippet given its pointer."""
    m, k = x.size()
    n = w.size(1)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        if writer == 0:
            hl.inline_triton(
                "tl.store({0} + {1}, {2})",
                args=(w, tile_n.index, x[tile_m.begin, tile_n]),
                output_like=None,
            )
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], v[tile_k, tile_n], acc=acc)
        y[tile_m, tile_n] = acc.to(x.dtype)
    for tile_m, tile_n in hl.tile([m, n]):
        if writer == 1:
            hl.inline_triton(
                "tl.store({0} + {1}, {2})",
                args=(w, tile_n.index, x[tile_m.begin, tile_n]),
                output_like=None,
            )
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc + y[tile_m, tile_n]
    return out


class TestOpaqueWrites(TestCase):
    @skipIfRefEager("checks generated code")
    def test_a_snippet_write_keeps_its_tensor_off_the_ungated_ring(self) -> None:
        """A snippet may write every tensor it is given
        (``opaque_access_target``): a ring producer streaming ``w`` ungated
        would race the body's store into it, so ``w`` stays a plain load
        (``_launch_writes``) behind a proxy fence; unwritten, it streams on
        the ring."""
        x = torch.empty([256, 1024], dtype=torch.bfloat16)
        w = torch.empty([1024, 256], dtype=torch.bfloat16)
        config = helion.Config(**_RING, block_sizes=[128, 128, 64], num_warps=4)
        for write in (False, True):
            with gluon_cpu_codegen():
                code = _snippet_then_mm.bind((x, w, write)).to_triton_code(config)
            self.assertIn("ring_put(", code)
            self.assertEqual("w_ring_desc" in code, not write, code)
            self.assertEqual("fence.proxy.async.global" in code, write, code)

    @skipIfRefEager("checks generated code")
    def test_a_snippet_write_orders_the_roots_streaming_its_tensor(self) -> None:
        """A snippet's tensors are tile accesses of its root, read and written
        anywhere (``memory_effects``): written by the other root, ``w``
        streams on a gated ring (behind the dependency waits); written by its
        own root, it is a plain load; unwritten, an ungated ring."""
        x = torch.empty([256, 1024], dtype=torch.bfloat16)
        w = torch.empty([1024, 128], dtype=torch.bfloat16)
        for writer, gated in ((None, [False]), (0, [True]), (1, [])):
            with gluon_cpu_codegen():
                bound = _snippet_in_root.bind((x, w, w, writer))
                slots = len(bound.config_spec.range_warp_specialize)
                code = bound.to_triton_code(
                    helion.Config(
                        **_RING,
                        block_sizes=[128, 128, 64, 128, 128, 64],
                        num_warps=4,
                        range_warp_specializes=[True] * slots,
                        cross_loop_pipeline="static",
                    )
                )
            # Whether each producer streaming w spins on a counter first.
            puts = [
                "ld.acquire" in body[: body.index("w_ring_desc, (")]
                for body in _bodies(code).values()
                if "w_ring_desc, (" in body
            ]
            self.assertEqual(puts, gated, code)


def _plan(rows: int, block: int) -> int:
    """Python that the host code cannot see into."""
    return max(1, rows // block)


@helion.kernel(static_shapes=False, backend="gluon")
def _planned_rows_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``rows @ w.T`` of a host view ``rows`` of ``x``, scaled by a number
    that the host code gets from an opaque call (``_plan``)."""
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(w.size())
    hl.specialize(w.stride())
    rows = x.view(x.size(0), x.size(1))
    scale = _plan(256, 128)
    out = torch.empty([rows.size(0), w.size(0)], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([rows.size(0), w.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(rows.size(1)):
            acc = hl.dot(rows[tile_m, tile_k], w[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc * scale
    return out


@helion.kernel(static_shapes=False, backend="gluon")
def _scaled_rows_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``_planned_rows_mm`` with the number computed in the host code."""
    hl.specialize(x.size())
    hl.specialize(x.stride())
    hl.specialize(w.size())
    hl.specialize(w.stride())
    rows = x.view(x.size(0), x.size(1))
    scale = max(1, 256 // 128)
    out = torch.empty([rows.size(0), w.size(0)], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([rows.size(0), w.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(rows.size(1)):
            acc = hl.dot(rows[tile_m, tile_k], w[tile_n, tile_k].T, acc=acc)
        out[tile_m, tile_n] = acc * scale
    return out


class TestOpaqueHostCalls(TestCase):
    @skipIfRefEager("checks generated code")
    def test_a_call_that_drops_a_descriptor_warns(self) -> None:
        """An opaque host call voids the layout facts of every tensor that
        the host code holds: the view ``rows`` loses the alignment proof of
        its tensor descriptor and is loaded by pointer, and one warning names
        the call and ``rows`` across configs. Computed in the host code, the
        number keeps the descriptor and nothing warns."""
        x = torch.empty([256, 512], dtype=torch.bfloat16)
        w = torch.empty([256, 512], dtype=torch.bfloat16)
        configs = [
            helion.Config(
                block_sizes=[128, 128, 64],
                indexing=["tensor_descriptor"] * 3,
                num_stages=stages,
                num_warps=4,
            )
            for stages in (2, 3)
        ]
        call = next(
            line
            for line, source in enumerate(
                Path(__file__).read_text().splitlines(), start=1
            )
            if source.strip() == "scale = _plan(256, 128)"
        )
        for kernel, warns in ((_planned_rows_mm, True), (_scaled_rows_mm, False)):
            with (
                self.subTest(kernel=kernel.name),
                gluon_cpu_codegen(),
                contextlib.redirect_stderr(io.StringIO()) as logs,
            ):
                bound = kernel.bind((x, w))
                for config in configs:
                    code = bound.to_triton_code(config)
                    self.assertEqual("rows_ring_desc" in code, not warns, code)
            warnings = [
                line
                for line in logs.getvalue().splitlines()
                if "HostCallDropsTensorDescriptors" in line
            ]
            if warns:
                self.assertEqual(len(warnings), 1, warnings)
                self.assertIn(f"{Path(__file__).name}:{call} ", warnings[0])
                self.assertIn(" so rows cannot use a tensor descriptor", warnings[0])
                self.assertIn(
                    "Move the call to the caller, or pass its result as an argument.",
                    warnings[0],
                )
            else:
                self.assertEqual(warnings, [])


@helion.kernel(static_shapes=True, backend="gluon")
def _decayed_gated_state(
    x: torch.Tensor, u: torch.Tensor, w: torch.Tensor, v: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """``gated_state`` behind a root halving its decays: a megakernel."""
    b, m, t = x.size()
    e = v.size(2)
    decays = torch.empty_like(g)
    out = torch.empty([b, m, e], dtype=torch.float32, device=x.device)
    for tile in hl.tile(g.size(0)):
        decays[tile, :] = g[tile, :] * 0.5
    for tile_b in hl.tile(b, block_size=1):
        wb = w[:, :]
        state = hl.zeros([m, e], dtype=torch.float32)
        for tile_t in hl.tile(t):
            gate = hl.dot(u[tile_b.begin, tile_t, :], wb, out_dtype=torch.float32)
            gated = (v[tile_b.begin, tile_t, :] * torch.sigmoid(gate)).to(v.dtype)
            decay = decays[tile_b.begin, tile_t.begin]
            state = hl.dot(x[tile_b.begin, :, tile_t], gated, acc=state * decay)
        out[tile_b.begin, :, :] = state
    return out


class TestMmaLoop(TestCase):
    """The dots the MMA partition issues: one rule per accumulator class
    (``RingLowering._issue_class``)."""

    _CONFIG: dict[str, Any] = {  # noqa: RUF012
        **_RING,
        "range_warp_specializes": [None, True],
    }

    def _partitions(
        self, kernel: Any, args: tuple[object, ...], **config: object
    ) -> dict[str, str]:
        """The partitions (by role), the MMA side issuing the dots, and the
        whole code."""
        with gluon_cpu_codegen():
            code = kernel.bind(args).to_triton_code(
                helion.Config(**{**self._CONFIG, **config})
            )
        parts = {
            m.group(1): part
            for part in re.split(r"\n@\w[\w.]*(?:\(.*\))?\ndef ", code)
            if (m := re.match(r"_helion_\w+?_(body|producer\d|mma)\(", part))
        }
        return parts | {"code": code}

    @skipIfRefEager("checks generated code")
    def test_mma_side_waits_for_every_slot(self) -> None:
        """Every operand an MMA-partition dot reads is one its partition waits
        for: a ring slot the partition acquires (through slot views), the
        step's first acquire of each channel waiting; a held operand
        (``hold_wait``); a carried step operand behind its ``carry_claim``.  An
        acquire the MMA side keeps only for a slot it names (dead-assignment
        elimination drops the rest): a dot reading a slot by any other name
        would run ahead of its TMA.  Plain and packed slots (flash attention,
        two page boxes a slot), a slot two dots read (F28), a row-gathered
        slot (F34), and the held and carried operands beside them."""

        def waits(code: str) -> int:
            (mma,) = [
                fn
                for fn in ast.parse(code).body
                if isinstance(fn, ast.FunctionDef) and fn.name.endswith("_mma")
            ]
            defs: dict[str, ast.expr] = {}
            for node in ast.walk(mma):
                if isinstance(node, ast.Assign) and isinstance(
                    target := node.targets[0], ast.Name
                ):
                    defs[target.id] = node.value

            def call(value: ast.expr | None) -> str:
                if not isinstance(value, ast.Call) or not isinstance(
                    value.func, ast.Attribute
                ):
                    return ""
                return value.func.attr

            waited: set[tuple[str, str]] = set()
            for node in ast.walk(mma):
                if call(node) == "ring_acquire" and not any(  # pyrefly: ignore [bad-argument-type]
                    k.arg == "WAIT"
                    for k in node.keywords  # pyrefly: ignore [missing-attribute]
                ):
                    full, step = node.args[1], node.args[3]  # pyrefly: ignore [missing-attribute]
                    waited.add((ast.unparse(full), ast.unparse(step)))
            source = ast.unparse(mma)
            dots = [
                n for n in ast.walk(mma) if call(n) in ("tmem_dot", "tmem_dot_scaled")
            ]  # pyrefly: ignore [bad-argument-type]
            for dot in dots:
                for operand in dot.args[:2]:  # pyrefly: ignore [missing-attribute]
                    names = [n.id for n in ast.walk(operand) if isinstance(n, ast.Name)]
                    reads = [n for n in names if n in defs or "carry_operand" in n]
                    self.assertTrue(reads, ast.unparse(operand))
                    for name in reads:
                        value = defs.get(name)
                        kind = call(value)
                        if "carry_operand" in name:
                            self.assertIn("carry_claim(", source)
                        elif kind == "ring_acquire":
                            assert isinstance(value, ast.Call)
                            key = (
                                ast.unparse(value.args[1]),
                                ast.unparse(value.args[3]),
                            )
                            self.assertIn(key, waited, name)
                        else:
                            self.assertEqual(kind, "hold_wait", name)
            return len(dots)

        q = torch.empty([64, 64], dtype=torch.bfloat16)
        pages = torch.empty([5, 2, 64, 64], dtype=torch.bfloat16)
        x = torch.empty([128, 512], dtype=torch.bfloat16)
        w = torch.empty([256, 512], dtype=torch.bfloat16)
        packed = torch.empty([8, 2, 64, 64], dtype=torch.bfloat16)
        bounds = torch.empty([2], dtype=torch.int32)
        keys = torch.empty([4, 6, 128, 64], dtype=torch.bfloat16)
        queries = torch.empty([4, 64, 64], dtype=torch.bfloat16)
        cache = torch.empty([64 * 16, 128], dtype=torch.bfloat16)
        table = torch.empty([40, 16], dtype=torch.int32)
        heads = torch.empty([40, 16, 128], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            facts = paged_logits.bind((cache, table, heads)).config_spec
        indexing = [
            "pointer" if f.tensor_name == "pages" else "tensor_descriptor"
            for f in facts.memory_op_facts
        ]
        for kernel, args, config, needle in (
            (paired_attention, (q, pages, pages), {"block_sizes": []}, "hold_wait("),
            (
                summed_mm_then_ranged_attention,
                (x, w, q.repeat(2, 1), packed, packed, bounds),
                {
                    "block_sizes": [64, 64, 64],
                    "range_warp_specializes": [None, True, None, True],
                },
                "pack_n",
            ),
            (
                _keys_against_two_queries,
                (keys, queries, queries),
                {"block_sizes": []},
                "KEEP=True",
            ),
            (
                paged_logits,
                (cache, table, heads),
                {
                    "block_sizes": [],
                    "range_warp_specializes": [True],
                    "indexing": indexing,
                },
                "GATHER=True",
            ),
        ):
            with self.subTest(kernel=kernel.name):
                parts = self._partitions(kernel, args, **config)
                self.assertIn(needle, parts["code"])
                self.assertGreater(waits(parts["code"]), 0)

    @skipIfRefEager("checks generated code")
    def test_per_step_dot(self) -> None:
        """A dot whose result is fresh at each step (none or a zero accumulator)
        issues from the MMA partition: its ring takes an accumulator a step,
        claimed and committed around the MMA, taken by the body in the step
        (depth two: the MMA a step ahead)."""
        x = torch.empty([1024, 64], dtype=torch.bfloat16)
        w = torch.empty([64, 512], dtype=torch.bfloat16)
        scale = torch.empty([512], dtype=torch.bfloat16)
        parts = self._partitions(step_scaled_mm, (x, w, scale), block_sizes=[128, 64])
        self.assertIn("acc_buffers(128, 64, 2)", parts["code"])
        self.assertNotIn("tmem_dot(", parts["body"])
        loop = parts["mma"].split("for offset_1 in")[1]
        calls = re.findall(r"_helion_gluon\.(acc_claim|tmem_dot|acc_commit)\(", loop)
        self.assertEqual(calls, ["acc_claim", "tmem_dot", "acc_commit"])
        self.assertIn("acc_take(", parts["body"].split("for offset_1 in")[1])
        # As the dot's dtype.
        scale16 = torch.empty([512], dtype=torch.float16)
        parts = self._partitions(step_scaled_mm, (x, w, scale16), block_sizes=[128, 64])
        self.assertRegex(parts["body"], r"acc_take\(.*\)\.to\(tl\.float16\)")
        # Without the tensor memory for a ring (two of 256 columns, two CTAs a
        # SM), the body issues it.
        parts = self._partitions(
            step_scaled_mm, (x, w, scale), block_sizes=[128, 256], num_sm_multiplier=2
        )
        self.assertIn("tmem_dot(", parts["body"])

    @skipIfRefEager("checks generated code")
    def test_held_operand(self) -> None:
        """A computed operand the dot's loop does not vary (an input of the loop
        it does not carry) is held: the body stores it ahead of the loop, the
        MMA side waits for it there and frees it after the loop."""
        x = torch.empty([1024, 64], dtype=torch.bfloat16)
        y = torch.empty([64, 512], dtype=torch.bfloat16)
        parts = self._partitions(scaled_panel_mm, (x, y), block_sizes=[128, 64])
        self.assertIn("fill_buffer(tl.bfloat16, 128, 64, 1)", parts["code"])
        self.assertNotIn("tmem_dot(", parts["body"])
        for role, calls in (
            ("body", ["hold_fill(", "for offset_2", "acc_take("]),
            ("mma", ["hold_wait(", "for offset_2", "tmem_dot(", "hold_free("]),
        ):
            at = [parts[role].find(call) for call in calls]
            self.assertEqual(at, sorted(at), role)
            self.assertNotIn(-1, at, role)

    @skipIfRefEager("checks generated code")
    def test_carried_accumulator(self) -> None:
        """A dot whose result its loop carries into the input its accumulator is
        computed from: the body writes the rewritten accumulator to tensor
        memory (``acc_put``, ready after the step's computed operands, which a
        buffer each holds) and reads it at its first use of the next step
        (``carry_take``), the MMA side waits for it (``carry_claim``),
        accumulates and commits the step."""
        k = torch.empty([64, 512, 128], dtype=torch.bfloat16)
        v = torch.empty([64, 512, 64], dtype=torch.bfloat16)
        g = torch.empty([64, 512], dtype=torch.float32)
        x = torch.empty([64, 128, 512], dtype=torch.bfloat16)
        config = {"range_warp_specializes": [True]}
        for kernel, args, body, mma in (
            (decayed_state, (k, v, g), ["carry_take(", "acc_put(", "carry_ready("], 1),
            (
                scaled_state,
                (x, v, g),
                ["carry_take(", "carry_store(", "carry_ready("],
                1,
            ),
            # Two dots onto it in turn: one hand-off a step.
            (chained_state, (k, v, g), ["carry_take(", "acc_put(", "carry_ready("], 2),
        ):
            parts = self._partitions(
                kernel, args, **config, block_sizes=[64] if mma == 1 else []
            )
            loop = {
                role: parts[role].split("for offset_1 in")[1]
                for role in ("body", "mma")
            }
            with self.subTest(kernel=kernel.name):
                self.assertIn("acc_tile(128, 64)", parts["code"])
                self.assertNotIn("tmem_dot(", parts["body"])
                for role, calls in (
                    ("body", body),
                    ("mma", ["carry_claim(", "tmem_dot(", "acc_commit("]),
                ):
                    at = [loop[role].find(call) for call in calls]
                    self.assertEqual(at, sorted(at), role)
                    self.assertNotIn(-1, at, role)
                claimed = loop["mma"].split("carry_claim(")[1].split("acc_commit(")[0]
                self.assertEqual(claimed.count("tmem_dot("), mma)
                # The read after the loop, the write ahead of it.
                self.assertIn("acc_put(_helion_carry0, state)", parts["body"])
                self.assertIn(
                    "state = _helion_gluon.carry_take(",
                    parts["body"]
                    .split("for offset_1 in")[-1]
                    .split("\n        tl.")[0],
                )

    @skipIfRefEager("checks generated code")
    def test_carried_operand_a(self) -> None:
        """A carried dot's step operand A as it is, of 64 or 128 rows, goes to
        tensor memory (tcgen05 reads A from there); its MMA reads it in place."""
        q = torch.empty([64, 64, 64], dtype=torch.bfloat16)
        k = torch.empty([64, 512, 64], dtype=torch.bfloat16)
        parts = self._partitions(
            running_max_dots,
            (q, k, k),
            block_sizes=[64],
            range_warp_specializes=[True],
        )
        self.assertIn(
            "_helion_carry_operand0 = _helion_gluon.operand_tile(tl.bfloat16, 64, 64)",
            parts["code"],
        )
        self.assertIn("acc_put(_helion_carry_operand0, ", parts["body"])
        self.assertIn("tmem_dot(_helion_carry_operand0, ", parts["mma"])

    @skipIfRefEager("checks generated code")
    def test_rotation_ignores_stamps(self) -> None:
        """Timeline stamps go with the statements they stamp
        (megakernel_timeline_steps): a profiled loop rotates as the served one
        (the next step's fresh dot under its guard), and dropping the
        timeline's statements leaves the served code."""
        args = tuple(
            torch.empty(shape, dtype=dtype)
            for shape, dtype in (
                ([64, 128, 512], torch.bfloat16),
                ([64, 512, 64], torch.bfloat16),
                ([64, 64], torch.bfloat16),
                ([64, 512, 64], torch.bfloat16),
                ([64, 512], torch.float32),
            )
        )
        codes = []
        for steps in (0, 4):
            kernel = helion.kernel(
                _decayed_gated_state.fn,
                static_shapes=True,
                backend="gluon",
                megakernel_timeline=os.path.join(os.getcwd(), "unused"),
                megakernel_timeline_steps=steps,
            )
            with gluon_cpu_codegen():
                bound = kernel.bind(args)
                slots = len(bound.config_spec.range_warp_specialize)
                config = {
                    **_RING,
                    "block_sizes": [16, 64],
                    "range_warp_specializes": [None] * (slots - 1) + [True],
                    "cross_loop_pipeline": "dynamic",
                }
                codes.append(bound.to_triton_code(helion.Config(**config)))
        off, on = codes
        self.assertIn("stamp_dot(", on)

        def served(text: str) -> list[str]:
            return [
                line
                for line in text.splitlines()
                if "timeline" not in line and not line.lstrip().startswith("#")
            ]

        self.assertEqual(served(on), served(off))
        self.assertIn("if offset_4 + _BLOCK_SIZE_4 < 512:", off)

    @skipIfRefEager("checks generated code")
    def test_rotated_issue_order(self) -> None:
        """A loop whose MMA side issues a dot fresh at each step (its operands
        slots or held) beside one onto a carried accumulator issues the next
        step's fresh dot ahead of the step's carried one, the first step's
        ahead of the loop, in the MMA partition and in the producer whose puts
        it takes, after the step's puts the body reads (``_rotate_loop``): a
        gated linear recurrence, dots exponentiated against a running max, and
        flash attention over a pair of pages a step (an ``hl.grid`` range)."""
        x = torch.empty([64, 128, 512], dtype=torch.bfloat16)
        u = torch.empty([64, 512, 64], dtype=torch.bfloat16)
        w = torch.empty([64, 64], dtype=torch.bfloat16)
        v = torch.empty([64, 512, 64], dtype=torch.bfloat16)
        g = torch.empty([64, 512], dtype=torch.float32)
        q = torch.empty([64, 64, 64], dtype=torch.bfloat16)
        k = torch.empty([64, 512, 64], dtype=torch.bfloat16)
        pages = torch.empty([5, 2, 64, 64], dtype=torch.bfloat16)
        tiled = {"block_sizes": [64], "range_warp_specializes": [True]}
        for kernel, args, config in (
            (gated_state, (x, u, w, v, g), tiled),
            (running_max_dots, (q, k, k), tiled),
            (paired_attention, (q[0], pages, pages), {"block_sizes": []}),
        ):
            parts = self._partitions(kernel, args, **config)
            with self.subTest(kernel=kernel.name):
                found = re.search(r"\n        for (\w+) in tl\.range", parts["mma"])
                assert found is not None
                var = found.group(1)
                head, loop = parts["mma"].split(f"for {var} in", 1)
                guard = head.rsplit("\n        if ", 1)[1]
                self.assertIn("acc_claim(", guard)
                self.assertNotIn("carry_claim(", guard)
                claims = re.findall(r"(acc_claim|carry_claim)\(", loop)
                self.assertEqual(
                    set(claims[: claims.index("carry_claim")]), {"acc_claim"}
                )
                self.assertIn(f"if {var} + ", loop.split("acc_claim(")[0])
                # The producer puts the next step's fresh-dot operands under the
                # same guard, after the step's operands the body reads.
                puts = parts["producer0"].split(f"for {var} in", 1)[1]
                ahead = puts.split(f"if {var} + ", 1)[1]
                self.assertIn("ring_put(", ahead.split("\n            _helion")[0])
                if kernel is gated_state:
                    self.assertLess(
                        puts.index("v_ring_desc"), puts.index(f"if {var} + ")
                    )

    @skipIfRefEager("checks generated code")
    def test_rotation_beside_skipping_producers(self) -> None:
        """A channel whose steps stream in both producer groups (the scores'
        keys written in the kernel, the product's values not): each group's
        producer skips the other's steps under its own group's byte count, and
        the skips of the fresh dot's step go ahead with it (``_rotate_loop``)."""
        q = torch.empty([64, 64, 64], dtype=torch.bfloat16)
        k = torch.empty([64, 512, 64], dtype=torch.bfloat16)
        config = helion.Config(
            **_RING,
            block_sizes=[64, 64],
            range_warp_specializes=[None, True],
            cross_loop_pipeline="dynamic",
        )
        with gluon_cpu_codegen():
            code = scaled_keys_running_max.bind((q, k, k)).to_triton_code(config)

        def ahead(role: str) -> str:
            """The loop's statements for the next step (under its guard)."""
            loop = code.split(f"def _helion_scaled_keys_running_max_{role}(")[1]
            loop = loop.split("for offset_4 in", 1)[1].split("\ndef ", 1)[0]
            found = re.search(r"\n( +)if offset_4 \+ .*:\n((?:\1 .*\n)+)", loop)
            assert found is not None, role
            return found.group(2)

        self.assertIn("acc_claim(", ahead("mma"))
        self.assertNotIn("carry_claim(", ahead("mma"))
        self.assertIn("ring_put(", ahead("producer1"))
        self.assertIn("ring_skip(", ahead("producer0"))
        self.assertNotIn("ring_put(", ahead("producer0"))

    @skipIfRefEager("checks generated code")
    def test_packed_loop_timeline(self) -> None:
        """A timeline of a packed loop (megakernel_timeline_steps): a group's
        acquires and MMAs stamp the step words of their channel, the group's
        step (``counter + pack_g``) the step they record; its put word is its
        first iteration's (J == 0, the put that waits for the slot), which the
        later iterations' puts leave."""
        args = (
            torch.empty([128, 512], dtype=torch.bfloat16),
            torch.empty([256, 512], dtype=torch.bfloat16),
            torch.empty([128, 64], dtype=torch.bfloat16),
            torch.empty([5, 2, 64, 64], dtype=torch.bfloat16),
            torch.empty([5, 2, 64, 64], dtype=torch.bfloat16),
        )
        kernel = helion.kernel(
            _scaled_q_attention.fn,
            static_shapes=True,
            backend="gluon",
            ignore_warnings=[helion.exc.FastMathUnused],
            megakernel_timeline=os.path.join(os.getcwd(), "unused"),
            megakernel_timeline_steps=4,
        )
        config = helion.Config(
            **_RING,
            block_sizes=[128, 128, 128],
            range_warp_specializes=[None, True, None, None, True],
            cross_loop_pipeline="dynamic",
        )
        with gluon_cpu_codegen():
            code = kernel.bind(args).to_triton_code(config)
        self.assertIn("PACK=2", code)
        self.assertRegex(code, r"stamp_dot\(.*_helion_ring_step0 \+ pack_g")
        # The group's put word, which only its first iteration writes.
        (put,) = re.findall(r"stamp_put\(.*pack_g.*", code)
        first = cast("re.Match[str]", re.search(r"pack_g - (\w+)\) \* 4\)", put))[1]
        mask = f"(_helion_ring_step0 + pack_g - {first} < 4) & (pack_j == 0)"
        self.assertIn(f", {mask}, ", put)
        # Rotated (``_rotate_loop``): the next step's K dots go under their
        # guard with the step's full-wait hold; the step's V dots, left in the
        # loop, hold it again after their own acquire (else they read the
        # guard's, undefined on the last step: a NameError in a function
        # where no earlier loop holds it).
        mma = re.split(r"\ndef \w+_mma\(", code)[1].split("\n@", 1)[0]
        loop = mma.rsplit("\n            for offset_6 in ", 1)[1]
        kept = [
            line.strip()
            for line in loop.splitlines()
            if line.startswith(" " * 16)
            and not line.startswith(" " * 17)
            and not line.lstrip().startswith("#")
        ]
        dot = next(i for i, line in enumerate(kept) if "stamp_dot(" in line)
        self.assertIn("full0)", kept[dot])
        acquire = max(i for i in range(dot) if "ring_acquire(" in kept[i])
        self.assertTrue(
            kept[acquire + 1].startswith("tile_dependency_timeline_full0 = ")
        )

    @skipIfRefEager("checks generated code")
    def test_packed_loop_int64_indices(self) -> None:
        """A packed loop in a kernel of int64 indices (``index_dtype``), whose
        loop variable and bounds are int64: its group arithmetic and the
        counter's advance past its groups stay int32, the ring counters' type
        (else the loop-carried int32 counter is reassigned an int64)."""
        kernel = helion.kernel(
            wide_mm_then_ranged_attention.fn,
            static_shapes=True,
            backend="gluon",
            ignore_warnings=[helion.exc.FastMathUnused],
            index_dtype=torch.int64,
        )
        pages = torch.empty([8, 2, 64, 64], dtype=torch.bfloat16)
        args = (
            torch.empty([128, 512], dtype=torch.bfloat16),
            torch.empty([256, 512], dtype=torch.bfloat16),
            torch.empty([128, 64], dtype=torch.bfloat16),
            pages,
            pages,
            torch.empty([2], dtype=torch.int32),
        )
        config = helion.Config(
            **_RING,
            block_sizes=[128, 128, 128],
            range_warp_specializes=[None, True, None, True],
        )
        with gluon_cpu_codegen():
            code = kernel.bind(args).to_triton_code(config)
        self.assertIn("PACK=2", code)
        self.assertRegex(
            code, r"for (offset_\d+) in tl\.range\(tl\.cast\(\w+, tl\.int64\)"
        )
        self.assertRegex(
            code, r"pack_n = tl\.cast\(\(offset_\d+ - .*\) // 1, tl\.int32\)"
        )
        self.assertRegex(
            code, r"pack_count = tl\.cast\(tl\.minimum\(.*, 2\), tl\.int32\)"
        )
        self.assertRegex(
            code,
            r"(?m)^\s+_helion_ring_step0 = _helion_ring_step0 \+ tl\.cast\(.*, tl\.int32\)$",
        )

    @skipIfRefEager("checks generated code")
    def test_packed_loop(self) -> None:
        """A loop whose MMA-side steps are plain TMA copies its MMAs read takes
        ``slot // iteration bytes`` iterations a slot (``_pack_loops``): the
        attention step's four 8 KB page boxes, two iterations in the channel's
        64 KB slot (the matmul's two 32 KB boxes), one buffer its lanes view;
        each group's step counted from the counter ahead of the loop, its first
        put waiting for the slot and expecting the group's bytes, its last MMA
        freeing it.  The MMA side issues a group's next scores a step ahead;
        the producer fills each group before the next."""
        x = torch.empty([128, 512], dtype=torch.bfloat16)
        w = torch.empty([256, 512], dtype=torch.bfloat16)
        q = torch.empty([128, 64], dtype=torch.bfloat16)
        pages = torch.empty([5, 2, 64, 64], dtype=torch.bfloat16)
        config = helion.Config(
            **_RING,
            block_sizes=[128, 128, 128],
            range_warp_specializes=[None, True, None, True],
        )
        with (
            gluon_cpu_codegen(),
            self.assertLogs("helion._compiler.triton.gluon_ring", "INFO") as logs,
        ):
            bound = wide_mm_then_paired_attention.bind((x, w, q, pages, pages))
            code = bound.to_triton_code(config)
        self.assertTrue(
            any("packs 2 iteration(s) of 4 step(s) a slot" in m for m in logs.output)
        )
        functions = _bodies(code)
        prefix = "_helion_wide_mm_then_paired_attention"
        # One 64 KB buffer for the channel: the other lane and the pages view it.
        self.assertEqual(code.count("ring_buffer(w_ring_desc, _helion_ring_S0 * 2)"), 1)
        self.assertEqual(
            len(
                re.findall(
                    r"ring_view\(_helion_ring_buf0, [kv]_ring_desc, _helion_ring_S0 \* 8\)",
                    code,
                )
            ),
            4,
        )
        mma = functions[f"{prefix}_mma"]
        loop = mma.split("for offset_5 in")[1]
        self.assertIn("PACK=2, STRIDE=4", loop)
        self.assertEqual(loop.count("KEEP=True"), 3)
        self.assertEqual(loop.count("LAST=pack_last"), 1)
        # The MMA side a step ahead: the next scores under the guard, a group's step.
        ahead = re.split(r"if offset_5 \+ 1 < \w+:", loop)[1]
        self.assertIn("pack_g_next", ahead.split("carry_claim(")[0])
        self.assertRegex(
            mma,
            r"_helion_ring_step0 = _helion_ring_step0 \+ "
            r"tl\.cast\(\(tl\.maximum\(.*\) \+ 1\) // 2, tl\.int32\)",
        )
        # The producer fills in the loop's order (no rotation).
        producer = functions[f"{prefix}_producer0"]
        puts = producer.split("for offset_5 in")[1].split("_helion_ring_step0 = ")[0]
        self.assertNotIn("_next", puts)
        firsts = re.findall(
            r"ring_put\([^\n]*?, (True|False), _helion_ring_bytes_", puts
        )
        self.assertEqual(firsts, ["True", "False", "False", "False"])

    @skipIfRefEager("checks generated code")
    def test_packed_loop_static_groups(self) -> None:
        """An iteration wider than a slot packs its equal steps ``slot // a
        step's bytes`` a slot where that divides them (``_pack_loops``), on
        either issuing side: the attention step's four 8 KB page boxes, two a
        16 KB slot (the matmul step's two 8 KB boxes), each pair's second in
        the slot's other lane at a static box (no ``J`` at run time).  A pair
        is one step of the counter: its first put waits for the slot and
        expects both boxes, its first MMA keeps the slot (from the body,
        arriving on its own barrier alone), its second frees it.  An
        iteration as wide as a slot is one such group (128-row page boxes: two
        to each 32 KB lane of the matmul's 64 KB slot)."""
        x = torch.empty([128, 512], dtype=torch.bfloat16)
        w = torch.empty([256, 512], dtype=torch.bfloat16)
        q = torch.empty([128, 64], dtype=torch.bfloat16)
        pages = torch.empty([8, 2, 64, 64], dtype=torch.bfloat16)
        bounds = torch.empty([2], dtype=torch.int32)
        prefix = "_helion_summed_mm_then_ranged_attention"
        for issue in ("body", "mma"):
            config = helion.Config(
                **_RING,
                block_sizes=[64, 64, 64],
                range_warp_specializes=[None, True, None, True],
            )
            with (
                gluon_cpu_codegen(),
                body_issued_dots() if issue == "body" else contextlib.nullcontext(),
                self.assertLogs("helion._compiler.triton.gluon_ring", "INFO") as logs,
            ):
                bound = summed_mm_then_ranged_attention.bind(
                    (x, w, q, pages, pages, bounds)
                )
                code = bound.to_triton_code(config)
            functions = _bodies(code)
            loop = functions[f"{prefix}_{issue}"].split("for offset_5 in")[-1]
            producer = functions[f"{prefix}_producer0"]
            puts = producer.split("for offset_5 in")[1].split("_helion_ring_step0 = ")[
                0
            ]
            first = re.search(
                r"ring_put\([^\n]*?, True, (_helion_ring_bytes_\w+), ", puts
            )
            with self.subTest(issue=issue):
                self.assertTrue(
                    any("packs 2 of its 4 steps a slot" in m for m in logs.output)
                )
                self.assertNotIn("PACK=", code)
                self.assertEqual(
                    len(
                        re.findall(
                            r"ring_view\(_helion_ring_buf1, [kv]_ring_desc, _helion_ring_S0 \* 1\)",
                            code,
                        )
                    ),
                    2,
                )
                self.assertEqual(loop.count("KEEP=True"), 2)
                self.assertEqual(loop.count("WAIT=False"), 2)
                self.assertIn("_helion_ring_step0 + pack_n * 2 + 1", loop)
                if issue == "body":
                    self.assertRegex(loop, r"tmem_done_\d+, KEEP=True\)")
                firsts = re.findall(
                    r"ring_put\([^\n]*?, (True|False), _helion_ring_bytes_", puts
                )
                self.assertEqual(firsts, ["True", "False", "True", "False"])
                assert first is not None
                self.assertIn(f"{first[1]} = tl.constexpr(16384)", code)
                self.assertRegex(
                    producer,
                    r"_helion_ring_step0 = _helion_ring_step0 \+ "
                    r"tl\.cast\(tl\.maximum\(.*\) \* 2, tl\.int32\)",
                )
        wide = torch.empty([5, 2, 128, 64], dtype=torch.bfloat16)
        config = helion.Config(
            **_RING,
            block_sizes=[128, 128, 128],
            range_warp_specializes=[None, True, None, True],
        )
        with (
            gluon_cpu_codegen(),
            self.assertLogs("helion._compiler.triton.gluon_ring", "INFO") as logs,
        ):
            bound = wide_mm_then_paired_attention.bind((x, w, q, wide, wide))
            code = bound.to_triton_code(config)
        self.assertTrue(
            any("packs 1 iteration(s) of 4 step(s) a slot" in m for m in logs.output)
        )
        self.assertNotIn("PACK=", code)
        for buf in (0, 1):
            self.assertEqual(
                len(
                    re.findall(
                        rf"ring_view\(_helion_ring_buf{buf}, [kv]_ring_desc, _helion_ring_S0 \* 2\)",
                        code,
                    )
                ),
                2,
            )
        loop = _bodies(code)["_helion_wide_mm_then_paired_attention_mma"]
        self.assertEqual(loop.split("for offset_5 in")[-1].count("KEEP=True"), 3)

    @skipIfRefEager("checks generated code")
    def test_packed_loop_stand_in_skips(self) -> None:
        """A packed loop's steps where a producer arrives for a group without
        producer (a filled operand's, ``filled_mm_then_paired_attention``):
        that stand-in skip, under the producer's own byte count, stays once a
        group (``_pack_rewrite`` keys it on the group it arrives for), beside
        the producer's own puts."""
        config = helion.Config(
            **{
                **_RING,
                "indexing": ["tensor_descriptor"] * 3
                + ["pointer"]
                + ["tensor_descriptor"] * 8,
            },
            block_sizes=[64] * 6,
            range_warp_specializes=[None, True, None, True, None, True],
            cross_loop_pipeline="dynamic",
        )
        args = (
            torch.empty([128, 512], dtype=torch.bfloat16),
            torch.empty([512, 128], dtype=torch.bfloat16),
            torch.empty([128, 64], dtype=torch.bfloat16),
            torch.empty([128, 64], dtype=torch.bfloat16),
            torch.empty([5, 2, 64, 64], dtype=torch.bfloat16),
            torch.empty([5, 2, 64, 64], dtype=torch.bfloat16),
        )
        with (
            gluon_cpu_codegen(),
            self.assertLogs("helion._compiler.triton.gluon_ring", "INFO") as logs,
        ):
            code = filled_mm_then_paired_attention.bind(args).to_triton_code(config)
        self.assertTrue(any("packs 2 of its 4 steps a slot" in m for m in logs.output))
        producer = _bodies(code)["_helion_filled_mm_then_paired_attention_producer0"]
        loop = producer.split("for offset_8 in")[1].split("_helion_ring_step0 = ")[0]
        self.assertEqual(
            re.findall(r"ring_skip\([^\n]*?(\+ pack_n \* 2(?: \+ 1)?),", loop),
            ["+ pack_n * 2", "+ pack_n * 2 + 1"],
        )
        self.assertEqual(loop.count("ring_put("), 4)

    @skipIfRefEager("checks generated code")
    def test_rotation_refusal(self) -> None:
        """A loop whose body fills a slot of the channels the next step's
        fresh dot would take ahead keeps its issue order (logged): the body
        steps them in the order it keeps."""
        x = torch.empty([64, 64, 512], dtype=torch.bfloat16)
        u = torch.empty([64, 512, 64], dtype=torch.bfloat16)
        w = torch.empty([64, 64], dtype=torch.bfloat16)
        v = torch.empty([64, 512, 64], dtype=torch.bfloat16)
        g = torch.empty([64, 512], dtype=torch.float32)
        with self.assertLogs("helion._compiler.triton.gluon_ring", "INFO") as logs:
            parts = self._partitions(
                gated_state_total,
                (x, u, w, v, g, x, v),
                block_sizes=[64],
                range_warp_specializes=[None, True],
            )
        self.assertIn("carry_claim(", parts["mma"])
        self.assertTrue(
            any("the body steps their channels" in line for line in logs.output)
        )


class TestBodyPipeline(TestCase):
    @skipIfRefEager("checks generated code")
    def test_range_num_stages_beside_tensor_descriptors(self) -> None:
        """A loop's ``range_num_stages`` sets the depth of its body pipeline
        (``pipe_alloc``) in a kernel with tensor-descriptor indexing too: gluon
        builds every descriptor on the host, so the knob is not dropped."""
        x = torch.empty([256, 512], dtype=torch.bfloat16)
        y = torch.empty([512, 256], dtype=torch.bfloat16)
        with gluon_cpu_codegen():
            bound = dot_mm.bind((x, y))
            for stages in (0, 2, 3):
                code = bound.to_triton_code(
                    helion.Config(
                        block_sizes=[128, 128, 64],
                        num_stages=4,
                        num_warps=4,
                        indexing=["pointer", "pointer", "tensor_descriptor"],
                        range_num_stages=[0, stages],
                    )
                )
                depths = re.findall(
                    r"pipe_alloc\(.*, (\d+), (?:True|False), True\)", code
                )
                self.assertEqual(depths, [str(stages or 4)] * 2, msg=f"stages={stages}")


class TestSmallestDot(TestCase):
    @skipIfRefEager("checks generated code")
    def test_operands_with_eight_columns_of_k_are_padded(self) -> None:
        """An MMA takes at least 16 columns of 16-bit numbers."""

        @helion.kernel(static_shapes=True, backend="gluon")
        def product(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
            for i in hl.tile(x.size(0)):
                out[i, :] = hl.dot(x[i, :], y[:, :], out_dtype=torch.float32)

        x, y = torch.empty([128, 8]).half(), torch.empty([8, 32]).half()
        # (Another GPU in this process may take smaller matrices.)
        smallest = patch("helion._compat._min_dot_size", return_value=(1, 1, 16))
        with gluon_cpu_codegen(), smallest:
            bound = product.bind((x, y, torch.empty([128, 32])))
            code = bound.to_triton_code(helion.Config(block_sizes=[64], num_warps=4))
        padded = "tl.reshape(tl.permute(tl.join({0}, tl.zeros_like({0})), {1}), "
        self.assertIn(padded.format("load", [0, 2, 1]) + "[64, 16])", code)
        self.assertIn(padded.format("load_1", [2, 0, 1]) + "[16, ", code)


if __name__ == "__main__":
    unittest.main()
