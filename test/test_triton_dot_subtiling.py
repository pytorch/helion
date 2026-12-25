"""Tests for the target-agnostic Triton dot subtiling pass."""

from __future__ import annotations

import importlib.util
from pathlib import Path
import re
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.backend_registry import get_backend
from helion._compiler.device_function import MEMORY_OP_SLOT_OVERRIDE_META
from helion._compiler.device_ir import codegen_memory_op_fact_pairs
from helion._compiler.device_ir import memory_op_slots
from helion._compiler.triton.state import triton_env_state
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cuda_metadata_trace
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.config_spec import ConfigSpec
from helion.exc import InvalidConfig
import helion.language as hl
from helion.language.matmul_ops import MATMUL_DIM_BLOCK_IDS_META
from helion.language.matmul_ops import MATMUL_FACT_ID_META

if TYPE_CHECKING:
    from helion.runtime.config import EvictionPolicyLiteral
    from helion.runtime.config import IndexingLiteral

pytestmark = pytest.mark.cpu_only

_EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples"


def _load_gdn_fwd_h():
    spec = importlib.util.spec_from_file_location(
        "gdn_fwd_h_dot_subtiling_test", _EXAMPLES_DIR / "gdn_fwd_h.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _ref_gdn_fwd_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Reference GDN recurrence supporting arbitrary (including non-divisible) seqlen."""
    batch, seqlen, nheads, dhead = k.shape
    dstate = u.shape[-1]
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    h = torch.empty(
        batch, nchunks, nheads, dhead, dstate, dtype=k.dtype, device=k.device
    )
    state = torch.zeros(
        batch, nheads, dhead, dstate, dtype=torch.float32, device=k.device
    )
    for ci in range(nchunks):
        h[:, ci] = state.to(k.dtype)
        s0 = ci * chunk_size
        s1 = min(s0 + chunk_size, seqlen)
        w_c = w[:, s0:s1].transpose(1, 2).float()
        u_c = u[:, s0:s1].transpose(1, 2).float()
        k_c = k[:, s0:s1].transpose(1, 2).float()
        g_c = g[:, s0:s1].transpose(1, 2).float()
        g_last = g_c[:, :, -1:]
        bv = (u_c - torch.matmul(w_c, state.to(k.dtype).float())) * torch.exp(
            g_last - g_c
        ).unsqueeze(-1)
        state = state * torch.exp(g_last).unsqueeze(-1) + torch.matmul(
            k_c.transpose(-1, -2), bv.to(k.dtype).float()
        )
    return h


def _subtile_cfg(
    *,
    block_sizes: list[int] | None = None,
    dot_subtile_size: int | None = 32,
    num_warps: int = 16,
    indexing: IndexingLiteral | list[IndexingLiteral] = "tensor_descriptor",
    loop_orders: list[list[int]] | None = None,
    reduction_loops: list[int | None] | None = None,
    load_eviction_policies: list[EvictionPolicyLiteral] | None = None,
) -> helion.Config:
    return helion.Config(
        block_sizes=block_sizes if block_sizes is not None else [128],
        num_warps=num_warps,
        num_stages=1,
        indexing=indexing,
        dot_subtile_size=dot_subtile_size,
        loop_orders=loop_orders,
        reduction_loops=reduction_loops,
        load_eviction_policies=load_eviction_policies,
    )


def _assert_all_rdim_args_used(testcase: TestCase, code: str) -> None:
    sig_match = re.search(r"def _helion_\w+\(([^)]+)\):", code)
    testcase.assertIsNotNone(sig_match)
    assert sig_match is not None
    sig = sig_match.group(1)
    body = code[sig_match.end() :]
    for rdim_name in re.findall(r"_RDIM_SIZE_\d+", sig):
        testcase.assertIn(
            rdim_name,
            body,
            f"Unused {rdim_name} leaked into kernel signature",
        )


# ---------------------------------------------------------------------------
# Test Kernels (module-level so Helion inspect.getsource works cleanly)
# ---------------------------------------------------------------------------


@helion.kernel(static_shapes=True)
def _direct_o1_nostore(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    p, c, k = a.shape
    _, _, v = b.shape
    _, m, _ = w.shape
    k = hl.specialize(k)
    c = hl.specialize(c)
    m = hl.specialize(m)
    y = torch.empty([p, m, v], dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y


@helion.kernel(static_shapes=True)
def _direct_o1_with_store(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    p, c, k = a.shape
    _, _, v = b.shape
    _, m, _ = w.shape
    k = hl.specialize(k)
    c = hl.specialize(c)
    m = hl.specialize(m)
    h = torch.empty([p, k, v], dtype=a.dtype, device=a.device)
    y = torch.empty([p, m, v], dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32).to(a.dtype)
        h[ip, :, tile_v] = s
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s, out_dtype=torch.float32).to(a.dtype)
    return h, y


@helion.kernel(static_shapes=True)
def _direct_o1_store_after_consumer(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct dot pair where ``h`` is stored AFTER the consumer dot."""
    p, c, k = a.shape
    _, _, v = b.shape
    _, m, _ = w.shape
    k = hl.specialize(k)
    c = hl.specialize(c)
    m = hl.specialize(m)
    y = torch.empty([p, m, v], dtype=a.dtype, device=a.device)
    h = torch.empty([p, k, v], dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32).to(a.dtype)
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s, out_dtype=torch.float32).to(a.dtype)
        h[ip, :, tile_v] = s
    return h, y


@helion.kernel(static_shapes=True)
def _direct_o2_mlp(x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor) -> torch.Tensor:
    p, m, c = x.shape
    _, _, k = w1.shape
    _, _, n = w2.shape
    m = hl.specialize(m)
    c = hl.specialize(c)
    k = hl.specialize(k)
    y = torch.empty([p, m, n], dtype=x.dtype, device=x.device)
    bn = hl.register_block_size(n)
    for tile_p, tile_n in hl.tile([p, n], block_size=[1, bn]):
        ip = tile_p.id
        s = hl.dot(x[ip, :, :], w1[ip, :, :], out_dtype=torch.float32)
        y[ip, :, tile_n] = hl.dot(
            torch.relu(s).to(x.dtype), w2[ip, :, tile_n], out_dtype=torch.float32
        ).to(x.dtype)
    return y


@helion.kernel(static_shapes=True)
def _loop_mode_a_final_state(
    k: torch.Tensor, w: torch.Tensor, u: torch.Tensor, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, d = k.shape
    _, _, v = u.shape
    d = hl.specialize(d)
    chunk_size = hl.specialize(chunk_size)
    out_v = torch.empty([b, t, v], dtype=k.dtype, device=k.device)
    final_h = torch.empty([b, d, v], dtype=k.dtype, device=k.device)
    bv = hl.register_block_size(v)
    for tile_b, tile_v in hl.tile([b, v], block_size=[1, bv]):
        ib = tile_b.id
        s = hl.zeros([d, tile_v], dtype=torch.float32)
        for t_i in hl.tile(t, block_size=chunk_size):
            v_cur = u[ib, t_i, tile_v].to(torch.float32) - hl.dot(
                w[ib, t_i, :], s.to(k.dtype), out_dtype=torch.float32
            )
            v_bf = v_cur.to(k.dtype)
            out_v[ib, t_i, tile_v] = v_bf
            s = s * 0.9 + hl.dot(k[ib, t_i, :].T, v_bf, out_dtype=torch.float32)
        final_h[ib, :, tile_v] = s.to(k.dtype)
    return out_v, final_h


@helion.kernel(static_shapes=True)
def _loop_direct_feedback(k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    b, t, d = k.shape
    out = torch.empty([b, d, 64], dtype=torch.float32, device=k.device)
    for tile_b in hl.tile(b, block_size=1):
        ib = tile_b.id
        s = hl.full([d, 64], 1.0, dtype=torch.float32)
        for ti in hl.tile(t, block_size=64):
            p = hl.dot(w[ib, ti, :], s.to(w.dtype), out_dtype=w.dtype)
            s = s * 0.5 + hl.dot(k[ib, ti, :].T, p, out_dtype=torch.float32)
        out[ib, :, :] = s
    return out


@helion.kernel(static_shapes=True)
def _loop_overlapping_stores(
    k: torch.Tensor, w: torch.Tensor, during: torch.Tensor, after: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    b, t, d = k.shape
    for tile_b in hl.tile(b, block_size=1):
        ib = tile_b.id
        s = hl.full([d, 64], 1.0, dtype=torch.float32)
        for ti in hl.tile(t, block_size=64):
            during[ib, 64:192, :] = s + during[ib, :128, :]
            p = hl.dot(w[ib, ti, :], s.to(w.dtype), out_dtype=w.dtype)
            s = s * 0.5 + hl.dot(k[ib, ti, :].T, p, out_dtype=torch.float32)
        after[ib, 64:192, :] = s + after[ib, :128, :]
    return during, after


@helion.kernel(static_shapes=True)
def _loop_readonly_capture_carry(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    scale: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Loop-carried dot pair with a read-only hoisted device capture preceding ``s``."""
    b, t, d = k.shape
    _, _, v = u.shape
    d = hl.specialize(d)
    chunk_size = hl.specialize(chunk_size)
    final_h = torch.empty([b, d, v], dtype=k.dtype, device=k.device)
    bv = hl.register_block_size(v)
    for tile_b, tile_v in hl.tile([b, v], block_size=[1, bv]):
        ib = tile_b.id
        sc = scale[ib, tile_v].to(torch.float32)
        s = hl.zeros([d, tile_v], dtype=torch.float32)
        for t_i in hl.tile(t, block_size=chunk_size):
            v_cur = (
                u[ib, t_i, tile_v].to(torch.float32)
                - hl.dot(w[ib, t_i, :], s.to(k.dtype), out_dtype=torch.float32)
            ) * sc[None, :]
            s = hl.dot(k[ib, t_i, :].T, v_cur.to(k.dtype), acc=s * 0.9)
        final_h[ib, :, tile_v] = s.to(k.dtype)
    return final_h


@helion.kernel(static_shapes=True)
def _loop_o2_carry(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, chunk_size: int
) -> torch.Tensor:
    """Loop-carried Orientation 2 dot pair: state ``s`` has shape ``[M, D]``."""
    b, t, m = x.shape
    _, _, d = w1.shape
    _, _, n = w2.shape
    m = hl.specialize(m)
    d = hl.specialize(d)
    chunk_size = hl.specialize(chunk_size)
    nchunks = (t + chunk_size - 1) // chunk_size
    out = torch.empty([b, nchunks, m, n], dtype=x.dtype, device=x.device)
    bn = hl.register_block_size(n)
    for tile_b, tile_n in hl.tile([b, n], block_size=[1, bn]):
        ib = tile_b.id
        s = hl.zeros([m, d], dtype=torch.float32)
        for t_i in hl.tile(t, block_size=chunk_size):
            y = hl.dot(s.to(x.dtype), w2[ib, :, tile_n], out_dtype=torch.float32)
            out[ib, t_i.id, :, tile_n] = y.to(x.dtype)
            s = hl.dot(x[ib, t_i, :].T, w1[ib, t_i, :], acc=s * 0.85)
    return out


@helion.kernel(static_shapes=True)
def _loop_aliased_h_arg(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    h_out: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Caller-supplied ``h_out`` cannot be assumed non-aliasing -> Mode A."""
    b, t, d = k.shape
    _, _, v = u.shape
    d = hl.specialize(d)
    chunk_size = hl.specialize(chunk_size)
    bv = hl.register_block_size(v)
    for tile_b, tile_v in hl.tile([b, v], block_size=[1, bv]):
        ib = tile_b.id
        s = hl.zeros([d, tile_v], dtype=torch.float32)
        for t_i in hl.tile(t, block_size=chunk_size):
            h_out[ib, t_i.id, :, tile_v] = s.to(k.dtype)
            v_cur = u[ib, t_i, tile_v].to(torch.float32) - hl.dot(
                w[ib, t_i, :], s.to(k.dtype), out_dtype=torch.float32
            )
            s = hl.dot(k[ib, t_i, :].T, v_cur.to(k.dtype), acc=s * 0.9)
    return h_out


@helion.kernel(static_shapes=True)
def _loop_multi_carry_live_second(
    k: torch.Tensor, w: torch.Tensor, u: torch.Tensor, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two-carry loop where the second carry is live post-loop."""
    b, t, d = k.shape
    _, _, v = u.shape
    d = hl.specialize(d)
    chunk_size = hl.specialize(chunk_size)
    nchunks = (t + chunk_size - 1) // chunk_size
    h = torch.empty([b, nchunks, d, v], dtype=k.dtype, device=k.device)
    v_sum_out = torch.empty([b, v], dtype=torch.float32, device=k.device)
    bv = hl.register_block_size(v)
    for tile_b, tile_v in hl.tile([b, v], block_size=[1, bv]):
        ib = tile_b.id
        s = hl.zeros([d, tile_v], dtype=torch.float32)
        v_acc = hl.zeros([tile_v], dtype=torch.float32)
        for t_i in hl.tile(t, block_size=chunk_size):
            h[ib, t_i.id, :, tile_v] = s.to(k.dtype)
            v_cur = u[ib, t_i, tile_v].to(torch.float32) - hl.dot(
                w[ib, t_i, :], s.to(k.dtype), out_dtype=torch.float32
            )
            v_acc = v_acc + v_cur.sum(dim=0)
            s = hl.dot(k[ib, t_i, :].T, v_cur.to(k.dtype), acc=s * 0.9)
        v_sum_out[ib, tile_v] = v_acc
    return h, v_sum_out


@helion.kernel(static_shapes=True)
def _loop_side_use_on_prod_acc(
    k: torch.Tensor, w: torch.Tensor, u: torch.Tensor, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Side-use hanging off ``prod_acc`` (``decayed.sum(0)``) -> decline cleanly."""
    b, t, d = k.shape
    _, _, v = u.shape
    d = hl.specialize(d)
    chunk_size = hl.specialize(chunk_size)
    nchunks = (t + chunk_size - 1) // chunk_size
    h = torch.empty([b, nchunks, d, v], dtype=k.dtype, device=k.device)
    diag = torch.empty([b, nchunks, v], dtype=torch.float32, device=k.device)
    bv = hl.register_block_size(v)
    for tile_b, tile_v in hl.tile([b, v], block_size=[1, bv]):
        ib = tile_b.id
        s = hl.zeros([d, tile_v], dtype=torch.float32)
        for t_i in hl.tile(t, block_size=chunk_size):
            h[ib, t_i.id, :, tile_v] = s.to(k.dtype)
            v_cur = u[ib, t_i, tile_v].to(torch.float32) - hl.dot(
                w[ib, t_i, :], s.to(k.dtype), out_dtype=torch.float32
            )
            decayed = s * 0.9
            diag[ib, t_i.id, tile_v] = decayed.sum(dim=0)
            s = hl.dot(k[ib, t_i, :].T, v_cur.to(k.dtype), acc=decayed)
    return h, diag


@helion.kernel(static_shapes=True)
def _direct_o1_aux_load_across_store(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, buf: torch.Tensor
) -> torch.Tensor:
    """Auxiliary sliceable load in consumer chain crosses an intervening store."""
    p, c, k = a.shape
    _, _, v = b.shape
    _, m, _ = w.shape
    k = hl.specialize(k)
    c = hl.specialize(c)
    m = hl.specialize(m)
    y = torch.empty([p, m, v], dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        aux = buf[ip, :, tile_v].to(torch.float32)
        buf[ip, :, tile_v] = hl.zeros([k, tile_v], dtype=buf.dtype)
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], (s + aux).to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y


@helion.kernel(static_shapes=True)
def _loop_duplicate_ret_carry(
    k: torch.Tensor, w: torch.Tensor, u: torch.Tensor, chunk_size: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two carry slots sharing the exact same ``ret_node`` -> decline cleanly."""
    b, t, d = k.shape
    _, _, v = u.shape
    d = hl.specialize(d)
    chunk_size = hl.specialize(chunk_size)
    nchunks = (t + chunk_size - 1) // chunk_size
    prev_sum = torch.empty([b, nchunks, v], dtype=torch.float32, device=k.device)
    final_h = torch.empty([b, d, v], dtype=k.dtype, device=k.device)
    bv = hl.register_block_size(v)
    for tile_b, tile_v in hl.tile([b, v], block_size=[1, bv]):
        ib = tile_b.id
        s = hl.zeros([d, tile_v], dtype=torch.float32)
        s_dup = hl.zeros([d, tile_v], dtype=torch.float32)
        for t_i in hl.tile(t, block_size=chunk_size):
            prev_sum[ib, t_i.id, tile_v] = s_dup.sum(dim=0)
            v_cur = u[ib, t_i, tile_v].to(torch.float32) - hl.dot(
                w[ib, t_i, :], s.to(k.dtype), out_dtype=torch.float32
            )
            s = hl.dot(k[ib, t_i, :].T, v_cur.to(k.dtype), acc=s * 0.9)
            s_dup = s
        final_h[ib, :, tile_v] = s.to(k.dtype)
    return prev_sum, final_h


@helion.kernel(static_shapes=True)
def _direct_o2_softmax_negative(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    """Reduction along D (softmax) couples D slices -> must NOT be subtiled."""
    p, m, c = x.shape
    _, _, k = w1.shape
    _, _, n = w2.shape
    m = hl.specialize(m)
    c = hl.specialize(c)
    k = hl.specialize(k)
    y = torch.empty([p, m, n], dtype=x.dtype, device=x.device)
    bn = hl.register_block_size(n)
    for tile_p, tile_n in hl.tile([p, n], block_size=[1, bn]):
        ip = tile_p.id
        s = hl.dot(x[ip, :, :], w1[ip, :, :], out_dtype=torch.float32)
        p_mat = torch.softmax(s, dim=-1).to(x.dtype)
        y[ip, :, tile_n] = hl.dot(p_mat, w2[ip, :, tile_n], out_dtype=torch.float32).to(
            x.dtype
        )
    return y


@helion.kernel(static_shapes=False)
def _gdn_dynamic_shapes(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    g: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Dynamic seqlen loop-carried dot pair."""
    batch, seqlen, nheads, dhead = k.shape
    dhead = hl.specialize(dhead)
    chunk_size = hl.specialize(chunk_size)
    dstate = u.shape[-1]
    nchunks = (seqlen + chunk_size - 1) // chunk_size
    h = torch.empty(
        batch, nchunks, nheads, dhead, dstate, dtype=k.dtype, device=k.device
    )
    block_v = hl.register_block_size(dstate)
    for tile_b, tile_h, tile_v in hl.tile(
        [batch, nheads, dstate], block_size=[1, 1, block_v]
    ):
        i_b = tile_b.id
        i_h = tile_h.id
        b_h = hl.zeros([dhead, tile_v], dtype=torch.float32)
        for t_i in hl.tile(seqlen, block_size=chunk_size):
            h[i_b, t_i.id, i_h, :, tile_v] = b_h.to(k.dtype)
            b_v = u[i_b, t_i, i_h, tile_v].to(torch.float32) - hl.dot(
                w[i_b, t_i, i_h, :], b_h.to(k.dtype), out_dtype=torch.float32
            )
            m_t = t_i.index < seqlen
            t_last = min(t_i.end, seqlen) - 1
            b_g_last = g[i_b, t_last, i_h]
            b_g = g[i_b, t_i, i_h]
            b_v = b_v * torch.where(m_t, torch.exp(b_g_last - b_g), 0)[:, None]
            b_h = hl.dot(
                k[i_b, t_i, i_h, :].T,
                b_v.to(k.dtype),
                acc=b_h * torch.exp(b_g_last),
            )
    return h


@helion.kernel
def _direct_o1_low_precision_consumer(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """Direct O1 dot pair where consumer_dot has bf16 out_dtype (acc=None)."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s.to(a.dtype), out_dtype=a.dtype)
    return y


@helion.kernel
def _direct_mixed_acc(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    p, k, d = a.shape
    k = hl.specialize(k)
    d = hl.specialize(d)
    v = b.shape[2]
    y = torch.empty(p, k, v, dtype=torch.float32, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        acc = hl.full([k, tile_v], -4096.0, dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s.to(a.dtype), acc, out_dtype=a.dtype)
    return y


@helion.kernel
def _direct_o1_default_out_dtype(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """Direct O1 dot pair where consumer_dot omits out_dtype (fp16 -> fp16)."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(w[ip, :, :], s.to(a.dtype))
    return y


@helion.kernel
def _loop_carry_feeds_prod_non_acc(
    w: torch.Tensor,
    u: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Loop-carry s_var also feeds producer_dot's non-acc LHS -> must decline."""
    b_dim, seqlen, d = w.shape
    d = hl.specialize(d)
    chunk_size = hl.specialize(chunk_size)
    v = u.shape[2]
    out = torch.empty(b_dim, d, v, dtype=w.dtype, device=w.device)
    bv = hl.register_block_size(v)
    for tile_b, tile_v in hl.tile([b_dim, v], block_size=[1, bv]):
        ib = tile_b.id
        s = hl.zeros([d, tile_v], dtype=torch.float32)
        for t_i in hl.tile(seqlen, block_size=chunk_size):
            s_lo = s.to(w.dtype)
            b_v = u[ib, t_i, tile_v].to(torch.float32) - hl.dot(
                w[ib, t_i, :], s_lo, out_dtype=torch.float32
            )
            b_v_lo = b_v.to(w.dtype)
            rhs = hl.dot(b_v_lo.T, b_v_lo, out_dtype=torch.float32)
            s = hl.dot(s_lo, rhs.to(w.dtype), acc=s * 0.9)
        out[ib, :, tile_v] = s.to(w.dtype)
    return out


@helion.kernel
def _direct_o1_with_3d_dot(
    a: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    p3: torch.Tensor,
    q3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Kernel combining a rewritten 2D dot pair and an untouched 3D hl.dot."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    z = torch.empty(p, 16, 16, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
        z[tile_p, :, :] = hl.dot(
            p3[tile_p, :, :], q3[tile_p, :, :], out_dtype=torch.float32
        ).to(a.dtype)
    return y, z


@helion.kernel
def _direct_o1_host_for_alias(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Host for-loop creates an alias of h -> must NOT pass freshness check."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    h = torch.empty(p, d, v, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for _ in range(1):
        alias = h.view(p, d, v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        h[ip, :, tile_v] = s.to(a.dtype)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y, alias


@helion.kernel
def _direct_o1_kwargs_out_alias(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, out_buf: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.empty(..., **kwargs)`` smuggling ``out=`` -> must reject freshness."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    kw = {"out": out_buf}
    h = torch.empty(p, d, v, dtype=a.dtype, device=a.device, **kw)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        h[ip, :, tile_v] = s.to(a.dtype)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y, h


@helion.kernel
def _loop_nonzero_begin_only_h(
    k: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Non-zero tile begin on orthogonal axis with only H store -> Mode A."""
    seqlen, d = k.shape
    d = hl.specialize(d)
    chunk_size = hl.specialize(chunk_size)
    nchunks = seqlen // chunk_size
    h = torch.zeros(nchunks, d, 192, dtype=k.dtype, device=k.device)
    bv = hl.register_block_size(128)
    for tile_v in hl.tile(64, 192, block_size=bv):
        s = hl.zeros([d, tile_v], dtype=torch.float32)
        for t_i in hl.tile(seqlen, block_size=chunk_size):
            h[t_i.id, :, tile_v] = s.to(k.dtype)
            b_v = u[t_i, tile_v].to(torch.float32) - hl.dot(
                w[t_i, :], s.to(k.dtype), out_dtype=torch.float32
            )
            s = hl.dot(k[t_i, :].T, b_v.to(k.dtype), acc=s * 0.9)
    return h


@helion.kernel
def _direct_o1_with_rollable_reduction(
    a: torch.Tensor, b: torch.Tensor, w: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct O1 dot pair with an unrelated rollable reduction whose
    length matches a candidate subtile width (128)."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    z_out = torch.empty(p, dtype=torch.float32, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        z_out[ip] = z[ip, :].sum()
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y, z_out


@helion.kernel
def _direct_o1_with_stack_store(
    a: torch.Tensor,
    b: torch.Tensor,
    w: torch.Tensor,
    template: torch.Tensor,
    dev_ptrs: torch.Tensor,
) -> torch.Tensor:
    """Direct O1 dot pair with a StackTensor store preceding the final output store."""
    p, k, d = a.shape
    v = b.shape[2]
    k = hl.specialize(k)
    d = hl.specialize(d)
    y = torch.empty(p, k, v, dtype=a.dtype, device=a.device)
    bv = hl.register_block_size(v)
    for tile_p, tile_v in hl.tile([p, v], block_size=[1, bv]):
        ip = tile_p.id
        stack = hl.stacktensor_like(template, dev_ptrs[0])
        stack[ip, tile_v] = 0.0  # pyrefly: ignore [unsupported-operation]
        s = hl.dot(a[ip, :, :].T, b[ip, :, tile_v], out_dtype=torch.float32)
        y[ip, :, tile_v] = hl.dot(
            w[ip, :, :], s.to(a.dtype), out_dtype=torch.float32
        ).to(a.dtype)
    return y


@onlyBackends(["triton"])
@skipIfTileIR("TileIR does not implement dot subtiling")
@skipIfRefEager("inspects Triton DeviceIR and dot pair facts")
class TestTritonDotSubtilingCPU(TestCase):
    """Target-agnostic codegen and ConfigSpec tests (run without a GPU)."""

    def test_target_agnostic_cuda_render_and_search(self):
        with cpu_render_target():
            bk_dir = cpu_bind(
                helion.kernel(_direct_o2_mlp.fn, static_shapes=True),
                (
                    torch.empty(4, 64, 64, dtype=torch.bfloat16),
                    torch.empty(4, 64, 256, dtype=torch.bfloat16),
                    torch.empty(4, 256, 256, dtype=torch.bfloat16),
                ),
            )
            self.assertEqual(bk_dir.env.device.type, "cpu")
            self.assertNotEqual(bk_dir.env.device.type, "xpu")
            facts = triton_env_state(bk_dir.env).dot_pair_facts
            self.assertEqual(len(facts), 1)
            self.assertEqual(facts[0].split_extent, 256)
            self.assertEqual(facts[0].split_axis, 1)

            cgen = ConfigGeneration(bk_dir.config_spec)
            widths = next(
                dim.values
                for dim in bk_dir.config_spec.iter_search_dimensions()
                if dim.name == "dot_subtile_size"
            )
            self.assertEqual(widths, [None, 32, 64, 128])
            default_cfg = bk_dir.config_spec.default_config()
            self.assertIsNone(default_cfg.dot_subtile_size)
            self.assertNotIn("dot_subtile_size", default_cfg.config)
            roundtrip = cgen.unflatten(cgen.flatten(default_cfg))
            self.assertNotIn("dot_subtile_size", roundtrip.config)
            for width in (32, 64, 128):
                split = helion.Config.from_dict(
                    {**default_cfg.config, "dot_subtile_size": width}
                )
                self.assertEqual(
                    cgen.unflatten(cgen.flatten(split)).dot_subtile_size, width
                )

            code_unsplit = bk_dir.to_triton_code(default_cfg)
            self.assertEqual(code_unsplit.count("tl.dot("), 2)
            _assert_all_rdim_args_used(self, code_unsplit)

            code_sub32 = bk_dir.to_triton_code(
                helion.Config(block_sizes=[128], dot_subtile_size=32)
            )
            self.assertEqual(code_sub32.count("tl.dot("), 16)
            _assert_all_rdim_args_used(self, code_sub32)

            # Epilogue pieces share one indexing slot but still consume
            # separate store cache modifiers when the dot pass pins slots.
            assert bk_dir.host_function is not None
            with bk_dir.env, bk_dir.host_function:
                graphs = bk_dir.host_function.device_ir.build_codegen_graphs(
                    helion.Config(
                        block_sizes=[128], dot_subtile_size=32, epilogue_subtile=2
                    )
                )
                ir = bk_dir.host_function.device_ir
                self.assertEqual(
                    codegen_memory_op_fact_pairs(graphs, ir.root_ids),
                    ir.config_memory_op_fact_pairs(default_cfg),
                )
            stores = [
                node.meta[MEMORY_OP_SLOT_OVERRIDE_META][0]
                for info in graphs
                for node in info.graph.nodes
                if "epilogue_subtile_group_id" in node.meta
            ]
            self.assertEqual(
                [(s.indexing_index, s.cache_modifier_index) for s in stores],
                [(3, 0), (3, 1)],
            )

            # Loop-carried Mode A on simulated CUDA target (with read-only capture).
            bk_loop = cpu_bind(
                helion.kernel(_loop_readonly_capture_carry.fn, static_shapes=True),
                (
                    torch.empty(2, 128, 256, dtype=torch.bfloat16),
                    torch.empty(2, 128, 256, dtype=torch.bfloat16),
                    torch.empty(2, 128, 128, dtype=torch.bfloat16),
                    torch.empty(2, 128, dtype=torch.bfloat16),
                    64,
                ),
            )
            self.assertEqual(len(triton_env_state(bk_loop.env).dot_pair_facts), 1)
            code_loop = bk_loop.to_triton_code(
                helion.Config(block_sizes=[64], dot_subtile_size=64)
            )
            self.assertEqual(code_loop.count("tl.dot("), 8)
            self.assertIn("scale", code_loop)
            _assert_all_rdim_args_used(self, code_loop)

    def test_store_plans_and_carry_update_uses(self):
        with cpu_render_target():
            a, b, w = (torch.empty(2, 128, 128, dtype=torch.bfloat16) for _ in range(3))
            cfg = helion.Config(block_sizes=[64], dot_subtile_size=64)
            for kernel, args in (
                (_direct_o1_store_after_consumer, (a, b, w)),
                (_loop_multi_carry_live_second, (a, b, w, 64)),
                (_loop_mode_a_final_state, (a, b, w, 64)),
            ):
                with self.subTest(kernel=kernel.fn.__name__):
                    bound = cpu_bind(helion.kernel(kernel.fn, static_shapes=True), args)
                    code = bound.to_triton_code(cfg)
                    self.assertEqual(code.count("tl.dot("), 4)
                    # Two state pieces and one unsplit output.
                    self.assertEqual(code.count("tl.store("), 3)

            rejected = cpu_bind(
                helion.kernel(_loop_side_use_on_prod_acc.fn, static_shapes=True),
                (a, b, w, 64),
            )
            self.assertFalse(triton_env_state(rejected.env).dot_pair_facts)

    def test_unmatched_dot_rewrite_preserves_prior_annotations(self):
        with cpu_render_target():
            bound = cpu_bind(
                helion.kernel(_direct_o2_mlp.fn, static_shapes=True),
                (
                    torch.empty(4, 64, 64, dtype=torch.bfloat16),
                    torch.empty(4, 64, 256, dtype=torch.bfloat16),
                    torch.empty(4, 256, 256, dtype=torch.bfloat16),
                ),
            )
            assert bound.host_function is not None
            with (
                bound.env,
                bound.host_function,
                patch(
                    "helion._compiler.triton.dot_subtiling._rewrite_direct_dot_pairs",
                    return_value=False,
                ) as rewrite,
            ):
                ir = bound.host_function.device_ir
                for split in (None, 2):
                    graphs = ir.build_codegen_graphs(
                        helion.Config(
                            block_sizes=[128],
                            dot_subtile_size=32,
                            epilogue_subtile=split,
                        )
                    )
                    rewrite.assert_called()
                    rewrite.reset_mock()
                    stores = [
                        node.meta[MEMORY_OP_SLOT_OVERRIDE_META][0].cache_modifier_index
                        for info in graphs
                        for node in info.graph.nodes
                        if "epilogue_subtile_group_id" in node.meta
                    ]
                    self.assertEqual(stores, [0, 1] if split else [])
                    if not split:
                        for info in graphs:
                            for node in info.graph.nodes:
                                self.assertNotIn(
                                    MEMORY_OP_SLOT_OVERRIDE_META, node.meta
                                )

    def test_rolled_config_analyzes_subtiled_graph(self):
        with cpu_render_target():
            bk = cpu_bind(
                helion.kernel(_direct_o1_with_rollable_reduction.fn),
                (
                    *(torch.empty(4, 64, 256, dtype=torch.bfloat16) for _ in range(3)),
                    torch.empty(4, 128),
                ),
            )
            assert bk.host_function is not None
            ir = bk.host_function.device_ir
            indexing: list[IndexingLiteral] = [
                "pointer"
            ] * bk.config_spec.indexing.length
            # Slot 5 is the output store; the reserved rolling graph follows it.
            indexing[5] = "tensor_descriptor"
            baseline = _subtile_cfg(
                indexing=indexing, reduction_loops=[32], dot_subtile_size=None
            )
            split = _subtile_cfg(
                indexing=indexing, reduction_loops=[32], dot_subtile_size=64
            )
            with bk.env:
                original = ir.config_codegen_graphs(baseline)
                expected = codegen_memory_op_fact_pairs(original, ir.root_ids)
                graphs = ir.config_codegen_graphs(split)
                self.assertTrue(
                    any(
                        MEMORY_OP_SLOT_OVERRIDE_META in node.meta
                        for info in graphs
                        for node in info.graph.nodes
                    )
                )
                self.assertEqual(
                    codegen_memory_op_fact_pairs(graphs, ir.root_ids), expected
                )
                self.assertEqual(
                    [slot for _, _, slot in memory_op_slots(graphs, ir.root_ids)],
                    [slot for _, _, slot in memory_op_slots(original, ir.root_ids)],
                )
            self.assertEqual(bk._descriptor_memory_ops(split), frozenset({5}))

    def test_explicit_width_outside_search(self):
        with cpu_render_target():
            bk = cpu_bind(
                helion.kernel(_direct_o2_mlp.fn, static_shapes=True),
                (
                    torch.empty(4, 64, 64, dtype=torch.bfloat16),
                    torch.empty(4, 64, 512, dtype=torch.bfloat16),
                    torch.empty(4, 512, 128, dtype=torch.bfloat16),
                ),
            )
            widths = next(
                dim.values
                for dim in bk.config_spec.iter_search_dimensions()
                if dim.name == "dot_subtile_size"
            )
            self.assertEqual(widths, [None, 64, 128, 256])
            # Sixteen pieces are legal when requested explicitly, but not 32.
            for width, dots in ((32, 32), (16, 2)):
                code = bk.to_triton_code(
                    helion.Config(block_sizes=[128], dot_subtile_size=width)
                )
                self.assertEqual(code.count("tl.dot("), dots)

    def test_cross_loop_access_stays_unsplit(self):
        def pipeline(a: torch.Tensor, b: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            tmp = torch.empty_like(a)
            out = torch.empty_like(b)
            for i in hl.tile(a.size(0), block_size=1):
                tmp[i.id, :, :] = a[i.id, :, :] + 1
            for j in hl.tile(a.size(0), block_size=1):
                s = hl.dot(tmp[j.id, :, :].T, b[j.id, :, :])
                out[j.id, :, :] = hl.dot(w[j.id, :, :], s.to(a.dtype)).to(a.dtype)
            return out

        with cuda_metadata_trace():
            x = torch.empty(4, 64, 256, dtype=torch.bfloat16)
            bk = cpu_bind(
                helion.kernel(pipeline, static_shapes=True),
                (x, torch.empty_like(x), torch.empty_like(x)),
            )
            assert bk.host_function is not None
            graph = bk.host_function.device_ir.tile_dependency_graph
            assert graph is not None and graph.edges
            self.assertFalse(triton_env_state(bk.env).dot_pair_facts)
            self.assertNotIn(
                "dot_subtile_size",
                {dim.name for dim in bk.config_spec.iter_search_dimensions()},
            )

    def test_config_validation_and_backend_gating(self):
        """Validate dot_subtile_size domain checks across devices and backends."""
        triton_backend = get_backend("triton")
        for dev in (torch.device("cuda"), torch.device("xpu"), torch.device("cpu")):
            spec = ConfigSpec(device=dev, backend=triton_backend)
            self.assertTrue(spec.supports_config_key("dot_subtile_size"))
            self.assertNotIn(
                "dot_subtile_size",
                {dim.name for dim in spec.iter_search_dimensions()},
            )
            for bad_val in (0, -32, 8, 24, 48, True, "32"):
                with self.subTest(dev=dev.type, bad_val=bad_val):
                    with self.assertRaises(InvalidConfig):
                        spec.normalize({"dot_subtile_size": bad_val})
                    fixed: dict[str, object] = {"dot_subtile_size": bad_val}
                    spec.normalize(fixed, _fix_invalid=True)
                    self.assertNotIn("dot_subtile_size", fixed)

            raw_false: dict[str, object] = {"dot_subtile_size": False}
            spec.normalize(raw_false)
            self.assertNotIn("dot_subtile_size", raw_false)

            raw_valid: dict[str, object] = {"dot_subtile_size": 32}
            spec.normalize(raw_valid, _fix_invalid=True)
            self.assertEqual(raw_valid["dot_subtile_size"], 32)

        for other_backend in ("gluon", "tileir", "pallas"):
            other_spec = ConfigSpec(
                device=torch.device("cuda"), backend=get_backend(other_backend)
            )
            self.assertFalse(other_spec.supports_config_key("dot_subtile_size"))
            with self.assertRaises(InvalidConfig):
                other_spec.normalize({"dot_subtile_size": 32})


@pytest.mark.cuda
@onlyBackends(["triton"])
@skipIfTileIR("TileIR does not implement dot subtiling")
@skipIfRefEager("inspects Triton DeviceIR and dot pair facts")
@unittest.skipUnless(
    DEVICE.type in ("cuda", "xpu"), "Requires CUDA or XPU device for Triton execution"
)
class TestTritonDotSubtiling(TestCase):
    def test_direct_o1_and_o2_rewrites_and_accuracy(self):
        p = 8
        cfg = _subtile_cfg()

        # Orientation 1: D=256 (bf16), D=128 (fp16), with and without store
        for d, dtype in ((256, torch.bfloat16), (128, torch.float16)):
            with self.subTest(orient="O1", d=d, dtype=dtype):
                torch.manual_seed(0)
                a = torch.randn(p, 64, d, device=DEVICE, dtype=dtype) * 0.05
                b = torch.randn(p, 64, 256, device=DEVICE, dtype=dtype) * 0.05
                w = torch.randn(p, 64, d, device=DEVICE, dtype=dtype) * 0.05
                ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(dtype)
                ref_y = torch.bmm(w.float(), ref_s.float()).to(dtype)

                bk = _direct_o1_nostore.bind((a, b, w))
                facts = triton_env_state(bk.env).dot_pair_facts
                self.assertEqual(len(facts), 1)
                self.assertEqual(facts[0].split_extent, d)
                self.assertEqual(facts[0].split_axis, 0)
                self.assertFalse(facts[0].is_loop_carried)
                y = bk.compile_config(cfg)(a, b, w)
                torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)

                bk_s = _direct_o1_with_store.bind((a, b, w))
                facts_s = triton_env_state(bk_s.env).dot_pair_facts
                self.assertEqual(len(facts_s), 1)
                h_out, y_s = bk_s.compile_config(cfg)(a, b, w)
                torch.testing.assert_close(h_out, ref_s, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(y_s, ref_y, atol=2e-2, rtol=2e-2)

        # Direct O1 where store_node appears AFTER consumer_dot (SSA dominance)
        with self.subTest(orient="O1_store_after_consumer"):
            torch.manual_seed(4)
            a = torch.randn(p, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(p, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(p, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.bfloat16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.bfloat16)
            bk_after = _direct_o1_store_after_consumer.bind((a, b, w))
            facts_after = triton_env_state(bk_after.env).dot_pair_facts
            self.assertEqual(len(facts_after), 1)
            h_after, y_after = bk_after.compile_config(cfg)(a, b, w)
            torch.testing.assert_close(h_after, ref_s, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(y_after, ref_y, atol=2e-2, rtol=2e-2)

        # Orientation 2: MLP-style X @ W1 -> relu -> @ W2 (split_axis=1)
        with self.subTest(orient="O2_mlp"):
            torch.manual_seed(1)
            x = torch.randn(p, 64, 64, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w1 = torch.randn(p, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w2 = torch.randn(p, 256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            ref_y = torch.bmm(
                torch.relu(torch.bmm(x.float(), w1.float())).to(torch.bfloat16).float(),
                w2.float(),
            ).to(torch.bfloat16)

            bk_m = _direct_o2_mlp.bind((x, w1, w2))
            facts_m = triton_env_state(bk_m.env).dot_pair_facts
            self.assertEqual(len(facts_m), 1)
            self.assertEqual(facts_m[0].split_axis, 1)
            self.assertFalse(facts_m[0].is_loop_carried)
            code = bk_m.to_triton_code(cfg)
            self.assertGreaterEqual(code.count("tl.dot("), 16)
            y_m = bk_m.compile_config(cfg)(x, w1, w2)
            torch.testing.assert_close(y_m, ref_y, atol=2e-2, rtol=2e-2)

    def test_loop_carried_mode_a_and_negative_safety(self):
        cfg = _subtile_cfg()

        # Loop-carried Mode A (live post-loop final state store + extra store)
        with self.subTest("mode_a_final_state"):
            torch.manual_seed(2)
            k = torch.randn(2, 256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(2, 256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(2, 256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _loop_mode_a_final_state.bind((k, w, u, 64))
            facts = triton_env_state(bk.env).dot_pair_facts
            self.assertEqual(len(facts), 1)
            self.assertTrue(facts[0].is_loop_carried)
            ov, fh = bk.compile_config(cfg)(k, w, u, 64)

            s_ref = torch.zeros(2, 256, 256, device=DEVICE, dtype=torch.float32)
            ov_ref = torch.empty_like(u)
            for t0 in range(0, 256, 64):
                vr = u[:, t0 : t0 + 64, :].float() - torch.bmm(
                    w[:, t0 : t0 + 64, :].float(), s_ref.to(torch.bfloat16).float()
                )
                vr_bf = vr.to(torch.bfloat16)
                ov_ref[:, t0 : t0 + 64, :] = vr_bf
                s_ref = s_ref * 0.9 + torch.bmm(
                    k[:, t0 : t0 + 64, :].transpose(1, 2).float(), vr_bf.float()
                )
            torch.testing.assert_close(ov, ov_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(
                fh, s_ref.to(torch.bfloat16), atol=2e-2, rtol=2e-2
            )

        # Loop-carried with read-only device capture preceding carry `s`
        with self.subTest("readonly_capture_before_carry"):
            torch.manual_seed(6)
            k = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            scale = torch.rand(2, 256, device=DEVICE, dtype=torch.bfloat16) + 0.5
            bk = _loop_readonly_capture_carry.bind((k, w, u, scale, 64))
            self.assertEqual(len(triton_env_state(bk.env).dot_pair_facts), 1)
            fh = bk.compile_config(cfg)(k, w, u, scale, 64)
            s_ref = torch.zeros(2, 256, 256, device=DEVICE, dtype=torch.float32)
            for t0 in range(0, 192, 64):
                vr = (
                    u[:, t0 : t0 + 64, :].float()
                    - torch.bmm(
                        w[:, t0 : t0 + 64, :].float(), s_ref.to(torch.bfloat16).float()
                    )
                ) * scale.float().unsqueeze(1)
                s_ref = s_ref * 0.9 + torch.bmm(
                    k[:, t0 : t0 + 64, :].transpose(1, 2).float(),
                    vr.to(torch.bfloat16).float(),
                )
            torch.testing.assert_close(
                fh, s_ref.to(torch.bfloat16), atol=2e-2, rtol=2e-2
            )

        # Loop-carried Orientation 2 (split_axis=1, state [M, D])
        with self.subTest("loop_o2_carry"):
            torch.manual_seed(11)
            x = torch.randn(2, 192, 64, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w1 = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w2 = torch.randn(2, 256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _loop_o2_carry.bind((x, w1, w2, 64))
            facts = triton_env_state(bk.env).dot_pair_facts
            self.assertEqual(len(facts), 1)
            self.assertEqual(facts[0].split_axis, 1)
            self.assertTrue(facts[0].is_loop_carried)
            out = bk.compile_config(cfg)(x, w1, w2, 64)
            s_ref = torch.zeros(2, 64, 256, device=DEVICE, dtype=torch.float32)
            out_ref = torch.empty(2, 3, 64, 256, device=DEVICE, dtype=torch.bfloat16)
            for ci, t0 in enumerate(range(0, 192, 64)):
                out_ref[:, ci] = torch.bmm(
                    s_ref.to(torch.bfloat16).float(), w2.float()
                ).to(torch.bfloat16)
                s_ref = s_ref * 0.85 + torch.bmm(
                    x[:, t0 : t0 + 64, :].transpose(1, 2).float(),
                    w1[:, t0 : t0 + 64, :].float(),
                )
            torch.testing.assert_close(out, out_ref, atol=2e-2, rtol=2e-2)

        # Caller-supplied H buffer with loop-carried subtiling
        with self.subTest("aliased_h_arg_mode_a"):
            torch.manual_seed(3)
            k = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            h_out = torch.empty(2, 3, 256, 256, device=DEVICE, dtype=torch.bfloat16)
            bk = _loop_aliased_h_arg.bind((k, w, u, h_out, 64))
            facts = triton_env_state(bk.env).dot_pair_facts
            self.assertEqual(len(facts), 1)
            self.assertTrue(facts[0].is_loop_carried)
            res = bk.compile_config(cfg)(k, w, u, h_out, 64)
            s_ref = torch.zeros(2, 256, 256, device=DEVICE, dtype=torch.float32)
            h_ref = torch.empty_like(h_out)
            for ci, t0 in enumerate(range(0, 192, 64)):
                h_ref[:, ci] = s_ref.to(torch.bfloat16)
                vr = u[:, t0 : t0 + 64, :].float() - torch.bmm(
                    w[:, t0 : t0 + 64, :].float(), s_ref.to(torch.bfloat16).float()
                )
                s_ref = s_ref * 0.9 + torch.bmm(
                    k[:, t0 : t0 + 64, :].transpose(1, 2).float(),
                    vr.to(torch.bfloat16).float(),
                )
            torch.testing.assert_close(res, h_ref, atol=2e-2, rtol=2e-2)

        # Multi-carry loop with a live second carry
        with self.subTest("multi_carry_live_second"):
            torch.manual_seed(12)
            k = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(2, 192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _loop_multi_carry_live_second.bind((k, w, u, 64))
            facts = triton_env_state(bk.env).dot_pair_facts
            self.assertEqual(len(facts), 1)
            self.assertTrue(facts[0].is_loop_carried)
            h_res, vsum_res = bk.compile_config(cfg)(k, w, u, 64)
            s_ref = torch.zeros(2, 256, 256, device=DEVICE, dtype=torch.float32)
            h_ref = torch.empty(2, 3, 256, 256, device=DEVICE, dtype=torch.bfloat16)
            vsum_ref = torch.zeros(2, 256, device=DEVICE, dtype=torch.float32)
            for ci, t0 in enumerate(range(0, 192, 64)):
                h_ref[:, ci] = s_ref.to(torch.bfloat16)
                vr = u[:, t0 : t0 + 64, :].float() - torch.bmm(
                    w[:, t0 : t0 + 64, :].float(), s_ref.to(torch.bfloat16).float()
                )
                vsum_ref = vsum_ref + vr.sum(dim=1)
                s_ref = s_ref * 0.9 + torch.bmm(
                    k[:, t0 : t0 + 64, :].transpose(1, 2).float(),
                    vr.to(torch.bfloat16).float(),
                )
            torch.testing.assert_close(h_res, h_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(vsum_res, vsum_ref, atol=1e-1, rtol=2e-2)

        # Negative cases: side-use on prod_acc, aux load across store, duplicate ret,
        # small D=64, and softmax reduction along D.
        with self.subTest("negative_side_use_on_prod_acc"):
            torch.manual_seed(13)
            k = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _loop_side_use_on_prod_acc.bind((k, w, u, 64))
            self.assertEqual(triton_env_state(bk.env).dot_pair_facts, [])
            h_res, diag_res = bk.compile_config(
                helion.Config(block_sizes=[64], num_warps=8, num_stages=1)
            )(k, w, u, 64)
            s_ref = torch.zeros(2, 256, 256, device=DEVICE, dtype=torch.float32)
            h_ref = torch.empty(2, 2, 256, 256, device=DEVICE, dtype=torch.bfloat16)
            diag_ref = torch.empty(2, 2, 256, device=DEVICE, dtype=torch.float32)
            for ci, t0 in enumerate(range(0, 128, 64)):
                h_ref[:, ci] = s_ref.to(torch.bfloat16)
                vr = u[:, t0 : t0 + 64, :].float() - torch.bmm(
                    w[:, t0 : t0 + 64, :].float(), s_ref.to(torch.bfloat16).float()
                )
                decayed = s_ref * 0.9
                diag_ref[:, ci] = decayed.sum(dim=1)
                s_ref = decayed + torch.bmm(
                    k[:, t0 : t0 + 64, :].transpose(1, 2).float(),
                    vr.to(torch.bfloat16).float(),
                )
            torch.testing.assert_close(h_res, h_ref, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(diag_res, diag_ref, atol=1e-1, rtol=2e-2)

        with self.subTest("negative_aux_load_across_store"):
            torch.manual_seed(14)
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            buf_orig = torch.full(
                (4, 256, 256), 0.25, device=DEVICE, dtype=torch.bfloat16
            )
            buf = buf_orig.clone()
            bk = _direct_o1_aux_load_across_store.bind((a, b, w, buf))
            self.assertEqual(triton_env_state(bk.env).dot_pair_facts, [])
            y = bk.compile_config(
                helion.Config(block_sizes=[64], num_warps=8, num_stages=1)
            )(a, b, w, buf)
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()) + buf_orig.float()
            ref_y = torch.bmm(w.float(), ref_s.to(torch.bfloat16).float()).to(
                torch.bfloat16
            )
            torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)
            self.assertEqual(buf.abs().max().item(), 0.0)

        with self.subTest("negative_duplicate_ret_carry"):
            torch.manual_seed(15)
            k = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _loop_duplicate_ret_carry.bind((k, w, u, 64))
            self.assertEqual(triton_env_state(bk.env).dot_pair_facts, [])

        with self.subTest("negative_small_d64"):
            a = torch.randn(4, 64, 64, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 64, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _direct_o1_nostore.bind((a, b, w))
            self.assertEqual(triton_env_state(bk.env).dot_pair_facts, [])

        with self.subTest("negative_softmax_reduction"):
            x = torch.randn(4, 64, 64, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w1 = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w2 = torch.randn(4, 256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _direct_o2_softmax_negative.bind((x, w1, w2))
            self.assertEqual(triton_env_state(bk.env).dot_pair_facts, [])
            self.assertNotIn(
                "dot_subtile_size",
                {dim.name for dim in bk.config_spec.iter_search_dimensions()},
            )

    def test_unmodified_gdn_fwd_h_and_edges(self):
        mod = _load_gdn_fwd_h()
        cfg = _subtile_cfg(loop_orders=[[2, 1, 0]])
        for label, seqlen, dhead, dtype in (
            ("divisible_k256_bf16", 256, 256, torch.bfloat16),
            ("divisible_k128_fp16", 192, 128, torch.float16),
            ("single_token_seq1", 1, 256, torch.bfloat16),
            ("single_chunk_seq64", 64, 256, torch.bfloat16),
            ("non_divisible_seq200", 200, 256, torch.bfloat16),
            ("tail_one_seq65", 65, 256, torch.bfloat16),
        ):
            with self.subTest(label=label):
                torch.manual_seed(7)
                k = torch.randn(2, seqlen, 2, dhead, device=DEVICE, dtype=dtype) * 0.05
                w = torch.randn(2, seqlen, 2, dhead, device=DEVICE, dtype=dtype) * 0.05
                u = torch.randn(2, seqlen, 2, 256, device=DEVICE, dtype=dtype) * 0.05
                g = -torch.rand(2, seqlen, 2, device=DEVICE, dtype=torch.float32) * 0.5
                bk = mod.helion_gdn_fwd_h.bind((k, w, u, g, 64))
                facts = triton_env_state(bk.env).dot_pair_facts
                self.assertEqual(len(facts), 1)
                self.assertEqual(facts[0].split_extent, dhead)
                self.assertTrue(facts[0].is_loop_carried)
                code = bk.to_triton_code(cfg)
                self.assertNotIn("tl.debug_barrier()", code)
                out = bk.compile_config(cfg)(k, w, u, g, 64)
                ref = _ref_gdn_fwd_h(k, w, u, g, 64)
                torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        with self.subTest("dynamic_shapes_mode_a"):
            torch.manual_seed(9)
            k = torch.randn(2, 200, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(2, 200, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(2, 200, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            g = -torch.rand(2, 200, 2, device=DEVICE, dtype=torch.float32) * 0.5
            bk = _gdn_dynamic_shapes.bind((k, w, u, g, 64))
            facts = triton_env_state(bk.env).dot_pair_facts
            self.assertEqual(len(facts), 1)
            self.assertTrue(facts[0].is_loop_carried)
            compiled = bk.compile_config(cfg)
            out = compiled(k, w, u, g, 64)
            ref = _ref_gdn_fwd_h(k, w, u, g, 64)
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
            k2 = torch.randn(2, 320, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w2 = torch.randn(2, 320, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u2 = torch.randn(2, 320, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            g2 = -torch.rand(2, 320, 2, device=DEVICE, dtype=torch.float32) * 0.5
            out2 = compiled(k2, w2, u2, g2, 64)
            ref2 = _ref_gdn_fwd_h(k2, w2, u2, g2, 64)
            torch.testing.assert_close(out2, ref2, atol=2e-2, rtol=2e-2)

    def test_loop_direct_feedback(self):
        k = torch.full((1, 128, 128), 1 / 64, device=DEVICE, dtype=torch.float16)
        w = torch.full_like(k, 1 / 128)
        bk = _loop_direct_feedback.bind((k, w))
        self.assertTrue(triton_env_state(bk.env).dot_pair_facts)
        cfg = _subtile_cfg(block_sizes=[], indexing="pointer", num_warps=4)
        out = bk.compile_config(cfg)(k, w)
        # Each iteration adds the old state to half of itself.
        torch.testing.assert_close(out, torch.full_like(out, 2.25))

    def test_loop_overlapping_stores(self):
        k = torch.full((1, 64, 128), 1 / 64, device=DEVICE, dtype=torch.float16)
        w = torch.full_like(k, 1 / 128)
        buf = torch.zeros((1, 192, 64), device=DEVICE)
        args = (k, w, buf, torch.zeros_like(buf))
        bound = _loop_overlapping_stores.bind(args)
        self.assertTrue(triton_env_state(bound.env).dot_pair_facts)
        cfg = _subtile_cfg(
            block_sizes=[], indexing="pointer", num_warps=4, dot_subtile_size=64
        )
        during, after = bound.compile_config(cfg)(*args)
        # The second piece reads rows 64:128 before the first overwrites them.
        for result, expected in ((during, 1.0), (after, 1.5)):
            torch.testing.assert_close(
                result[:, 64:], torch.full_like(result[:, 64:], expected)
            )

    def test_consumer_rounds_before_accumulation(self):
        a = torch.ones((1, 64, 128), device=DEVICE, dtype=torch.float16)
        b = torch.full_like(a, 1 / 64)
        w = torch.full_like(a, 32)
        w[:, :, 0] = 33
        bk = _direct_mixed_acc.bind((a, b, w))
        out = bk.compile_config(_subtile_cfg(indexing="pointer"))(a, b, w)
        # The fp16 product rounds 4097 to 4096 before adding -4096 in fp32.
        torch.testing.assert_close(out, torch.zeros_like(out))
        self.assertFalse(triton_env_state(bk.env).dot_pair_facts)

    def test_consumer_low_precision_out_dtype_and_safety_guards(self):
        cfg = _subtile_cfg()

        with self.subTest("direct_o1_bf16_out_dtype"):
            torch.manual_seed(21)
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _direct_o1_low_precision_consumer.bind((a, b, w))
            self.assertEqual(len(triton_env_state(bk.env).dot_pair_facts), 1)
            y = bk.compile_config(cfg)(a, b, w)
            self.assertEqual(y.dtype, torch.bfloat16)
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.bfloat16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.bfloat16)
            torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)

        with self.subTest("direct_o1_default_fp16_out_dtype"):
            torch.manual_seed(22)
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.float16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.float16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.float16) * 0.05
            bk = _direct_o1_default_out_dtype.bind((a, b, w))
            self.assertEqual(len(triton_env_state(bk.env).dot_pair_facts), 1)
            y = bk.compile_config(cfg)(a, b, w)
            self.assertEqual(y.dtype, torch.float16)
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.float16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.float16)
            torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)

        with self.subTest("loop_carry_feeds_prod_non_acc"):
            torch.manual_seed(23)
            w = torch.randn(2, 128, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(2, 128, 64, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _loop_carry_feeds_prod_non_acc.bind((w, u, 64))
            self.assertEqual(triton_env_state(bk.env).dot_pair_facts, [])

        with self.subTest("matmul_facts_preserves_3d_dot"):
            torch.manual_seed(24)
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            p3 = torch.randn(4, 16, 16, device=DEVICE, dtype=torch.bfloat16) * 0.05
            q3 = torch.randn(4, 16, 16, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _direct_o1_with_3d_dot.bind((a, b, w, p3, q3))
            self.assertEqual(len(triton_env_state(bk.env).dot_pair_facts), 1)
            assert bk.host_function is not None
            seen_ids: set[int] = set()
            saw_3d = False
            for ginfo in bk.host_function.device_ir.graphs:
                for node in ginfo.graph.nodes:
                    if MATMUL_FACT_ID_META in node.meta:
                        fid = node.meta[MATMUL_FACT_ID_META]
                        seen_ids.add(fid)
                        fact = bk.config_spec.matmul_facts[fid]
                        out_ndim = max(fact.lhs_ndim, fact.rhs_ndim)
                        dim_bids = node.meta[MATMUL_DIM_BLOCK_IDS_META]
                        self.assertEqual(len(dim_bids), out_ndim)
                        if out_ndim == 3:
                            saw_3d = True
            self.assertTrue(saw_3d)
            self.assertEqual(seen_ids, set(range(len(bk.config_spec.matmul_facts))))
            y, z = bk.compile_config(cfg)(a, b, w, p3, q3)
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.bfloat16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.bfloat16)
            ref_z = torch.bmm(p3.float(), q3.float()).to(torch.bfloat16)
            torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)
            torch.testing.assert_close(z, ref_z, atol=2e-2, rtol=2e-2)

        with self.subTest("negative_host_for_alias_and_kwargs_out"):
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk_for = _direct_o1_host_for_alias.bind((a, b, w))
            self.assertEqual(triton_env_state(bk_for.env).dot_pair_facts, [])
            out_buf = torch.empty(4, 256, 256, device=DEVICE, dtype=torch.bfloat16)
            bk_kw = _direct_o1_kwargs_out_alias.bind((a, b, w, out_buf))
            self.assertEqual(triton_env_state(bk_kw.env).dot_pair_facts, [])

        with self.subTest("nonzero_begin_orth_mode_a"):
            torch.manual_seed(25)
            k = torch.randn(192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(192, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(192, 192, device=DEVICE, dtype=torch.bfloat16) * 0.05
            bk = _loop_nonzero_begin_only_h.bind((k, w, u, 64))
            facts = triton_env_state(bk.env).dot_pair_facts
            self.assertEqual(len(facts), 1)
            self.assertTrue(facts[0].is_loop_carried)
            out_h = bk.compile_config(cfg)(k, w, u, 64)
            s_ref = torch.zeros(256, 128, device=DEVICE, dtype=torch.float32)
            h_ref = torch.zeros(3, 256, 192, device=DEVICE, dtype=torch.bfloat16)
            for ci, t0 in enumerate(range(0, 192, 64)):
                h_ref[ci, :, 64:192] = s_ref.to(torch.bfloat16)
                b_v = u[t0 : t0 + 64, 64:192].float() - (
                    w[t0 : t0 + 64, :].float() @ s_ref.to(torch.bfloat16).float()
                )
                s_ref = s_ref * 0.9 + (
                    k[t0 : t0 + 64, :].T.float() @ b_v.to(torch.bfloat16).float()
                )
            torch.testing.assert_close(out_h, h_ref, atol=2e-2, rtol=2e-2)

    def test_subtile_sizes_preserve_memory_op_slots(self):
        """Changing dot_subtile_size preserves indexing and eviction slots."""
        with self.subTest("direct_o2_multi_granularity_and_noop"):
            torch.manual_seed(31)
            x = torch.randn(4, 64, 64, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w1 = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w2 = torch.randn(4, 256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            ref_y = torch.bmm(
                torch.relu(torch.bmm(x.float(), w1.float())).to(torch.bfloat16).float(),
                w2.float(),
            ).to(torch.bfloat16)
            bk = _direct_o2_mlp.bind((x, w1, w2))
            for subtile, expected_dots in (
                (64, 8),
                (None, 2),
                (256, 2),
                (128, 4),
                (32, 16),
                (16, 32),
            ):
                cfg = _subtile_cfg(dot_subtile_size=subtile)
                code = bk.to_triton_code(cfg)
                self.assertEqual(code.count("tl.dot("), expected_dots)
                _assert_all_rdim_args_used(self, code)
                if subtile in (None, 32, 64, 128):
                    y = bk.compile_config(cfg)(x, w1, w2)
                    torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)

        with self.subTest("per_op_list_slots"):
            mod = _load_gdn_fwd_h()
            torch.manual_seed(34)
            k = torch.randn(2, 128, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(2, 128, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            u = torch.randn(2, 128, 2, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            g = -torch.rand(2, 128, 2, device=DEVICE, dtype=torch.float32) * 0.5
            ref = _ref_gdn_fwd_h(k, w, u, g, 64)
            bk = mod.helion_gdn_fwd_h.bind((k, w, u, g, 64))

            n_idx = bk.config_spec.indexing.length
            n_evict = bk.config_spec.load_eviction_policies.length
            idx_list: list[IndexingLiteral] = [
                "pointer" if i % 2 == 0 else "tensor_descriptor" for i in range(n_idx)
            ]
            evict_list: list[EvictionPolicyLiteral] = ["" for _ in range(n_evict)]
            for subtile, expected_dots in ((None, 2), (64, 8), (32, 16)):
                # Keep the unsplit state within the shared memory of SM89.
                per_op_cfg = _subtile_cfg(
                    block_sizes=[64],
                    dot_subtile_size=subtile,
                    indexing=idx_list,
                    loop_orders=[[2, 1, 0]],
                    load_eviction_policies=evict_list,
                )
                code = bk.to_triton_code(per_op_cfg)
                self.assertEqual(code.count("tl.dot("), expected_dots)
                out = bk.compile_config(per_op_cfg)(k, w, u, g, 64)
                torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)

        with self.subTest("rollable_reduction_and_stack_store_isolation"):
            torch.manual_seed(41)
            a = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            b = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            w = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
            z = torch.randn(4, 128, device=DEVICE, dtype=torch.float32)
            bk_red = _direct_o1_with_rollable_reduction.bind((a, b, w, z))
            # Reachable-graph traversal must register exactly 1 dot pair candidate
            # (ignoring ReductionLoopGraphInfo bookkeeping copies).
            self.assertEqual(len(triton_env_state(bk_red.env).dot_pair_facts), 1)
            ref_s = torch.bmm(a.transpose(1, 2).float(), b.float()).to(torch.bfloat16)
            ref_y = torch.bmm(w.float(), ref_s.float()).to(torch.bfloat16)
            ref_z = z.sum(dim=-1)
            n_idx = bk_red.config_spec.indexing.length
            per_op_idx: list[IndexingLiteral] = ["pointer"] * (n_idx - 1)
            per_op_idx.append("tensor_descriptor")
            assert bk_red.host_function is not None
            pairs_by_subtile: dict[int | None, list[object]] = {}
            for subtile in (None, 32, 128):
                cfg_red = _subtile_cfg(
                    dot_subtile_size=subtile,
                    indexing=per_op_idx,
                    reduction_loops=[32],
                )
                with bk_red.env:
                    pairs_by_subtile[subtile] = list(
                        bk_red.host_function.device_ir.config_memory_op_fact_pairs(
                            cfg_red
                        )
                    )
                y, z_out = bk_red.compile_config(cfg_red)(a, b, w, z)
                torch.testing.assert_close(y, ref_y, atol=2e-2, rtol=2e-2)
                torch.testing.assert_close(z_out, ref_z, atol=1e-3, rtol=1e-3)
            self.assertEqual(pairs_by_subtile[32], pairs_by_subtile[None])
            self.assertEqual(pairs_by_subtile[128], pairs_by_subtile[None])

            buf = torch.ones(4, 256, device=DEVICE, dtype=torch.float32)
            dev_ptrs = torch.tensor([buf.data_ptr()], dtype=torch.uint64, device=DEVICE)
            bk_stack = _direct_o1_with_stack_store.bind((a, b, w, buf, dev_ptrs))
            n_sidx = bk_stack.config_spec.indexing.length
            s_idx_list: list[IndexingLiteral] = ["pointer"] * (n_sidx - 1)
            s_idx_list.append("tensor_descriptor")
            cfg_stack = _subtile_cfg(dot_subtile_size=32, indexing=s_idx_list)
            y_st = bk_stack.compile_config(cfg_stack)(a, b, w, buf, dev_ptrs)
            torch.testing.assert_close(y_st, ref_y, atol=2e-2, rtol=2e-2)
            self.assertEqual(buf.abs().max().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
