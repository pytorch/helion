"""Real CUDA coverage for independent GEMM roots of a kernel.

Independent roots (no ``hl.barrier()``, every cross-root access pair
involving a write either on distinct storage or on provably disjoint static
slices of one storage) launch once per root and match the fp32 torch reference.  A
GEMM that reads another's output without ``hl.barrier()`` is no independent
root: it keeps the persistent schedules its implicit dependency stage needs.

``tcgen05_merge_roots`` runs the per-root two-CTA persistent launches as ONE
persistent launch over their concatenated tiles (``merged_roots``).  Each
root runs the same tiles, K order and epilogue arithmetic in either form, so
the merged outputs match the per-root launches bitwise and the reference
within bf16 rounding.  Covered: roots that differ in N (unequal tile counts
per root), a shape whose roots each fit one wave on their own (the merged
CTAs walk tiles of several roots), a partial last M tile, roots narrower
than the merged tile, a bias row per root in the merged epilogue (also on
partial M and N tiles of padded-row outputs), batched roots (the batch an
index, or helion.inductor's rank-3 tiles), and a linear layer's backward,
whose two roots read their operands in different major modes.  A skinny M
computed transposed (rank-3 tiles of 128 x 16), and rank-3 A tiles against
a weight every batch entry shares, launch per root on tcgen05 and match the
reference.

An attention backward's dP and dV, batched roots of different major modes
over transposed host views, merge as well, and so do roots reading host
aliases of the arguments.  Roots of different K on the CLC region schedule
(``persistent_clc``), merged and per root, match the static sweep bitwise.
Roots reading a per-row bias through a stride-0 host view
(``b.unsqueeze(1).expand(n, m)``) launch per root only (no merge is offered
for that epilogue) and match the reference.  Roots writing provably disjoint
row or column slices of one freshly allocated output (with optional chained
``permute().reshape()`` input views), and sequential K-parts reading host-sliced
weights, also match the reference.
"""

from __future__ import annotations

import math
import os
import re
from unittest import mock

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_materialized import (
    CuteMaterializedMmaHeuristic,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
from helion._testing import DEVICE
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfNotCUDA
from helion._testing.cute_codegen import stage_sources
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _three_projections(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y0 = torch.empty([m, w0.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, w1.size(0)], dtype=x.dtype, device=x.device)
    y2 = torch.empty([m, w2.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc.to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w2.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w2[tile_n, tile_k].T)
        y2[tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1, y2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_biased_projections(
    x: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y0 = torch.empty([m, w0.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, w1.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = (acc + b0[tile_n].to(torch.float32)).to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = (acc + b1[tile_n].to(torch.float32)).to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_batched_projections(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    b, m, k = x.size()
    y0 = torch.empty([b, m, w0.size(2)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([b, m, w1.size(2)], dtype=x.dtype, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile(
        [b, m, w0.size(2)], block_size=[1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, x[tile_b.begin, tile_m, tile_k], w0[tile_b.begin, tile_k, tile_n]
            )
        y0[tile_b.begin, tile_m, tile_n] = acc.to(x.dtype)
    for tile_b, tile_m, tile_n in hl.tile(
        [b, m, w1.size(2)], block_size=[1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, x[tile_b.begin, tile_m, tile_k], w1[tile_b.begin, tile_k, tile_n]
            )
        y1[tile_b.begin, tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_rank3_batched_projections(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # helion.inductor's form of torch.bmm: rank-3 tiles and baddbmm
    b, m, k = x.size()
    y0 = torch.empty([b, m, w0.size(2)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([b, m, w1.size(2)], dtype=x.dtype, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, w0.size(2)]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, x[tile_b, tile_m, tile_k], w0[tile_b, tile_k, tile_n]
            )
        y0[tile_b, tile_m, tile_n] = acc.to(x.dtype)
    for tile_b, tile_m, tile_n in hl.tile([b, m, w1.size(2)]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, x[tile_b, tile_m, tile_k], w1[tile_b, tile_k, tile_n]
            )
        y1[tile_b, tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_transposed_rank3_projections(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # a skinny M computed transposed per batch entry, y^T = w^T x^T
    b, m, k = x.size()
    y0 = torch.empty([b, m, w0.size(2)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([b, m, w1.size(2)], dtype=x.dtype, device=x.device)
    xt = x.transpose(1, 2)
    w0t = w0.transpose(1, 2)
    w1t = w1.transpose(1, 2)
    y0t = y0.transpose(1, 2)
    y1t = y1.transpose(1, 2)
    for tile_b, tile_n, tile_m in hl.tile([b, w0.size(2), m]):
        acc = hl.zeros([tile_b, tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, w0t[tile_b, tile_n, tile_k], xt[tile_b, tile_k, tile_m]
            )
        y0t[tile_b, tile_n, tile_m] = acc.to(x.dtype)
    for tile_b, tile_n, tile_m in hl.tile([b, w1.size(2), m]):
        acc = hl.zeros([tile_b, tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, w1t[tile_b, tile_n, tile_k], xt[tile_b, tile_k, tile_m]
            )
        y1t[tile_b, tile_n, tile_m] = acc.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_shared_weight_rank3_projections(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # rank-3 A tiles against one weight matrix per root
    b, m, k = x.size()
    y0 = torch.empty([b, m, w0.size(1)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([b, m, w1.size(1)], dtype=x.dtype, device=x.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, w0.size(1)]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_b, tile_m, tile_k], w0[tile_k, tile_n], acc=acc)
        y0[tile_b, tile_m, tile_n] = acc.to(x.dtype)
    for tile_b, tile_m, tile_n in hl.tile([b, m, w1.size(1)]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_b, tile_m, tile_k], w1[tile_k, tile_n], acc=acc)
        y1[tile_b, tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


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
def _attention_dp_dv(
    do: torch.Tensor, v: torch.Tensor, p: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    b, s, d = do.size()
    vt = v.transpose(1, 2)
    pt = p.transpose(1, 2)
    dp = torch.empty([b, s, s], dtype=do.dtype, device=do.device)
    dv = torch.empty([b, s, d], dtype=do.dtype, device=do.device)
    for tile_b, tile_q, tile_k in hl.tile([b, s, s], block_size=[1, None, None]):
        acc = hl.zeros([tile_q, tile_k], dtype=torch.float32)
        for tile_d in hl.tile(d):
            acc = torch.addmm(
                acc, do[tile_b.begin, tile_q, tile_d], vt[tile_b.begin, tile_d, tile_k]
            )
        dp[tile_b.begin, tile_q, tile_k] = acc.to(do.dtype)
    for tile_b, tile_s, tile_e in hl.tile([b, s, d], block_size=[1, None, None]):
        acc = hl.zeros([tile_s, tile_e], dtype=torch.float32)
        for tile_r in hl.tile(s):
            acc = torch.addmm(
                acc, pt[tile_b.begin, tile_s, tile_r], do[tile_b.begin, tile_r, tile_e]
            )
        dv[tile_b.begin, tile_s, tile_e] = acc.to(do.dtype)
    return dp, dv


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_biased_projections_padded(
    x: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    n0, n1 = w0.size(0), w1.size(0)
    # outputs on 16-byte aligned rows: TMA-legal for any width
    y0 = torch.empty_strided(
        [m, n0], [(n0 + 7) // 8 * 8, 1], dtype=x.dtype, device=x.device
    )
    y1 = torch.empty_strided(
        [m, n1], [(n1 + 7) // 8 * 8, 1], dtype=x.dtype, device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n0]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = (acc + b0[tile_n].to(torch.float32)).to(x.dtype)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = (acc + b1[tile_n].to(torch.float32)).to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_aliased_projections(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    # host names bound to the arguments, as helion.inductor binds a
    # reinterpreted argument
    w0a = w0
    w1a = w1
    y0 = torch.empty([m, w0.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, w1.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0a[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc.to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1a[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_column_biased_projections(
    x: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # the transposed frame: each bias a column vector, read through a
    # stride-0 host view
    m, k = x.size()
    n0 = w0.size(0)
    n1 = w1.size(0)
    b0c = b0.unsqueeze(1).expand(n0, m)
    b1c = b1.unsqueeze(1).expand(n1, m)
    y0 = torch.empty([n0, m], dtype=x.dtype, device=x.device)
    y1 = torch.empty([n1, m], dtype=x.dtype, device=x.device)
    for tile_n, tile_m in hl.tile([n0, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w0[tile_n, tile_k], x[tile_m, tile_k].T)
        y0[tile_n, tile_m] = (acc + b0c[tile_n, tile_m].to(torch.float32)).to(x.dtype)
    for tile_n, tile_m in hl.tile([n1, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, w1[tile_n, tile_k], x[tile_m, tile_k].T)
        y1[tile_n, tile_m] = (acc + b1c[tile_n, tile_m].to(torch.float32)).to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_independent_projections(
    x0: torch.Tensor, w0: torch.Tensor, x1: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m0, k0 = x0.size()
    m1, k1 = x1.size()
    y0 = torch.empty([m0, w0.size(0)], dtype=x0.dtype, device=x0.device)
    y1 = torch.empty([m1, w1.size(0)], dtype=x1.dtype, device=x1.device)
    for tile_m, tile_n in hl.tile([m0, w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k0):
            acc = torch.addmm(acc, x0[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc.to(x0.dtype)
    for tile_m, tile_n in hl.tile([m1, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k1):
            acc = torch.addmm(acc, x1[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(x1.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _projection_chain(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y0 = torch.empty([m, w0.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, w1.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc.to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(w0.size(0)):
            acc = torch.addmm(acc, y0[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_independent_roots_launch_per_root() -> None:
    generator = torch.Generator().manual_seed(2025)
    m, k = 1024, 512
    x = torch.randn((m, k), generator=generator) / k**0.5
    ws = [torch.randn((n, k), generator=generator) for n in (1024, 512, 256)]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, *ws))
    bound = _three_projections._bind_isolated(args)
    config = bound.config_spec.default_config()
    assert "_helion_cute_launches = 3" in bound.to_code(config)
    outs = bound.compile_config(config, allow_print=False)(*args)
    for actual, w in zip(outs, args[1:], strict=True):
        reference = args[0].float() @ w.float().T
        torch.testing.assert_close(actual.float(), reference, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_dependent_roots_keep_their_schedule() -> None:
    # The second GEMM reads the first's output without hl.barrier(): an
    # implicit dependency stage installed after the search surface, not two
    # independent roots, so the persistent schedules it needs stay.
    generator = torch.Generator().manual_seed(2032)
    x = torch.randn((256, 256), generator=generator)
    w0 = torch.randn((256, 256), generator=generator) / 16
    w1 = torch.randn((256, 256), generator=generator) / 16
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, w0, w1))
    bound = _projection_chain._bind_isolated(args)
    assert bound.config_spec.allowed_pid_types
    assert not bound.config_spec._cute_tcgen05_config.region_pid_type_search_enabled
    y0, y1 = bound.compile_config(bound.config_spec.default_config())(*args)
    x32, w032, w132 = (t.float() for t in args)
    torch.testing.assert_close(y0.float(), x32 @ w032.T, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(y1.float(), y0.float() @ w132.T, atol=2e-2, rtol=2e-2)


def _merged_and_per_root(
    bound: helion.runtime.kernel.BoundKernel,  # type: ignore[name-defined]
) -> tuple[helion.Config, helion.Config]:
    with bound.env:
        seeds = CuteMaterializedMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    merged = next(
        seed for seed in seeds if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY)
    )
    per_root = helion.Config.from_dict(
        {**merged.config, TCGEN05_MERGE_ROOTS_CONFIG_KEY: False}
    )
    return merged, per_root


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_bias_rows_match_per_root_launches() -> None:
    generator = torch.Generator().manual_seed(2027)
    m, k = 1024, 512
    x = torch.randn((m, k), generator=generator) / k**0.5
    tensors = [x]
    for n in (1024, 512):
        tensors += [
            torch.randn((n, k), generator=generator),
            torch.randn(n, generator=generator),
        ]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in tensors)
    bound = _two_biased_projections._bind_isolated(args)
    merged, per_root = _merged_and_per_root(bound)
    assert merged.config["tcgen05_aux_load_placement"] == "pre_acc_wait"
    merged_out = bound.compile_config(merged, allow_print=False)(*args)
    per_root_out = bound.compile_config(per_root, allow_print=False)(*args)
    torch.cuda.synchronize()
    for i, (actual, expected) in enumerate(zip(merged_out, per_root_out, strict=True)):
        assert torch.equal(actual, expected)
        w, b = args[1 + 2 * i], args[2 + 2 * i]
        reference = args[0].float() @ w.float().T + b.float()
        torch.testing.assert_close(actual.float(), reference, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize(
    ("m", "k", "ns"),
    [
        (1024, 512, (1024, 512, 256)),
        (256, 1024, (256, 512, 256)),
        (1000, 512, (1024, 512, 256)),
        (1024, 512, (80, 16, 48)),
    ],
    ids=["several_waves", "one_wave_per_root", "partial_m_tile", "narrow_roots"],
)
def test_merged_roots_match_per_root_launches(
    m: int, k: int, ns: tuple[int, int, int]
) -> None:
    generator = torch.Generator().manual_seed(2026)
    x = torch.randn((m, k), generator=generator) / k**0.5
    ws = [torch.randn((n, k), generator=generator) for n in ns]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, *ws))
    bound = _three_projections._bind_isolated(args)
    merged, per_root = _merged_and_per_root(bound)
    merged_fn = bound.compile_config(merged, allow_print=False)
    per_root_fn = bound.compile_config(per_root, allow_print=False)
    merged_out = merged_fn(*args)
    per_root_out = per_root_fn(*args)
    torch.cuda.synchronize()
    for actual, expected, w in zip(merged_out, per_root_out, args[1:], strict=True):
        assert torch.equal(actual, expected)
        reference = args[0].float() @ w.float().T
        torch.testing.assert_close(actual.float(), reference, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_clc_region_launches_match_the_static_sweep() -> None:
    # Roots of K 2048 and 256 on the CLC region schedule (``persistent_clc``),
    # merged and per root: the hardware tile scheduler deals the tiles in
    # another order than the static sweep, but each tile is computed by one
    # CTA pair with the same code, so the outputs are equal bitwise.  On
    # 128x128 pairs the merged launch has 288 units, several waves of CTA
    # pairs, so the scheduler deals beyond the first wave.
    generator = torch.Generator().manual_seed(2028)
    tensors = []
    for m, n, k in ((512, 1024, 2048), (4096, 1024, 256)):
        tensors += [
            torch.randn((m, k), generator=generator) / k**0.5,
            torch.randn((n, k), generator=generator),
        ]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in tensors)
    bound = _two_independent_projections._bind_isolated(args)
    seed, _per_root = _merged_and_per_root(bound)
    static = {**seed.config, "block_sizes": [128, 128, 64] * 2}
    clc = {**static, "tcgen05_region_pid_types": ["persistent_clc"] * 2}
    configs = [
        helion.Config.from_dict(static),
        helion.Config.from_dict(clc),
        helion.Config.from_dict({**clc, TCGEN05_MERGE_ROOTS_CONFIG_KEY: False}),
    ]
    (merged_clc,) = stage_sources(bound.to_code(configs[1]))
    assert "tcgen05_merged_tile = tcgen05_role_local_0_mailbox[0]" in merged_clc
    assert len(stage_sources(bound.to_code(configs[2]))) == 2
    outs = [
        bound.compile_config(config, allow_print=False)(*args) for config in configs
    ]
    torch.cuda.synchronize()
    for i, expected in enumerate(outs[0]):
        for out in outs[1:]:
            assert torch.equal(out[i], expected)
        reference = args[2 * i].float() @ args[2 * i + 1].float().T
        torch.testing.assert_close(expected.float(), reference, atol=2e-2, rtol=2e-2)


def _check_merged(
    bound: helion.runtime.kernel.BoundKernel,  # type: ignore[name-defined]
    args: tuple[torch.Tensor, ...],
    references: list[torch.Tensor],
) -> None:
    merged, per_root = _merged_and_per_root(bound)
    merged_out = bound.compile_config(merged, allow_print=False)(*args)
    per_root_out = bound.compile_config(per_root, allow_print=False)(*args)
    torch.cuda.synchronize()
    for actual, expected, reference in zip(
        merged_out, per_root_out, references, strict=True
    ):
        assert torch.equal(actual, expected)
        torch.testing.assert_close(actual.float(), reference, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_batched_roots_match_per_root_launches() -> None:
    generator = torch.Generator().manual_seed(2028)
    batch, m, k = 8, 512, 256
    x = torch.randn((batch, m, k), generator=generator) / k**0.5
    ws = [torch.randn((batch, k, n), generator=generator) for n in (128, 256)]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, *ws))
    bound = _two_batched_projections._bind_isolated(args)
    _check_merged(
        bound, args, [torch.bmm(args[0].float(), w.float()) for w in args[1:]]
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_rank3_batched_roots_match_per_root_launches() -> None:
    generator = torch.Generator().manual_seed(2031)
    batch, m, k = 8, 512, 256
    x = torch.randn((batch, m, k), generator=generator) / k**0.5
    ws = [torch.randn((batch, k, n), generator=generator) for n in (128, 256)]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, *ws))
    bound = _two_rank3_batched_projections._bind_isolated(args)
    _check_merged(
        bound, args, [torch.bmm(args[0].float(), w.float()) for w in args[1:]]
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_skinny_transposed_rank3_roots_match_the_reference() -> None:
    generator = torch.Generator().manual_seed(2032)
    batch, m, k = 64, 16, 128
    x = torch.randn((batch, m, k), generator=generator) / k**0.5
    ws = [torch.randn((batch, k, 128), generator=generator) for _ in range(2)]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, *ws))
    bound = _two_transposed_rank3_projections._bind_isolated(args)
    config = bound.config_spec.default_config()
    # one launch per root (the shared launch of both roots is one stage)
    assert len(stage_sources(bound.to_code(config))) == 2
    outputs = bound.compile_config(config, allow_print=False)(*args)
    torch.cuda.synchronize()
    for actual, w in zip(outputs, args[1:], strict=True):
        reference = torch.bmm(args[0].float(), w.float())
        torch.testing.assert_close(actual.float(), reference, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_one_cta_rank3_roots_match_per_root_launches() -> None:
    # The same skinny roots on the one-CTA persistent pipeline: the merged
    # launch of their 128 x 16 tiles against its per-root launches and
    # torch.bmm.
    generator = torch.Generator().manual_seed(2034)
    batch, m, k = 64, 16, 128
    x = torch.randn((batch, m, k), generator=generator) / k**0.5
    ws = [torch.randn((batch, k, 128), generator=generator) for _ in range(2)]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, *ws))
    bound = _two_transposed_rank3_projections._bind_isolated(args)
    merged, _per_root = _merged_and_per_root(bound)
    assert merged.config["tcgen05_cta_group"] == "auto"
    assert merged.config["tcgen05_cluster_m"] == 1
    references = [torch.bmm(args[0].float(), w.float()) for w in args[1:]]
    _check_merged(bound, args, references)
    # The per-root seed: each root persistent on its own 64 x 16 tiles.
    with bound.env:
        seeds = CuteMaterializedMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    per_root = next(
        seed
        for seed in seeds
        if seed.config.get("tcgen05_region_pid_types")
        and not seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY)
    )
    assert per_root.config["tcgen05_cta_group"] == "auto"
    outputs = bound.compile_config(per_root, allow_print=False)(*args)
    torch.cuda.synchronize()
    for actual, reference in zip(outputs, references, strict=True):
        torch.testing.assert_close(actual.float(), reference, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_rank3_roots_against_a_shared_weight_match_the_reference() -> None:
    generator = torch.Generator().manual_seed(2033)
    batch, m, k = 4, 256, 128
    x = torch.randn((batch, m, k), generator=generator) / k**0.5
    ws = [torch.randn((k, n), generator=generator) for n in (128, 256)]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, *ws))
    bound = _two_shared_weight_rank3_projections._bind_isolated(args)
    config = bound.config_spec.default_config()
    assert len(stage_sources(bound.to_code(config))) == 2
    outputs = bound.compile_config(config, allow_print=False)(*args)
    torch.cuda.synchronize()
    for actual, w in zip(outputs, args[1:], strict=True):
        reference = args[0].float() @ w.float()
        torch.testing.assert_close(actual.float(), reference, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_linear_backward_matches_per_root_launches() -> None:
    # dX = dY @ W reads W MN-major; dW = dY^T @ X reads both MN-major.
    generator = torch.Generator().manual_seed(2029)
    t, ki, no = 2048, 512, 512
    x = torch.randn((t, ki), generator=generator)
    w = torch.randn((no, ki), generator=generator) / no**0.5
    dy = torch.randn((t, no), generator=generator) / t**0.5
    args = tuple(v.to(DEVICE, torch.bfloat16) for v in (x, w, dy))
    bound = _linear_backward._bind_isolated(args)
    x32, w32, dy32 = (v.float() for v in args)
    _check_merged(bound, args, [dy32 @ w32, dy32.T @ x32])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _three_products(
    x0: torch.Tensor,
    w0: torch.Tensor,
    x1: torch.Tensor,
    w1: torch.Tensor,
    x2: torch.Tensor,
    w2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y0 = torch.empty([x0.size(0), w0.size(0)], dtype=x0.dtype, device=x0.device)
    y1 = torch.empty([x1.size(0), w1.size(0)], dtype=x1.dtype, device=x1.device)
    y2 = torch.empty([x2.size(0), w2.size(0)], dtype=x2.dtype, device=x2.device)
    for tile_m, tile_n in hl.tile([x0.size(0), w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x0.size(1)):
            acc = torch.addmm(acc, x0[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = torch.relu(acc).to(y0.dtype)
    for tile_m, tile_n in hl.tile([x1.size(0), w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x1.size(1)):
            acc = torch.addmm(acc, x1[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = torch.relu(acc).to(y1.dtype)
    for tile_m, tile_n in hl.tile([x2.size(0), w2.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x2.size(1)):
            acc = torch.addmm(acc, x2[tile_m, tile_k], w2[tile_n, tile_k].T)
        y2[tile_m, tile_n] = torch.relu(acc).to(y2.dtype)
    return y0, y1, y2


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
@pytest.mark.parametrize("schedule", ["persistent_blocked", "persistent_clc"])
@pytest.mark.parametrize(
    "shapes",
    [
        # Rows that end inside a tile, and a product of one tile.
        ((308, 1024, 512), (64, 1024, 512), (640, 1024, 512)),
        # Tiles along the columns in some products only, and K loops of 4 to 32 tiles.
        ((1024, 64, 2048), (1024, 512, 256), (128, 200, 512)),
    ],
    ids=["rows", "columns_and_k"],
)
def test_products_with_unlike_ends_and_one_body_match_the_reference(
    shapes: tuple[tuple[int, int, int], ...], schedule: str
) -> None:
    """Each tile picks the ends and the TMA descriptors of its product, and then runs one
    code (test_products_with_unlike_ends_run_one_body)."""
    # Other values for each schedule. The outputs of the kernel can lie where those of the
    # last case did, and a tile that nothing stores must not find the right ones there.
    generator = torch.Generator().manual_seed(len(schedule))
    operands = [
        (
            torch.randint(-3, 4, (m, k), generator=generator),
            torch.randint(-3, 4, (n, k), generator=generator),
        )
        for m, n, k in shapes
    ]
    operands = [tuple(t.to(DEVICE, torch.bfloat16) for t in pair) for pair in operands]
    args = tuple(t for pair in operands for t in pair)
    bound = _three_products._bind_isolated(args)
    merged, _per_root = _merged_and_per_root(bound)
    config = dict(merged.config)
    config["tcgen05_region_pid_types"] = [schedule] * 3
    bound.config_spec.normalize(config)
    assert config["tcgen05_region_pid_types"] == [schedule] * 3
    code = bound.to_code(helion.Config.from_dict(config))
    assert "tma_desc_ptr=_helion_tc_pro.descriptor_at(tma_atom_a_at)" in code
    outputs = bound.compile_config(helion.Config.from_dict(config), allow_print=False)(
        *args
    )
    # Sums of a few products of whole numbers up to 3 are exact in fp32, and bf16 rounds
    # them once.
    for (x, w), actual in zip(operands, outputs, strict=True):
        expected = torch.relu(x.double() @ w.double().T).to(torch.bfloat16)
        assert torch.equal(actual, expected)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_attention_backward_matches_per_root_launches() -> None:
    # dP = dO V^T and dV = P^T dO: batched roots of other operand major modes
    # that read V and P through transposed host views; dP's K is one block.
    generator = torch.Generator().manual_seed(2030)
    b, s, d = 4, 512, 64
    do = torch.randn((b, s, d), generator=generator)
    v = torch.randn((b, s, d), generator=generator) / d**0.5
    p = torch.softmax(torch.randn((b, s, s), generator=generator), -1)
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (do, v, p))
    bound = _attention_dp_dv._bind_isolated(args)
    do32, v32, p32 = (t.float() for t in args)
    _check_merged(
        bound,
        args,
        [torch.bmm(do32, v32.transpose(1, 2)), torch.bmm(p32.transpose(1, 2), do32)],
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_partial_bias_tiles_match_per_root_launches() -> None:
    # Detection-head widths on padded rows: every root ends M (1000) and N
    # (91, 364) in a partial tile, with a bias row in the epilogue.
    generator = torch.Generator().manual_seed(2031)
    m, k = 1000, 512
    x = torch.randn((m, k), generator=generator) / k**0.5
    tensors = [x]
    for n in (91, 364):
        tensors += [
            torch.randn((n, k), generator=generator),
            torch.randn(n, generator=generator),
        ]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in tensors)
    bound = _two_biased_projections_padded._bind_isolated(args)
    x32 = args[0].float()
    _check_merged(
        bound,
        args,
        [x32 @ args[1 + 2 * i].float().T + args[2 + 2 * i].float() for i in range(2)],
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_host_aliased_roots_match_the_reference() -> None:
    # Roots reading their weights through host aliases run the per-root and
    # the merged launches, which match each other and the reference.
    generator = torch.Generator().manual_seed(2031)
    m, k = 1024, 512
    x = torch.randn((m, k), generator=generator) / k**0.5
    ws = [torch.randn((n, k), generator=generator) for n in (1024, 512)]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, *ws))
    bound = _two_aliased_projections._bind_isolated(args)
    _check_merged(bound, args, [args[0].float() @ w.float().T for w in args[1:]])


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_broadcast_column_biased_roots_match_the_reference() -> None:
    # The transposed frame's per-row biases, through stride-0 host views:
    # each root's tcgen05 launch adds its row's bias (row-dependent values,
    # so a bias read from the wrong row shows).
    generator = torch.Generator().manual_seed(2032)
    m, k = 256, 512
    x = torch.randn((m, k), generator=generator) / k**0.5
    tensors = [x]
    for n in (1024, 512):
        tensors += [
            torch.randn((n, k), generator=generator),
            torch.arange(n, dtype=torch.float32) * 0.25,
        ]
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in tensors)
    bound = _two_column_biased_projections._bind_isolated(args)
    with bound.env:
        seeds = CuteMaterializedMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    references = [
        args[1 + 2 * i].float() @ args[0].float().T + args[2 + 2 * i].float()[:, None]
        for i in range(2)
    ]
    assert len(seeds) >= 2
    for config in (bound.config_spec.default_config(), *seeds[:2]):
        stages = stage_sources(bound.to_code(config))
        assert len(stages) == 2
        assert all("tcgen05_acc_pipeline" in stage for stage in stages)
        outputs = bound.compile_config(config, allow_print=False)(*args)
        torch.cuda.synchronize()
        for actual, reference in zip(outputs, references, strict=True):
            torch.testing.assert_close(actual.float(), reference, atol=2e-1, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_mixed_n_edge_roots_match_reference() -> None:
    # Roots mixing whole and partial last N tiles merge under the launch's
    # combined edge flags: (1) two-CTA without M-edge (512x256, N = 256, 136),
    # (2) two-CTA with M-edge (300x192, N = 64, 48, 64), and (3) one-CTA
    # skinny 64-row (64x512, N = 256, 8) without M-edge.
    generator = torch.Generator().manual_seed(2033)
    # 1. Two-CTA, M whole, mixed N (256 full, 136 partial on 128-wide tiles)
    x = torch.randn((512, 256), generator=generator) / 16.0
    ws = [torch.randn((n, 256), generator=generator) for n in (256, 136)]
    args2 = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, ws[0], x, ws[1]))
    b2 = _two_independent_projections._bind_isolated(args2)
    _check_merged(
        b2,
        args2,
        [args2[0].float() @ args2[1].float().T, args2[2].float() @ args2[3].float().T],
    )
    # 1b. Two-CTA, different M/N edges whose union is a double edge:
    # root 0 has M partial (300) and N full (256); root 1 has M full (256)
    # and N partial (136) on 256x128 pairs.
    xd0 = torch.randn((300, 256), generator=generator) / 16.0
    xd1 = torch.randn((256, 256), generator=generator) / 16.0
    wd0 = torch.randn((256, 256), generator=generator)
    wd1 = torch.randn((136, 256), generator=generator)
    args_de = tuple(t.to(DEVICE, torch.bfloat16) for t in (xd0, wd0, xd1, wd1))
    bde = _two_independent_projections._bind_isolated(args_de)
    _check_merged(
        bde,
        args_de,
        [
            args_de[0].float() @ args_de[1].float().T,
            args_de[2].float() @ args_de[3].float().T,
        ],
    )
    # 2. Two-CTA, M partial (300), mixed N (64 full, 48 partial, 64 full)
    x3 = torch.randn((300, 192), generator=generator) / (192**0.5)
    ws3 = [torch.randn((n, 192), generator=generator) for n in (64, 48, 64)]
    args3 = tuple(t.to(DEVICE, torch.bfloat16) for t in (x3, *ws3))
    b3 = _three_projections._bind_isolated(args3)
    _check_merged(b3, args3, [args3[0].float() @ w.float().T for w in args3[1:]])
    # 3. One-CTA skinny 64-row, M whole, mixed N (256 full, 8 partial on 64)
    x1 = torch.randn((64, 512), generator=generator) / (512**0.5)
    ws1 = [torch.randn((n, 512), generator=generator) for n in (256, 8)]
    args1 = tuple(t.to(DEVICE, torch.bfloat16) for t in (x1, ws1[0], x1, ws1[1]))
    b1 = _two_independent_projections._bind_isolated(args1)
    with b1.env:
        seeds = CuteMaterializedMmaHeuristic.get_seed_configs(
            b1.env, b1.host_function.device_ir
        )
    one_cta_merged = [
        seed
        for seed in seeds
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
        and seed.config.get("tcgen05_cluster_m") == 1
    ]
    assert one_cta_merged
    out = b1.compile_config(one_cta_merged[0], allow_print=False)(*args1)
    torch.cuda.synchronize()
    for actual, ref in zip(
        out,
        (args1[0].float() @ args1[1].float().T, args1[2].float() @ args1[3].float().T),
        strict=True,
    ):
        torch.testing.assert_close(actual.float(), ref, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_m_pair_512x256_matches_reference() -> None:
    # M-paired 512x256x64 on independent GEMM roots mixing a whole-N root
    # (N=512) and a partial-N root (N=320): merged static persistent, merged
    # CLC persistent, and per-root mixed 512x256 + 256x256.
    generator = torch.Generator().manual_seed(2034)
    x = torch.randn((1024, 256), generator=generator) / 16.0
    w0 = torch.randn((512, 256), generator=generator)
    w1 = torch.randn((320, 256), generator=generator)
    args = tuple(t.to(DEVICE, torch.bfloat16) for t in (x, w0, x, w1))
    refs = (args[0].float() @ args[1].float().T, args[2].float() @ args[3].float().T)
    bound = _two_independent_projections._bind_isolated(args)
    base = dict(bound.config_spec.default_config().config)
    common = {
        "block_sizes": [512, 256, 64, 512, 256, 64],
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_cta_group": "two",
        "tcgen05_acc_stages": 2,
        "tcgen05_region_ab_stages": [4, 4],
        "tcgen05_region_c_stages": [2, 2],
        "tcgen05_tile_n": 0,
    }
    for overrides in (
        {
            **common,
            TCGEN05_MERGE_ROOTS_CONFIG_KEY: True,
            "tcgen05_region_pid_types": ["persistent_blocked", "persistent_blocked"],
        },
        {
            **common,
            TCGEN05_MERGE_ROOTS_CONFIG_KEY: True,
            "tcgen05_region_pid_types": ["persistent_clc", "persistent_clc"],
        },
        {
            **common,
            TCGEN05_MERGE_ROOTS_CONFIG_KEY: False,
            "block_sizes": [512, 256, 64, 256, 256, 64],
            "tcgen05_region_ab_stages": [4, 6],
            "tcgen05_region_pid_types": ["persistent_blocked", "persistent_blocked"],
        },
    ):
        cfg = dict(base) | overrides
        bound.config_spec.normalize(cfg, _fix_invalid=False)
        out = bound.compile_config(helion.Config.from_dict(cfg), allow_print=False)(
            *args
        )
        torch.cuda.synchronize()
        for actual, ref in zip(out, refs, strict=True):
            torch.testing.assert_close(actual.float(), ref, atol=2e-2, rtol=2e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _b2b_gemm_barrier(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    hdim = w1.size(0)
    n = w2.size(0)
    h = torch.empty([m, hdim], dtype=x.dtype, device=x.device)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, th in hl.tile([m, hdim]):
        a1 = hl.zeros([tm, th], dtype=torch.float32)
        for tk in hl.tile(k):
            a1 = torch.addmm(a1, x[tm, tk], w1[th, tk].T)
        h[tm, th] = torch.nn.functional.silu(a1).to(x.dtype)
    hl.barrier()
    for tm2, tn in hl.tile([m, n]):
        a2 = hl.zeros([tm2, tn], dtype=torch.float32)
        for th2 in hl.tile(hdim):
            a2 = torch.addmm(a2, h[tm2, th2], w2[tn, th2].T)
        y[tm2, tn] = a2.to(x.dtype)
    return y


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_barrier_b2b_dep_zero_cuda() -> None:
    # Back-to-back hl.barrier() GEMM (dep_part=0, 2-CTA TMA store): vary inputs
    # across 4 consecutive launches and verify every output against its own
    # reference so a missing counter reset cannot hide behind stale data.
    generator = torch.Generator().manual_seed(2035)
    batches = [
        (
            (torch.randn((512, 256), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
            (torch.randn((256, 256), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
            (torch.randn((512, 256), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
        )
        for _ in range(4)
    ]
    refs = [
        torch.nn.functional.silu(x.float() @ w1.float().T).to(torch.bfloat16).float()
        @ w2.float().T
        for x, w1, w2 in batches
    ]
    bound = _b2b_gemm_barrier.bind(batches[0])
    state = bound.config_spec._cute_tcgen05_config
    assert state.region_phase_deps == ((0, 1, 0),)
    seed = next(
        s
        for s in bound.config_spec.compiler_seed_configs
        if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    )
    fn = bound.compile_config(seed)
    for (x, w1, w2), ref in zip(batches, refs, strict=True):
        out = fn(x, w1, w2)
        torch.cuda.synchronize()
        torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _three_phase_gemm_barrier(
    x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor, w3: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    h1_dim = w1.size(0)
    h2_dim = w2.size(0)
    n = w3.size(0)
    h1 = torch.empty([m, h1_dim], dtype=x.dtype, device=x.device)
    h2 = torch.empty([m, h2_dim], dtype=x.dtype, device=x.device)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, t1 in hl.tile([m, h1_dim]):
        a1 = hl.zeros([tm, t1], dtype=torch.float32)
        for tk in hl.tile(k):
            a1 = torch.addmm(a1, x[tm, tk], w1[t1, tk].T)
        h1[tm, t1] = a1.to(x.dtype)
    hl.barrier()
    for tm2, t2 in hl.tile([m, h2_dim]):
        a2 = hl.zeros([tm2, t2], dtype=torch.float32)
        for th1 in hl.tile(h1_dim):
            a2 = torch.addmm(a2, h1[tm2, th1], w2[t2, th1].T)
        h2[tm2, t2] = a2.to(x.dtype)
    hl.barrier()
    for tm3, tn in hl.tile([m, n]):
        a3 = hl.zeros([tm3, tn], dtype=torch.float32)
        for th2 in hl.tile(h2_dim):
            a3 = torch.addmm(a3, h2[tm3, th2], w3[tn, th2].T)
        y[tm3, tn] = a3.to(x.dtype)
    return y


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_barrier_multiwave_concurrent_streams_and_3phase_cuda() -> None:
    # 1. Multi-wave (> resident clusters) b2b barrier GEMM + concurrent 2-stream
    #    launches: exercises CTAs running both producer and consumer tiles,
    #    cached ready flags, multi-tile counter reset, and cooperative full-grid
    #    residency under concurrent streams (no deadlock).
    generator = torch.Generator().manual_seed(2036)

    def _b2b_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return (
            (torch.randn((2048, 256), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
            (torch.randn((1024, 256), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
            (torch.randn((1024, 1024), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
        )

    batch_a, batch_b = _b2b_batch(), _b2b_batch()
    ref_a = (
        torch.nn.functional.silu(batch_a[0].float() @ batch_a[1].float().T)
        .to(torch.bfloat16)
        .float()
        @ batch_a[2].float().T
    )
    ref_b = (
        torch.nn.functional.silu(batch_b[0].float() @ batch_b[1].float().T)
        .to(torch.bfloat16)
        .float()
        @ batch_b[2].float().T
    )
    bound_mw = _b2b_gemm_barrier.bind(batch_a)
    seed_mw = next(
        s
        for s in bound_mw.config_spec.compiler_seed_configs
        if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    )
    # Pin a 128x128 tile so both producer (2048x1024 -> 128 tiles) and consumer
    # (2048x1024 -> 128 tiles) exceed the device's resident 2-CTA cluster count,
    # guaranteeing multi-wave execution (every CTA runs both producer & consumer
    # tiles, hits the cached ready flag, and exercises multi-tile counter reset
    # plus full-GPU cooperative residency under concurrent 2-stream launches).
    cfg_mw_dict = dict(seed_mw.config)
    cfg_mw_dict["block_sizes"] = [128, 128, 64, 128, 128, 64]
    bound_mw.config_spec.normalize(cfg_mw_dict, _fix_invalid=True)
    cfg_mw = helion.Config.from_dict(cfg_mw_dict)
    code_mw = bound_mw.to_code(cfg_mw)
    cluster_m = int(cfg_mw.config.get("tcgen05_cluster_m", 1))
    num_sm = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    grid_clusters = max(1, num_sm // cluster_m)
    prod_match = re.search(r"_TCGEN05_SYNC_TARGET_0 = (\d+)", code_mw)
    cons_match = re.search(r"_TCGEN05_SYNC_RESET_0 = (\d+)", code_mw)
    assert prod_match is not None and cons_match is not None
    prod_target = int(prod_match.group(1))
    cons_reset = int(cons_match.group(1))
    assert prod_target // cluster_m > grid_clusters
    assert cons_reset // cluster_m > grid_clusters
    fn_mw = bound_mw.compile_config(cfg_mw)
    # Warm up first, then launch concurrently on two non-default streams.
    torch.testing.assert_close(fn_mw(*batch_a).float(), ref_a, atol=2e-2, rtol=2e-2)
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    for _ in range(4):
        with torch.cuda.stream(s1):
            out_a = fn_mw(*batch_a)
        with torch.cuda.stream(s2):
            out_b = fn_mw(*batch_b)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_a.float(), ref_a, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(out_b.float(), ref_b, atol=2e-2, rtol=2e-2)

    # 2. Three-phase barrier chain (0 -> 1 -> 2) across 2 consecutive launches.
    b3_inputs = [
        (
            (torch.randn((512, 256), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
            (torch.randn((256, 256), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
            (torch.randn((512, 256), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
            (torch.randn((512, 512), generator=generator) / 16.0).to(
                DEVICE, torch.bfloat16
            ),
        )
        for _ in range(2)
    ]
    bound_3 = _three_phase_gemm_barrier.bind(b3_inputs[0])
    assert bound_3.config_spec._cute_tcgen05_config.region_phase_deps == (
        (0, 1, 0),
        (1, 2, 0),
    )
    seed_3 = next(
        s
        for s in bound_3.config_spec.compiler_seed_configs
        if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    )
    fn_3 = bound_3.compile_config(seed_3)
    for x, w1, w2, w3 in b3_inputs:
        h1_ref = (x.float() @ w1.float().T).to(torch.bfloat16).float()
        h2_ref = (h1_ref @ w2.float().T).to(torch.bfloat16).float()
        y_ref = h2_ref @ w3.float().T
        out_3 = fn_3(x, w1, w2, w3)
        torch.cuda.synchronize()
        torch.testing.assert_close(out_3.float(), y_ref, atol=3e-2, rtol=3e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _lora_one_launch_barrier(
    x: torch.Tensor, w: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float
) -> torch.Tensor:
    m, k = x.size()
    n = w.size(0)
    r = a.size(0)
    t = torch.empty([m, r], dtype=x.dtype, device=x.device)
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tr in hl.tile([m, r]):
        acc = hl.zeros([tm, tr], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], a[tr, tk].T)
        t[tm, tr] = (acc.to(x.dtype).to(torch.float32) * scale).to(x.dtype)
    hl.barrier()
    for tm2, tn in hl.tile([m, n]):
        acc2 = hl.zeros([tm2, tn], dtype=torch.float32)
        for tk2 in hl.tile(k):
            acc2 = torch.addmm(acc2, x[tm2, tk2], w[tn, tk2].T)
        for tq in hl.tile(r):
            acc2 = torch.addmm(acc2, t[tm2, tq], b[tn, tq].T)
        y[tm2, tn] = acc2.to(x.dtype)
    return y


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_barrier_lora_dep_part_and_swap_ab_cuda() -> None:
    # LoRA 1-launch (dep_part=1): 2-CTA TMA store (M=512, r=64), 1-CTA SIMT
    # store (M=64, r=16), and skinny-M swap_ab 1-CTA (M=16, r=16) + CUDA graph
    # replay across distinct inputs to verify self-resetting sync counters.
    generator = torch.Generator().manual_seed(2036)
    scale = 2.0
    for m, k, n, r, want_cm, test_graph in (
        (512, 512, 512, 64, 2, False),
        (64, 512, 512, 16, 1, False),
        (16, 512, 512, 16, 1, True),
    ):
        batches = [
            (
                (torch.randn((m, k), generator=generator) / k**0.5).to(
                    DEVICE, torch.bfloat16
                ),
                (torch.randn((n, k), generator=generator) / k**0.5).to(
                    DEVICE, torch.bfloat16
                ),
                (torch.randn((r, k), generator=generator) / k**0.5).to(
                    DEVICE, torch.bfloat16
                ),
                (torch.randn((n, r), generator=generator) / r**0.5).to(
                    DEVICE, torch.bfloat16
                ),
            )
            for _ in range(3)
        ]
        refs = [
            xl.float() @ wl.float().T
            + ((xl.float() @ al.float().T).to(torch.bfloat16).float() * scale)
            .to(torch.bfloat16)
            .float()
            @ bl.float().T
            for xl, wl, al, bl in batches
        ]
        bound = _lora_one_launch_barrier._bind_isolated((*batches[0], scale))
        assert bound.config_spec._cute_tcgen05_config.region_phase_deps == ((0, 1, 1),)
        with bound.env:
            seeds = CuteMaterializedMmaHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        chosen = next(
            seed
            for seed in seeds
            if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
            and seed.config.get("tcgen05_cluster_m") == want_cm
        )
        fn = bound.compile_config(chosen, allow_print=False)
        outs = [fn(*args, scale) for args in batches]
        torch.cuda.synchronize()
        for actual, ref in zip(outs, refs, strict=True):
            torch.testing.assert_close(actual.float(), ref, atol=2e-2, rtol=2e-2)
        if test_graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                g_outs = [fn(*args, scale) for args in batches]
            for _ in range(4):
                graph.replay()
            torch.cuda.synchronize()
            for actual, ref in zip(g_outs, refs, strict=True):
                torch.testing.assert_close(actual.float(), ref, atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_disjoint_sliced_outputs_and_sliced_k_parts_cuda() -> None:
    """Blackwell end-to-end correctness for (a) merged disjoint column-slice
    outputs (``cat_n_mm``), (b) merged disjoint row-slice outputs with chained
    permute+reshape views (``qkv_grad_cat_mm``), and (c) sequential K-parts
    with host-sliced weights (``cat_k_mm``)."""
    torch.manual_seed(0)

    @helion.kernel(static_shapes=True)
    def _cat_n_3(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        n0, n1, n2 = w0.size(0), w1.size(0), w2.size(0)
        out = torch.empty([m, n0 + n1 + n2], dtype=x.dtype, device=x.device)
        o0 = out[:, :n0]
        o1 = out[:, n0 : n0 + n1]
        o2 = out[:, n0 + n1 :]
        for tm, tn in hl.tile([m, n0]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], w0[tn, tk].T)
            o0[tm, tn] = acc.to(out.dtype)
        for tm, tn in hl.tile([m, n1]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], w1[tn, tk].T)
            o1[tm, tn] = acc.to(out.dtype)
        for tm, tn in hl.tile([m, n2]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], w2[tn, tk].T)
            o2[tm, tn] = acc.to(out.dtype)
        return out

    x = torch.randn((512, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    w0 = torch.randn((256, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    w1 = torch.randn((256, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    w2 = torch.randn((256, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref_n = torch.cat([x @ w0.T, x @ w1.T, x @ w2.T], dim=1)
    bound_n = _cat_n_3.bind((x, w0, w1, w2))
    seeds_n = [
        cfg for _, cfg in ConfigGeneration(bound_n.config_spec).seed_flat_config_pairs()
    ]
    merged_n = next(
        s for s in seeds_n if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    )
    got_n = bound_n.compile_config(merged_n, allow_print=False)(x, w0, w1, w2)
    torch.testing.assert_close(got_n.float(), ref_n.float(), atol=2e-2, rtol=2e-2)

    @helion.kernel(static_shapes=True)
    def _qkv_grad_2(
        dq: torch.Tensor, dk: torch.Tensor, x_in: torch.Tensor
    ) -> torch.Tensor:
        _b, h, _s, d = dq.size()
        t, c = x_in.size()
        w = h * d
        aq = dq.permute(0, 2, 1, 3).reshape(t, w)
        ak = dk.permute(0, 2, 1, 3).reshape(t, w)
        out = torch.empty([2 * w, c], dtype=x_in.dtype, device=x_in.device)
        oq = out[:w]
        ok = out[w:]
        for tm, tn in hl.tile([w, c]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(t):
                acc = torch.addmm(acc, aq[tk, tm].T, x_in[tk, tn])
            oq[tm, tn] = acc.to(out.dtype)
        for tm, tn in hl.tile([w, c]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(t):
                acc = torch.addmm(acc, ak[tk, tm].T, x_in[tk, tn])
            ok[tm, tn] = acc.to(out.dtype)
        return out

    dq = (
        torch.randn((4, 64, 4, 64), dtype=torch.bfloat16, device=DEVICE).permute(
            0, 2, 1, 3
        )
        * 0.2
    )
    dk = (
        torch.randn((4, 64, 4, 64), dtype=torch.bfloat16, device=DEVICE).permute(
            0, 2, 1, 3
        )
        * 0.2
    )
    x_in = torch.randn((256, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref_q = torch.cat(
        [
            dq.permute(0, 2, 1, 3).reshape(256, 256).T @ x_in,
            dk.permute(0, 2, 1, 3).reshape(256, 256).T @ x_in,
        ],
        dim=0,
    )
    bound_q = _qkv_grad_2.bind((dq, dk, x_in))
    seeds_q = [
        cfg for _, cfg in ConfigGeneration(bound_q.config_spec).seed_flat_config_pairs()
    ]
    merged_q = next(
        s for s in seeds_q if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    )
    got_q = bound_q.compile_config(merged_q, allow_print=False)(dq, dk, x_in)
    torch.testing.assert_close(got_q.float(), ref_q.float(), atol=2e-2, rtol=2e-2)

    @helion.kernel(static_shapes=True)
    def _cat_k_3(
        x0: torch.Tensor, x1: torch.Tensor, x2: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        m, k0 = x0.size()
        k1, k2 = x1.size(1), x2.size(1)
        n = w.size(1)
        w0 = w[:k0]
        w1 = w[k0 : k0 + k1]
        w2 = w[k0 + k1 :]
        out = torch.empty([m, n], dtype=x0.dtype, device=x0.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k0):
                acc = torch.addmm(acc, x0[tm, tk], w0[tk, tn])
            for tk in hl.tile(k1):
                acc = torch.addmm(acc, x1[tm, tk], w1[tk, tn])
            for tk in hl.tile(k2):
                acc = torch.addmm(acc, x2[tm, tk], w2[tk, tn])
            out[tm, tn] = acc.to(out.dtype)
        return out

    x0 = torch.randn((512, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    x1 = torch.randn((512, 128), dtype=torch.bfloat16, device=DEVICE) * 0.2
    x2 = torch.randn((512, 128), dtype=torch.bfloat16, device=DEVICE) * 0.2
    w_all = torch.randn((512, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref_k = torch.cat([x0, x1, x2], dim=1) @ w_all
    bound_k = _cat_k_3.bind((x0, x1, x2, w_all))
    assert bound_k.config_spec._cute_tcgen05_config.matmul_operands_tma_provable
    got_k = bound_k.compile_config(
        bound_k.config_spec.default_config(), allow_print=False
    )(x0, x1, x2, w_all)
    torch.testing.assert_close(got_k.float(), ref_k.float(), atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_pad_n_mm_bounds_padded_tma_cuda() -> None:
    """Verify bounds-padded MMA operands lowered via TMA OOB zero-fill on
    Blackwell across prefill and swapped flat decode."""

    @helion.kernel(static_shapes=True)
    def _pad_n(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        v = w.size(0)
        vp = (v + 7) // 8 * 8
        out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, vp]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                wt = hl.load(w, [tn, tk], extra_mask=(tn.index < v)[:, None])
                acc = torch.addmm(acc, x[tm, tk], wt.T)
            out[tm, tn] = acc.to(out.dtype)
        return out

    # 1. Prefill two-CTA TMA bounds-padded matmul.
    x0 = torch.randn((512, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    w0 = torch.randn((505, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref0 = torch.nn.functional.pad(x0 @ w0.T, (0, 7))
    b0 = _pad_n.bind((x0, w0))
    assert b0.config_spec._cute_tcgen05_config.matmul_operands_tma_provable
    got0 = b0.compile_config(
        b0.config_spec.compiler_seed_configs[0], allow_print=False
    )(x0, w0)
    torch.testing.assert_close(got0.float(), ref0.float(), atol=2e-2, rtol=2e-2)
    assert got0[:, 505:].abs().max().item() == 0.0

    # 2. Swapped decode M=16 over partial Vp=296 (not multiple of 64 -> flat
    #    1-CTA swapped seed).
    x1 = torch.randn((16, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    w1 = torch.randn((289, 256), dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref1 = torch.nn.functional.pad(x1 @ w1.T, (0, 7))
    b1 = _pad_n.bind((x1, w1))
    assert b1.config_spec._cute_tcgen05_config.swap_ab
    assert "flat" in b1.config_spec.allowed_pid_types
    assert "persistent_interleaved" not in b1.config_spec.allowed_pid_types
    assert any(
        s.config.get("pid_type") == "flat" for s in b1.config_spec.compiler_seed_configs
    )
    got1 = b1.compile_config(
        b1.config_spec.compiler_seed_configs[0], allow_print=False
    )(x1, w1)
    torch.testing.assert_close(got1.float(), ref1.float(), atol=2e-2, rtol=2e-2)
    assert got1[:, 289:].abs().max().item() == 0.0


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_pad_n_mm_non_tma_fallbacks_cuda() -> None:
    """Verify non-TMA fallbacks on bounds-padded operands preserve exact masked
    semantics (unaligned K, seeded accumulator, warp tiles, no flat-edge TMA)."""

    @helion.kernel(static_shapes=True)
    def _pad_n(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        v = w.size(0)
        vp = (v + 7) // 8 * 8
        out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, vp]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                wt = hl.load(w, [tn, tk], extra_mask=(tn.index < v)[:, None])
                acc = torch.addmm(acc, x[tm, tk], wt.T)
            out[tm, tn] = acc.to(out.dtype)
        return out

    # 1. Unaligned K=130 on a tcgen05-sized shape declines TMA bounds-padding
    #    at operand analysis and falls back cleanly without losing zeros.
    x2 = torch.randn((256, 130), dtype=torch.bfloat16, device=DEVICE) * 0.2
    w2 = torch.randn((249, 130), dtype=torch.bfloat16, device=DEVICE) * 0.2
    ref2 = torch.nn.functional.pad(x2 @ w2.T, (0, 7))
    b2 = _pad_n.bind((x2, w2))
    assert not b2.config_spec._cute_tcgen05_config.search_enabled
    got2 = b2.compile_config(b2.config_spec.default_config(), allow_print=False)(x2, w2)
    torch.testing.assert_close(got2.float(), ref2.float(), atol=2e-2, rtol=2e-2)
    assert got2[:, 249:].abs().max().item() == 0.0

    # 2. Non-zero accumulator seed declines TMA bounds-padding and preserves
    #    exact 1.0 in the padded tail columns (no scalar-copy OOB read).
    @helion.kernel(static_shapes=True)
    def _pad_n_seeded(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        v = w.size(0)
        vp = (v + 7) // 8 * 8
        out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, vp]):
            acc = hl.full([tm, tn], 1.0, dtype=torch.float32)
            for tk in hl.tile(k):
                wt = hl.load(w, [tn, tk], extra_mask=(tn.index < v)[:, None])
                acc = torch.addmm(acc, x[tm, tk], wt.T)
            out[tm, tn] = acc.to(out.dtype)
        return out

    xs = torch.randn((256, 128), dtype=torch.bfloat16, device=DEVICE) * 0.2
    ws = torch.randn((249, 128), dtype=torch.bfloat16, device=DEVICE) * 0.2
    refs = torch.nn.functional.pad(xs @ ws.T, (0, 7)) + 1.0
    bs = _pad_n_seeded.bind((xs, ws))
    gots = bs.compile_config(bs.config_spec.default_config(), allow_print=False)(xs, ws)
    torch.testing.assert_close(gots.float(), refs.float(), atol=2e-2, rtol=2e-2)
    assert gots[:, 249:].sub(1.0).abs().max().item() == 0.0

    # 3. Non-tcgen05 small warp tiles (16, 8, 16) under HELION_CUTE_MMA_IMPL=warp
    #    keep full K lanes (sum = 128.0 on valid cols, 0.0 on padded tail).
    @helion.kernel(static_shapes=True)
    def _pad_n_small_warp(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        v = w.size(0)
        vp = (v + 7) // 8 * 8
        out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, vp], block_size=[16, 8]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k, block_size=16):
                wt = hl.load(w, [tn, tk], extra_mask=(tn.index < v)[:, None])
                acc = torch.addmm(acc, x[tm, tk], wt.T)
            out[tm, tn] = acc.to(out.dtype)
        return out

    x_ones = torch.ones((256, 128), dtype=torch.bfloat16, device=DEVICE)
    w_ones = torch.ones((249, 128), dtype=torch.bfloat16, device=DEVICE)
    with mock.patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "warp"}):
        b_ones = _pad_n_small_warp.bind((x_ones, w_ones))
        got_ones = b_ones.compile_config(
            b_ones.config_spec.default_config(), allow_print=False
        )(x_ones, w_ones)
    assert got_ones[:, :249].sub(128.0).abs().max().item() == 0.0
    assert got_ones[:, 249:].abs().max().item() == 0.0

    # 4. cute_flat_edge_tma=False declines mixed TMA+scalar copy and preserves
    #    exact zeros on padded tail columns.
    @helion.kernel(static_shapes=True, cute_flat_edge_tma=False)
    def _pad_n_no_edge_tma(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        v = w.size(0)
        vp = (v + 7) // 8 * 8
        out = torch.empty([m, vp], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, vp]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                wt = hl.load(w, [tn, tk], extra_mask=(tn.index < v)[:, None])
                acc = torch.addmm(acc, x[tm, tk], wt.T)
            out[tm, tn] = acc.to(out.dtype)
        return out

    b_ne = _pad_n_no_edge_tma.bind((xs, ws))
    got_ne = b_ne.compile_config(b_ne.config_spec.default_config(), allow_print=False)(
        xs, ws
    )
    ref_ne = torch.nn.functional.pad(xs @ ws.T, (0, 7))
    torch.testing.assert_close(got_ne.float(), ref_ne.float(), atol=2e-2, rtol=2e-2)
    assert got_ne[:, 249:].abs().max().item() == 0.0


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_hier_k_head_merge_fwd_and_wgrad_cuda() -> None:
    """Hierarchical-K tcgen05 execution across nk/kn, ragged M, D=96, and mid-batch wgrad."""

    @helion.kernel(static_shapes=True)
    def _hm_nk(o: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        b, h, s, d = o.size()
        n = w.size(0)
        h = hl.specialize(h)
        w3 = w.view(n, h, d)
        out = torch.empty([b, s, n], dtype=o.dtype, device=o.device)
        for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
            acc = hl.zeros([ts, tn], dtype=torch.float32)
            for hh in hl.grid(h):
                for td in hl.tile(d):
                    acc = torch.addmm(acc, o[tb.begin, hh, ts, td], w3[tn, hh, td].T)
            out[tb.begin, ts, tn] = acc.to(out.dtype)
        return out

    @helion.kernel(static_shapes=True)
    def _hm_kn(o: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        b, h, s, d = o.size()
        n = w.size(1)
        h = hl.specialize(h)
        w3 = w.view(h, d, n)
        out = torch.empty([b, s, n], dtype=o.dtype, device=o.device)
        for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
            acc = hl.zeros([ts, tn], dtype=torch.float32)
            for hh in hl.grid(h):
                for td in hl.tile(d):
                    acc = torch.addmm(acc, o[tb.begin, hh, ts, td], w3[hh, td, tn])
            out[tb.begin, ts, tn] = acc.to(out.dtype)
        return out

    @helion.kernel(static_shapes=True)
    def _hm_wgrad(o: torch.Tensor, dy: torch.Tensor) -> torch.Tensor:
        b, h, s, d = o.size()
        n = dy.size(-1)
        b = hl.specialize(b)
        dy3 = dy.view(b, s, n)
        dw = torch.empty([n, h, d], dtype=o.dtype, device=o.device)
        for tn, th, td in hl.tile([n, h, d], block_size=[None, 1, None]):
            acc = hl.zeros([tn, td], dtype=torch.float32)
            for bi in hl.grid(b):
                for ts in hl.tile(s):
                    acc = torch.addmm(acc, dy3[bi, ts, tn].T, o[bi, th.begin, ts, td])
            dw[tn, th.begin, td] = acc.to(dw.dtype)
        return dw.view(n, h * d)

    gen = torch.Generator(device=DEVICE).manual_seed(2026)

    # 1. nk, kn, ragged S=197 (2-CTA persistent pair), and D=96 (bk=32).
    for kfn, (b, h, s, d, _n), w_shape, layout in (
        (_hm_nk, (2, 4, 256, 64, 256), (256, 256), "nk"),
        (_hm_kn, (2, 4, 256, 64, 256), (256, 256), "kn"),
        (_hm_nk, (32, 4, 197, 64, 512), (512, 256), "nk"),
        (_hm_nk, (2, 4, 256, 96, 256), (256, 384), "nk"),
    ):
        o = torch.randn(
            (b, h, s, d), dtype=torch.bfloat16, device=DEVICE, generator=gen
        ) / math.sqrt(h * d)
        w = torch.randn(w_shape, dtype=torch.bfloat16, device=DEVICE, generator=gen)
        bk = kfn.bind((o, w))
        seeds = [
            c for _, c in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
        ]
        cfg = seeds[0] if seeds else bk.config_spec.default_config()
        if s == 197:
            assert any(
                s_.config.get("block_sizes") == [256, 256, 64]
                and s_.config.get("tcgen05_cluster_m") == 2
                for s_ in seeds
            )
        if d == 96:
            assert cfg.config["block_sizes"][-1] == 32
        assert "'lhs_hier_k_view':" in bk.to_triton_code(cfg)
        got = bk.compile_config(cfg, allow_print=False)(o, w)
        o_flat = o.transpose(1, 2).reshape(b, s, h * d)
        ref = o_flat @ (w.T if layout == "nk" else w)
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)

    # 1b. Padded inner K of heads of 80 and 96, whose largest divisors are 16 and 32:
    #     execute both bk=64 (k_in_tiles=2, k % 2 / k // 2 split) and bk=128
    #     (k_in_tiles=1, box wider than k_in) with hardware TMA OOB zero-fill past D.
    for d, bk_k in ((80, 64), (80, 128), (96, 64), (96, 128)):
        o = torch.randn(
            (2, 4, 128, d), dtype=torch.bfloat16, device=DEVICE, generator=gen
        ) / math.sqrt(4 * d)
        w = torch.randn(
            (256, 4 * d), dtype=torch.bfloat16, device=DEVICE, generator=gen
        )
        padded = helion.Config(
            block_sizes=[128, 128, bk_k],
            pid_type="persistent_blocked",
            tcgen05_cluster_m=2,
            tcgen05_cta_group="two",
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
        )
        bk = _hm_nk.bind((o, w))
        code = bk.to_triton_code(padded)
        assert "'padded': True" in code
        assert {64: "% cutlass.Int32(2)", 128: "tma_gA[None, 0,"}[bk_k] in code
        got = bk.compile_config(padded, allow_print=False)(o, w)
        ref = o.transpose(1, 2).reshape(2, 128, 4 * d) @ w.T
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)

    # 1c. The last tiles of 16 matrices of 200 x 300 are partial, in such a step as well.
    o = torch.randn(
        (16, 4, 200, 96), dtype=torch.bfloat16, device=DEVICE, generator=gen
    )
    w = torch.randn((300, 4 * 96), dtype=torch.bfloat16, device=DEVICE, generator=gen)
    o /= math.sqrt(4 * 96)
    bk = _hm_nk.bind((o, w))
    partial = helion.Config(block_sizes=[64, 128, 64], pid_type="flat")
    assert "'padded': True" in bk.to_triton_code(partial)
    got = bk.compile_config(partial, allow_print=False)(o, w)
    ref = o.transpose(1, 2).reshape(16, 200, 4 * 96) @ w.T
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)

    # 2. wgrad with mid-batch output dw[tile_n, tile_h.begin, tile_d]: whole TMA
    #    store (D=64), partial SIMT edge store (D=80), and H=128 >= bm with
    #    ragged N=304 (16B-aligned, N % 128 != 0) under mixed SIMT non-TMA store.
    for b, h, s, d, n, force_direct in (
        (2, 4, 256, 64, 256, False),
        (2, 4, 128, 80, 256, False),
        (2, 128, 128, 64, 304, True),
    ):
        o = torch.randn(
            (b, h, s, d), dtype=torch.bfloat16, device=DEVICE, generator=gen
        ) / math.sqrt(b * s)
        dy = torch.randn((b, s, n), dtype=torch.bfloat16, device=DEVICE, generator=gen)
        bk = _hm_wgrad.bind((o, dy))
        if force_direct:
            cfg = helion.Config(
                block_sizes=[128, 64, 64],
                pid_type="flat",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=2,
                tcgen05_c_store_mode="direct",
            )
        else:
            seeds = [
                c for _, c in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
            ]
            cfg = seeds[0] if seeds else bk.config_spec.default_config()
        assert "'lhs_hier_k_view':" in bk.to_triton_code(cfg)
        got = bk.compile_config(cfg, allow_print=False)(o, dy)
        ref = dy.reshape(b * s, n).T @ o.transpose(1, 2).reshape(b * s, h * d)
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_unit_m_shared_weight_batch_collapse_cuda() -> None:
    """Shared-weight unit-M batch-M collapse executes accurately on tcgen05 for
    both hierarchical-K decode and ordinary batched shared-weight GEMMs
    (including swapped B=32 < 64)."""

    @helion.kernel(static_shapes=True)
    def _hm_decode(o: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        b, h, s, d = o.size()
        n = w.size(0)
        h = hl.specialize(h)
        w3 = w.view(n, h, d)
        out = torch.empty([b, s, n], dtype=o.dtype, device=o.device)
        for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
            acc = hl.zeros([ts, tn], dtype=torch.float32)
            for hh in hl.grid(h):
                for td in hl.tile(d):
                    acc = torch.addmm(acc, o[tb.begin, hh, ts, td], w3[tn, hh, td].T)
            out[tb.begin, ts, tn] = acc.to(out.dtype)
        return out

    @helion.kernel(static_shapes=True)
    def _bmm_shared_w(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        b, s, k = x.size()
        n = w.size(0)
        out = torch.empty([b, s, n], dtype=x.dtype, device=x.device)
        for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
            acc = hl.zeros([ts, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tb.begin, ts, tk], w[tn, tk].T)
            out[tb.begin, ts, tn] = acc.to(out.dtype)
        return out

    gen = torch.Generator(device=DEVICE).manual_seed(2028)
    for b_sz in (64, 32):
        expect_swap = b_sz < 64
        # 1. Hierarchical-K decode (B=64 native + B=32 tcgen05_swap_ab=True).
        o = torch.randn(
            (b_sz, 8, 1, 128), dtype=torch.bfloat16, device=DEVICE, generator=gen
        ) / math.sqrt(8 * 128)
        w = torch.randn((512, 1024), dtype=torch.bfloat16, device=DEVICE, generator=gen)
        bk = _hm_decode.bind((o, w))
        assert len(bk.host_function.device_ir.grid_block_ids[0]) == 2
        seeds = [
            c for _, c in ConfigGeneration(bk.config_spec).seed_flat_config_pairs()
        ]
        cfg = (
            next(s for s in seeds if s.config.get("tcgen05_swap_ab") is True)
            if expect_swap
            else seeds[0]
        )
        code = bk.to_triton_code(cfg)
        assert "'lhs_hier_k_view':" in code and "'rhs_hier_k_view':" in code
        if expect_swap:
            assert cfg.config.get("tcgen05_swap_ab") is True
            assert "mode=[2, 0]" in code
        got = bk.compile_config(cfg, allow_print=False)(o, w)
        ref = o.transpose(1, 2).reshape(b_sz, 1, 1024) @ w.T
        torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)

        # 2. Ordinary batched shared-weight decode (B=64 native + B=32 swap_ab).
        x = torch.randn(
            (b_sz, 1, 1024), dtype=torch.bfloat16, device=DEVICE, generator=gen
        ) / math.sqrt(1024)
        bk_p = _bmm_shared_w.bind((x, w))
        assert len(bk_p.host_function.device_ir.grid_block_ids[0]) == 2
        seeds_p = [
            c for _, c in ConfigGeneration(bk_p.config_spec).seed_flat_config_pairs()
        ]
        cfg_p = (
            next(s for s in seeds_p if s.config.get("tcgen05_swap_ab") is True)
            if expect_swap
            else seeds_p[0]
        )
        code_p = bk_p.to_triton_code(cfg_p)
        if expect_swap:
            assert cfg_p.config.get("tcgen05_swap_ab") is True
            assert "'rhs_flat_view':" in code_p and "mode=[2, 0]" in code_p
        else:
            assert "'lhs_flat_view':" in code_p
        got_p = bk_p.compile_config(cfg_p, allow_print=False)(x, w)
        ref_p = x @ w.T
        torch.testing.assert_close(got_p.float(), ref_p.float(), atol=2e-2, rtol=2e-2)

    # 3. Column-major singleton-0 output and oversized destination clipping.
    @helion.kernel(static_shapes=True)
    def _bmm_col_major(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        b, s, k = x.size()
        n = w.size(0)
        out = torch.empty([s, n, b], dtype=x.dtype, device=x.device).permute(0, 2, 1)
        for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
            acc = hl.zeros([ts, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tb.begin, ts, tk], w[tn, tk].T)
            out[ts, tb.begin, tn] = acc.to(out.dtype)
        return out

    @helion.kernel(static_shapes=True)
    def _bmm_oversized(
        x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        b, s, k = x.size()
        n = w.size(0)
        for tb, ts, tn in hl.tile([b, s, n], block_size=[1, None, None]):
            acc = hl.zeros([ts, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tb.begin, ts, tk], w[tn, tk].T)
            out[tb.begin, ts, tn] = acc.to(out.dtype)
        return out

    x64 = torch.randn(
        (64, 1, 512), dtype=torch.bfloat16, device=DEVICE, generator=gen
    ) / math.sqrt(512)
    w512 = torch.randn((512, 512), dtype=torch.bfloat16, device=DEVICE, generator=gen)
    bk_col = _bmm_col_major.bind((x64, w512))
    cfg_col = helion.Config(
        block_sizes=[64, 64, 64],
        pid_type="flat",
        tcgen05_cluster_m=1,
        tcgen05_ab_stages=2,
    )
    code_col = bk_col.to_triton_code(cfg_col)
    assert "tcgen05_d_tma" not in code_col and "rank3_mnl_tensor" not in code_col
    got_col = bk_col.compile_config(cfg_col, allow_print=False)(x64, w512)
    ref_col = (x64 @ w512.T).permute(1, 0, 2)
    torch.testing.assert_close(got_col.float(), ref_col.float(), atol=2e-2, rtol=2e-2)

    w520 = torch.randn((520, 512), dtype=torch.bfloat16, device=DEVICE, generator=gen)
    out_big = torch.full((64, 1, 584), 7.5, dtype=torch.bfloat16, device=DEVICE)
    bk_big = _bmm_oversized.bind((x64, w520, out_big))
    cfg_big = helion.Config(
        block_sizes=[64, 64, 64],
        pid_type="flat",
        tcgen05_cluster_m=1,
        tcgen05_ab_stages=2,
    )
    got_big = bk_big.compile_config(cfg_big, allow_print=False)(x64, w520, out_big)
    torch.testing.assert_close(
        got_big[:, :, :520].float(), (x64 @ w520.T).float(), atol=2e-2, rtol=2e-2
    )
    assert torch.equal(
        got_big[:, :, 520:],
        torch.full((64, 1, 64), 7.5, dtype=torch.bfloat16, device=DEVICE),
    )


@skipIfNotCUDA()
@skipIfCudaCapabilityLessThan((10, 0))
def test_merged_roots_2x1_n_fastest_loop_orders_cuda() -> None:
    """Merged (2, 1) persistent roots execute accurately with N-fastest
    ``loop_orders=[[1, 0], [1, 0]]``."""

    @helion.kernel(static_shapes=True)
    def _cat_m_two_cuda(
        a0: torch.Tensor, a1: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        m0, k = a0.size()
        m1 = a1.size(0)
        n = b.size(1)
        out = torch.empty([m0 + m1, n], dtype=b.dtype, device=b.device)
        o0 = out[:m0]
        o1 = out[m0:]
        for tm, tn in hl.tile([m0, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, a0[tm, tk], b[tk, tn])
            o0[tm, tn] = acc.to(out.dtype)
        for tm, tn in hl.tile([m1, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, a1[tm, tk], b[tk, tn])
            o1[tm, tn] = acc.to(out.dtype)
        return out

    gen = torch.Generator(device=DEVICE).manual_seed(2027)
    a0 = (
        torch.randn((512, 256), dtype=torch.bfloat16, device=DEVICE, generator=gen) / 16
    )
    a1 = (
        torch.randn((256, 256), dtype=torch.bfloat16, device=DEVICE, generator=gen) / 16
    )
    b = torch.randn((256, 512), dtype=torch.bfloat16, device=DEVICE, generator=gen) / 16
    bk = _cat_m_two_cuda.bind((a0, a1, b))
    merged = next(
        s
        for s in bk.config_spec.compiler_seed_configs
        if s.config.get("tcgen05_merge_roots") is True
    )
    cfg_dict = dict(merged.config)
    cfg_dict["loop_orders"] = [[1, 0], [1, 0]]
    bk.config_spec.normalize(cfg_dict, _fix_invalid=False)
    assert cfg_dict["tcgen05_cluster_m"] == 2
    assert cfg_dict["tcgen05_cta_group"] == "two"
    cfg = helion.Config(**cfg_dict)
    got = bk.compile_config(cfg, allow_print=False)(a0, a1, b)
    ref = torch.cat([a0 @ b, a1 @ b], dim=0)
    torch.testing.assert_close(got.float(), ref.float(), atol=2e-2, rtol=2e-2)
