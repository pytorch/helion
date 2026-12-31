"""Independent GEMM roots of a kernel, each on its own tcgen05 launch.

A kernel whose top-level ``hl.tile`` loops are independent GEMMs (no
``hl.barrier()``, every cross-root access pair involving a write either on
distinct storage or on provably disjoint static slices of one storage) is
planned per launch like an ordered barrier chain: each root owns its tile
triple and may run the static persistent two-CTA pipeline
(``tcgen05_region_pid_types``), instead of one shared launch whose program
ids are split between the roots and which cannot run a persistent tcgen05
pipeline.  A matmul-free root beside them keeps the shared launch (the root
dispatch).

The persistent launches of an ordered chain take partial M/N edge tiles
(zero-filled loads, predicated stores), 16-bit bias rows (their
``pre_acc_wait`` row stage priced in the launch's budget) and batched GEMMs
(one batch per tile, whole tiles); a fission plan's launches keep whole
tiles.

``tcgen05_merge_roots`` ties the launches to one pipeline and replaces them
with ONE persistent kernel whose role schedulers walk the concatenated tile
list, longest K first, and run each tile with the body of the root that
owns it (``merged_roots.merge_stage_launches``).  CPU render pins: the knob's
surface, repair (the ties, the edge rule, strict-mode disagreement, the flat
launches' ceilings) and seeds, the merged module (one kernel, one launch,
the concatenated scheduler problem, the per-tile root dispatch, the per-root
TMA atoms and remapped wrapper plans, names kept apart from the kernel's
own), the persistent loop kept for roots whose own tiles fit one wave, roots
of other operand major modes over one ring, batched roots (the batch an index
or, in helion.inductor's form, a rank-3 tile, also against a weight shared by
every batch entry), and the merge's refusal of root kernels that differ in a
statement with effects.  Repair gives a merged launch's roots one order of
their M and N axes (``loop_orders``), one tile decode form (their
``l2_groupings``) and the plain persistent scheduler (no L2 swizzle), so no
merged config it passes is refused for those.

Roots that read their operands through transposed host views (``v.transpose(
1, 2)``) launch and merge too: the ordered launches capture each view. So do
roots reading host aliases of the arguments (``w0a = w0``). Roots reading a
transposed frame's column bias through a broadcast view
(``b.unsqueeze(1).expand(n, m)``) are captured without copying and also take
the region pipelines and merged launches once column-vector bias SMEM facts
are modeled.
"""

from __future__ import annotations

import ast
import copy
import functools
import itertools
import random
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import merged_roots
from helion._compiler.cute import shared_tile_body
from helion._compiler.cute.autotune.heuristics.cute_materialized import (
    CuteMaterializedMmaHeuristic,
)
from helion._compiler.cute.ordered_phases import _UNKNOWN_STORAGE
from helion._compiler.cute.ordered_phases import _root_accesses_provably_disjoint
from helion._compiler.cute.ordered_phases import _RootStorageAccess
from helion._compiler.cute.ordered_phases import independent_roots
from helion._compiler.cute.ordered_phases import independent_roots_supported
from helion._compiler.cute.promote_output_axis import _fresh_tensors
from helion._compiler.cute.tcgen05.merged_phase_sync import build_stage_sync_plans
from helion._compiler.cute.tcgen05.merged_phase_sync import emit_epi_sync_lines
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import TCGEN05_MERGE_ROOTS_CONFIG_KEY
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import stage_sources
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_projections(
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
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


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
def _two_projections_barrier(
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
    hl.barrier()
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_biased_padded_projections(
    x: torch.Tensor,
    w0: torch.Tensor,
    b0: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_two_biased_projections`` into outputs whose rows are padded to 16
    bytes (Inductor's comprehensive padding), so any width stores through
    TMA."""
    m, k = x.size()
    n0 = w0.size(0)
    n1 = w1.size(0)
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
    # The transposed (decode) frame: the weights' rows on the MMA's M side,
    # each bias a column vector read through a stride-0 host view.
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
            # K-major dY, MN-major W
            acc = torch.addmm(acc, dy[tile_t, tile_n], w[tile_n, tile_k])
        dx[tile_t, tile_k] = acc.to(x.dtype)
    for tile_o, tile_i in hl.tile([no, ki]):
        acc = hl.zeros([tile_o, tile_i], dtype=torch.float32)
        for tile_r in hl.tile(t):
            # MN-major dY^T and X
            acc = torch.addmm(acc, dy[tile_r, tile_o].T, x[tile_r, tile_i])
        dw[tile_o, tile_i] = acc.to(x.dtype)
    return dx, dw


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _projection_and_pointwise(
    x: torch.Tensor, w: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y = torch.empty([m, w.size(0)], dtype=x.dtype, device=x.device)
    z1 = torch.empty_like(z)
    for tile_m, tile_n in hl.tile([m, w.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        y[tile_m, tile_n] = acc.to(x.dtype)
    for tile in hl.tile(z.numel()):
        z1[tile] = z[tile] + 1
    return y, z1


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
    # a skinny M computed transposed per batch entry, y^T = w^T x^T, as
    # helion.inductor lowers it: the weight's N runs on the MMA's M side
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
    # rank-3 A tiles against one weight matrix per root, shared by every
    # batch entry (a B without a batch mode)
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
def _attention_dp_dv(
    do: torch.Tensor, v: torch.Tensor, p: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    b, s, d = do.size()
    # transposed views of the inputs, read MN-major by the GEMMs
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
def _two_projections_named_like_atoms(
    tma_atom_a_r0: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = tma_atom_a_r0.size()
    y0 = torch.empty([m, w0.size(0)], dtype=w0.dtype, device=w0.device)
    y1 = torch.empty([m, w1.size(0)], dtype=w1.dtype, device=w1.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, tma_atom_a_r0[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc.to(w0.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, tma_atom_a_r0[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(w1.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_projections_disjoint_n(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    block_n0 = hl.register_block_size(64, 64)
    block_n1 = hl.register_block_size(128, 128)
    y0 = torch.empty([m, w0.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, w1.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)], block_size=[None, block_n0]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc.to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)], block_size=[None, block_n1]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_projections_bounded_n(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    block_n0 = hl.register_block_size(16, 16)
    y0 = torch.empty([m, w0.size(0)], dtype=x.dtype, device=x.device)
    y1 = torch.empty([m, w1.size(0)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, w0.size(0)], block_size=[None, block_n0]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w0[tile_n, tile_k].T)
        y0[tile_m, tile_n] = acc.to(x.dtype)
    for tile_m, tile_n in hl.tile([m, w1.size(0)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = acc.to(x.dtype)
    return y0, y1


def _args(m: int, k: int, ns: tuple[int, ...]) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(m, k, dtype=torch.bfloat16),
        *(torch.empty(n, k, dtype=torch.bfloat16) for n in ns),
    )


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


@functools.cache
def _bound_independent(
    shapes: tuple[tuple[int, int, int], ...],
) -> BoundKernel[Any]:
    """``_two_independent_projections`` over roots ``(m, n, k)``."""
    args = tuple(
        t
        for m, n, k in shapes
        for t in (
            torch.empty(m, k, dtype=torch.bfloat16),
            torch.empty(n, k, dtype=torch.bfloat16),
        )
    )
    with cpu_target():
        return _two_independent_projections._bind_isolated(args)


@functools.cache
def _bound(name: str, m: int, k: int, ns: tuple[int, ...]) -> BoundKernel[Any]:
    kernel = {
        "two": _two_projections,
        "three": _three_projections,
        "barrier": _two_projections_barrier,
        "biased": _two_biased_projections,
        "biased_padded": _two_biased_padded_projections,
        "aliased": _two_aliased_projections,
        "column_biased": _two_column_biased_projections,
        "backward": _linear_backward,
        "batched": _two_batched_projections,
        "rank3": _two_rank3_batched_projections,
        "rank3_t": _two_transposed_rank3_projections,
        "rank3_shared_w": _two_shared_weight_rank3_projections,
        "attention": _attention_dp_dv,
        "atom_names": _two_projections_named_like_atoms,
        "bounded_n": _two_projections_bounded_n,
        "disjoint_n": _two_projections_disjoint_n,
    }[name]
    args = _args(m, k, ns)
    if name in ("batched", "rank3", "rank3_t", "rank3_shared_w"):
        # m holds the batch: x is m x 256 x k (m x 16 x k for rank3_t) and
        # each weight m x k x n (one k x n matrix for rank3_shared_w)
        rows = 16 if name == "rank3_t" else 256
        batch = () if name == "rank3_shared_w" else (m,)
        args = (
            torch.empty(m, rows, k, dtype=torch.bfloat16),
            *(torch.empty(*batch, k, n, dtype=torch.bfloat16) for n in ns),
        )
    if name == "attention":
        # m holds the batch, k the sequence, ns the head dim
        (d,) = ns
        args = (
            torch.empty(m, k, d, dtype=torch.bfloat16),
            torch.empty(m, k, d, dtype=torch.bfloat16),
            torch.empty(m, k, k, dtype=torch.bfloat16),
        )
    if name == "backward":
        (no,) = ns
        args = (
            torch.empty(m, k, dtype=torch.bfloat16),
            torch.empty(no, k, dtype=torch.bfloat16),
            torch.empty(m, no, dtype=torch.bfloat16),
        )
    if name in ("biased", "biased_padded", "column_biased"):
        x, *ws = args
        args = (x, *(t for w in ws for t in (w, torch.empty(w.size(0), dtype=w.dtype))))
    with cpu_target():
        return kernel._bind_isolated(args)


def _seeds(bound: BoundKernel[Any]) -> list[helion.Config]:
    with cpu_target(), bound.env:
        return CuteMaterializedMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def _render(bound: BoundKernel[Any], config: helion.Config) -> str:
    with cpu_target():
        return bound.to_code(config)


def _merged_seed(bound: BoundKernel[Any]) -> helion.Config:
    return next(
        seed
        for seed in _seeds(bound)
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    )


@functools.cache
def _merged_stage(name: str, m: int, k: int, ns: tuple[int, ...]) -> str:
    """The one stage module of a bound's merged seed, rendered once."""
    bound = _bound(name, m, k, ns)
    (stage,) = stage_sources(_render(bound, _merged_seed(bound)))
    return stage


def _unmerged(config: helion.Config) -> helion.Config:
    return helion.Config.from_dict(
        {**config.config, TCGEN05_MERGE_ROOTS_CONFIG_KEY: False}
    )


def _kernel_defs(source: str) -> list[ast.FunctionDef]:
    return [
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
    ]


def test_independent_gemm_roots_launch_per_root() -> None:
    # No barrier and no data dependency: each GEMM root owns its tile triple
    # and its launch (the per-root pid types of an ordered chain).
    bound = _bound("two", 1024, 512, (1024, 512))
    state = bound.config_spec._cute_tcgen05_config
    assert len(state.materialized_matmul_block_ids) == 2
    assert surface.region_pid_type_choices(state) is not None
    code = _render(bound, bound.config_spec.default_config())
    assert len(stage_sources(code)) == 2
    assert "_helion_cute_launches = 2" in code


def test_host_aliases_of_arguments_keep_the_per_root_launches() -> None:
    # A root reading an argument through a host name bound to it
    # (``w0a = w0``) is the same GEMM: the ordered launches capture the
    # alias, the very argument object, as they capture a view, and the
    # merged launch runs both roots.
    bound = _bound("aliased", 1024, 512, (1024, 512))
    state = bound.config_spec._cute_tcgen05_config
    assert len(state.materialized_matmul_block_ids) == 2
    code = _render(bound, bound.config_spec.default_config())
    assert len(stage_sources(code)) == 2
    assert "w0a=w0a, w1a=w1a" in code
    (stage,) = stage_sources(_render(bound, _merged_seed(bound)))
    assert stage.count("_launcher(") == 1


def test_a_broadcast_column_bias_captures_per_root_default_and_offers_regions() -> None:
    # A per-row bias in the transposed frame, read through a host view that
    # adds a size-1 and then a stride-0 dimension: no copy, captured like
    # any other view, each root's tcgen05 epilogue adds its column, and both
    # region pipelines and merged launches are offered.
    bound = _bound("column_biased", 64, 512, (1024, 512))
    state = bound.config_spec._cute_tcgen05_config
    assert len(state.materialized_matmul_block_ids) == 2
    assert surface.region_pid_type_choices(state) is not None
    assert any(s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) for s in _seeds(bound))
    code = _render(bound, bound.config_spec.default_config())
    stages = stage_sources(code)
    assert len(stages) == 2
    assert all("tcgen05_acc_pipeline" in stage for stage in stages)
    assert "b0c=b0c, b1c=b1c" in code


def test_gemm_beside_a_pointwise_root_keeps_one_launch() -> None:
    # A matmul-free root keeps the shared launch of the root dispatch.
    with cpu_target():
        bound = _projection_and_pointwise._bind_isolated(
            (
                torch.empty(512, 256, dtype=torch.bfloat16),
                torch.empty(256, 256, dtype=torch.bfloat16),
                torch.empty(4096, dtype=torch.bfloat16),
            )
        )
    state = bound.config_spec._cute_tcgen05_config
    assert not state.materialized_matmul_block_ids
    assert not state.region_merge_search_enabled
    assert not stage_sources(_render(bound, bound.config_spec.default_config()))


def test_dependent_copy_after_bmm_reports_the_scheduling_conflict() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def bmm_then_mask(
        a: torch.Tensor, b: torch.Tensor, ids: torch.Tensor
    ) -> torch.Tensor:
        batch, n, k = a.shape
        rhs = b.transpose(1, 2)
        tmp = a.new_empty((batch, n, n))
        out = torch.empty_like(tmp)
        for z, i, j in hl.tile([batch, n, n]):
            acc = hl.zeros([z, i, j], dtype=torch.float32)
            for t in hl.tile(k):
                acc = torch.baddbmm(acc, a[z, i, t], rhs[z, t, j])
            tmp[z, i, j] = acc
        for z, i, j in hl.tile([batch, n, n]):
            out[z, i, j] = torch.where(
                ids[z, i, None] == ids[z, None, j], tmp[z, i, j], 0.0
            )
        return out

    x = torch.empty(2, 128, 128, dtype=torch.bfloat16)
    ids = torch.empty(2, 128, dtype=torch.int32)
    with (
        cpu_render_target(
            fake_device_sm_count=148, mma_support=default_cute_mma_support()
        ),
        pytest.raises(exc.BackendUnsupported) as error,
    ):
        bmm_then_mask._bind_isolated((x, torch.empty_like(x), ids))
    assert "local grid barriers require a persistent kernel" in str(error.value)
    assert "multi-root kernels do not support persistent" in str(error.value)


def _region_config(
    bound: BoundKernel[Any], tile: tuple[int, int, int], stages: int, **extra: object
) -> dict[str, object]:
    """Every GEMM launch on the two-CTA persistent region pipeline."""
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    count = len(state.materialized_matmul_block_ids)
    config = dict(spec.default_config().config)
    config.update(
        block_sizes=list(tile) * count,
        pid_type="flat",
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_region_pid_types=["persistent_blocked"] * count,
        tcgen05_region_ab_stages=[stages] * count,
        **extra,
    )
    return config


def test_region_launches_take_partial_edge_tiles() -> None:
    # M = 1000 is no whole number of 256-row CTA-pair tiles: the last tile's
    # loads zero-fill and its store clips at row 1000.
    bound = _bound("two", 1000, 512, (1024, 512))
    state = bound.config_spec._cute_tcgen05_config
    config = _region_config(bound, (256, 256, 64), 4)
    assert smem._materialized_paired_stage_limits(state, config) is not None
    with cpu_target():
        code = bound.to_code(helion.Config.from_dict(config))
    assert len(stage_sources(code)) == 2


def test_bias_rows_price_their_row_stage() -> None:
    bound = _bound("biased", 1024, 512, (1024, 512))
    state = bound.config_spec._cute_tcgen05_config
    assert surface.region_pid_type_choices(state) is not None
    assert all(facts.rows for facts in state.materialized_pipeline_facts)
    # The row stage ahead of the accumulator wait takes SMEM from the ring.
    post = smem._materialized_paired_stage_limits(
        state,
        _region_config(
            bound, (256, 256, 64), 4, tcgen05_aux_load_placement="post_acc_wait"
        ),
    )
    pre = smem._materialized_paired_stage_limits(
        state,
        _region_config(
            bound, (256, 256, 64), 4, tcgen05_aux_load_placement="pre_acc_wait"
        ),
    )
    assert post is not None and pre is not None
    assert all(p <= q for p, q in zip(pre, post, strict=True))
    assert pre != post


def test_batched_roots_launch_per_root() -> None:
    bound = _bound("batched", 16, 128, (128, 256))
    state = bound.config_spec._cute_tcgen05_config
    assert len(state.materialized_matmul_block_ids) == 2
    assert surface.region_pid_type_choices(state) is not None
    with cpu_target():
        code = bound.to_code(
            helion.Config.from_dict(_region_config(bound, (256, 128, 64), 2))
        )
    assert len(stage_sources(code)) == 2


def test_independent_gemm_roots_search_the_merged_launch() -> None:
    bound = _bound("three", 1024, 512, (1024, 512, 512))
    state = bound.config_spec._cute_tcgen05_config
    assert len(state.materialized_matmul_block_ids) == 3
    assert state.region_merge_search_enabled
    assert TCGEN05_MERGE_ROOTS_CONFIG_KEY in surface.optional_fragments(
        state, for_search=True
    )
    # The merged seeds run every root on one CTA-pair tile.
    seed = _merged_seed(bound)
    blocks = seed.config["block_sizes"]
    assert blocks[0:3] == blocks[3:6] == blocks[6:9]
    assert seed.config["tcgen05_region_pid_types"] == ["persistent_blocked"] * 3


def test_barrier_phases_merge_with_proved_deps_and_refuse_unproved() -> None:
    # 1. Disjoint fresh outputs across hl.barrier() prove zero inter-phase deps
    #    and retain fresh-allocation TMA output legality.
    bound = _bound("barrier", 1024, 512, (1024, 1024))
    state = bound.config_spec._cute_tcgen05_config
    assert len(state.materialized_matmul_block_ids) == 2
    assert state.region_merge_search_enabled
    assert state.region_phase_deps == ()
    assert state.materialized_output_tma_legal == (True, True)

    # 2. Dependent RAW barrier chain (b2b GEMM): dep_part=0, TMA store,
    #    structured merged_sync wrapper plan, resolved module-level tile-count
    #    constants, PDL launch_dependents suppressed at emission, acquire poll
    #    placed after griddepcontrol_wait, CLC and region split-K refused.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _b2b_barrier(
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

    with cpu_target():
        b2b = _b2b_barrier._bind_isolated(
            (
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16),
                torch.empty((512, 256), dtype=torch.bfloat16),
            )
        )
        b2b_state = b2b.config_spec._cute_tcgen05_config
        assert b2b_state.region_merge_search_enabled
        assert b2b_state.region_phase_deps == ((0, 1, 0),)
        assert b2b_state.materialized_output_tma_legal == (True, True)
        b2b_seed = _merged_seed(b2b)
        b2b_code = _render(b2b, b2b_seed)
        assert "helion_tcgen05_merged_sync" in b2b_code
        assert "_helion_cute_cooperative = True" in b2b_code
        assert "cp_async_bulk_wait_group" in b2b_code
        assert "_tcgen05_dep_ready_p0" in b2b_code
        assert "_TCGEN05_SYNC_TARGET_0" in b2b_code
        assert "_TCGEN05_SYNC_RESET_0" in b2b_code
        stage_src = stage_sources(b2b_code)[0]
        poll_pos = stage_src.index("if not _tcgen05_dep_ready_p0:")
        pdl_pos = stage_src.rindex("cute.arch.griddepcontrol_wait()", 0, poll_pos)
        assert pdl_pos < poll_pos
        clc_cfg = {
            **b2b_seed.config,
            "tcgen05_region_pid_types": ["persistent_clc", "persistent_clc"],
        }
        with pytest.raises(exc.InvalidConfig):
            b2b.config_spec.normalize(clc_cfg, _fix_invalid=False)
        split_cfg = {**b2b_seed.config, "tcgen05_region_split_k": [2, 1]}
        with pytest.raises(exc.InvalidConfig):
            b2b.config_spec.normalize(split_cfg, _fix_invalid=False)
        ewg_cfg = {**b2b_seed.config, "tcgen05_epi_warp_groups": 2}
        with pytest.raises(exc.InvalidConfig):
            b2b.config_spec.normalize(ewg_cfg, _fix_invalid=False)
        assert not _fresh_tensors(b2b.host_function, integer_metadata_calls=True)
        assert _fresh_tensors(
            b2b.host_function, integer_metadata_calls=True, allow_barrier=True
        )

    # 2b. Consumer epilogue reading a producer output (outside MMA A/B loads)
    #     must decline merging because the inter-phase poll only gates the
    #     consumer A/B TMA warp.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _barrier_epilogue_consumer(
        x: torch.Tensor,
        w0: torch.Tensor,
        w1: torch.Tensor,
        residual: torch.Tensor,
    ) -> torch.Tensor:
        m, k = x.size()
        n = w0.size(0)
        h = torch.empty([m, n], dtype=x.dtype, device=x.device)
        y = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            a0 = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                a0 = torch.addmm(a0, x[tm, tk], w0[tn, tk].T)
            h[tm, tn] = (a0 + residual[tm, tn].to(torch.float32)).to(x.dtype)
        hl.barrier()
        for tm2, tn2 in hl.tile([m, n]):
            a1 = hl.zeros([tm2, tn2], dtype=torch.float32)
            for tk2 in hl.tile(k):
                a1 = torch.addmm(a1, x[tm2, tk2], w1[tn2, tk2].T)
            y[tm2, tn2] = (a1 + h[tm2, tn2].to(torch.float32)).to(x.dtype)
        return y

    with cpu_target():
        epi_cons = _barrier_epilogue_consumer._bind_isolated(
            (
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
            )
        )
        epi_state = epi_cons.config_spec._cute_tcgen05_config
        assert len(epi_state.materialized_matmul_block_ids) == 2
        assert not epi_state.region_merge_search_enabled
        assert epi_state.region_phase_deps == ()

    # 3. Argument-aliased WAR/WAW barrier kernel proves dep_part=0.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _war_barrier(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        n = w0.size(0)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], w0[tn, tk].T)
            out[tm, tn] = acc.to(x.dtype)
        hl.barrier()
        for tm2, tn2 in hl.tile([m, n]):
            acc2 = hl.zeros([tm2, tn2], dtype=torch.float32)
            for tk2 in hl.tile(k):
                acc2 = torch.addmm(acc2, x[tm2, tk2], w1[tn2, tk2].T)
            out[tm2, tn2] = acc2.to(x.dtype)
        return out

    with cpu_target():
        war = _war_barrier._bind_isolated(
            (
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
            )
        )
        assert war.config_spec._cute_tcgen05_config.region_phase_deps == ((0, 1, 0),)

    # 4. Unsupported barrier phase (batched GEMM with leading passthrough)
    #    retains per-phase planning but declines merging and refuses
    #    tcgen05_merge_roots=True under strict normalization.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _batched_barrier(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
    ) -> torch.Tensor:
        b, m, k = x.size()
        n = w0.size(1)
        h = torch.empty([b, m, n], dtype=x.dtype, device=x.device)
        y = torch.empty([b, m, n], dtype=x.dtype, device=x.device)
        for tb, tm, tn in hl.tile([b, m, n], block_size=[1, None, None]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tb.begin, tm, tk], w0[tb.begin, tk, tn])
            h[tb.begin, tm, tn] = acc.to(x.dtype)
        hl.barrier()
        for tb2, tm2, tn2 in hl.tile([b, m, n], block_size=[1, None, None]):
            acc2 = hl.zeros([tm2, tn2], dtype=torch.float32)
            for tk2 in hl.tile(n):
                acc2 = torch.addmm(
                    acc2, h[tb2.begin, tm2, tk2], w1[tb2.begin, tk2, tn2]
                )
            y[tb2.begin, tm2, tn2] = acc2.to(x.dtype)
        return y

    with cpu_target():
        unproved = _batched_barrier._bind_isolated(
            (
                torch.empty((2, 256, 256), dtype=torch.bfloat16),
                torch.empty((2, 256, 256), dtype=torch.bfloat16),
                torch.empty((2, 256, 256), dtype=torch.bfloat16),
            )
        )
        u_state = unproved.config_spec._cute_tcgen05_config
        assert len(u_state.materialized_matmul_block_ids) == 2
        assert not u_state.region_merge_search_enabled
        assert TCGEN05_MERGE_ROOTS_CONFIG_KEY not in surface.optional_fragments(
            u_state, for_search=True
        )
        cfg = dict(unproved.config_spec.default_config().config)
        cfg[TCGEN05_MERGE_ROOTS_CONFIG_KEY] = True
        with pytest.raises(exc.InvalidConfig, match="tcgen05_merge_roots"):
            unproved.config_spec.normalize(cfg)

    # 5. Three-phase barrier chain (0 -> 1 -> 2): proves both dependency edges,
    #    allocates 6 sync slots, emits both target/reset constant pairs, and
    #    preserves strict topological order (0, 1, 2) even when phase 2 has a
    #    longer K than phase 0.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _three_phase_barrier(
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

    with cpu_target():
        b3 = _three_phase_barrier._bind_isolated(
            (
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16),
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
            )
        )
        s3 = b3.config_spec._cute_tcgen05_config
        assert s3.region_merge_search_enabled
        assert s3.region_phase_deps == ((0, 1, 0), (1, 2, 0))
        code3 = _render(b3, _merged_seed(b3))
        src3 = stage_sources(code3)[0]
        assert "'num_slots': 6" in src3
        assert "_helion_cute_cooperative = True" in src3
        assert "_TCGEN05_SYNC_TARGET_0" in src3 and "_TCGEN05_SYNC_RESET_0" in src3
        assert "_TCGEN05_SYNC_TARGET_1" in src3 and "_TCGEN05_SYNC_RESET_1" in src3

    # 6. Producer with unaligned SIMT store (bf16 N=130, not 16B aligned) must
    #    emit the 128-thread epilogue barrier ahead of warp 0's release atomic
    #    without cp_async_bulk_wait_group, while partial-M TMA stores emit both.
    with cpu_target():
        b_simt = _war_barrier._bind_isolated(
            (
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((130, 256), dtype=torch.bfloat16),
                torch.empty((130, 256), dtype=torch.bfloat16),
                torch.empty((512, 130), dtype=torch.bfloat16),
            )
        )
        assert b_simt.config_spec._cute_tcgen05_config.region_phase_deps == ((0, 1, 0),)
        src_simt = stage_sources(_render(b_simt, _merged_seed(b_simt)))[0]
        assert "cute.arch.barrier(barrier_id=2, number_of_threads=128)" in src_simt
        assert "cp_async_bulk_wait_group" not in src_simt
        b_partial = _b2b_barrier._bind_isolated(
            (
                torch.empty((500, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16),
                torch.empty((512, 256), dtype=torch.bfloat16),
            )
        )
        src_partial = stage_sources(_render(b_partial, _merged_seed(b_partial)))[0]
        assert "cute.arch.barrier(barrier_id=2, number_of_threads=128)" in src_partial
        assert "cp_async_bulk_wait_group" in src_partial

    # 7. Unmodeled host-tensor op (hl.prefetch) in a barrier phase must be
    #    rejected by the _host_tensor allowlist (declining merging).
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _prefetch_barrier(
        x: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        hdim = w1.size(0)
        n = w2.size(0)
        h = torch.empty([m, hdim], dtype=x.dtype, device=x.device)
        y = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, th in hl.tile([m, hdim]):
            hl.prefetch(x, [tm, 0])
            a1 = hl.zeros([tm, th], dtype=torch.float32)
            for tk in hl.tile(k):
                a1 = torch.addmm(a1, x[tm, tk], w1[th, tk].T)
            h[tm, th] = a1.to(x.dtype)
        hl.barrier()
        for tm2, tn in hl.tile([m, n]):
            a2 = hl.zeros([tm2, tn], dtype=torch.float32)
            for th2 in hl.tile(hdim):
                a2 = torch.addmm(a2, h[tm2, th2], w2[tn, th2].T)
            y[tm2, tn] = a2.to(x.dtype)
        return y

    with cpu_target():
        b_pf = _prefetch_barrier._bind_isolated(
            (
                torch.empty((512, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16),
                torch.empty((512, 256), dtype=torch.bfloat16),
            )
        )
        pf_state = b_pf.config_spec._cute_tcgen05_config
        assert not pf_state.region_merge_search_enabled
        assert pf_state.region_phase_deps == ()


def test_barrier_lora_dep_part_and_swap_ab_merge() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _lora_one_launch(
        x: torch.Tensor,
        w: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        scale: float,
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

    with cpu_target():
        # Large-M 2-CTA: dep_part=1 overlaps part 0 (x @ w.T) with phase 0,
        # polling directly ahead of part 1, with TMA store and cooperative launch.
        bound_2cta = _lora_one_launch._bind_isolated(
            (
                torch.empty((1024, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
                torch.empty((64, 512), dtype=torch.bfloat16),
                torch.empty((512, 64), dtype=torch.bfloat16),
                2.0,
            )
        )
        st = bound_2cta.config_spec._cute_tcgen05_config
        assert st.region_merge_search_enabled
        assert st.region_phase_deps == ((0, 1, 1),)
        assert st.materialized_output_tma_legal == (True, True)
        code_2cta = _render(bound_2cta, _merged_seed(bound_2cta))
        src_2cta = stage_sources(code_2cta)[0]
        assert "helion_tcgen05_merged_sync" in code_2cta
        assert "_helion_cute_cooperative = True" in code_2cta
        assert "tcgen05_c_pipeline" in src_2cta
        assert "cp_async_bulk_wait_group" in src_2cta
        kp0_pos = src_2cta.index("for _tcgen05_kp0 ")
        poll_pos = src_2cta.index("if not _tcgen05_dep_ready_p0:")
        kp1_pos = src_2cta.index("for _tcgen05_kp1 ")
        assert kp0_pos < poll_pos < kp1_pos

        # Skinny-M (M=16, r=16): multi-phase swap_ab swaps both phases and
        # seeds a 1-CTA merged launch with SIMT barrier sync.
        bound_16 = _lora_one_launch._bind_isolated(
            (
                torch.empty((16, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
                torch.empty((16, 512), dtype=torch.bfloat16),
                torch.empty((512, 16), dtype=torch.bfloat16),
                2.0,
            )
        )
        st16 = bound_16.config_spec._cute_tcgen05_config
        assert len(st16.swap_ab_nodes) == 2
        assert st16.region_merge_search_enabled
        assert st16.region_phase_deps == ((0, 1, 1),)
        assert st16.materialized_output_tma_legal == (True, True)
        one_cta_seeds = [
            s
            for s in _seeds(bound_16)
            if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
            and s.config.get("tcgen05_cluster_m") == 1
        ]
        assert one_cta_seeds
        code_16 = _render(bound_16, one_cta_seeds[0])
        src_16 = stage_sources(code_16)[0]
        assert "helion_tcgen05_merged_sync" in code_16
        assert "_helion_cute_cooperative = True" in code_16
        assert "CopyR2GOp" in src_16
        assert "cute.arch.barrier(barrier_id=2, number_of_threads=128)" in src_16
        assert (
            src_16.index("for _tcgen05_kp0 ")
            < src_16.index("if not _tcgen05_dep_ready_p0:")
            < src_16.index("for _tcgen05_kp1 ")
        )

        # Single-root skinny-M GEMM with a scalar epilogue stays unswapped.
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def _single_scaled(
            x: torch.Tensor, w: torch.Tensor, scale: float
        ) -> torch.Tensor:
            m, k = x.size()
            n = w.size(0)
            y = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tn in hl.tile([m, n]):
                acc = hl.zeros([tm, tn], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], w[tn, tk].T)
                y[tm, tn] = (acc * scale).to(x.dtype)
            return y

        b_single = _single_scaled._bind_isolated(
            (
                torch.empty((16, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
                2.0,
            )
        )
        assert not b_single.config_spec._cute_tcgen05_config.swap_ab_nodes

        # Multi-phase skinny-M kernel with an extra side store declines swap_ab.
        @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
        def _lora_with_side_store(
            x: torch.Tensor,
            w: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            side_in: torch.Tensor,
            scale: float,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = x.size()
            n = w.size(0)
            r = a.size(0)
            t = torch.empty([m, r], dtype=x.dtype, device=x.device)
            side_out = torch.empty([m, r], dtype=x.dtype, device=x.device)
            y = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tm, tr in hl.tile([m, r]):
                acc = hl.zeros([tm, tr], dtype=torch.float32)
                for tk in hl.tile(k):
                    acc = torch.addmm(acc, x[tm, tk], a[tr, tk].T)
                t[tm, tr] = (acc * scale).to(x.dtype)
                side_out[tm, tr] = side_in[tm, tr]
            hl.barrier()
            for tm2, tn in hl.tile([m, n]):
                acc2 = hl.zeros([tm2, tn], dtype=torch.float32)
                for tk2 in hl.tile(k):
                    acc2 = torch.addmm(acc2, x[tm2, tk2], w[tn, tk2].T)
                for tq in hl.tile(r):
                    acc2 = torch.addmm(acc2, t[tm2, tq], b[tn, tq].T)
                y[tm2, tn] = acc2.to(x.dtype)
            return y, side_out

        b_side = _lora_with_side_store._bind_isolated(
            (
                torch.empty((16, 512), dtype=torch.bfloat16),
                torch.empty((512, 512), dtype=torch.bfloat16),
                torch.empty((16, 512), dtype=torch.bfloat16),
                torch.empty((512, 16), dtype=torch.bfloat16),
                torch.empty((16, 16), dtype=torch.bfloat16),
                2.0,
            )
        )
        assert not b_side.config_spec._cute_tcgen05_config.swap_ab_nodes


def test_repair_ties_the_launches_to_the_first_root() -> None:
    bound = _bound("two", 1024, 512, (1024, 1024))
    spec = bound.config_spec
    config = dict(_merged_seed(bound).config)
    config["block_sizes"] = [128, 256, 64, 256, 128, 128]
    config["tcgen05_region_pid_types"] = ["persistent_interleaved", "inherit"]
    config["tcgen05_region_ab_stages"] = [4, 6]
    spec.normalize(config, _fix_invalid=True)
    assert config[TCGEN05_MERGE_ROOTS_CONFIG_KEY] is True
    assert config["block_sizes"] == [128, 256, 64, 128, 256, 64]
    assert config["tcgen05_region_pid_types"] == ["persistent_interleaved"] * 2
    assert config["tcgen05_region_ab_stages"] == [4, 4]
    assert (config["tcgen05_cluster_m"], config["tcgen05_cta_group"]) == (2, "two")


def test_roots_with_unlike_edge_tiles_merge_under_combined_edges() -> None:
    # One root ends N whole (1024) and the other ends in a partial tile
    # (520): every root of the merged launch lowers under the launch's
    # combined edge flags, so whole- and partial-tile roots render the same
    # setup and TMA store statements and merge into one launch.
    bound = _bound("two", 1024, 512, (1024, 520))
    merged = [
        seed
        for seed in _seeds(bound)
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    ]
    assert merged
    code = _render(bound, merged[0])
    assert "_helion__two_projections__merged" in code
    # An aligned root beside an odd-row root (85 columns, 170-byte rows, no
    # TMA store) also agrees on the SIMT store even at ab=2, where the
    # aligned root alone would fit the output-edge TMA store.
    odd = _bound("two", 1024, 512, (128, 85))
    odd_merged = next(
        dict(seed.config)
        for seed in _seeds(odd)
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    )
    odd_merged["tcgen05_region_ab_stages"] = [2, 2]
    odd.config_spec.normalize(odd_merged)
    assert "_helion__two_projections__merged" in _render(
        odd, helion.Config(**odd_merged)
    )
    # Whole-N beside partial-N on a 256-wide pair at ab=2: both roots agree
    # on ``tcgen05_plain_narrow_subtile`` instead of splitting on ``covers_n``.
    wide = _bound("two", 256, 512, (512, 520))
    wide_cfg = dict(wide.config_spec.default_config().config) | {
        "block_sizes": [256, 256, 64] * 2,
        "tcgen05_cta_group": "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_region_pid_types": ["persistent_blocked"] * 2,
        "tcgen05_region_ab_stages": [2, 2],
        TCGEN05_MERGE_ROOTS_CONFIG_KEY: True,
    }
    wide.config_spec.normalize(wide_cfg)
    assert "_helion__two_projections__merged" in _render(
        wide, helion.Config(**wide_cfg)
    )


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def _two_col_major_projections(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = x.size()
    y0 = torch.empty([w0.size(0), m], dtype=x.dtype, device=x.device).t()
    y1 = torch.empty([w1.size(0), m], dtype=x.dtype, device=x.device).t()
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
    return y0, y1


def test_column_major_merged_roots_keep_tma_store() -> None:
    # Column-major destinations (``materialized_output_tma_legal`` checked
    # with ``candidate.output_column_major``) keep the TMA store when merged.
    with cpu_target():
        bound = _two_col_major_projections._bind_isolated(
            (
                torch.empty(256, 256, dtype=torch.bfloat16),
                torch.empty(256, 256, dtype=torch.bfloat16),
                torch.empty(256, 256, dtype=torch.bfloat16),
            )
        )
        assert all(bound.config_spec._cute_tcgen05_config.materialized_output_tma_legal)
        merged = next(
            seed
            for seed in _seeds(bound)
            if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
        )
        code = _render(bound, merged)
    assert "_helion__two_col_major_projections__merged" in code
    assert "tma_store" in code and "CopyR2GOp" not in code


def test_skinny_64_row_roots_merge_with_a_partial_n_root_on_one_cta() -> None:
    # bf16 64x4096 into N = (8192, 8): the 64-row one-CTA merged seed takes
    # 64x64x64 at 12 AB stages (129 CTAs, one wave) across the whole 8192
    # root and the partial 8-column root.
    bound = _bound("two", 64, 4096, (8192, 8))
    one_cta = [
        seed
        for seed in _seeds(bound)
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
        and seed.config.get("tcgen05_cluster_m") == 1
    ]
    assert {
        (
            tuple(seed.config["block_sizes"][:3]),
            seed.config["tcgen05_region_ab_stages"][0],
        )
        for seed in one_cta
    } == {((64, 64, 64), 12), ((64, 64, 128), 6)}
    assert "_helion__two_projections__merged" in _render(bound, one_cta[0])


def test_mixed_n_edge_tall_roots_seed_the_narrow_pair_with_deep_ring() -> None:
    # bf16 39200x192 into N = (64, 48, 64): only the middle root ends N
    # partially on 64-wide tiles, and K=192 has 3 k-blocks across 462 pair
    # tiles (multi-wave). The merged seed takes 256x64x64 (not 128x64 or
    # 256x128) with a ring past the 3-step K loop.
    bound = _bound("three", 39200, 192, (64, 48, 64))
    merged = [
        seed
        for seed in _seeds(bound)
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
    ]
    assert len(merged) == 1
    assert merged[0].config["block_sizes"][:3] == [256, 64, 64]
    assert merged[0].config["tcgen05_region_ab_stages"][0] > 3
    assert "_helion__three_projections__merged" in _render(bound, merged[0])


def test_merged_launch_walks_the_concatenated_tiles() -> None:
    m, k, ns = 1024, 512, (1024, 512, 512)
    bound = _bound("three", m, k, ns)
    seed = _merged_seed(bound)
    bm, bn = seed.config["block_sizes"][0:2]
    tiles = [(m // bm) * (n // bn) for n in ns]
    unmerged = _render(bound, _unmerged(seed))
    assert len(stage_sources(unmerged)) == 3
    assert "_helion_cute_launches = 3" in unmerged
    code = _render(bound, seed)
    (stage,) = stage_sources(code)
    # One kernel, one launch, every root's tensors and TMA atoms.
    (kernel,) = _kernel_defs(stage)
    params = [arg.arg for arg in kernel.args.args]
    assert params[:7] == ["x", "w0", "y0", "w1", "y1", "w2", "y2"]
    for root in range(3):
        assert f"tma_atom_a_r{root}" in params
        assert f"tcgen05_tma_store_atom_r{root}" in params
    assert stage.count("_launcher(") == 1
    assert f"min({sum(tiles)}, max(1, _NUM_SM // 2))" in stage
    assert "_helion_cute_launches" not in code
    # Each role's scheduler walks the tiles of all roots, two CTAs per tile,
    # and each tile counts from the first one of the root that owns it.
    problem = f"PersistentTileSchedulerParams(({2 * sum(tiles)}, 1, 1), (2, 1, 1))"
    roles = stage.count("while tcgen05_role_local_")
    assert roles == 3
    assert stage.count(problem) == roles
    assert (
        stage.count(
            "tcgen05_merged_tile = tcgen05_role_local_0_work_tile.tile_idx[0]"
            " >> cutlass.Int32(1)"
        )
        == 1
    )
    for start in (tiles[0], tiles[0] + tiles[1]):
        assert stage.count(f"tcgen05_merged_tile >= cutlass.Int32({start})") == roles
        assert (
            stage.count(f"virtual_pid = tcgen05_merged_tile - cutlass.Int32({start})")
            == roles
        )
    # The host wrapper builds every root's atoms over its own tensors.
    plans_line = next(
        line for line in stage.splitlines() if "_helion_cute_wrapper_plans = " in line
    )
    plans = ast.literal_eval(plans_line.split(" = ", 1)[1])
    ab = [plan for plan in plans if plan["kind"] == "tcgen05_ab_tma"]
    d = [plan for plan in plans if plan["kind"] == "tcgen05_d_tma"]
    assert [(plan["lhs_idx"], plan["rhs_idx"]) for plan in ab] == [
        (0, 1),
        (0, 3),
        (0, 5),
    ]
    assert [plan["d_idx"] for plan in d] == [2, 4, 6]
    assert [plan["n_size"] for plan in ab] == list(ns)


def _roles(stage: str) -> list[str]:
    """The tile loops of the load, the MMA and the epilogue warps."""
    return re.split(r"while tcgen05_role_local_\d_work_tile", stage)[1:]


def test_products_with_unlike_ends_run_one_body() -> None:
    # The rows of a product end where its last tile does, 308 or 64, and TMA copies with
    # the descriptors of its own matrices:
    #
    #     tcgen05_root_end = cutlass.Int32(308)
    #     tma_atom_a_at = _helion_tc_pro.descriptor_address(tma_atom_a_r0, tma_atom_a_r0)
    #     if tcgen05_merged_tile >= cutlass.Int32(24):
    #         tcgen05_root_end = cutlass.Int32(64)
    #         tma_atom_a_at = _helion_tc_pro.descriptor_address(tma_atom_a_r1, tma_atom_a_r0)
    #
    # With a body for each, the launch takes longer the more code the products have.
    bound = _bound_independent(((308, 1024, 512), (64, 512, 256)))
    (stage,) = stage_sources(_render(bound, _merged_seed(bound)))
    load, mma, epilogue = _roles(stage)
    assert mma.count("cute.gemm(") == 1
    assert epilogue.count("cute.copy(tcgen05_tma_store_atom_r") == 1
    assert not re.search(r"cute\.copy\(tma_atom_[ab]_r1", load)
    for atom, role in (("tma_atom_a", load), ("tcgen05_tma_store_atom", epilogue)):
        for root in range(2):
            assert (
                f"{atom}_at = _helion_tc_pro.descriptor_address({atom}_r{root}, "
                in role
            )
        copies = re.findall(rf"cute\.copy\({atom}_r0, .*", role)
        assert copies
        for line in copies:
            assert f"tma_desc_ptr=_helion_tc_pro.descriptor_at({atom}_at)" in line
    for end in (308, 64):
        assert f"tcgen05_root_end = cutlass.Int32({end})" in load


def test_an_axis_with_tiles_in_one_product_alone_runs_the_same_body() -> None:
    # The 64 columns of the first product are one tile. Its coordinate tensor has no stride
    # along them, and with that every tile of the second one would load the first columns
    # of its matrix. So the body reads the coordinates of the second.
    bound = _bound_independent(((1024, 64, 512), (1024, 512, 512)))
    seed = next(
        seed
        for seed in _seeds(bound)
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) and seed.block_sizes[1] == 64
    )
    (stage,) = stage_sources(_render(bound, seed))
    load = _roles(stage)[0]
    assert "tma_gB = tma_gB_all_r1[" in load
    assert "tma_gB = tma_gB_all_r0[" not in load
    assert "same_coordinates(tma_gB_all_r1, tma_gB_all_r0)" in load


def test_products_with_epilogues_of_their_own_keep_a_body_each() -> None:
    # A bias row is a tensor of the product, and no descriptor stands for it. The load and
    # the MMA are the same for both.
    load, mma, epilogue = _roles(_merged_stage("biased", 1024, 512, (1024, 512)))
    assert mma.count("cute.gemm(") == 1
    assert not re.search(r"cute\.copy\(tma_atom_[ab]_r1", load)
    assert epilogue.count("cute.copy(tcgen05_tma_store_atom_r") == 2
    assert "tcgen05_tma_store_atom_at" not in epilogue


def _tile_root(root: int, rows: int) -> shared_tile_body.TileRoot:
    return shared_tile_body.TileRoot(
        own={f"out_r{root}": "out", f"tma_atom_a_r{root}": "tma_atom_a"},
        extents=(rows, 64, 512, 1),
        tile=(128, 64, 64, 1),
        plans="",
    )


_BODY = "pid = virtual_pid\noffset = pid * _BLOCK_SIZE_0\n"


@pytest.mark.parametrize(
    "case",
    ["same", "constant", "own_tensor", "carried", "atom", "picked", "int64"],
)
def test_one_body_needs_the_same_code(case: str) -> None:
    """Which statements two roots may share, on code of a few lines."""
    line = {
        "same": "x = offset < cutlass.Int32({end})",
        # A tile of 64 or 128 can be a constant expression of CuTe.
        "constant": "x = cute.local_tile(t, ({end}, 64))",
        "own_tensor": "x = out_r{root}[offset]",
        # A count that every tile adds to is one variable of both roots.
        "carried": "count = count + cutlass.Int32({end})",
        "atom": "x = tma_atom_a_r{root}.smem_layout",
        "picked": "cute.copy(tma_atom_a_r{root}, t, t, tma_desc_ptr=other)",
        "int64": "x = offset < cutlass.Int64({end})",
    }[case]
    bodies = [
        ast.parse(_BODY + line.format(root=root, end=64 * (root + 1))).body
        for root in range(2)
    ]
    codes = shared_tile_body.shared_bodies(
        "unit",
        [0, 2],
        bodies,
        [_tile_root(root, 256) for root in range(2)],
        {"count", "cute", "cutlass", "t", "other"},
        str,
        "rt",
    )
    assert bool(codes) == (case == "same")


@pytest.mark.parametrize("order", ([0, 1, 2], [2, 1, 0], [1, 2, 0]))
def test_the_tiles_of_unlike_roots_run_their_own_code(order: list[int]) -> None:
    # Roots 0 and 2 share a code, and root 1 stores into a tensor of its own. The one
    # test finds the tiles of 0 and 2 on both sides of those of 1:
    #
    #     if (unit >= cutlass.Int32(0) and unit < cutlass.Int32(2)) or (
    #         unit >= cutlass.Int32(5) and unit < cutlass.Int32(9)
    #     ):
    counts, ends = [2, 3, 4], [200, 300, 500]
    lines = [f"seen.append((offset, offset < cutlass.Int32({end})))" for end in ends]
    lines[1] = "seen.append((offset, out_r1))"
    # (A root's code reads this name, so that the end of the tiles gets another.)
    lines = [f"{line}\nseen.append(tcgen05_root_end)" for line in lines]
    taken = {"tcgen05_root_end"}
    code = merged_roots._unit_decode(
        "unit",
        order,
        counts,
        [ast.parse(_BODY + line).body for line in lines],
        list(itertools.starmap(_tile_root, enumerate(ends))),
        merged_roots._Renames([{}, {}, {}], taken).fresh,
        "rt",
    )
    source = ast.unparse(ast.Module(body=code, type_ignores=[]))
    assert source.count("virtual_pid = unit") == 3
    assert source.count(" and unit < ") == (2 if order[1] == 1 else 0)
    unit = 0
    for root in order:
        for tile in range(counts[root]):
            seen: list[object] = []
            names = {
                "unit": unit,
                "seen": seen,
                "cutlass": SimpleNamespace(Int32=int),
                "_BLOCK_SIZE_0": 128,
                "out_r1": "own",
                "tcgen05_root_end": "the kernel's",
            }
            exec(source, names)
            offset = 128 * tile
            own = "own" if root == 1 else offset < ends[root]
            assert seen == [(offset, own), "the kernel's"]
            unit += 1


@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_a_merged_tile_has_the_type_of_the_indices(index_dtype: torch.dtype) -> None:
    """The scheduler counts in Int32. A tile of an output of more than 2**31 elements
    can start beyond that."""
    kernel = helion.kernel(
        _two_projections.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=index_dtype,
    )
    with cpu_target():
        bound = kernel._bind_isolated(_args(1024, 512, (1024, 512)))
    tile = "tcgen05_role_local_0_work_tile.tile_idx[0]"
    if index_dtype == torch.int64:
        tile = f"cutlass.Int64({tile})"
    code = _render(bound, _merged_seed(bound))
    assert f"tcgen05_merged_tile = {tile} >> cutlass.Int32(1)" in code


def test_roots_that_fit_one_wave_keep_the_persistent_loop() -> None:
    # Each root alone is 4 CTA-pair tiles, which one wave runs one tile per
    # CTA (no scheduler walk); merged, a CTA may run tiles of several roots.
    bound = _bound("two", 256, 512, (256, 256))
    code = _render(bound, _merged_seed(bound))
    (stage,) = stage_sources(code)
    assert stage.count("while tcgen05_role_local_") == 3


@functools.cache
def _stage_pair() -> tuple[tuple[str, ...], tuple[str, ...]]:
    # Roots of several waves each: their own launches walk their tiles with
    # the persistent loop the merge needs.
    bound = _bound("two", 4096, 512, (4096, 4096))
    code = _render(bound, _unmerged(_merged_seed(bound)))
    sources = stage_sources(code)
    names = re.findall(r"_helion_cute_region_\d+_module\.(\w+)\(", code)
    assert len(sources) == len(names) == 2
    return tuple(sources), tuple(names)


def test_merge_of_the_rendered_stages_is_deterministic() -> None:
    sources, names = _stage_pair()
    first, plans = merged_roots.merge_stage_sources(sources, names, merged_name="m")
    again, _plans = merged_roots.merge_stage_sources(sources, names, merged_name="m")
    assert first == again
    assert len(plans) == 4
    ast.parse(first)


def test_merge_refuses_roots_that_differ_in_an_effect() -> None:
    sources, names = _stage_pair()
    # A second root whose setup initializes its barriers differently cannot
    # share the first root's pipeline.
    altered = sources[1].replace(
        "cute.arch.mbarrier_init(tcgen05_l2_warm_release, 1)",
        "cute.arch.mbarrier_init(tcgen05_l2_warm_release, 2)",
        1,
    )
    if altered == sources[1]:
        altered = re.sub(
            r"num_stages=(\d+)",
            lambda m: f"num_stages={int(m.group(1)) + 1}",
            sources[1],
            count=1,
        )
    assert altered != sources[1]
    with pytest.raises(merged_roots._Refused, match="differ"):
        merged_roots.merge_stage_sources([sources[0], altered], names, merged_name="m")


def test_merge_refuses_roots_whose_hosts_differ() -> None:
    # A host statement only the second root has (a guard before its launch)
    # would be dropped from the merged host, which is the first root's.
    sources, names = _stage_pair()
    altered = sources[1].replace(
        "\n    _launcher(",
        "\n    if x.size(0) < 0:\n        raise RuntimeError('guard')\n    _launcher(",
        1,
    )
    assert altered != sources[1]
    with pytest.raises(merged_roots._Refused, match="host statement"):
        merged_roots.merge_stage_sources([sources[0], altered], names, merged_name="m")


def test_merge_shares_layout_statements_but_not_views_of_tensors() -> None:
    def merge(source: str, tensors: set[str]) -> list[str]:
        renames = merged_roots._Renames([{}, {}], set())
        renames.tensor.update(tensors)
        blocks = [ast.parse(source.format(r=root)).body for root in range(2)]
        return [
            ast.unparse(stmt) for stmt in merged_roots._merge_blocks(blocks, renames)
        ]

    # A buffer sized from the roots' operand layouts (one size) is shared;
    # a method of a root's own layout object runs once per root.
    assert merge(
        "sA_layout = make_smem_layout_a(a{r})\n"
        "tiled_mma = make_trivial_tiled_mma(a{r})\n"
        "smem = alloc_smem(cosize(sA_layout))\n"
        "tiled_mma.set(acc, False)",
        set(),
    ) == [
        "sA_layout_r0 = make_smem_layout_a(a0)",
        "sA_layout_r1 = make_smem_layout_a(a1)",
        "tiled_mma_r0 = make_trivial_tiled_mma(a0)",
        "tiled_mma_r1 = make_trivial_tiled_mma(a1)",
        "smem = alloc_smem(cosize(sA_layout_r0))",
        "tiled_mma_r0.set(acc, False)",
        "tiled_mma_r1.set(acc, False)",
    ]
    # A view of a root's own output stays the root's own, also when a layout
    # builds it (``thr_mma.partition_C(gC)``): a statement with effects on it
    # is no shared layout statement and refuses the merge.
    with pytest.raises(merged_roots._Refused, match="statement with effects"):
        merge(
            "thr_mma = make_trivial_tiled_mma(a{r})\n"
            "gC = local_tile(y{r}, tile)\n"
            "tcgc = thr_mma.partition_C(gC)\n"
            "ttr = thr_copy.partition_D(tcgc)",
            {"y0", "y1"},
        )
    # So does a view of an input every root reads alike (``x``), taken
    # through a root's own layout object.
    with pytest.raises(merged_roots._Refused, match="statement with effects"):
        merge(
            "thr_copy = make_trivial_tiled_mma(a{r})\n"
            "x_view = make_tensor(x.iterator, layout)\n"
            "v = partition_S(thr_copy, x_view)",
            {"x"},
        )


def test_merge_refuses_a_tile_body_read_of_a_conditional_copy() -> None:
    sources, names = _stage_pair()

    def probed(source: str, value: int) -> str:
        # Setup that gives ``probe`` a per-root value under a condition, and
        # a tile body that reads it: the merged tile body would read the
        # value from before the condition.
        module = ast.parse(source)
        (kernel,) = [
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef)
            and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
        ]
        kernel.body[0:0] = ast.parse(
            f"probe = 0\nif cutlass.const_expr(True):\n    probe = {value}"
        ).body
        loop = next(
            node
            for node in ast.walk(kernel)
            if isinstance(node, ast.While) and "work_tile" in ast.unparse(node.test)
        )
        loop.body.insert(1, ast.parse("probe_use = probe").body[0])
        return ast.unparse(module)

    with pytest.raises(merged_roots._Refused, match="read after it"):
        merged_roots.merge_stage_sources(
            [probed(sources[0], 1), probed(sources[1], 2)], names, merged_name="m"
        )

    def role_local(source: str, value: int) -> str:
        # A per-root value bound in a role block's prelude (only that role's
        # warps run it) and read after the block.
        module = ast.parse(source)
        (kernel,) = [
            node
            for node in module.body
            if isinstance(node, ast.FunctionDef)
            and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
        ]
        at = next(
            i
            for i, stmt in enumerate(kernel.body)
            if merged_roots._role_index(stmt) is not None
        )
        cast("ast.If", kernel.body[at]).body.insert(
            0, ast.parse(f"probe = {value}").body[0]
        )
        kernel.body.insert(at + 1, ast.parse("probe_use = probe").body[0])
        return ast.unparse(module)

    with pytest.raises(merged_roots._Refused, match="read after it"):
        merged_roots.merge_stage_sources(
            [role_local(sources[0], 1), role_local(sources[1], 2)],
            names,
            merged_name="m",
        )


def test_bias_rows_run_the_merged_launch() -> None:
    # A bias row per root: the region launches price its pre-accumulator-wait
    # row stage, so the roots run the persistent two-CTA pipeline and merge.
    bound = _bound("biased", 1024, 512, (1024, 512))
    state = bound.config_spec._cute_tcgen05_config
    assert surface.region_pid_type_choices(state) is not None
    assert all(f.rows for f in state.materialized_pipeline_facts)
    seed = _merged_seed(bound)
    assert seed.config["tcgen05_aux_load_placement"] == "pre_acc_wait"
    stage = _merged_stage("biased", 1024, 512, (1024, 512))
    (kernel,) = _kernel_defs(stage)
    params = [arg.arg for arg in kernel.args.args]
    assert params[:7] == ["x", "w0", "y0", "b0", "w1", "y1", "b1"]
    assert stage.count("_launcher(") == 1


def test_longest_k_root_leads_the_merged_tiles() -> None:
    # dW = dY^T X runs K = tokens (4096) per tile, dX = dY W K = 1024: the
    # wgrad tiles come first, so the cheap dgrad tiles end the walk.
    t, ki, no = 4096, 1024, 1024
    bound = _bound("backward", t, ki, (no,))
    seed = _merged_seed(bound)
    bm, bn = seed.config["block_sizes"][0:2]
    wgrad_tiles = -(-no // bm) * -(-ki // bn)
    stage = _merged_stage("backward", t, ki, (no,))
    assert f"tcgen05_merged_tile < cutlass.Int32({wgrad_tiles})" in stage
    assert f"virtual_pid = tcgen05_merged_tile - cutlass.Int32({wgrad_tiles})" in stage
    first = stage.index("virtual_pid = tcgen05_merged_tile\n")
    assert stage.index("tma_atom_a_r1", first) < stage.index("tma_atom_a_r0", first)


def test_roots_with_other_operand_major_modes_share_one_ring() -> None:
    # dgrad (K-major A) and wgrad (MN-major A) on one tile: each root keeps
    # its tiled MMA and SMEM layouts, over one A ring, one B ring and one AB
    # pipeline sized from the first root's layouts (both are one size).
    stage = _merged_stage("backward", 4096, 1024, (1024,))
    assert "OperandMajorMode.K, cute.nvgpu.OperandMajorMode.MN" in stage
    assert "OperandMajorMode.MN, cute.nvgpu.OperandMajorMode.MN" in stage
    assert stage.count("tiled_mma_r0 = ") == stage.count("tiled_mma_r1 = ") == 1
    assert stage.count("smem_a = cute.arch.alloc_smem(") == 1
    assert "cute.cosize(sA_layout_r0.outer)" in stage
    assert "cute.recast_ptr(smem_a, sA_layout_r1.inner" in stage
    assert stage.count("tcgen05_ab_pipeline = ") == 1
    assert stage.count("_launcher(") == 1


def test_batched_roots_walk_the_batch_in_the_merged_tiles() -> None:
    # bmm roots (one batch per tile): each root's scheduler problem carries
    # its batch, and the merged problem counts every batch's tiles.
    batch, k, ns = 16, 128, (128, 256)
    bound = _bound("batched", batch, k, ns)
    state = bound.config_spec._cute_tcgen05_config
    assert state.materialized_matmul_batches == (batch, batch)
    seed = _merged_seed(bound)
    bm, bn = seed.config["block_sizes"][0:2]
    tiles = sum(batch * -(-256 // bm) * -(-n // bn) for n in ns)
    (stage,) = stage_sources(_render(bound, seed))
    assert f"PersistentTileSchedulerParams(({2 * tiles}, 1, 1), (2, 1, 1))" in stage
    assert stage.count("_launcher(") == 1


def test_rank3_batched_roots_walk_the_batch_in_the_merged_tiles() -> None:
    # helion.inductor's bmm form: each operand tile is rank 3, its leading
    # batch tile pinned to one batch entry, and the roots plan, launch and
    # merge as the rank-2 form's do (the batch an index, ``tile_b.begin``).
    batch, k, ns = 16, 128, (128, 256)
    bound = _bound("rank3", batch, k, ns)
    state = bound.config_spec._cute_tcgen05_config
    assert state.materialized_matmul_batches == (batch, batch)
    seed = _merged_seed(bound)
    blocks = seed.config["block_sizes"]
    assert blocks[0] == blocks[4] == 1
    bm, bn = blocks[1:3]
    tiles = sum(batch * -(-256 // bm) * -(-n // bn) for n in ns)
    (stage,) = stage_sources(_render(bound, seed))
    assert f"PersistentTileSchedulerParams(({2 * tiles}, 1, 1), (2, 1, 1))" in stage
    assert stage.count("_launcher(") == 1


def test_skinny_transposed_rank3_roots_launch_per_root() -> None:
    # M = 16 computed transposed: each root is a 128 x 16 tcgen05 GEMM per
    # batch entry on a launch of its own, where the shared launch of both
    # roots had only the SIMT lowering.
    bound = _bound("rank3_t", 64, 128, (128, 128))
    state = bound.config_spec._cute_tcgen05_config
    assert state.materialized_matmul_batches == (64, 64)
    with cpu_target():
        code = bound.to_code(bound.config_spec.default_config())
    stages = stage_sources(code)
    assert len(stages) == 2
    assert all("make_trivial_tiled_mma" in stage for stage in stages)


def _region_seeds(bound: BoundKernel[Any]) -> list[helion.Config]:
    """The seeds that run every GEMM launch on a persistent region pipeline."""
    return [
        seed for seed in _seeds(bound) if seed.config.get("tcgen05_region_pid_types")
    ]


def test_skinny_transposed_rank3_roots_run_the_one_cta_pipeline() -> None:
    # The roots' 16-row outputs fit no CTA-pair tile (the pair's region
    # pipeline takes N of 64 to 256), so the region seeds run the one-CTA
    # persistent pipeline: per root on its 64 x 16 tile, and both roots as
    # one merged launch on the 128 x 16 tile, which walks the two roots'
    # 2 x 64 tiles with clusters of one CTA.
    bound = _bound("rank3_t", 64, 128, (128, 128))
    seeds = _region_seeds(bound)
    assert seeds
    assert all(
        seed.config["tcgen05_cta_group"] == "auto"
        and seed.config["tcgen05_cluster_m"] == 1
        for seed in seeds
    )
    per_root = next(
        s for s in seeds if not s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY)
    )
    merged = next(s for s in seeds if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY))
    assert per_root.config["block_sizes"][1:3] == [64, 16]
    assert merged.config["block_sizes"][1:3] == [128, 16]
    stages = stage_sources(_render(bound, per_root))
    assert len(stages) == 2
    assert all("PersistentTileSchedulerParams((64, " in stage for stage in stages)
    (stage,) = stage_sources(_render(bound, merged))
    assert "PersistentTileSchedulerParams((128, 1, 1), (1, 1, 1))" in stage
    assert stage.count("_launcher(") == 1


def test_one_cta_region_rings_fit_their_budgets() -> None:
    # 128 x 16 x 128 tiles keep 36 KB of operands a stage: past five stages
    # the merged one-CTA launch exceeds its shared memory, so repair clamps
    # the rings to the budget and a strict normalization refuses them.
    bound = _bound("rank3_t", 64, 128, (128, 128))
    spec = bound.config_spec
    merged = next(
        seed
        for seed in _region_seeds(bound)
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY)
        and seed.config["block_sizes"][3] == 128
    )
    config = {**merged.config, "tcgen05_region_ab_stages": [8, 8]}
    strict = dict(config)
    spec.normalize(config, _fix_invalid=True)
    assert config["tcgen05_region_ab_stages"] == [5, 5]
    with pytest.raises(
        exc.InvalidConfig, match="exceed their complete per-region SMEM budgets"
    ):
        spec.normalize(strict)


def test_a_launch_without_room_for_a_stage_declines_the_one_cta_schedule(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A flat launch beside a persistent one keeps its ring in the chain's
    # flat arena.  Where that arena leaves no room for one AB stage (here by
    # fiat), the one-CTA schedule declines, as the two-CTA schedule's proof
    # does: repair drops the region schedule instead of keeping a launch at
    # a depth of one its budget refuses, and a strict normalization refuses
    # the config.
    bound = _bound("rank3_t", 64, 128, (128, 128))
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    per_root = next(
        seed
        for seed in _region_seeds(bound)
        if not seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY)
    )
    config = {
        **per_root.config,
        "tcgen05_region_pid_types": ["persistent_blocked", "inherit"],
    }
    assert smem._materialized_one_cta_stage_limits(state, config) is not None
    measured = smem._flat_region_ab_stage_limits

    def no_room_in_the_second(
        state: object, config: dict[str, object]
    ) -> list[int] | None:
        limits = measured(state, config)  # type: ignore[arg-type]
        return None if limits is None else [limits[0], 0]

    monkeypatch.setattr(smem, "_flat_region_ab_stage_limits", no_room_in_the_second)
    assert smem._materialized_one_cta_stage_limits(state, config) is None
    strict = dict(config)
    spec.normalize(config, _fix_invalid=True)
    assert "tcgen05_region_pid_types" not in config
    with pytest.raises(exc.InvalidConfig, match="proved per-region budgets"):
        spec.normalize(strict)


def test_roots_with_cta_pair_seeds_take_no_one_cta_seeds() -> None:
    # 256-row roots fit the CTA pair's region tiles: their seeds stay on the
    # pair, per root and merged, as before the one-CTA pipeline.
    bound = _bound("rank3", 16, 128, (128, 256))
    seeds = _region_seeds(bound)
    assert any(s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) for s in seeds)
    assert all(
        seed.config["tcgen05_cta_group"] == "two"
        and seed.config["tcgen05_cluster_m"] == 2
        for seed in seeds
    )


def test_rank3_roots_against_a_shared_weight_launch_per_root() -> None:
    # Rank-3 A tiles against a rank-2 shared weight B without a batch mode:
    # ``analyze_pipeline_smem_facts`` admits the mixed rank-(3, 2) operands,
    # so the roots expose persistent region schedules (per-root and merged)
    # alongside the per-root default launch on tcgen05.
    bound = _bound("rank3_shared_w", 16, 128, (128, 256))
    state = bound.config_spec._cute_tcgen05_config
    assert state.materialized_matmul_batches == (16, 16)
    assert surface.region_pid_type_choices(state) == (
        "inherit",
        "persistent_blocked",
        "persistent_interleaved",
    )
    with cpu_target():
        default_code = bound.to_code(bound.config_spec.default_config())
        merged_code = bound.to_code(_merged_seed(bound))
    default_stages = stage_sources(default_code)
    assert len(default_stages) == 2
    assert all("make_trivial_tiled_mma" in stage for stage in default_stages)
    merged_stages = stage_sources(merged_code)
    assert len(merged_stages) == 1
    assert "make_trivial_tiled_mma" in merged_stages[0]


def test_transposed_host_views_launch_and_merge() -> None:
    # dP = dO V^T and dV = P^T dO read V and P through transposed views made
    # on the host: the ordered launches capture each view and pass it to the
    # stage that reads it.  dP's K is one block; the merged ring is as deep
    # as dV's K and the budgets allow, since dP refills it from its next tiles.
    bound = _bound("attention", 8, 512, (64,))
    state = bound.config_spec._cute_tcgen05_config
    assert len(state.materialized_matmul_block_ids) == 2
    seed = _merged_seed(bound)
    assert seed.config["block_sizes"][2] == 64
    assert seed.config["tcgen05_region_ab_stages"][0] > 1
    (stage,) = stage_sources(_render(bound, seed))
    assert stage.count("_launcher(") == 1


def test_merge_renames_around_the_kernel_names() -> None:
    # A tensor argument named like root 0's renamed TMA atom keeps its name;
    # the atom takes another one.
    bound = _bound("atom_names", 1024, 512, (1024, 512))
    (stage,) = stage_sources(_render(bound, _merged_seed(bound)))
    (kernel,) = _kernel_defs(stage)
    params = [arg.arg for arg in kernel.args.args]
    assert params[0] == "tma_atom_a_r0"
    assert len(params) == len(set(params))


def test_merge_refuses_a_differing_store_and_renames_warm_up_locals() -> None:
    def statements(source: str) -> list[ast.stmt]:
        return ast.parse(source).body

    def merge(blocks: list[list[ast.stmt]]) -> list[str]:
        renames = merged_roots._Renames([{}, {}], set())
        return [
            ast.unparse(stmt) for stmt in merged_roots._merge_blocks(blocks, renames)
        ]

    def per_root(source: str) -> list[list[ast.stmt]]:
        return [statements(source.format(r=root)) for root in range(2)]

    with pytest.raises(merged_roots._Refused):
        merge(per_root("buf[0] = a{r}"))
    # One block under the common test, each root's line in its own local.
    assert merge(
        per_root("if warp == 0:\n    line = base + a{r}\n    cute.prefetch(line)")
    ) == [
        (
            "if warp == 0:\n"
            "    line_r0 = base + a0\n"
            "    line_r1 = base + a1\n"
            "    cute.prefetch(line_r0)\n"
            "    cute.prefetch(line_r1)"
        )
    ]
    # Both branches of an if read the names as they stood before it.
    assert merge(
        per_root(
            "line = base\nif warp == 0:\n    line = line + a{r}\n"
            "else:\n    line = line + b{r}"
        )
    ) == [
        "line = base",
        (
            "if warp == 0:\n    line_r0 = line + a0\n    line_r1 = line + a1\n"
            "else:\n    line_r0 = line + b0\n    line_r1 = line + b1"
        ),
    ]
    # A warm-up whose headers differ is copied per root: each copy reads its
    # own local after assigning it, and a block that reads a name before it
    # assigns its copy (which would read the copy unbound) is refused.
    assert merge(
        per_root("if warp < {r} + 1:\n    line = base + 64\n    cute.prefetch(line)")
    ) == [
        "if warp < 0 + 1:\n    line_r0 = base + 64\n    cute.prefetch(line_r0)",
        "if warp < 1 + 1:\n    line_r1 = base + 64\n    cute.prefetch(line_r1)",
    ]
    with pytest.raises(merged_roots._Refused, match="reads a name before it assigns"):
        merge(
            per_root(
                "line = base\nif warp < {r} + 1:\n    line = line + 64\n"
                "    cute.prefetch(line)"
            )
        )
    # Inner warm-ups in both branches keep their locals to themselves.
    nested = (
        "if warp == 0:\n    if lane == 0:\n        line = a{r}\n"
        "        cute.prefetch(line)\n"
        "else:\n    if lane == 0:\n        line = b{r}\n"
        "        cute.prefetch(line)"
    )
    assert len(merge(per_root(nested))) == 1
    # A per-root copy made under a condition and read after it would be
    # unset on the path that skipped the assignment: refused, whether one
    # branch, both, or a shared rebind on the other branch assigns it.
    for source in (
        "line = base\nif warp == 0:\n    line = line + a{r}\ncute.prefetch(line)",
        "if warp == 0:\n    line = a{r}\nelse:\n    line = b{r}\ncute.prefetch(line)",
        (
            "line = base\nif warp == 0:\n    line = c\nelse:\n    line = line + b{r}\n"
            "cute.prefetch(line)"
        ),
    ):
        with pytest.raises(merged_roots._Refused, match="read after it"):
            merge(per_root(source))
    # A per-root value carried across the iterations of a merged loop, also
    # through an assignment under a condition, has no merged form: refused.
    for source in (
        "off = 0\nfor i in cutlass.range_constexpr(2):\n    off = off + s{r}",
        (
            "off = 0\nfor i in cutlass.range_constexpr(2):\n    if i == 0:\n"
            "        off = 0\n    off = off + s{r}\nresult = off"
        ),
    ):
        with pytest.raises(merged_roots._Refused, match="carried across a merged loop"):
            merge(per_root(source))
    # A body that may not run (a loop, an elected thread) binds no name for
    # sure: its assignment leaves the poison of an earlier conditional copy.
    # (The bodies differ per root, so the statement is merged body by body.)
    for body in (
        "for i in cutlass.range_constexpr(n):\n    cute.prefetch(a{r})\n    line = 5",
        "with cute.arch.elect_one():\n    cute.prefetch(a{r})\n    line = 5",
    ):
        with pytest.raises(merged_roots._Refused, match="read after it"):
            merge(
                per_root(
                    "line = base\nif warp == 0:\n    line = a{r}\n"
                    + body
                    + "\ncute.prefetch(line)"
                )
            )
    # An augmented assignment that differs per root is no plain assignment.
    with pytest.raises(merged_roots._Refused, match="statement with effects"):
        merge(
            per_root("off = 0\nfor i in cutlass.range_constexpr(2):\n    off += s{r}")
        )
    # A per-iteration temporary (assigned before it is read) is no carry.
    temporary = (
        "for i in cutlass.range_constexpr(2):\n"
        "    line = base{r} + i\n    cute.prefetch(line)"
    )
    assert "line_r0 = base0 + i" in merge(per_root(temporary))[0]


def test_overshoot_keeps_user_bounds_and_flat_ceilings() -> None:
    # The N block registered as (16, 16) keeps its range; the free one may
    # run the persistent region pipeline's 256-wide tile over 16 columns,
    # but a flat launch of that root takes the planner's ceiling back.
    bound = _bound("bounded_n", 1024, 512, (16, 16))
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    (_m0, n0, _k0), (_m1, n1, _k1) = state.materialized_matmul_block_ids
    assert spec.block_sizes.block_id_lookup(n0).max_size == 16
    assert spec.block_sizes.block_id_lookup(n1).max_size == 256
    assert state.region_overshoot_ceilings[n1] == 16
    config = dict(spec.default_config().config)
    index = spec.block_sizes.block_id_to_index(n1)
    config["block_sizes"][index] = 128
    config["tcgen05_region_pid_types"] = ["inherit", "inherit"]
    strict = copy.deepcopy(config)
    spec.normalize(config, _fix_invalid=True)
    assert config["block_sizes"][index] == 16
    with pytest.raises(exc.InvalidConfig, match="flat launch"):
        spec.normalize(strict)


def test_repair_rejects_roots_that_disagree() -> None:
    bound = _bound("two", 1024, 512, (1024, 1024))
    config = dict(_merged_seed(bound).config)
    config["tcgen05_region_ab_stages"] = [4, 6]
    with pytest.raises(exc.InvalidConfig, match="disagree in tcgen05_region_ab_stages"):
        bound.config_spec.normalize(config)


def test_merge_needs_one_tile_every_root_admits() -> None:
    # The N blocks are registered (64, 64) and (128, 128): no tile runs both
    # roots, so repair keeps them per launch (and a given config raises).
    bound = _bound("disjoint_n", 1024, 512, (128, 128))
    spec = bound.config_spec
    config = dict(spec.default_config().config)
    config[TCGEN05_MERGE_ROOTS_CONFIG_KEY] = True
    strict = copy.deepcopy(config)
    spec.normalize(config, _fix_invalid=True)
    assert config[TCGEN05_MERGE_ROOTS_CONFIG_KEY] is False
    (_m0, n0, _k0), (_m1, n1, _k1) = (
        spec._cute_tcgen05_config.materialized_matmul_block_ids
    )
    assert config["block_sizes"][spec.block_sizes.block_id_to_index(n0)] == 64
    with pytest.raises(exc.InvalidConfig, match="block-size range"):
        spec.normalize(strict)


def _merged_with(
    bound: BoundKernel[Any], config: dict[str, object]
) -> dict[str, object]:
    """``config`` repaired, after asserting that it renders one merged launch."""
    repaired = dict(config)
    bound.config_spec.normalize(repaired, _fix_invalid=True)
    assert repaired[TCGEN05_MERGE_ROOTS_CONFIG_KEY] is True
    (stage,) = stage_sources(_render(bound, helion.Config.from_dict(repaired)))
    assert stage.count("_launcher(") == 1
    return repaired


def _decode_case(
    bound: BoundKernel[Any],
    base: dict[str, object],
    cases: tuple[tuple[list[int], list[int]], ...],
) -> None:
    for given, repaired in cases:
        config = dict(base, l2_groupings=given)
        assert _merged_with(bound, config)["l2_groupings"] == repaired
        if given == repaired:
            bound.config_spec.normalize(copy.deepcopy(config))
        else:
            with pytest.raises(exc.InvalidConfig, match="tile decode alike"):
                bound.config_spec.normalize(copy.deepcopy(config))


def test_merged_matrix_roots_render_one_decode_form() -> None:
    # The merge shares the roots' top-level setups statement by statement, and
    # a decode hoists every statement that reads no per-tile name. At 12 M
    # tiles a grouping of 1 renders the flat decode, 4 full groups and 8 a
    # partial last group (both hoist one group statement), and 16 one group
    # (two), so 1, 4 or 8 beside 16, and 1 beside 4 or 8, were refused ("the
    # roots differ in kernel structure"). Repair gives a flat root the
    # grouping whose one group holds its 12 tiles (the flat decode's order)
    # where that unifies the forms, and otherwise every root 1; a merge that
    # rendered (full beside partial groups) keeps its groupings.
    bound = _bound("two", 1536, 512, (1024, 512))
    base = dict(_merged_seed(bound).config)
    blocks = list(cast("list[int]", base["block_sizes"]))
    blocks[0] = blocks[3] = 128
    base["block_sizes"] = blocks
    _decode_case(
        bound,
        base,
        (
            ([1, 16], [16, 16]),
            ([4, 8], [4, 8]),
            ([1, 4], [1, 1]),
            ([8, 16], [1, 1]),
        ),
    )
    # 128 M tiles: no grouping holds them in one group, so a flat root takes
    # every root to 1.
    bound = _bound("two", 16384, 512, (1024, 512))
    base = dict(_merged_seed(bound).config)
    blocks = list(cast("list[int]", base["block_sizes"]))
    blocks[0] = blocks[3] = 128
    _decode_case(bound, dict(base, block_sizes=blocks), (([1, 4], [1, 1]),))


def test_merged_batched_roots_render_one_decode_form() -> None:
    # A rank-3 root's decode groups its batch axis and always hoists
    # num_pid_m (its inner 2-D slice reads it): at a batch of 12, full groups
    # (4) and one group (16) hoist alike and a partial last group (8) one
    # statement fewer. At a batch of 1 every grouping above 1 is one group.
    bound = _bound("rank3", 12, 128, (128, 128))
    _decode_case(
        bound,
        dict(_merged_seed(bound).config),
        (([1, 4], [16, 4]), ([4, 16], [4, 16]), ([4, 8], [1, 1])),
    )
    bound = _bound("rank3", 1, 128, (128, 128))
    _decode_case(
        bound,
        dict(_merged_seed(bound).config),
        (([1, 8], [2, 8]), ([2, 8], [2, 8])),
    )
    # A batch tile fixed in the kernel (block_size=[1, None, None]) has no
    # config block size: one batch per tile all the same.
    bound = _bound("batched", 12, 128, (128, 128))
    _decode_case(
        bound,
        dict(_merged_seed(bound).config),
        (([1, 4], [16, 4]), ([4, 16], [4, 16]), ([4, 8], [1, 1])),
    )


def test_merged_roots_group_the_axis_their_loop_order_leads() -> None:
    # Under loop_orders [1, 0] (the one-CTA merged schedule takes them) the
    # decode groups the N axis, one tile here: 2 and 16 both render one
    # group, and a flat root takes 2.
    bound = _bound("two", 1024, 512, (128, 128))
    base = dict(bound.config_spec.default_config().config)
    base.update(
        block_sizes=[64, 128, 64] * 2,
        pid_type="flat",
        tcgen05_cta_group="auto",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_region_pid_types=["persistent_blocked"] * 2,
        loop_orders=[[1, 0], [1, 0]],
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: True},
    )
    _decode_case(bound, base, (([2, 16], [2, 16]), ([1, 16], [2, 16])))
    # Each root's host wrapper assigns its M and N block sizes in its loop
    # order, so roots in different orders were refused ("the roots differ in
    # a host statement"); a root takes the majority's order, the first root's
    # on a tie.
    mixed = dict(base, l2_groupings=[1, 1], loop_orders=[[1, 0], [0, 1]])
    assert _merged_with(bound, mixed)["loop_orders"] == [[1, 0], [1, 0]]
    with pytest.raises(exc.InvalidConfig, match="host code alike"):
        bound.config_spec.normalize(copy.deepcopy(mixed))
    # A batch axis gets no host statement (one batch per tile): moving it
    # alone keeps the merge, swapping M and N does not.
    bound = _bound("rank3", 12, 128, (128, 128))
    base = dict(bound.config_spec.default_config().config)
    base.update(
        block_sizes=[1, 128, 128, 64] * 2,
        pid_type="flat",
        tcgen05_cta_group="auto",
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_region_pid_types=["persistent_blocked"] * 2,
        l2_groupings=[1, 1],
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: True},
    )
    moved = dict(base, loop_orders=[[0, 1, 2], [1, 0, 2]])
    assert _merged_with(bound, moved)["loop_orders"] == [[0, 1, 2], [1, 0, 2]]
    bound.config_spec.normalize(copy.deepcopy(moved))
    swapped = dict(base, loop_orders=[[0, 1, 2], [0, 2, 1]])
    assert _merged_with(bound, swapped)["loop_orders"] == [[0, 1, 2], [0, 1, 2]]
    with pytest.raises(exc.InvalidConfig, match="host code alike"):
        bound.config_spec.normalize(copy.deepcopy(swapped))


def test_merged_roots_walk_the_plain_scheduler() -> None:
    # The swizzled persistent scheduler has no static problem shape for the
    # concatenated walk ("role scheduler without a static problem shape").
    bound = _bound("two", 1024, 512, (1024, 512))
    config = dict(_merged_seed(bound).config, tcgen05_l2_swizzle_size=2)
    assert _merged_with(bound, config)["tcgen05_l2_swizzle_size"] == 1
    with pytest.raises(exc.InvalidConfig, match="tcgen05_l2_swizzle_size must be 1"):
        bound.config_spec.normalize(copy.deepcopy(config))


def test_merged_search_samples_render() -> None:
    # The search's merged samples take one loop order, one decode form and
    # the plain scheduler, so it spends none on merges the merge refuses.
    bound = _bound("three", 1024, 512, (1024, 512, 512))
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    rng_state = random.getstate()
    try:
        random.seed(0)
        with cpu_target(), bound.env:
            generation = ConfigGeneration(spec)
            configs = [
                generation.unflatten(generation.random_flat()).config
                for _ in range(200)
            ]
    finally:
        random.setstate(rng_state)
    merged = [
        config for config in configs if config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY)
    ]
    assert merged
    for config in merged:
        assert config.get("tcgen05_l2_swizzle_size", 1) == 1
        orders = cast("list[list[int]]", config["loop_orders"])
        assert len({tuple(order) for order in orders}) == 1
        decodes = repair._merged_root_decodes(state, config)
        assert decodes is not None
        groupings = cast("list[int]", config["l2_groupings"])
        forms = {
            repair._merged_root_decode_form(rank, tiles, groupings[index])
            for index, rank, tiles in decodes
        }
        assert len(forms) == 1
    for config in merged[:3]:
        (stage,) = stage_sources(_render(bound, helion.Config.from_dict(config)))
        assert stage.count("_launcher(") == 1


def _region_edge_config(
    bound: BoundKernel[Any], *, merge: bool, block_n: int
) -> dict[str, object]:
    """Two persistent 256x``block_n`` CTA-pair region launches over ragged N
    tiles (``_merged_seed``'s schedule), bias rows read after the
    accumulator wait."""
    config = dict(
        _merged_seed(bound).config,
        block_sizes=[256, block_n, 64] * 2,
        tcgen05_region_ab_stages=[4, 4],
        tcgen05_c_stages=2,
        tcgen05_aux_load_placement="post_acc_wait",
        tcgen05_aux_load_mode="simt",
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: merge},
    )
    bound.config_spec.normalize(config, _fix_invalid=True)
    assert config[TCGEN05_MERGE_ROOTS_CONFIG_KEY] is merge
    return config


@pytest.mark.parametrize(
    ("name", "ns"),
    (
        # plain roots over partial N tiles (96 = 64 + 32, 368 = 2 x 128 + 112)
        ("two", (96, 368)),
        # bias roots, one narrower than a 128-wide tile
        ("biased", (96, 368)),
        # shared_a_bias 14's widths over 16-byte-padded output rows
        ("biased_padded", (91, 364)),
    ),
)
def test_region_launches_store_partial_tiles_through_tma(
    name: str, ns: tuple[int, int]
) -> None:
    # A region launch judges the output-edge TMA store on its own arena
    # (``smem.region_output_edge_store_fits``). The single-GEMM checks read
    # store facts a materialized launch has none of and failed closed, so
    # every tile of a root over a partial N tile stored through SIMT copies,
    # whole tiles unpredicated and edge tiles predicated:
    #
    #     tcgen05_simt_atom = cute.make_copy_atom(cute.nvgpu.CopyR2GOp(), ...)
    #     if tcgen05_full_tile:
    #         cute.copy(tcgen05_simt_atom, tcgen05_tTR_rD, tcgen05_tTR_gC_subtile)
    #
    # A bias root narrower than its tile (91 or 96 columns of 128) takes the
    # partial-output body, every tile on the TMA store. Both roots then
    # render alike, so they merge.
    bound = _bound(name, 8192, 1024, ns)
    for merge, block_n in ((False, 64), (False, 128), (True, 128)):
        config = _region_edge_config(bound, merge=merge, block_n=block_n)
        stages = stage_sources(_render(bound, helion.Config.from_dict(config)))
        assert len(stages) == (1 if merge else 2)
        # Padding and storage following a view look alike. Let the
        # descriptor write only whole packets in either case.
        for n in ns:
            if n % 8:
                prefix = n - n % 8
                assert any(
                    f"'d_tma_extents': [8192, {prefix}]" in stage
                    and f"_coord[1] >= {prefix}" in stage
                    for stage in stages
                )
        for stage in stages:
            assert "tcgen05_tma_store_atom" in stage
            assert "cute.nvgpu.CopyR2GOp()" not in stage
            if name == "biased":
                # The bias row loads one tile ahead (two row slots) on a
                # launch of its own, never in a merged launch, whose next
                # tile may be another root's.
                assert ("row_lookahead" in stage) is not merge


@pytest.mark.parametrize(
    ("name", "ns"),
    (
        # the 91-wide output's 182-byte rows have no TensorMap
        ("two", (96, 91)),
        ("two", (91, 96)),
        # both outputs padded, but only the 96-wide bias row is whole
        # 128-bit copies, so only that root stages its row
        ("biased_padded", (96, 91)),
        ("biased_padded", (91, 96)),
    ),
)
def test_merged_roots_take_the_region_store_route_together(
    name: str, ns: tuple[int, int]
) -> None:
    # The roots of a merged launch share its setup statements, so they take
    # the region edge store together, alike, or not at all
    # (``smem.merged_region_routes_agree``); here they keep the SIMT store
    # and merge as before. With one root alone on the TMA store, or staging
    # a row its sibling does not, the render answered
    #
    #     InvalidConfig: tcgen05_merge_roots: the roots differ in kernel structure
    #
    # Launched per root, each root takes its own route.
    bound = _bound(name, 8192, 1024, ns)
    merged = _region_edge_config(bound, merge=True, block_n=128)
    (stage,) = stage_sources(_render(bound, helion.Config.from_dict(merged)))
    assert "tcgen05_tma_store_atom" not in stage
    assert "cute.nvgpu.CopyR2GOp()" in stage
    per_root = _region_edge_config(bound, merge=False, block_n=128)
    stages = stage_sources(_render(bound, helion.Config.from_dict(per_root)))
    assert ["tcgen05_tma_store_atom" in stage for stage in stages] == [
        name == "biased_padded" or n == 96 for n in ns
    ]


def test_merged_roots_offset_bias_stays_consistent_with_route_guard() -> None:
    """An unaligned bias view whose width does not divide 128-bit copies must
    stay unstaged so it agrees with ``smem.merged_region_routes_agree``."""
    m, k, n0, n1 = 8192, 1024, 91, 364
    x = torch.empty(m, k, dtype=torch.bfloat16)
    w0 = torch.empty(n0, k, dtype=torch.bfloat16)
    b0 = torch.empty(n0 + 1, dtype=torch.bfloat16)[1:]
    w1 = torch.empty(n1, k, dtype=torch.bfloat16)
    b1 = torch.empty(n1, dtype=torch.bfloat16)
    with cpu_target():
        bound = _two_biased_padded_projections._bind_isolated((x, w0, b0, w1, b1))
    merged = _region_edge_config(bound, merge=True, block_n=128)
    (stage,) = stage_sources(_render(bound, helion.Config.from_dict(merged)))
    assert "tcgen05_tma_store_atom" in stage
    assert "tcgen05_aux_rowvec_tiled_copy" not in stage


def _clc_config(bound: BoundKernel[Any], *, merge: bool) -> dict[str, object]:
    """``_merged_seed``'s schedule with every region launch on the CLC
    schedule (``persistent_clc``)."""
    config = dict(
        _merged_seed(bound).config,
        tcgen05_region_pid_types=["persistent_clc"] * 2,
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: merge},
    )
    bound.config_spec.normalize(config)
    return config


def test_region_launches_run_the_clc_schedule() -> None:
    # ``persistent_clc`` projects the CLC schedule onto each region launch
    # (``TCGEN05_REGION_CLC_LAUNCH_PROJECTION``): each CtaGroup.TWO launch runs
    # the direct Tile-0 hardware multicast CLC path (``PipelineClcFetchAsync``
    # + ``issue_clc_query(..., multicast=True)``) and starts one cluster per
    # tile.
    bound = _bound("two", 4096, 1024, (512, 1024))
    config = _clc_config(bound, merge=False)
    stages = stage_sources(_render(bound, helion.Config.from_dict(config)))
    assert len(stages) == 2
    for stage in stages:
        assert "cutlass.pipeline.PipelineClcFetchAsync.create(" in stage
        assert "cute.arch.issue_clc_query(" in stage
        assert "multicast=True)" in stage
        assert "cute.arch.clc_response(" in stage


def test_merged_clc_launch_deals_every_roots_units() -> None:
    # The merged CLC launch: one scheduler warp over the concatenated units
    # (the merged problem ``(units * cluster_m, 1, 1)``), roles reading the
    # unit their mailbox names, one cluster started per unit. Root 0
    # (4096 x 512 on 128x256 pairs) has 64 units, root 1 128.
    bound = _bound("two", 4096, 1024, (512, 1024))
    code = _render(bound, helion.Config.from_dict(_clc_config(bound, merge=True)))
    (stage,) = stage_sources(code)
    assert (
        "tcgen05_clc_initial_sched_params = cutlass.utils.PersistentTileSchedulerParams("
        "(384, 1, 1), (2, 1, 1))"
    ) in stage
    for role in range(3):
        assert (
            f"tcgen05_merged_tile = tcgen05_role_local_{role}_mailbox[0] >> cutlass.Int32(1)"
        ) in stage
    assert "if tcgen05_merged_tile >= cutlass.Int32(64):" in stage
    assert "virtual_pid = tcgen05_merged_tile - cutlass.Int32(64)" in stage
    assert ", (2, 1, 192), " in stage


def test_merged_clc_launch_deals_the_longest_k_first() -> None:
    # The roots' units come longest K first, so the hardware scheduler deals
    # the long tiles first and hands the short ones to the pairs that free
    # up: root 1 (K = 4096, 24 tiles on 128x64 pairs) ahead of root 0.
    bound = _bound_independent(((4096, 512, 384), (384, 512, 4096)))
    (seed,) = [
        seed.config
        for seed in _seeds(bound)
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY)
        and seed.config.get("tcgen05_region_pid_types") == ["persistent_clc"] * 2
        and seed.config["block_sizes"][2] == 64
    ]
    config = dict(seed)
    bound.config_spec.normalize(config)
    (stage,) = stage_sources(_render(bound, helion.Config.from_dict(config)))
    # The K loop of the first 24 tiles ends at 4096, and that of the others at 384.
    long, short = stage.split("if tcgen05_merged_tile >= cutlass.Int32(24):", 2)[:2]
    ends = r"tcgen05_root_end(?:_\d)? = cutlass\.Int32\((\d+)\)"
    assert re.findall(ends, long) == ["384", "4096"]
    assert re.findall(ends, short)[:2] == ["4096", "384"]


def test_skewed_roots_seed_a_clc_merged_launch() -> None:
    # A CLC twin of the merged seed joins where the tile-cost model
    # (``seeds._merged_dealing_stats``) finishes greedy dealing at least 1.3x
    # sooner than the static sweep: roots of K 4096 and 384 do (1.4x on
    # 128x64 pairs); roots of one K deal alike under either schedule and get
    # none.
    skewed = _bound_independent(((384, 512, 4096), (4096, 512, 384)))
    even = _bound_independent(((2048, 1024, 1024), (2048, 1024, 1024)))

    def clc_seeds(bound: BoundKernel[Any]) -> list[dict[str, object]]:
        return [
            seed.config
            for seed in _seeds(bound)
            if seed.config.get("tcgen05_region_pid_types") == ["persistent_clc"] * 2
        ]

    assert clc_seeds(skewed)
    assert not clc_seeds(even)


def test_clc_region_schedule_runs_plain_pair_launches_only() -> None:
    # The CLC region schedule takes plain GEMM launches on CTA pairs: a chain
    # with epilogue operands (bias rows here) is not offered it, and a plain
    # chain on the one-CTA schedule keeps the static sweep (the search
    # repairs to it).
    bound = _bound("biased", 8192, 1024, (96, 368))
    state = bound.config_spec._cute_tcgen05_config
    choices = surface.region_pid_type_choices(state)
    assert choices is not None
    assert "persistent_clc" not in choices
    config = dict(
        _merged_seed(bound).config,
        tcgen05_region_pid_types=["persistent_clc"] * 2,
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: False},
    )
    with pytest.raises(exc.InvalidConfig, match="persistent_clc"):
        bound.config_spec.normalize(config)
    plain = _bound("two", 1024, 512, (16, 16))
    one_cta = next(
        seed.config
        for seed in _region_seeds(plain)
        if seed.config.get("tcgen05_cta_group", "auto") != "two"
    )
    config = dict(one_cta, tcgen05_region_pid_types=["persistent_clc"] * 2)
    strict = dict(config)
    plain.config_spec.normalize(config, _fix_invalid=True)
    assert config["tcgen05_region_pid_types"] == ["persistent_interleaved"] * 2
    with pytest.raises(exc.InvalidConfig, match="runs plain GEMM launches"):
        plain.config_spec.normalize(strict)


def test_clc_region_launches_fit_the_grid() -> None:
    # A CLC launch starts one cluster per tile on grid z, which CUDA caps at
    # 65535: two 16384 x 16384 roots on 128x64 pairs fit per root (32768
    # clusters each) but not merged (65536), which repair returns to the
    # static sweep and a strict normalization refuses.
    bound = _bound_independent(((16384, 16384, 1024), (16384, 16384, 1024)))
    config = dict(
        _merged_seed(bound).config,
        block_sizes=[128, 64, 64] * 2,
        tcgen05_region_pid_types=["persistent_clc"] * 2,
    )
    per_root = {**config, TCGEN05_MERGE_ROOTS_CONFIG_KEY: False}
    bound.config_spec.normalize(per_root)
    assert per_root["tcgen05_region_pid_types"] == ["persistent_clc"] * 2
    merged = {**config, TCGEN05_MERGE_ROOTS_CONFIG_KEY: True}
    strict = dict(merged)
    bound.config_spec.normalize(merged, _fix_invalid=True)
    assert merged[TCGEN05_MERGE_ROOTS_CONFIG_KEY]
    assert merged["tcgen05_region_pid_types"] == ["persistent_interleaved"] * 2
    with pytest.raises(exc.InvalidConfig, match="65535 clusters a launch"):
        bound.config_spec.normalize(strict)


def test_clc_region_launches_count_their_swizzle_slots() -> None:
    # A per-root CLC launch also starts its scheduler's swizzle-padding slots
    # (its N clusters rounded up to the L2 swizzle): a 32768 x 16320 root on
    # 128x64 pairs has 256 x 255 tiles, which fit grid z, but launches
    # 256 x 256 under swizzle 2, which does not.
    bound = _bound_independent(((32768, 16320, 1024), (32768, 16320, 1024)))
    config = {
        **_merged_seed(bound).config,
        "block_sizes": [128, 64, 64] * 2,
        "tcgen05_region_pid_types": ["persistent_clc"] * 2,
        TCGEN05_MERGE_ROOTS_CONFIG_KEY: False,
    }
    unswizzled = dict(config, tcgen05_l2_swizzle_size=1)
    bound.config_spec.normalize(unswizzled)
    assert unswizzled["tcgen05_region_pid_types"] == ["persistent_clc"] * 2
    swizzled = dict(config, tcgen05_l2_swizzle_size=2)
    with pytest.raises(exc.InvalidConfig, match="65535 clusters a launch"):
        bound.config_spec.normalize(swizzled)


def test_merged_seed_ignores_small_padding() -> None:
    # 12608 rows (G7 ViT qkv): the 256-row pair pads 1.5% (its last M tile
    # holds 64 of 256 rows), the 128-row pair 0.5%.  Padding under
    # ``TCGEN05_MERGED_SEED_PADDING_TOLERANCE`` (3%) counts as none, so the
    # tiles tie on fill and the wider 256 x 256 pair is seeded, with or
    # without bias rows.  2944 rows pad the 256-row pair 4.2% and none of
    # the 128-row pair, which keeps the 128 x 256 seed.
    def merged_tiles(bound: BoundKernel[Any]) -> list[list[int]]:
        return [
            seed.config["block_sizes"][:3]
            for seed in _seeds(bound)
            if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
            and seed.config.get("tcgen05_region_pid_types") != ["persistent_clc"] * 2
        ]

    for name in ("two", "biased"):
        assert merged_tiles(_bound(name, 12608, 768, (768, 768))) == [
            [256, 256, 64],
            [256, 256, 128],
        ]
    assert merged_tiles(_bound("two", 2944, 768, (768, 768))) == [
        [128, 256, 64],
        [128, 256, 128],
    ]


def test_region_launches_keep_the_simt_store_for_rows_ahead_of_the_wait() -> None:
    # Bias rows staged ahead of the accumulator wait (``pre_acc_wait``) keep
    # the SIMT store, as a single GEMM's do: the hybrid store failed PTX
    # assembly for shared_a_bias 13's and 14's merged picks on 128x64x128
    # pairs.
    bound = _bound("biased_padded", 8192, 1024, (91, 364))
    config = dict(
        _merged_seed(bound).config,
        block_sizes=[128, 64, 128] * 2,
        tcgen05_region_ab_stages=[8, 8],
        tcgen05_c_stages=2,
        tcgen05_aux_load_placement="pre_acc_wait",
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: True},
    )
    bound.config_spec.normalize(config, _fix_invalid=True)
    (stage,) = stage_sources(_render(bound, helion.Config.from_dict(config)))
    assert "tcgen05_tma_store_atom" not in stage
    assert "cute.nvgpu.CopyR2GOp()" in stage


def test_region_launches_keep_the_simt_store_for_unaligned_rows() -> None:
    # Output rows of 91 and 364 bf16 elements are no 16-byte multiple: no
    # TensorMap describes them, so the roots keep the SIMT store.
    bound = _bound("biased", 8192, 1024, (91, 364))
    config = _region_edge_config(bound, merge=False, block_n=128)
    for stage in stage_sources(_render(bound, helion.Config.from_dict(config))):
        assert "tcgen05_tma_store_atom" not in stage
        assert "cute.nvgpu.CopyR2GOp()" in stage


def test_merged_m_pair_seed_and_render() -> None:
    # 4096x7168 into N=(1536, 576): 72 M-paired 512x256 pairs fill 0.95 of a
    # 76-pair wave (0.97 on the 74-pair CPU target), so the merged 512x256x64
    # seed is offered alongside 256x256x64 and renders with the _tcgen05_msub
    # two-subtile epilogue loop over both roots (root 0 whole N, root 1 N edge).
    bound = _bound("two", 4096, 7168, (1536, 576))
    m_pair_seeds = [
        seed
        for seed in _seeds(bound)
        if seed.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
        and seed.config["block_sizes"][:3] == [512, 256, 64]
    ]
    assert len(m_pair_seeds) == 1
    seed = m_pair_seeds[0]
    assert seed.config["block_sizes"] == [512, 256, 64, 512, 256, 64]
    assert seed.config["tcgen05_region_ab_stages"] == [4, 4]
    assert seed.config["tcgen05_c_stages"] == 2
    assert seed.config["tcgen05_region_pid_types"] == ["persistent_blocked"] * 2
    (stage,) = stage_sources(_render(bound, seed))
    assert "_tcgen05_msub" in stage
    assert "min(72," in stage

    # Small grid (512x256 into N=(512, 256) = 3 pairs) does not seed 512x256,
    # while an explicit 512x256x64 merged config still normalizes and renders.
    small = _bound("two", 512, 256, (512, 256))
    assert not [
        s
        for s in _seeds(small)
        if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
        and s.config["block_sizes"][0] == 512
    ]
    explicit = dict(
        _merged_seed(small).config,
        block_sizes=[512, 256, 64, 512, 256, 64],
        tcgen05_region_ab_stages=[4, 4],
    )
    small.config_spec.normalize(explicit, _fix_invalid=False)
    (small_stage,) = stage_sources(_render(small, helion.Config.from_dict(explicit)))
    assert "_tcgen05_msub" in small_stage

    # Biased roots and unaligned-row roots keep M capped at 256 (M-paired
    # requires plain epilogues and TMA-legal stores).
    biased = _bound("biased", 4096, 7168, (1536, 576))
    assert all(b.max_size <= 256 for b in biased.config_spec.block_sizes)
    unaligned = _bound("two", 4096, 1024, (91, 364))
    assert all(b.max_size <= 256 for b in unaligned.config_spec.block_sizes)


def test_region_m_pair_validation_and_repair() -> None:
    bound = _bound("two", 4096, 7168, (1536, 576))
    base_512 = dict(
        _merged_seed(bound).config,
        block_sizes=[512, 256, 64, 512, 256, 64],
        tcgen05_region_ab_stages=[4, 4],
        tcgen05_region_c_stages=[2, 2],
    )

    # 1. Flat (unmerged) launch refuses bm=512 strictly and clamps to 256 on repair.
    flat = dict(
        base_512,
        tcgen05_cta_group="auto",
        tcgen05_cluster_m=1,
        tcgen05_region_pid_types=["inherit", "inherit"],
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: False},
    )
    with pytest.raises(exc.InvalidConfig, match="block_m=512"):
        bound.config_spec.normalize(dict(flat), _fix_invalid=False)
    repaired_flat = dict(flat)
    bound.config_spec.normalize(repaired_flat, _fix_invalid=True)
    assert repaired_flat["block_sizes"] == [256, 256, 64, 256, 256, 64]

    # 2. Non-256 N tile (512x128) refuses strictly and repairs to 256x128 while
    # keeping the two-CTA persistent schedule.
    narrow_n = dict(base_512, block_sizes=[512, 128, 64, 512, 128, 64])
    with pytest.raises(exc.InvalidConfig, match="block_m=512"):
        bound.config_spec.normalize(dict(narrow_n), _fix_invalid=False)
    repaired_n = dict(narrow_n)
    bound.config_spec.normalize(repaired_n, _fix_invalid=True)
    assert repaired_n["block_sizes"] == [256, 128, 64, 256, 128, 64]
    assert repaired_n["tcgen05_cta_group"] == "two"
    assert repaired_n["tcgen05_cluster_m"] == 2

    # 3. SMEM budget: c_stages=4 at ab=4 overflows 512x256, while ab=3 fits.
    overflow = dict(base_512, tcgen05_region_c_stages=[4, 4])
    with pytest.raises(exc.InvalidConfig, match="SMEM"):
        bound.config_spec.normalize(dict(overflow), _fix_invalid=False)
    c4_ab3 = dict(
        base_512,
        tcgen05_region_c_stages=[4, 4],
        tcgen05_region_ab_stages=[3, 3],
    )
    bound.config_spec.normalize(c4_ab3, _fix_invalid=False)

    # 4. Split-K refuses bm=512 (M-paired uses both accumulator stages).
    split = dict(base_512, tcgen05_region_split_k=[2, 1])
    with pytest.raises(exc.InvalidConfig, match="one accumulator|whole tiles"):
        bound.config_spec.normalize(dict(split), _fix_invalid=False)

    # 5. Per-root mixed 512x256 (root 0) + 256x256 (root 1) renders cleanly.
    per_root = dict(
        base_512,
        block_sizes=[512, 256, 64, 256, 256, 64],
        tcgen05_region_ab_stages=[4, 6],
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: False},
    )
    bound.config_spec.normalize(per_root, _fix_invalid=False)
    s0, s1 = stage_sources(_render(bound, helion.Config.from_dict(per_root)))
    assert "_tcgen05_msub" in s0
    assert "_tcgen05_msub" not in s1

    # 6. Merged launch where root 1 has an M edge (1000 % 512 != 0): root 1's
    # ceiling stays 256 so merge clamps M to 256 under repair and refuses strictly.
    m_edge = _bound_independent(((4096, 1536, 7168), (1000, 576, 7168)))
    m_edge_cfg = dict(
        _merged_seed(m_edge).config,
        block_sizes=[512, 256, 64, 256, 256, 64],
        tcgen05_region_ab_stages=[4, 4],
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: True},
    )
    with pytest.raises(exc.InvalidConfig):
        m_edge.config_spec.normalize(dict(m_edge_cfg), _fix_invalid=False)
    repaired_me = dict(m_edge_cfg)
    m_edge.config_spec.normalize(repaired_me, _fix_invalid=True)
    assert repaired_me["block_sizes"][0] == 256
    assert repaired_me["block_sizes"][3] == 256

    # 7. Persistent 512-row root beside a flat (inherit) sibling: strict
    # normalization and rendering succeed; reversing which root is flat is
    # refused strictly and repaired to 256.
    mixed_flat = dict(
        base_512,
        block_sizes=[512, 256, 64, 128, 128, 64],
        tcgen05_region_pid_types=["persistent_blocked", "inherit"],
        tcgen05_region_ab_stages=[4, 2],
        **{TCGEN05_MERGE_ROOTS_CONFIG_KEY: False},
    )
    bound.config_spec.normalize(mixed_flat, _fix_invalid=False)
    ms0, ms1 = stage_sources(_render(bound, helion.Config.from_dict(mixed_flat)))
    assert "_tcgen05_msub" in ms0
    assert "_tcgen05_msub" not in ms1
    flat_512_sibling = dict(
        mixed_flat,
        tcgen05_region_pid_types=["inherit", "persistent_blocked"],
    )
    with pytest.raises(exc.InvalidConfig, match="block_m=512"):
        bound.config_spec.normalize(dict(flat_512_sibling), _fix_invalid=False)
    repaired_sib = dict(flat_512_sibling)
    bound.config_spec.normalize(repaired_sib, _fix_invalid=True)
    assert repaired_sib["block_sizes"][0] == 256


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _plain_and_biased_projections(
    x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor, b1: torch.Tensor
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
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        y1[tile_m, tile_n] = (acc + b1[tile_n].to(torch.float32)).to(x.dtype)
    return y0, y1


def test_region_m_pair_excludes_mixed_aux_and_batch_one_rank3() -> None:
    # A plain root beside a biased root keeps M capped at 256 because codegen
    # gates M-paired tiles on the host-wide aux_kernel_detected flag.
    with cpu_target():
        mixed_aux = _plain_and_biased_projections._bind_isolated(
            (
                torch.empty(4096, 7168, dtype=torch.bfloat16),
                torch.empty(1536, 7168, dtype=torch.bfloat16),
                torch.empty(576, 7168, dtype=torch.bfloat16),
                torch.empty(576, dtype=torch.bfloat16),
            )
        )
    assert all(b.max_size <= 256 for b in mixed_aux.config_spec.block_sizes)
    assert not [s for s in _seeds(mixed_aux) if 512 in s.config["block_sizes"]]

    # A rank-3 batched root with batch=1 still carries a leading passthrough
    # axis (which codegen's M-paired gate refuses), so M stays capped at 256
    # and no 512x256 seed is emitted.
    with cpu_target():
        batch1 = _two_rank3_batched_projections._bind_isolated(
            (
                torch.empty(1, 4096, 7168, dtype=torch.bfloat16),
                torch.empty(1, 7168, 1536, dtype=torch.bfloat16),
                torch.empty(1, 7168, 768, dtype=torch.bfloat16),
            )
        )
    assert all(b.max_size <= 256 for b in batch1.config_spec.block_sizes)
    assert not [s for s in _seeds(batch1) if 512 in s.config["block_sizes"]]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _b2b_biased_producer_barrier(
    x: torch.Tensor,
    w1: torch.Tensor,
    b1: torch.Tensor,
    w2: torch.Tensor,
    b2: torch.Tensor,
) -> torch.Tensor:
    m, k1 = x.shape
    n1 = w1.size(0)
    n2 = w2.size(0)
    h = torch.empty([m, n1], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n2], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n1]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k1):
            acc = torch.addmm(acc, x[tile_m, tile_k], w1[tile_n, tile_k].T)
        h[tile_m, tile_n] = (acc + b1[tile_n].to(torch.float32)).to(x.dtype)
    hl.barrier()
    for tile_m, tile_n in hl.tile([m, n2]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(n1):
            acc = torch.addmm(acc, h[tile_m, tile_k], w2[tile_n, tile_k].T)
        out[tile_m, tile_n] = (acc + b2[tile_n].to(torch.float32)).to(x.dtype)
    return out


def test_merged_barrier_with_biased_producer_and_cp_async_aux_refusal() -> None:
    """Merged inter-phase sync with auxiliary epilogue operands (rowvec bias)
    renders cleanly without AttributeError, and staged cp.async rowvec aux
    raises InvalidConfig via emit_epi_sync_lines."""
    with cpu_target():
        bound = _b2b_biased_producer_barrier._bind_isolated(
            (
                torch.empty(512, 256, dtype=torch.bfloat16),
                torch.empty(512, 256, dtype=torch.bfloat16),
                torch.empty(512, dtype=torch.bfloat16),
                torch.empty(512, 512, dtype=torch.bfloat16),
                torch.empty(512, dtype=torch.bfloat16),
            )
        )
        merged_seeds = [
            s for s in _seeds(bound) if s.config.get("tcgen05_merge_roots") is True
        ]
        assert merged_seeds
        src = bound.to_code(merged_seeds[0])
        assert "_TCGEN05_SYNC_TARGET_0" in src
        assert "_tcgen05_merged_sync" in src
        assert "cute.arch.atomic_add(_tcgen05_sync_ptr" in src
        assert "tcgen05_aux_view2d_0" in src

        # Direct refusal coverage for staged cp.async rowvec aux.
        plan = build_stage_sync_plans(2, ((0, 1, 0),))[0]
        with pytest.raises(helion.exc.InvalidConfig, match="cp.async"):
            emit_epi_sync_lines(
                plan,
                epi_warp_count=4,
                has_tma_store=True,
                has_simt_store=False,
                grouped_epilogue=False,
                has_store_warp=False,
                has_aux_producer_warp=False,
                has_cp_async_aux=True,
                has_store_fanout=False,
            )


def test_independent_roots_disjoint_output_slices_and_chained_views() -> None:
    """Disjoint row/column output slices (``out[:m0]``/``out[m0:]`` and
    ``out[:, :n0]``/``out[:, n0:]``) and chained host views
    (``dq.permute(...).reshape(...)``) qualify as independent GEMM roots, while
    overlapping column slices and mixed-dtype views are rejected."""

    @helion.kernel(static_shapes=True)
    def _disjoint_rows(
        x0: torch.Tensor, x1: torch.Tensor, w: torch.Tensor
    ) -> torch.Tensor:
        m0, k = x0.size()
        m1 = x1.size(0)
        n = w.size(1)
        out = torch.empty([m0 + m1, n], dtype=w.dtype, device=w.device)
        o0 = out[:m0]
        o1 = out[m0:]
        for tm, tn in hl.tile([m0, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x0[tm, tk], w[tk, tn])
            o0[tm, tn] = acc.to(out.dtype)
        for tm, tn in hl.tile([m1, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x1[tm, tk], w[tk, tn])
            o1[tm, tn] = acc.to(out.dtype)
        return out

    @helion.kernel(static_shapes=True)
    def _disjoint_cols(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        n0 = w0.size(0)
        n1 = w1.size(0)
        out = torch.empty([m, n0 + n1], dtype=x.dtype, device=x.device)
        o0 = out[:, :n0]
        o1 = out[:, n0:]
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
        return out

    @helion.kernel(static_shapes=True)
    def _chained_permute_reshape(
        dq: torch.Tensor, dk: torch.Tensor, x: torch.Tensor
    ) -> torch.Tensor:
        _b, h, _s, d = dq.size()
        t, c = x.size()
        w = h * d
        aq = dq.permute(0, 2, 1, 3).reshape(t, w)
        ak = dk.permute(0, 2, 1, 3).reshape(t, w)
        out = torch.empty([2 * w, c], dtype=x.dtype, device=x.device)
        oq = out[:w]
        ok = out[w:]
        for tm, tn in hl.tile([w, c]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(t):
                acc = torch.addmm(acc, aq[tk, tm].T, x[tk, tn])
            oq[tm, tn] = acc.to(out.dtype)
        for tm, tn in hl.tile([w, c]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(t):
                acc = torch.addmm(acc, ak[tk, tm].T, x[tk, tn])
            ok[tm, tn] = acc.to(out.dtype)
        return out

    @helion.kernel(static_shapes=True)
    def _overlapping_cols(
        x: torch.Tensor, w0: torch.Tensor, w1: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        n0 = w0.size(0)
        n1 = w1.size(0)
        out = torch.empty([m, n0 + n1], dtype=x.dtype, device=x.device)
        o0 = out[:, :n0]
        o1 = out[:, n0 - 1 : n0 - 1 + n1]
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
        return out

    b_rows = cpu_bind(
        _disjoint_rows,
        (
            torch.empty((256, 128), dtype=torch.bfloat16),
            torch.empty((256, 128), dtype=torch.bfloat16),
            torch.empty((128, 256), dtype=torch.bfloat16),
        ),
    )
    with b_rows.env, b_rows.host_function:
        assert independent_roots(b_rows.host_function.device_ir)
        assert independent_roots_supported(
            b_rows.host_function, b_rows.host_function.device_ir
        )

    b_cols = cpu_bind(
        _disjoint_cols,
        (
            torch.empty((256, 128), dtype=torch.bfloat16),
            torch.empty((256, 128), dtype=torch.bfloat16),
            torch.empty((256, 128), dtype=torch.bfloat16),
        ),
    )
    with b_cols.env, b_cols.host_function:
        assert len(b_cols.host_function.device_ir.phases) == 1
        assert not b_cols.host_function.device_ir.implicit_dependency_starts
        assert independent_roots(b_cols.host_function.device_ir)
        assert independent_roots_supported(
            b_cols.host_function, b_cols.host_function.device_ir
        )

    dq_base = torch.empty((4, 32, 4, 64), dtype=torch.bfloat16)
    dq = dq_base.permute(0, 2, 1, 3)
    dk = torch.empty((4, 32, 4, 64), dtype=torch.bfloat16).permute(0, 2, 1, 3)
    b_chain = cpu_bind(
        _chained_permute_reshape,
        (dq, dk, torch.empty((128, 256), dtype=torch.bfloat16)),
    )
    with b_chain.env, b_chain.host_function:
        assert independent_roots(b_chain.host_function.device_ir)
        assert independent_roots_supported(
            b_chain.host_function, b_chain.host_function.device_ir
        )

    with pytest.raises(helion.exc.LoopDependencyError):
        cpu_bind(
            _overlapping_cols,
            (
                torch.empty((256, 128), dtype=torch.bfloat16),
                torch.empty((256, 128), dtype=torch.bfloat16),
                torch.empty((256, 128), dtype=torch.bfloat16),
            ),
        )

    # Direct unit tests of _root_accesses_provably_disjoint rejection paths.
    base = torch.empty((16, 64), dtype=torch.bfloat16)
    sid = base.untyped_storage()._cdata
    acc_r0 = _RootStorageAccess(sid, base[:8], True)
    acc_r1_ok = _RootStorageAccess(sid, base[8:], True)
    acc_r1_ov = _RootStorageAccess(sid, base[7:], True)
    acc_c0 = _RootStorageAccess(sid, base[:, :32], True)
    acc_c1_ok = _RootStorageAccess(sid, base[:, 32:], True)
    acc_c1_ov = _RootStorageAccess(sid, base[:, 31:], True)
    acc_wrap = _RootStorageAccess(
        sid, torch.as_strided(base, (8, 32), (64, 1), 48), True
    )
    acc_diff_stride = _RootStorageAccess(
        sid, torch.as_strided(base, (8, 16), (32, 1), 16), True
    )
    acc_mixed_dtype = _RootStorageAccess(
        sid, base.view(torch.int32).view(8, 64)[:, 32:], True
    )
    acc_oob = _RootStorageAccess(sid, base[8:], False)
    acc_unk = _RootStorageAccess(_UNKNOWN_STORAGE, None, False)
    assert _root_accesses_provably_disjoint(acc_r0, acc_r1_ok)
    assert not _root_accesses_provably_disjoint(acc_r0, acc_r1_ov)
    assert _root_accesses_provably_disjoint(acc_c0, acc_c1_ok)
    assert not _root_accesses_provably_disjoint(acc_c0, acc_c1_ov)
    assert not _root_accesses_provably_disjoint(acc_c0, acc_wrap)
    assert not _root_accesses_provably_disjoint(acc_c0, acc_diff_stride)
    assert not _root_accesses_provably_disjoint(acc_c0, acc_mixed_dtype)
    assert not _root_accesses_provably_disjoint(acc_r0, acc_oob)
    assert not _root_accesses_provably_disjoint(acc_r0, acc_unk)


def test_merged_roots_full_height_256x128_seed() -> None:
    """Three 768x768x4096 roots (54 pairs at 256x128 vs 216 at 128x64) also
    seed the full-height 256x128 two-CTA merged orientation."""

    @helion.kernel(static_shapes=True)
    def _three_768(
        a0: torch.Tensor,
        a1: torch.Tensor,
        a2: torch.Tensor,
        b: torch.Tensor,
    ) -> torch.Tensor:
        c, k = a0.size()
        n = b.size(1)
        out = torch.empty([3 * c, n], dtype=a0.dtype, device=a0.device)
        o0 = out[:c]
        o1 = out[c : 2 * c]
        o2 = out[2 * c :]
        for tm, tn in hl.tile([c, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, a0[tm, tk], b[tk, tn])
            o0[tm, tn] = acc.to(out.dtype)
        for tm, tn in hl.tile([c, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, a1[tm, tk], b[tk, tn])
            o1[tm, tn] = acc.to(out.dtype)
        for tm, tn in hl.tile([c, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, a2[tm, tk], b[tk, tn])
            o2[tm, tn] = acc.to(out.dtype)
        return out

    with cpu_target():
        bound = cpu_bind(
            _three_768,
            (
                torch.empty((768, 4096), dtype=torch.bfloat16),
                torch.empty((768, 4096), dtype=torch.bfloat16),
                torch.empty((768, 4096), dtype=torch.bfloat16),
                torch.empty((4096, 768), dtype=torch.bfloat16),
            ),
        )
        merged = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get("tcgen05_merge_roots") is True
        ]
        assert any(
            s.config.get("block_sizes") == [256, 128, 64] * 3
            and s.config.get("tcgen05_region_ab_stages") == [8, 8, 8]
            for s in merged
        )
        assert any(s.config.get("block_sizes") == [256, 128, 128] * 3 for s in merged)


def test_merged_roots_2x1_allows_n_fastest_loop_orders_and_seeds_large_a() -> None:
    @helion.kernel(static_shapes=True)
    def _cat_m_two(a0: torch.Tensor, a1: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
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

    with cpu_target():
        bound = cpu_bind(
            _cat_m_two,
            (
                torch.empty((8192, 4096), dtype=torch.bfloat16),
                torch.empty((64, 4096), dtype=torch.bfloat16),
                torch.empty((4096, 4096), dtype=torch.bfloat16),
            ),
        )
        n_fast_seeds = [
            s
            for s in bound.config_spec.compiler_seed_configs
            if s.config.get(TCGEN05_MERGE_ROOTS_CONFIG_KEY) is True
            and s.config.get("loop_orders") == [[1, 0], [1, 0]]
        ]
        assert len(n_fast_seeds) == 1
        cfg = dict(n_fast_seeds[0].config)
        # Normalization must accept non-default loop_orders on (2, 1) merged launches
        # and codegen must emit the merged 2-CTA kernel cleanly.
        bound.config_spec.normalize(cfg, _fix_invalid=False)
        assert cfg["loop_orders"] == [[1, 0], [1, 0]]
        code = bound.to_triton_code(n_fast_seeds[0])
        assert "CtaGroup.TWO" in code
        assert "tcgen05_merged_tile" in code
