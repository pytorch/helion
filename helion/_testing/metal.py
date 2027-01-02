"""Helpers for Metal backend tests."""

from __future__ import annotations

import contextlib
import math
import re
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import overload
from unittest import mock

import torch
from torch._inductor.codecache import PyCodeCache

import helion
from helion._compiler.metal.export import record_launches
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence
    from types import ModuleType

    from helion._compiler.autotuner_heuristics.registry import AutotunerHeuristic
    from helion._compiler.metal.metal_jit import LaunchPlan
    from helion._compiler.metal.metal_jit import _MetalKernel
    from helion.runtime.kernel import BoundKernel

_T = TypeVar("_T")


def _load(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config | None,
    module_key: str = "",
) -> tuple[ModuleType, str, tuple[object, ...]]:
    """The module ``kernel`` generates for ``args`` at ``config``, loaded, its
    source, and the normalized arguments its entrypoint takes: raw generated
    entrypoints take every argument explicitly, defaults included, so they
    bind and run the same normalized arguments."""
    args = kernel.normalize_args(*args)
    code = kernel.bind(args).to_code(config)
    return PyCodeCache.load(code, module_key), code, args


@helion.kernel(backend="metal", static_shapes=True, fp_contraction=False)
def mul_add_without_contraction(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
) -> torch.Tensor:
    """``a * b + c``, each rounded on its own (``fp_contraction=False``)."""
    out = torch.empty_like(a)
    for tile in hl.tile(a.size(0)):
        out[tile] = a[tile] * b[tile] + c[tile]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def lane_copy(load_run: torch.Tensor) -> torch.Tensor:
    """A copy whose input is named like a vector run's temporary (``load_run``
    for the load ``load``)."""
    out = torch.empty_like(load_run)
    for tile in hl.tile(load_run.numel()):
        out[tile] = load_run[tile]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def explicit_row_max(x: torch.Tensor, out: torch.Tensor) -> None:
    """Explicit row loop whose post-loop store observes the maximum's bits."""
    m, n = x.shape
    for row in hl.tile(m):
        acc = hl.full([row], float("-inf"), dtype=torch.float32)
        for col in hl.tile(n):
            acc = torch.maximum(acc, x[row, col].amax(-1))
        out[row] = acc


@helion.kernel(backend="metal", static_shapes=True)
def explicit_stats(
    x: torch.Tensor,
    peak: torch.Tensor,
    total: torch.Tensor,
    observe_early: hl.constexpr = False,  # pyrefly: ignore[bad-function-definition]
) -> None:
    """A row's stored max and exp-sum: sibling strict scans of a visible max,
    stored before the exp-sum's scan (``observe_early``) or after it."""
    m, n = x.shape
    for row in hl.tile(m):
        m_acc = hl.full([row], float("-inf"), dtype=torch.float32)
        for col in hl.tile(n):
            m_acc = torch.maximum(m_acc, x[row, col].float().amax(-1))
        if observe_early:
            peak[row] = m_acc
        s_acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(n):
            broadcast = m_acc.reshape([row, 1])  # pyrefly: ignore[no-matching-overload]
            shifted = x[row, col].float() - broadcast
            s_acc = s_acc + torch.exp(shifted).sum(-1)
        if not observe_early:
            peak[row] = m_acc
        total[row] = s_acc


@helion.kernel(backend="metal", static_shapes=True)
def row_sums_of_float2(float2: torch.Tensor) -> torch.Tensor:
    """FP32 row sums of an argument named like the type of a compensated
    sum's pair, which the kernel body names."""
    m, n = float2.shape
    out = torch.empty([m], dtype=torch.float32, device=float2.device)
    for row in hl.tile(m):
        acc = hl.zeros([row], dtype=torch.float32)
        for col in hl.tile(n):
            acc = acc + float2[row, col].float().sum(-1)
        out[row] = acc
    return out


def heuristic_seeds(
    heuristic: type[AutotunerHeuristic], bound: BoundKernel
) -> list[helion.Config]:
    """``heuristic``'s seed configs for a bound kernel, as the autotuner
    plants them at bind: its list, or its one seed where it gives none."""
    assert bound.host_function is not None
    with bound.env:
        device_ir = bound.host_function.device_ir
        seeds = heuristic.get_seed_configs(bound.env, device_ir)
        if seeds is None:
            seed = heuristic.get_seed_config(bound.env, device_ir)
            seeds = [] if seed is None else [seed]
    return seeds


def render_msl(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config,
    num_sm: int = 16,
    run_args: tuple[object, ...] | None = None,
) -> str:
    """The MSL ``kernel`` generates for ``args`` at ``config``, without an
    Apple GPU: its generated module runs on ``args``, CPU tensors whose
    dtypes and shapes are all the MSL depends on, with a launcher that
    records its launch (``metal.export.record_launches``), so nothing
    compiles or launches.  A persistent kernel bakes the GPU's core count,
    which CPU tensors don't have, into its MSL: ``num_sm``.

    The module is generated anew, not taken from the bound kernel's compile
    cache, so a render under a patched heuristic sees the code the patch
    generates.  Each launch renders its MSL again, so one module serves
    every core count.

    ``run_args``, when given, are what the module runs on instead of
    ``args``: the same shapes and dtypes, sharing storage differently from
    the arguments codegen saw."""
    return render_code_and_msl(kernel, args, config, num_sm, run_args)[1]


def render_code_and_msl(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config,
    num_sm: int = 16,
    run_args: tuple[object, ...] | None = None,
) -> tuple[str, str]:
    """The Python module ``kernel`` generates for ``args`` at ``config`` and
    the MSL its launch renders, from one generation (:func:`render_msl`)."""
    module, code, args = _load(kernel, args, config, "render_msl")
    if run_args is not None:
        args = kernel.normalize_args(*run_args)
    entry = getattr(module, kernel.fn.__name__)
    (launch,) = record_launches(entry, args, num_sm=num_sm)
    return code, launch.source


def msl_renderer(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config,
    num_sm: int = 16,
) -> tuple[str, Callable[[tuple[object, ...]], str]]:
    """The Python module ``kernel`` generates for ``args`` at ``config``,
    generated once, and a function from the arguments of a call (the same
    shapes and dtypes, sharing storage as they may) to the MSL that call
    renders (:func:`render_msl`): one generation serves several calls."""
    module, code, _ = _load(kernel, args, config, "render_msl")
    entry = getattr(module, kernel.fn.__name__)

    def render(run_args: tuple[object, ...]) -> str:
        (launch,) = record_launches(
            entry, kernel.normalize_args(*run_args), num_sm=num_sm
        )
        return launch.source

    return code, render


def direct_argument(index: int) -> Callable[[Sequence[object]], object]:
    """A source projection of argument ``index`` that carries the index, as
    the prepared call's projections of direct arguments do
    (``_helion_arg_index``), for tests of prepared guard factories."""

    def extract(args: Sequence[object]) -> object:  # noqa: FURB118
        return args[index]

    extract._helion_arg_index = index  # pyrefly: ignore[missing-attribute]
    return extract


def run_with_msl(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: helion.Config | None = None,
    module_key: str = "",
) -> tuple[object, str, str]:
    """Compile and run ``kernel`` on ``args`` at ``config`` (None: as
    ``BoundKernel.to_code`` picks one, the kernel's own config if it has
    one) through the normal Helion pipeline;
    return its result, its generated Python and the MSL of the plan the
    call dispatched, which an earlier call of the module may have compiled.
    A new ``module_key`` loads a fresh module, whose MSL is generated anew."""
    # Imported here, on macOS: Linux CI imports the Metal test modules only to
    # skip them, and they import metal_jit behind a darwin check.
    from .._compiler.metal.metal_jit import _MetalKernel

    module, code, args = _load(kernel, args, config, module_key)
    recorded = {
        obj: _RecordedPlans(obj._plans)
        for obj in vars(module).values()
        if isinstance(obj, _MetalKernel)
    }
    for metal_kernel, plans in recorded.items():
        metal_kernel._plans = plans
    try:
        result = getattr(module, kernel.fn.__name__)(*args)
    finally:
        for metal_kernel, plans in recorded.items():
            metal_kernel._plans = dict(plans)
    torch.mps.synchronize()
    ((key, plans),) = [(p.key, p) for p in recorded.values() if p.key is not None]
    return result, code, plans[key][2]


class _RecordedPlans(dict["tuple[object, ...]", "LaunchPlan"]):
    """A Metal kernel's plans, which note the key of the last plan a launch
    looked up or stored: the plan that launch dispatched."""

    key: tuple[object, ...] | None = None

    @overload
    def get(
        self, key: tuple[object, ...], default: None = None, /
    ) -> LaunchPlan | None: ...

    @overload
    def get(self, key: tuple[object, ...], default: LaunchPlan, /) -> LaunchPlan: ...

    @overload
    def get(self, key: tuple[object, ...], default: _T, /) -> LaunchPlan | _T: ...

    def get(self, key: tuple[object, ...], default: object = None, /) -> object:
        self.key = key
        return super().get(key, default)

    def __setitem__(self, key: tuple[object, ...], value: LaunchPlan, /) -> None:
        self.key = key
        super().__setitem__(key, value)


@helion.kernel(backend="metal", static_shapes=True)
def subtract_row_max(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``y = x - max(x, dim=1)``: a loop over a row's tiles for its max, then
    another, on tiles of its own block, that reads them again
    (``tile_stash``).  ``y`` may be ``x``."""
    m, n = x.size()
    for tile_m in hl.tile(m):
        mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        for tile_n in hl.tile(n):
            mi = torch.maximum(mi, torch.amax(x[tile_m, tile_n].float(), dim=1))
        for tile_n in hl.tile(n):
            y[tile_m, tile_n] = (x[tile_m, tile_n].float() - mi[:, None]).to(y.dtype)
    return y


@helion.kernel(backend="metal", static_shapes=True)
def elementwise_add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x + y`` over one tiled dim: a tail tile masks every position of
    its loads, and the kernel has no reduction dim."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(backend="metal", static_shapes=False)
def copy_intervals(x: torch.Tensor, bounds: torch.Tensor) -> torch.Tensor:
    """Copy each row's interval, leaving the other elements undefined."""
    out = torch.empty_like(x)
    for row in hl.grid(bounds.size(0)):
        start = bounds[row, 0]
        stop = bounds[row, 1]
        for tile in hl.tile(start, stop):
            out[row, tile] = x[row, tile]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def previous_rows(x: torch.Tensor) -> torch.Tensor:
    """Row t is x's row t - 1, 0 for t = 0: a load of a column tile under
    a user's condition on the row (``extra_mask``)."""
    t_len, n = x.shape
    out = torch.empty_like(x)
    for tile_n, tile_t in hl.tile([n, t_len], block_size=[None, 1]):
        t = tile_t.begin
        out[t, tile_n] = hl.load(
            x, [t - 1, tile_n], extra_mask=tile_n.index * 0 + t - 1 >= 0
        )
    return out


@helion.kernel(backend="metal", static_shapes=True)
def slice_row_sums(x: torch.Tensor) -> torch.Tensor:
    """Each row's sum over its ``:`` slice: a row tile whose last tile is
    partial masks the rows, not the slice, whose lanes each thread walks
    when the slice is wider than its threads."""
    out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].sum(-1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def chunk_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, chunk: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each query row's attention over each ``chunk`` of keys, as a
    one-token decode splits it: the unnormalized output, the running max and
    the sum of exponentials of base 2 (merged by :func:`merge_chunks`).  q
    is [heads, rows, D], k and v [heads, S, D].  The keys of a chunk are
    dealt to ``block_w`` slots, each with its own softmax state, merged at
    the chunk's end; each key's score reduces over the head dim."""
    heads, rows, d = q.size()
    s = k.size(1)
    nchunks = (s + chunk - 1) // chunk
    acc_out = torch.empty(
        [nchunks, heads, rows, d], dtype=torch.float32, device=q.device
    )
    m_out = torch.empty([nchunks, heads, rows], dtype=torch.float32, device=q.device)
    l_out = torch.empty([nchunks, heads, rows], dtype=torch.float32, device=q.device)
    block_w = hl.register_block_size(1, 64)
    for tile_c, tile_b, tile_m in hl.tile(
        [nchunks, heads, rows], block_size=[1, 1, None]
    ):
        qq = q[tile_b, tile_m, :].to(torch.float32)
        m_i = hl.full([tile_b, tile_m, block_w], -1e30, dtype=torch.float32)
        l_i = hl.zeros([tile_b, tile_m, block_w], dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, block_w, d], dtype=torch.float32)
        for tile_n in hl.tile(  # pyrefly: ignore[no-matching-overload]
            tile_c.begin * chunk,
            torch.sym_min(s, (tile_c.begin + 1) * chunk),
            block_size=block_w,
        ):
            kk = k[tile_b, tile_n, :].to(torch.float32)
            vv = v[tile_b, tile_n, :].to(torch.float32)
            qk = torch.sum(qq[:, :, None, :] * kk[:, None, :, :], -1)
            m_new = torch.maximum(m_i, qk)
            p = torch.exp2(qk - m_new)
            alpha = torch.exp2(m_i - m_new)
            l_i = l_i * alpha + p
            acc = acc * alpha[:, :, :, None] + p[:, :, :, None] * vv[:, None, :, :]
            m_i = m_new
        mx = torch.amax(m_i, -1)
        corr = torch.exp2(m_i - mx[:, :, None])
        acc_out[tile_c, tile_b, tile_m, :] = torch.sum(acc * corr[:, :, :, None], 2)[
            None, :, :, :
        ]
        m_out[tile_c, tile_b, tile_m] = mx[None, :, :]
        l_out[tile_c, tile_b, tile_m] = torch.sum(l_i * corr, -1)[None, :, :]
    return acc_out, m_out, l_out


def merge_chunks(
    acc: torch.Tensor, peaks: torch.Tensor, sums: torch.Tensor
) -> torch.Tensor:
    """The attention :func:`chunk_attention`'s chunks make up: [heads, rows,
    D]."""
    w = torch.exp2(peaks - peaks.amax(0))
    return (acc * w[..., None]).sum(0) / (sums * w).sum(0)[..., None]


def chunk_attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """:func:`merge_chunks` of :func:`chunk_attention` in float64 on the
    CPU: a softmax of base 2 over every key."""
    scores = torch.einsum("brd,bsd->brs", q.cpu().double(), k.cpu().double())
    weights = torch.softmax(scores * math.log(2), -1)
    return torch.einsum("brs,bsd->brd", weights, v.cpu().double())


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def folded_rms_rotary(x: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    """One full-row RMS contraction feeds two half-row stores."""
    half = hl.specialize(x.size(-1)) // 2
    y, h, _ = x.shape
    out = torch.empty_like(x)
    for ty, th in hl.tile([y, h]):
        row = x[ty, th, :].float()
        inv_rms = torch.rsqrt((row * row).mean(-1, keepdim=True) + 1e-6)
        lo = x[ty, th, :half].float() * inv_rms
        hi = x[ty, th, half:].float() * inv_rms
        a = angle[ty, :half].float().reshape([ty.block_size, 1, half])
        b = angle[ty, half:].float().reshape([ty.block_size, 1, half])
        out[ty, th, :half] = (lo * a - hi * b).to(x.dtype)
        out[ty, th, half:] = (lo * b + hi * a).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def rotate_half_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    """An RMS norm, then the two halves of each row combined as rotary
    embeddings combine them: disjoint terminal slices of one output."""
    half = hl.specialize(x.size(-1)) // 2
    for row in hl.tile(x.size(0)):
        vals = x[row, :].to(torch.float32)
        inv = torch.rsqrt((vals * vals).mean(-1, keepdim=True) + 1e-6)
        lo = x[row, :half].to(torch.float32) * inv
        hi = x[row, half:].to(torch.float32) * inv
        out[row, :half] = (lo - hi).to(x.dtype)
        out[row, half:] = (lo + hi).to(x.dtype)


@helion.kernel(backend="metal", static_shapes=True)
def bits_scaled_products(
    x: torch.Tensor, w: torch.Tensor, d: torch.Tensor
) -> torch.Tensor:
    """Each 32-deep K tile's product scaled by its columns' half-precision
    scales, which ``d`` holds as int16 bits: a bitcast (``.view``, traced as
    ``aten.view.dtype`` and ``aten.alias``) decodes them in the update."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=32):
            part = x[tile_m, tile_k] @ w[tile_n, tile_k].T
            scale = d[tile_n, tile_k.begin // 32].view(torch.float16).to(torch.float32)
            acc = acc + part * scale[None, :]
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def addmm_k_loop(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A K loop accumulating ``torch.addmm``: every Metal matmul lowering
    takes it."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def scores_softmax(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """softmax(q @ k.T) over one key tile.  Under ``metal_matmul="scalar"``
    the passes after the max read the key tile again, from a lane array per
    head-dim lane of the scalar contraction."""
    m, _ = q.size()
    n = k.size(0)
    out = torch.empty([m, n], dtype=torch.float32, device=q.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            s = torch.mm(
                q[tile_m, :].to(torch.float32), k[tile_n, :].T.to(torch.float32)
            )
            p = torch.exp(s - torch.amax(s, -1, keepdim=True))
            out[tile_m, tile_n] = p / p.sum(-1, keepdim=True)
    return out


#: An MPP op's lhs read at the op from ``q``: the device view of a q tile
#: loaded before the op's loop (``attention_q_before_loop``), its extents
#: static where every tile is whole.
Q_VIEW = (
    r"_mpp_a = tensor<device half, (?:dextents<int32_t, 2>|"
    r"extents<int32_t, \d+, \d+>), tensor_inline>\(q \+"
)


@helion.kernel(backend="metal", static_shapes=True)
def attention_q_before_loop(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Online-softmax attention over [B, M, D] whose q tile, loaded before
    the key loop, is the QK op's lhs itself, as in the benchmark's
    ``gqa_attention_partial`` (``examples/attention.py`` scales it in the
    loop first)."""
    b, m, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    out = torch.empty_like(q)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=torch.float32)
        qt = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            kt = k[tile_b, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp(qk - m_ij[:, :, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_b, tile_n, :])
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def attention_q_before_loop_into(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``attention_q_before_loop`` writing into ``out``, an argument a call
    may pass sharing ``q``'s storage."""
    b, m, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=torch.float32)
        qt = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            kt = k[tile_b, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp(qk - m_ij[:, :, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            acc = torch.baddbmm(acc, p.to(v.dtype), v[tile_b, tile_n, :])
            m_i = m_ij
        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def attention_v_converted(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``attention_q_before_loop`` over bfloat16 inputs whose P.V takes P and
    V converted to float16: V, computed, is staged at each key tile by the
    head dim's ``:`` lane loop, which moves into the key loop with q's
    tile, staged once before it, ahead of it (``mpp_matmul._sink_lane_loop``)."""
    b, m, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=torch.float32)
        qt = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            kt = k[tile_b, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp(qk - m_ij[:, :, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            vt = v[tile_b, tile_n, :].to(torch.float16)
            acc = torch.baddbmm(acc, p.to(torch.float16), vt)
            m_i = m_ij
        out[tile_b, tile_m, :] = acc / l_i[:, :, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def attention_split_p(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``attention_v_converted`` with P split into two float16 parts, hi =
    half(P) and lo = half(P - hi), which keep about 22 bits of P: two P.V
    matmuls chained on one accumulator, each key tile running both into its
    cooperative tensor (``mpp_matmul.MppGroup.links``)."""
    b, m, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([tile_b, tile_m], dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=torch.float32)
        qt = q[tile_b, tile_m, :]
        for tile_n in hl.tile(n):
            kt = k[tile_b, tile_n, :]
            qk = torch.bmm(qt, kt.transpose(1, 2), out_dtype=torch.float32)
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            p = torch.exp(qk - m_ij[:, :, None])
            alpha = torch.exp(m_i - m_ij)
            l_i = l_i * alpha + torch.sum(p, -1)
            acc = acc * alpha[:, :, None]
            vt = v[tile_b, tile_n, :].to(torch.float16)
            p_hi = p.to(torch.float16)
            p_lo = (p - p_hi.to(torch.float32)).to(torch.float16)
            acc = torch.baddbmm(acc, p_hi, vt)
            acc = torch.baddbmm(acc, p_lo, vt)
            m_i = m_ij
        out[tile_b, tile_m, :] = acc / l_i[:, :, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def chained_addmm(a1: torch.Tensor, a2: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``a1 @ half(b) + a2 @ half(b)``, two addmm chained on one carry: the
    first's result is the second's acc, and the operand they share, half(b),
    is staged once per K tile."""
    m, k = a1.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a1.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            bt = b[tk, tn].to(torch.float16)
            acc = torch.addmm(acc, a1[tm, tk], bt)
            acc = torch.addmm(acc, a2[tm, tk], bt)
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def chained_addmm_scaled(
    a1: torch.Tensor, a2: torch.Tensor, a3: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    """Three addmm chained on one carry, which an element-wise update halves
    ahead of the first at each K tile."""
    m, k = a1.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a1.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = acc * 0.5
            acc = torch.addmm(acc, a1[tm, tk], b[tk, tn])
            acc = torch.addmm(acc, a2[tm, tk], b[tk, tn])
            acc = torch.addmm(acc, a3[tm, tk], b[tk, tn])
        out[tm, tn] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def chained_around_another(
    a1: torch.Tensor,
    a2: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``chained_addmm`` with another group's op, staging an operand of its
    own, between the two links that read half(b)'s one tile."""
    m, k = a1.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=a1.device)
    out2 = torch.empty([m, n], dtype=torch.float32, device=a1.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        acc2 = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k):
            bt = b[tk, tn].to(torch.float16)
            acc = torch.addmm(acc, a1[tm, tk], bt)
            acc2 = torch.addmm(acc2, c[tm, tk], d[tk, tn].to(torch.float16))
            acc = torch.addmm(acc, a2[tm, tk], bt)
        out[tm, tn] = acc
        out2[tm, tn] = acc2
    return out, out2


#: :func:`attention_q_before_loop` under ``fast_math``.
attention_q_before_loop_fast = helion.kernel(
    attention_q_before_loop.fn, backend="metal", static_shapes=True, fast_math=True
)


@helion.kernel(backend="metal", static_shapes=True)
def attention_dot_acc(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """An unnormalized online softmax over tiles of batches and rows: the
    running max of the float32 product of bf16 Q and K rescales ``acc``, and
    an ``hl.dot`` adds P, rounded to V's dtype, times V into it."""
    b, m, d = q.size()
    n = k.size(1)
    hl.specialize(d)
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        acc = hl.zeros([tile_b, tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(n):
            kt = k[tile_b, tile_n, :]
            qk = torch.bmm(
                q[tile_b, tile_m, :], kt.transpose(1, 2), out_dtype=torch.float32
            )
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            acc = acc * torch.exp(m_i - m_ij)[:, :, None]
            p = torch.exp(qk - m_ij[:, :, None])
            acc = hl.dot(p.to(v.dtype), v[tile_b, tile_n, :], acc=acc)
            m_i = m_ij
        out[tile_b, tile_m, :] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def int_row_sums(x: torch.Tensor, y: torch.Tensor, offset: int) -> torch.Tensor:
    """The row sums of ``(acc - offset)`` in float32, ``acc`` an int8
    matmul's int32 accumulator: a line reduction whose terms are integer
    ops on the accumulator, converted to float only after them."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m):
        acc = hl.zeros([tm, n], dtype=torch.int32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, :])
        out[tm] = (acc - offset).to(torch.float32).sum(-1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def held_beside_half_rows(
    x: torch.Tensor, y: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """exp of a K loop's accumulator, stored twice, beside its row sums in
    half, which no line holds: no row value in registers, so no held one."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    out2 = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, :])
        e = torch.exp(acc * 0.1)
        out[tile_m, :] = e
        out2[tile_m, :] = 2 * e
        rows[tile_m] = acc.sum(1).to(torch.float16)
    return out, out2


@helion.kernel(backend="metal", static_shapes=True)
def held_partner_sum(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two accumulators of one K loop, a = x @ y with its row sums in
    registers and p = a + b stored twice: a value held over a's elements
    that reads its partner b at each element."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    out2 = torch.empty([m, n], dtype=torch.float32, device=x.device)
    rows = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, n], dtype=torch.float32)
        b = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = torch.addmm(a, x[tile_m, tile_k], y[tile_k, :])
            b = torch.addmm(b, x[tile_m, tile_k], z[tile_k, :])
        rows[tile_m] = a.sum(-1)
        p = a + b
        out[tile_m, :] = p
        out2[tile_m, :] = 2 * p
    return out, out2, rows


@helion.kernel(backend="metal", static_shapes=True)
def row_sum_of_column_shift(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """The row sums of ``acc * 0.5 + c``, ``c`` a column max of ``w`` staged
    over the N block: a line reduction whose elements read a staged
    vector."""
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m):
        for tn in hl.tile(n, block_size=n):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
            c = torch.amax(w[:, tn].to(torch.float32), 0)
            out[tm] = (acc * 0.5 + c[None, :]).sum(-1)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def held_partner_relu(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Two accumulators of one K loop, a = x @ y with its row sums in
    registers and p = relu(b) held over b's elements, which the store of
    a + 2 * p reads in a loop over a: a held value of a partner."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    out2 = torch.empty([m, n], dtype=torch.float32, device=x.device)
    rows = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        a = hl.zeros([tile_m, n], dtype=torch.float32)
        b = hl.zeros([tile_m, n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = torch.addmm(a, x[tile_m, tile_k], y[tile_k, :])
            b = torch.addmm(b, x[tile_m, tile_k], z[tile_k, :])
        rows[tile_m] = a.sum(-1)
        p = torch.relu(b)
        out[tile_m, :] = p
        out2[tile_m, :] = a + p * 2
    return out, out2, rows


@helion.kernel(backend="metal", static_shapes=True)
def two_column_sums(
    x: torch.Tensor, y: torch.Tensor, out_x: torch.Tensor, out_y: torch.Tensor
) -> None:
    """Column sums of ``x`` and of ``y`` in one row loop: under the column
    layout both folds share one private lane loop."""
    n, m = x.shape
    for cols in hl.tile(m):
        ax = hl.zeros([cols], dtype=torch.float32)
        ay = hl.zeros([cols], dtype=torch.float32)
        for rows in hl.tile(n):
            ax = ax + x[rows, cols].sum(0)
            ay = ay + y[rows, cols].sum(0)
        out_x[cols] = ax
        out_y[cols] = ay


@helion.kernel(backend="metal", static_shapes=True)
def grid_softmax(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    """Softmax over the last axis of ``x + y`` on a three-axis grid, three
    passes over each row (``MetalGridRowReductionHeuristic``'s seeds)."""
    zs, ys, xs, rs = x.shape
    for tile_z, tile_y, tile_x in hl.tile([zs, ys, xs]):
        top = hl.full([tile_z, tile_y, tile_x], float("-inf"), dtype=torch.float32)
        for tile_r in hl.tile(rs):
            v = (
                x[tile_z, tile_y, tile_x, tile_r].float()
                + y[tile_z, tile_y, tile_x, tile_r].float()
            )
            top = torch.maximum(top, torch.amax(v, -1))
        total = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(rs):
            v = (
                x[tile_z, tile_y, tile_x, tile_r].float()
                + y[tile_z, tile_y, tile_x, tile_r].float()
            )
            total = total + torch.sum(torch.exp(v - top[:, :, :, None]), -1)
        for tile_r in hl.tile(rs):
            v = (
                x[tile_z, tile_y, tile_x, tile_r].float()
                + y[tile_z, tile_y, tile_x, tile_r].float()
            )
            p = torch.exp(v - top[:, :, :, None]) / total[:, :, :, None]
            out[tile_z, tile_y, tile_x, tile_r] = p.to(out.dtype)


@helion.kernel(backend="metal", static_shapes=True)
def row_and_column_sums(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row and column sums of ``acc * 0.5`` over 32-row tiles: the column
    sum keeps the value in the Scalar layout, so its row sum can't be a
    line."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    rows = torch.empty([m], dtype=torch.float32, device=x.device)
    cols = torch.empty([m // 32, n], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m, block_size=32):
        acc = hl.zeros([tm, n], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, :])
        d = acc * 0.5
        rows[tm] = d.sum(-1)
        cols[tm.id, :] = d.sum(0)
    return rows, cols


@helion.kernel(backend="metal", static_shapes=True)
def centered_column_sums(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Row sums of ``acc`` over 32-row tiles, and column sums of ``acc``
    less them: the difference reads the row sum as a line, but its column
    sum keeps it in the Scalar layout."""
    m, k = x.size()
    n = hl.specialize(y.size(1))
    rows = torch.empty([m], dtype=torch.float32, device=x.device)
    cols = torch.empty([m // 32, n], dtype=torch.float32, device=x.device)
    for tm in hl.tile(m, block_size=32):
        acc = hl.zeros([tm, n], dtype=torch.float32)
        for tk in hl.tile(k):
            acc = torch.addmm(acc, x[tm, tk], y[tk, :])
        r = acc.sum(-1)
        rows[tm] = r
        cols[tm.id, :] = (acc - r[:, None]).sum(0)
    return rows, cols


@helion.kernel(backend="metal", static_shapes=True)
def lane_scale_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Each row of x times w: with a block wider than its threads, a lane
    loop whose loads and store move four lanes at a time
    (``metal/lane_vectors.py``)."""
    r, h = x.size()
    out = torch.empty([r, h], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([r, h]):
        out[tile_r, tile_c] = x[tile_r, tile_c] * w[tile_c][None, :]
    return out


@helion.kernel(backend="metal", static_shapes=False)
def lane_scale_rows_dynamic(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``lane_scale_rows`` at run-time sizes: its strides baked in."""
    r, h = x.size()
    out = torch.empty([r, h], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([r, h]):
        out[tile_r, tile_c] = x[tile_r, tile_c] * w[tile_c][None, :]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def lane_add_int_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Each int32 row of x plus w: lane_scale_rows's lane loop over integer
    loads, which move four lanes at a time too."""
    r, h = x.size()
    out = torch.empty([r, h], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([r, h]):
        out[tile_r, tile_c] = x[tile_r, tile_c] + w[tile_c][None, :]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def lane_scale_rows_into(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """lane_scale_rows converted to out's type, which may be an integer's."""
    r, h = x.size()
    for tile_r, tile_c in hl.tile([r, h]):
        out[tile_r, tile_c] = (x[tile_r, tile_c] * w[tile_c][None, :]).to(out.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def run_triple_groups(x4: torch.Tensor) -> torch.Tensor:
    """``x4 * 3`` over [M, groups, lanes, P], each thread one run of P
    consecutive elements of each of its groups, one ``hl.static_range``
    step an element, masked where the tile of groups overhangs them: its
    steps are straight-line runs (``lane_vectors.vector_straight_runs``)."""
    m, ng, lanes, per = x4.shape
    out = torch.empty_like(x4)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        for v in hl.static_range(per):
            out[tm, tg, :, v] = x4[tm, tg, :, v] * 3
    return out


@helion.kernel(backend="metal", static_shapes=False)
def run_triple_groups_dynamic(x4: torch.Tensor) -> torch.Tensor:
    """``run_triple_groups`` at run-time sizes, its lanes and steps fixed:
    the strides reach the shader as integer arguments, which it bakes in."""
    m, ng, lanes, per = x4.shape
    hl.specialize(lanes)
    hl.specialize(per)
    out = torch.empty_like(x4)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        for v in hl.static_range(per):
            out[tm, tg, :, v] = x4[tm, tg, :, v] * 3
    return out


@helion.kernel(backend="metal", static_shapes=True)
def run_kept_quads(x4: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
    """``x4 * 3`` over [M, groups, lanes, 4] where ``keep`` is nonzero, zero
    elsewhere: each thread's four consecutive elements loaded and stored
    under masks of their own, which ``keep`` gives before the first."""
    m, ng, lanes, _ = x4.shape
    out = torch.zeros_like(x4)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        k0 = keep[tm, tg, :, 0] != 0
        k1 = keep[tm, tg, :, 1] != 0
        k2 = keep[tm, tg, :, 2] != 0
        k3 = keep[tm, tg, :, 3] != 0
        a0 = hl.load(x4, [tm, tg, slice(None), 0], extra_mask=k0)
        a1 = hl.load(x4, [tm, tg, slice(None), 1], extra_mask=k1)
        a2 = hl.load(x4, [tm, tg, slice(None), 2], extra_mask=k2)
        a3 = hl.load(x4, [tm, tg, slice(None), 3], extra_mask=k3)
        hl.store(out, [tm, tg, slice(None), 0], a0 * 3, extra_mask=k0)
        hl.store(out, [tm, tg, slice(None), 1], a1 * 3, extra_mask=k1)
        hl.store(out, [tm, tg, slice(None), 2], a2 * 3, extra_mask=k2)
        hl.store(out, [tm, tg, slice(None), 3], a3 * 3, extra_mask=k3)
    return out


#: Whether this Torch can tell which MPS buffers its allocator owns
#: (``torch._C._mps_host_alias_storage``).  Without it no two MPS buffers are
#: proven apart, so on an MPS call the passes that would move an access
#: across another argument's (straight-line runs, staged stores) leave it
#: in place; a run that moves none still forms.
MPS_PROVES_BUFFERS_APART = (
    getattr(torch._C, "_mps_host_alias_storage", None) is not None
)


def kernel_body(msl: str) -> str:
    """A rendered kernel's function, without the helpers defined before it."""
    return msl[msl.index("kernel void") :]


@helion.kernel(backend="metal", static_shapes=True)
def stage_codes_rows(x: torch.Tensor) -> torch.Tensor:
    """int8 codes ``clamp(round(4 x), -127, 127)`` of x [M, G, P, L], each
    thread one lane of a group's P rows, the rows' byte stores a lane apart
    (the fused producers' layout): with L the SIMD width and P >= 8, they
    are staged (``staged_stores``)."""
    m, ng, per, lanes = x.shape
    hl.specialize(per)
    hl.specialize(lanes)
    out = torch.empty([m, ng, per, lanes], dtype=torch.int8, device=x.device)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        for a in hl.static_range(per):
            q = torch.clamp(torch.round(x[tm, tg, a, :] * 4.0), -127.0, 127.0)
            out[tm, tg, a, :] = q.to(torch.int8)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def stage_codes_rows_into(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """stage_codes_rows into out, which may start anywhere in its storage."""
    m, ng, per, lanes = x.shape
    hl.specialize(per)
    hl.specialize(lanes)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        for a in hl.static_range(per):
            q = torch.clamp(torch.round(x[tm, tg, a, :] * 4.0), -127.0, 127.0)
            out[tm, tg, a, :] = q.to(torch.int8)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def stage_codes_rows_pair(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """stage_codes_rows's codes and their negations, each row's two stores
    side by side: two groups whose stores interleave."""
    m, ng, per, lanes = x.shape
    hl.specialize(per)
    hl.specialize(lanes)
    out = torch.empty([m, ng, per, lanes], dtype=torch.int8, device=x.device)
    neg = torch.empty_like(out)
    for tm, tg in hl.tile([m, ng], block_size=[1, None]):
        for a in hl.static_range(per):
            q = torch.clamp(torch.round(x[tm, tg, a, :] * 4.0), -127.0, 127.0)
            out[tm, tg, a, :] = q.to(torch.int8)
            neg[tm, tg, a, :] = (-q).to(torch.int8)
    return out, neg


@helion.kernel(backend="metal", static_shapes=True)
def stage_codes_rows_looped(x: torch.Tensor) -> torch.Tensor:
    """stage_codes_rows with each threadgroup looping over a row's groups:
    the SIMD groups reuse their staged rows from one step to the next."""
    m, ng, per, lanes = x.shape
    hl.specialize(per)
    hl.specialize(lanes)
    out = torch.empty([m, ng, per, lanes], dtype=torch.int8, device=x.device)
    for tm in hl.tile(m, block_size=1):
        for tg in hl.tile(ng):
            for a in hl.static_range(per):
                q = torch.clamp(torch.round(x[tm, tg, a, :] * 4.0), -127.0, 127.0)
                out[tm, tg, a, :] = q.to(torch.int8)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def stage_codes_rows_2d(x: torch.Tensor) -> torch.Tensor:
    """stage_codes_rows with both the rows and the groups tiled by the
    config: a threadgroup of 32 x groups x rows threads."""
    m, ng, per, lanes = x.shape
    hl.specialize(per)
    hl.specialize(lanes)
    out = torch.empty([m, ng, per, lanes], dtype=torch.int8, device=x.device)
    for tm, tg in hl.tile([m, ng]):
        for a in hl.static_range(per):
            q = torch.clamp(torch.round(x[tm, tg, a, :] * 4.0), -127.0, 127.0)
            out[tm, tg, a, :] = q.to(torch.int8)
    return out


#: stage_codes_rows's config: 8 groups a threadgroup, one SIMD group each.
STAGE_CONFIG = helion.Config(block_sizes=[8], num_warps=8)


@helion.kernel(backend="metal", static_shapes=True)
def run_quant_groups(
    x4: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row symmetric int8 codes of x4 [M, K / 256, 32, 8] with each
    256-group's code sum: a pass over the groups for the row's absolute
    maximum, then one for the codes, each thread's eight consecutive
    elements of a group as ``hl.static_range`` steps."""
    m, ng, lanes, per = x4.shape
    bm = hl.register_block_size(1, ng)
    bg = hl.register_block_size(1, ng)
    xq = torch.empty([m, ng, lanes, per], dtype=torch.int8, device=x4.device)
    sx = torch.empty([m], dtype=torch.float16, device=x4.device)
    xs = torch.empty([m, ng], dtype=torch.float32, device=x4.device)
    for tm in hl.tile(m, block_size=1):
        acc = hl.zeros([tm, bm, lanes], dtype=torch.float32)
        for tr in hl.tile(ng, block_size=bm):
            for v in hl.static_range(per):
                acc = torch.maximum(acc, torch.abs(x4[tm, tr, :, v].to(torch.float32)))
        row = torch.amax(torch.amax(acc, dim=-1), dim=-1)
        sc = torch.clamp(row / 127.0, min=2.0**-24).to(torch.float16)
        scf = sc.to(torch.float32)
        for tg in hl.tile(ng, block_size=bg):
            s = hl.zeros([tm, tg, lanes], dtype=torch.float32)
            for v in hl.static_range(per):
                x = x4[tm, tg, :, v].to(torch.float32) / scf[:, None, None]
                q = torch.clamp(torch.round(x), -127.0, 127.0)
                xq[tm, tg, :, v] = q.to(torch.int8)
                s = s + q
            xs[tm, tg] = torch.sum(s, dim=-1)
        sx[tm] = sc
    return xq, sx, xs


#: run_quant_groups's config: 16 groups a step, one SIMD group each.
RUN_QUANT_CONFIG = helion.Config(
    block_sizes=[16, 16], num_warps=16, num_threads=[16, 16]
)


@helion.kernel(backend="metal", static_shapes=True)
def lane_copy_of_a_helper_name(_helion_vload4_selected: torch.Tensor) -> torch.Tensor:
    """``lane_copy`` with its input named like the vector load it calls."""
    out = torch.empty_like(_helion_vload4_selected)
    for tile in hl.tile(_helion_vload4_selected.numel()):
        out[tile] = _helion_vload4_selected[tile]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def lane_rms_norm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A row's sum of squares over its one tile, whose loads the store pass
    reads back from the lane stash (``lane_reduction``)."""
    r, h = x.size()
    out = torch.empty_like(x)
    for tile_r in hl.tile(r):
        for tile_c in hl.tile(h):
            xf = x[tile_r, tile_c].to(torch.float32)
            inv = torch.rsqrt(torch.sum(xf * xf, dim=-1) / h + 1e-5)
            normed = (xf * inv[:, None]).to(x.dtype)
            out[tile_r, tile_c] = (w[tile_c].to(torch.float32) * normed).to(x.dtype)
    return out


@helion.kernel(backend="metal", static_shapes=True)
def lane_named_local(x: torch.Tensor) -> torch.Tensor:
    """A row sum that keeps column 0 in a local spelled like a lane copy of
    the slice index (``indices_1__lane0``) and reads it after the slice:
    the lane passes' copies of ``indices_1`` take another name."""
    out = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        indices_1__lane0 = x[tile, 0]
        row = x[tile, :] + indices_1__lane0[:, None]
        out[tile] = row.sum(-1) + indices_1__lane0
    return out


@helion.kernel(backend="metal", static_shapes=True)
def norm_add_norm(
    x: torch.Tensor, res: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A decoder layer's norm, residual add and second norm over ``:`` rows:
    the add written in x's dtype, then its own RMSNorm.  Two reductions over
    each row, every element of it read by both, so a row wider than its
    threads rolls into chunks read again per pass, or, under
    ``metal_lane_walk``, walks in lanes held across both."""
    r, h = x.size()
    h_out = torch.empty_like(x)
    n_out = torch.empty_like(x)
    for tile_r in hl.tile(r):
        xf = x[tile_r, :].to(torch.float32)
        inv1 = torch.rsqrt(torch.sum(xf * xf, -1) / h + 1e-6)
        n1 = (xf * inv1[:, None] * w1[None, :]).to(x.dtype)
        hb = (res[tile_r, :].to(torch.float32) + n1.to(torch.float32)).to(x.dtype)
        h_out[tile_r, :] = hb
        hf = hb.to(torch.float32)
        inv2 = torch.rsqrt(torch.sum(hf * hf, -1) / h + 1e-6)
        n_out[tile_r, :] = (hf * inv2[:, None] * w2[None, :]).to(x.dtype)
    return h_out, n_out


@helion.kernel(backend="metal", static_shapes=True)
def row_sums_and_positives(x: torch.Tensor, kept: torch.Tensor) -> torch.Tensor:
    """Each row's sum over a ':' dim, and the row's positive elements stored
    under an if on each element of that dim: a fold of the row's lanes
    can't copy the if per lane."""
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        row = x[tile_m, :]
        out[tile_m] = row.float().sum(-1)
        if row > 0:
            kept[tile_m, :] = row
    return out


def norm_add_norm_reference(
    x: torch.Tensor, res: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """:func:`norm_add_norm` in torch, rounding where it does."""
    h = x.size(-1)
    xf = x.float()
    inv1 = torch.rsqrt((xf * xf).sum(-1, keepdim=True) / h + 1e-6)
    hb = (res.float() + (xf * inv1 * w1).to(x.dtype).float()).to(x.dtype)
    hf = hb.float()
    inv2 = torch.rsqrt((hf * hf).sum(-1, keepdim=True) / h + 1e-6)
    return hb, (hf * inv2 * w2).to(x.dtype)


def no_mpp_lines() -> mock._patch[mock.MagicMock]:
    """A patch under which MPP plans keep row values in the Scalar layout,
    as for ops whose layout keeps none in registers (``metal/mpp_lines.py``):
    for tests of the Scalar layout's paths, which lines take over where a
    layout keeps them.  A context manager, or ``start()`` and ``stop()``."""
    from .._compiler.metal import fragment_lines

    return mock.patch.object(fragment_lines, "has_row_reductions", return_value=False)


@contextlib.contextmanager
def metal_gpu_cores(backend_name: str) -> Iterator[None]:
    """A GPU core count for the Metal backend's grid budget off a Mac.

    An autotuner asks the backend whether a config is viable, and Metal
    answers by the cores of this Mac's GPU (``grid_budget.gpu_cores``,
    ``torch.backends.mps.get_core_count()``). A torch built without MPS has
    none to report, so under ``backend_name`` "metal" there the CPU-only
    checks get an M4 Pro's 16; with MPS built, or for another backend,
    nothing is patched."""
    if backend_name != "metal" or torch.backends.mps.is_built():
        yield
        return
    with mock.patch("helion._compiler.metal.grid_budget.gpu_cores", return_value=16):
        yield


def mpp_only(
    kernel: helion.Kernel, args: tuple[object, ...], config: helion.Config | None
) -> helion.Config:
    """``config`` (the default for None) naming MPP's lowering, which a
    config without ``metal_matmul`` falls back from
    (``search_surface.MatmulFallback``): its refusals raise."""
    if config is None:
        config = kernel.bind(args).config_spec.default_config()
    return helion.Config.from_dict({"metal_matmul": "mpp", **config.config})


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def scale_by_0dim(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``x * s`` for a 0-dim ``s``, which binds as a buffer."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * s[()]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def row_scaled_sums(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    """``(x * s[:, None]).sum(-1)`` over a tile of rows wider than its
    threads: each row's scale, a lone load ahead of the K loop that reads
    it, and the rows' loads of x in the loop, which issue together."""
    m, k = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        sv = s[tile_m]
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + (x[tile_m, tile_k] * sv[:, None]).sum(-1)
        out[tile_m] = acc
    return out


@helion.kernel(backend="metal", static_shapes=True)
def scaled_rint_matvec(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``s * sum_k rint(x[k] / s) * w[n, k]`` with ``s = max(|x|) / 128``: a
    per-program prologue loop (the amax, which no output column reads) and
    a loop doing math (``metal::rint``, ``c10::metal::max``) beside a lane
    loop over each thread's output columns, when the column block holds
    more columns than threads (lane-loop placement runs the prologue once,
    outside the column lanes, and jams them into the main loop)."""
    (k,) = x.size()
    n = w.size(0)
    bk = hl.register_block_size(1, k)
    out = torch.empty([n], dtype=torch.float32, device=x.device)
    for tile_n in hl.tile(n):
        amax = hl.zeros([bk], dtype=torch.float32)
        for tile_a in hl.tile(k, block_size=bk):
            amax = torch.maximum(amax, torch.abs(x[tile_a]))
        s = amax.amax(0) / 128.0
        acc = hl.zeros([tile_n, bk], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=bk):
            q = torch.round(x[tile_k] / s)
            acc = acc + w[tile_n, tile_k] * q[None, :]
        out[tile_n] = acc.sum(1) * s
    return out


@helion.kernel(backend="metal", static_shapes=True)
def slice_sum_beside_loop_sum(x: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """``x.sum(-1) + z.sum(-1)``: a ':' slice's sum, whose lanes run in a
    loop when the slice is wider than its threads, then a device loop's
    accumulator, which the slice's reduction (a call the lane loop pins)
    reads after it; the loop and its accumulator's start run in the slice's
    lane loop together."""
    m, n = x.shape
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    block_n = hl.register_block_size(n)
    for tile_m in hl.tile(m):
        row = z[tile_m, :].sum(-1)
        acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
        for tile_n in hl.tile(n, block_size=block_n):
            acc += x[tile_m, tile_n]
        out[tile_m] = acc.sum(-1) + row
    return out


@helion.kernel(backend="metal", static_shapes=True)
def split_scaled_sum(part: torch.Tensor, sx: torch.Tensor) -> torch.Tensor:
    """``part.sum(0) * sx[:, None]`` over a tile of rows and columns wider than
    its threads: the row scale, read after the loop over the splits, stays
    after that loop in the column lane loop."""
    splits, m, n = part.size()
    out = torch.empty([m, n], dtype=torch.float32, device=part.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for s in range(splits):
            acc = acc + part[s, tile_m, tile_n]
        out[tile_m, tile_n] = acc * sx[tile_m][:, None]
    return out


@helion.kernel(backend="metal", static_shapes=True)
def w4a8_rows(
    xq: torch.Tensor,
    xs: torch.Tensor,
    wks: torch.Tensor,
    s: torch.Tensor,
    sx: torch.Tensor,
) -> torch.Tensor:
    """A W4A8 GEMM over K-step-major bytes ``wks`` [K / 256, N, 128] whose
    fold and epilogue read per-row values: each K tile's int8 x signed 4-bit
    product plus its rows' group sums ``xs`` [M, K / 256] times 8, scaled by
    the group's column scales, and the result by the rows' scales ``sx``."""
    m, k = xq.size()
    n = wks.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=xq.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(k, block_size=256):
            g = tk.begin // 256
            byte = wks[g, tn, (tk.index - tk.begin) // 2].to(torch.int32)
            nib = (byte >> ((tk.index % 2) * 4)[None, :]) & 0xF
            d = hl.dot(
                xq[tm, tk], ((nib ^ 8) - 8).to(torch.int8).T, out_dtype=torch.int32
            )
            acc = (
                acc
                + (d.to(torch.float32) + xs[tm, g][:, None] * 8.0) * s[g, tn][None, :]
            )
        out[tm, tn] = acc * sx[tm][:, None]
    return out


def w4a8_rows_args(
    m: int, k: int = 512, n: int = 256, device: str | torch.device = "cpu"
) -> tuple[torch.Tensor, ...]:
    """Inputs of :func:`w4a8_rows` at ``m`` rows, seeded."""
    gen = torch.Generator().manual_seed(0)
    args = (
        torch.randint(-127, 128, (m, k), dtype=torch.int8, generator=gen),
        torch.randn(m, k // 256, generator=gen),
        torch.randint(0, 256, (k // 256, n, 128), dtype=torch.uint8, generator=gen),
        torch.rand(k // 256, n, generator=gen),
        torch.rand(m, generator=gen),
    )
    return tuple(a.to(device) for a in args)


#: The block dims and runtime-scalar positions of :func:`launch_key_cases`.
LAUNCH_KEY_DIMS = (64, 1, 1)
LAUNCH_KEY_BY_VALUE = (3,)


def _five_parameters(a: object, b: object, c: object, d: object, e: object) -> None:
    """The body of :func:`flagged_launch_kernel`: five parameters, one per
    argument of :func:`launch_key_cases` (the run facts zip the parameter
    names with the arguments)."""


def flagged_launch_kernel(
    *,
    relations: bool,
    atomic: bool,
    overlaps: bool,
    visible_max: bool,
    tiles: bool,
    spans: bool,
) -> _MetalKernel:
    """A kernel whose flags, read from its body otherwise, say which facts
    of the arguments its launch key holds (``_MetalKernel._launch_key``)."""
    from .._compiler.metal.metal_jit import _MetalKernel

    kernel = _MetalKernel(_five_parameters)
    kernel.__dict__.update(
        _plan_keys_relations=relations,
        _has_atomic_add=atomic,
        _may_replay_visible_max=visible_max,
        _keys_spans=spans,
    )
    kernel._keys_overlaps = overlaps
    kernel._keys_tiles = tiles
    return kernel


def launch_key_cases(device: str | torch.device) -> dict[str, tuple[object, ...]]:
    """Launch arguments on ``device`` that a launch key tells apart: distinct
    tensors, views of one storage that overlap and that do not, one tensor
    twice, empty views, a parameter, with a runtime scalar at
    :data:`LAUNCH_KEY_BY_VALUE` and baked values elsewhere."""
    buf = torch.empty(64, device=device)

    def empty(*shape: int, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        return torch.empty(*shape, dtype=dtype, device=device)

    return {
        "distinct": (empty(16), empty(4, 4), empty(0), 2.0, 3),
        "overlapping views": (buf[:32], buf[16:48], empty(8), 2.0, 3),
        "disjoint views": (buf[:32], buf[32:], buf[::2], 2.0, "baked"),
        "one tensor twice": (buf, buf, empty(8), 1, None),
        "empty views": (buf[:0], buf[:0], empty(8, dtype=torch.half), 2.0, 3),
        "parameter": (torch.nn.Parameter(empty(8)), buf, buf[1:], 2.0, 3),
    }


def walked_launch_key(
    kernel: _MetalKernel, args: tuple[object, ...], *, keys_runs: bool
) -> tuple[object, ...]:
    """``kernel``'s key for a launch of ``args`` from the walks of the
    arguments alone, without the one pass (``metal_jit._launch_facts``)."""
    from .._compiler.metal import metal_jit

    with mock.patch.object(metal_jit, "_launch_facts", return_value=None):
        return kernel._launch_key(
            LAUNCH_KEY_DIMS, args, LAUNCH_KEY_BY_VALUE, keys_runs=keys_runs
        )


def bf16_conversions_unread(msl: str, value: str) -> bool:
    """Whether ``msl`` converts ``value`` to bfloat through float
    (``static_cast<bfloat>`` or a lane copy's ``helion_bf16_cast``) and never
    widens such a conversion back to float (``metal/exact_int_bf16.py``)."""
    names = re.findall(
        r"auto (\w+) = (?:static_cast<bfloat>|helion_bf16_cast)\("
        rf"static_cast<float>\({re.escape(value)}\)\);",
        msl,
    )
    return bool(names) and all(f"static_cast<float>({n})" not in msl for n in names)
