"""Triton code generation for ROCm targets.

Checks bind on CPU against modelled ROCm GPUs for the pipeline stages
of chained-dot loops (``Backend.loop_pipeline_stages``), the loads of
one-wide matmul operand tiles (``Backend.squeezes_unit_tile_loads``) and
double-precision atomic exchanges.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._hardware import HardwareInfo
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["triton"])]


def _attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(k.size(1)):
            qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, tile_n, :].T)
            p = torch.exp2(qk - qk.amax(-1, keepdim=True))
            acc = hl.dot(p.to(v.dtype), v[tile_b.begin, tile_n, :], acc=acc)
        out[tile_b.begin, tile_m, :] = acc
    return out


def _attention_atomic(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """``_attention`` whose loop also adds into an argument: its
    ``range_num_stages`` slot is pinned (triton#8259)."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(k.size(1)):
            qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, tile_n, :].T)
            p = torch.exp2(qk - qk.amax(-1, keepdim=True))
            acc = hl.dot(p.to(v.dtype), v[tile_b.begin, tile_n, :], acc=acc)
            hl.atomic_add(counts, [tile_b.begin, tile_n], 1.0)
        out[tile_b.begin, tile_m, :] = acc
    return out


def _attention_branch(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``_attention`` with its second dot under a test on a block size,
    which code generation decides: the emitted loop holds both dots."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(k.size(1)):
            qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, tile_n, :].T)
            p = torch.exp2(qk - qk.amax(-1, keepdim=True))
            if tile_n.block_size == 32:
                acc = hl.dot(p.to(v.dtype), v[tile_b.begin, tile_n, :], acc=acc)
        out[tile_b.begin, tile_m, :] = acc
    return out


def _attention_static(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``_attention`` with its second dot in a one-trip loop, which a config
    can emit as a ``tl.static_range`` that Triton unrolls into the outer
    loop."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(k.size(1)):
            qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, tile_n, :].T)
            p = torch.exp2(qk - qk.amax(-1, keepdim=True))
            for _ in hl.grid(1):
                acc = hl.dot(p.to(v.dtype), v[tile_b.begin, tile_n, :], acc=acc)
        out[tile_b.begin, tile_m, :] = acc
    return out


def _carried_static(q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A two-trip loop whose dot reads the dot of the trip before."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for _tile_n in hl.tile(w.size(1)):
            p = q[tile_b.begin, tile_m, :].to(torch.float32)
            for _ in hl.grid(2):
                p = hl.dot(p.to(w.dtype), w[tile_b.begin, :, :])
            acc = acc + p
        out[tile_b.begin, tile_m, :] = acc
    return out


def _carried_grid(q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``_carried_loop`` over a 2-D device loop (``w`` is ``[32, 2, d, d]``):
    each axis is a loop of its own, the second, of two trips, inside the
    first."""
    b, m, _ = q.shape
    out = torch.empty_like(q, dtype=torch.float32)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        p = q[tile_b.begin, tile_m, :].to(torch.float32)
        for i, j in hl.grid([w.size(0), w.size(1)]):
            p = hl.dot(p.to(w.dtype), w[i, j, :, :])
        out[tile_b.begin, tile_m, :] = p
    return out


def _carried_loop(q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """A loop whose dot reads the dot of the trip before, with a matrix
    loaded per trip (``w`` is ``[b, trips, d, d]``)."""
    b, m, _ = q.shape
    out = torch.empty_like(q, dtype=torch.float32)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        p = q[tile_b.begin, tile_m, :].to(torch.float32)
        for trip in hl.grid(w.size(1)):
            p = hl.dot(p.to(w.dtype), w[tile_b.begin, trip, :, :])
        out[tile_b.begin, tile_m, :] = p
    return out


def _attention_inline_dot(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``_attention`` with its second dot in ``hl.inline_triton``."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(k.size(1)):
            qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, tile_n, :].T)
            p = torch.exp2(qk - qk.amax(-1, keepdim=True))
            acc = hl.inline_triton(
                "tl.dot({0}, {1}, acc={2})",
                [p.to(v.dtype), v[tile_b.begin, tile_n, :], acc],
                acc,
            )
        out[tile_b.begin, tile_m, :] = acc
    return out


def _attention_inline_both(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``_attention`` with both dots, and the exp2 between them, in one
    ``hl.inline_triton`` snippet."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(k.size(1)):
            acc = hl.inline_triton(
                "tl.dot(tl.exp2(tl.dot({0}, tl.trans({1}))).to({2}.dtype), {2},"
                " acc={3})",
                [
                    q[tile_b.begin, tile_m, :],
                    k[tile_b.begin, tile_n, :],
                    v[tile_b.begin, tile_n, :],
                    acc,
                ],
                acc,
            )
        out[tile_b.begin, tile_m, :] = acc
    return out


_CHAINED_DOTS_HELPER = """
@triton.jit
def chained_dots(q, k, v):
    acc = tl.zeros(q.shape, tl.float32)
    for _ in tl.range(0, 4):
        p = tl.exp2(tl.dot(q, tl.trans(k)))
        acc = tl.dot(p.to(v.dtype), v, acc)
    return acc
"""


def _attention_helper(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """A flat root whose ``hl.triton_kernel`` helper holds a loop of two
    chained dots, which runs at the kernel's ``num_stages``."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        out[tile_b.begin, tile_m, :] = hl.triton_kernel(
            _CHAINED_DOTS_HELPER,
            args=(
                q[tile_b.begin, tile_m, :],
                k[tile_b.begin, :, :],
                v[tile_b.begin, :, :],
            ),
            output_like=hl.zeros([tile_m, d], dtype=torch.float32),
        )
    return out


def _attention_root(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``_attention`` over whole K and V: its dots chain in the root body."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, :, :].T)
        p = torch.exp2(qk - qk.amax(-1, keepdim=True))
        out[tile_b.begin, tile_m, :] = hl.dot(p.to(v.dtype), v[tile_b.begin, :, :])
    return out


def _attention_root_then_in_place(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    """``_attention_root``, then a second root that reads and writes ``x``
    (pinned for triton#8259); a persistent kernel runs both in one range."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, :, :].T)
        p = torch.exp2(qk - qk.amax(-1, keepdim=True))
        out[tile_b.begin, tile_m, :] = hl.dot(p.to(v.dtype), v[tile_b.begin, :, :])
    for tile in hl.tile(x.size(0)):
        x[tile] = x[tile] + 1
    return out


def _copy_then_attention_sharing_its_block(
    x: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    counts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A root that copies ``x`` in tiles of a registered block size, then an
    ``_attention`` root whose KV loop tiles by the same block size (that loop
    and the first root's grid share one block id) and that then updates
    ``counts`` in place (pinned for triton#8259); a persistent kernel runs
    both roots in one range."""
    bs = hl.register_block_size(32, 64)
    copy = torch.empty_like(x)
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile in hl.tile(x.size(0), block_size=bs):
        copy[tile] = x[tile]
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(k.size(1), block_size=bs):
            qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, tile_n, :].T)
            p = torch.exp2(qk - qk.amax(-1, keepdim=True))
            acc = hl.dot(p.to(v.dtype), v[tile_b.begin, tile_n, :], acc=acc)
        out[tile_b.begin, tile_m, :] = acc
        counts[tile_b.begin, tile_m] = counts[tile_b.begin, tile_m] + 1
    return copy, out


def _carried_inline(q: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``_carried_loop`` whose carried operand passes through an
    ``hl.inline_triton`` snippet whose ``output_like`` is a loaded tile."""
    b, m, _ = q.shape
    out = torch.empty_like(q, dtype=torch.float32)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        p = q[tile_b.begin, tile_m, :].to(torch.float32)
        for trip in hl.grid(w.size(1)):
            like = q[tile_b.begin, tile_m, :]
            lhs = hl.inline_triton("{0}", [p.to(w.dtype)], like)
            p = hl.dot(lhs, w[tile_b.begin, trip, :, :])
        out[tile_b.begin, tile_m, :] = p
    return out


def _attention_step(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """``_attention_static`` with a stepped one-trip loop."""
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(k.size(1)):
            qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, tile_n, :].T)
            p = torch.exp2(qk - qk.amax(-1, keepdim=True))
            for _ in hl.grid(0, 1, 1):
                acc = hl.dot(p.to(v.dtype), v[tile_b.begin, tile_n, :], acc=acc)
        out[tile_b.begin, tile_m, :] = acc
    return out


def _attention_2d_loop(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``_attention`` whose KV loop is the inner axis of a 2-D device
    loop."""
    b, m, d = q.shape
    out = torch.zeros([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m], block_size=[1, None]):
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for _tile_h, tile_n in hl.tile([2, k.size(1)], block_size=[1, None]):
            qk = hl.dot(q[tile_b.begin, tile_m, :], k[tile_b.begin, tile_n, :].T)
            p = torch.exp2(qk - qk.amax(-1, keepdim=True))
            acc = hl.dot(p.to(v.dtype), v[tile_b.begin, tile_n, :], acc=acc)
        out[tile_b.begin, tile_m, :] = acc
    return out


def _matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.shape
    out = torch.empty([m, y.size(1)], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, y.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


def _render(
    fn,
    args,
    arch: str | None,
    *,
    settings: dict[str, object] | None = None,
    without_range_slot: int | None = None,
    current_arch: str | None = None,
    **config: object,
) -> str:
    """``fn``'s Triton code for ``config`` on a modelled ROCm GPU of
    ``arch``, or on a CUDA GPU for ``None``; ``without_range_slot`` drops a
    block's ``range_num_stages`` slot, as ``ConfigSpec._remove_duplicates``
    does for a block that two loops of different ranks share."""
    kernel = helion.kernel(
        fn,
        backend="triton",
        **{"static_shapes": True, "fast_math": True, **(settings or {})},
    )
    if arch is None:
        with cpu_render_target():
            return kernel._bind_isolated(args).to_code(helion.Config(**config))
    rocm = HardwareInfo("rocm", arch, "7.0.2", arch)
    with (
        cpu_render_target(is_hip=True, hardware=rocm, capability=(9, 5)),
        # The compile device's arch, which the load squeeze and the
        # chained-dot clamp read: the render's device is the CPU.
        patch("helion._compat.amd_device_arch", return_value=arch),
        # Keep the modelled probes out of the per-device property cache.
        patch("helion._compat._amd_base_arch", return_value=current_arch or arch),
        patch("helion._compat._current_amd_arch", return_value=current_arch or arch),
        patch("helion._compat._is_amd_cdna", return_value=True),
    ):
        bound = kernel._bind_isolated(args)
        if without_range_slot is not None:
            bound.config_spec.range_num_stages.disable_block_id(without_range_slot)
        return bound.to_code(helion.Config(**config))


def _inner_range(code: str) -> str:
    """The first ``tl.range`` loop: the root's device loop."""
    return next(line.strip() for line in code.splitlines() if "tl.range(" in line)


def _kernel_stages(code: str) -> int:
    """The ``num_stages`` launch option of the kernel."""
    (line,) = [line for line in code.splitlines() if "_launcher(" in line]
    return int(line.split("num_stages=")[1].split(",")[0].split(")")[0])


@skipIfRefEager("checks generated code")
def test_persistent_root_of_chained_dots_runs_three_deep():
    """A persistent kernel's ``tl.range`` runs the root once a trip, as a
    device loop runs its body, and counts as one, with every graph nested in
    it: on an MI350 at a kernel ``num_stages`` of 4 Triton gives it the
    block-pingpong schedule (``amdg.cond_barrier`` in the TTGIR) for two
    chained dots in the root, and for those of a device loop of one trip,
    which it folds into the root, though that loop runs 3 deep. The range
    takes the option of the root's first grid block, lowered from 4 to 3
    where the config gives it 4; without one it runs at the kernel's
    num_stages, which becomes 3, as in a range that a pinned root shares
    (triton#8259), which gets no option of its own, also where a device
    loop of another root shares that block and is lowered. A flat root,
    a root without chained dots and other architectures keep the config's
    stages; the compile device's architecture counts, not the current
    GPU's."""
    bf16 = torch.bfloat16
    q = torch.randn(2, 64, 32, dtype=bf16)
    whole = (q, torch.randn(2, 32, 32, dtype=bf16), torch.randn(2, 32, 32, dtype=bf16))
    attention = (
        q,
        torch.randn(2, 64, 32, dtype=bf16),
        torch.randn(2, 64, 32, dtype=bf16),
    )
    matmul = (torch.randn(64, 64, dtype=bf16), torch.randn(64, 64, dtype=bf16))
    four = {"num_stages": 4}

    def ranges(code: str) -> list[str]:
        return [line.strip() for line in code.splitlines() if "tl.range(" in line]

    for pid_type in ("persistent_blocked", "persistent_interleaved"):
        for root_stages in ([0], [4]):
            code = _render(
                _attention_root,
                whole,
                "gfx950",
                block_sizes=[32],
                pid_type=pid_type,
                range_num_stages=root_stages,
                **four,
            )
            (persistent,) = ranges(code)
            option = "num_stages=3" if root_stages == [4] else None
            assert (
                (option in persistent) if option else ("num_stages" not in persistent)
            ), (pid_type, root_stages, persistent)
            assert _kernel_stages(code) == 3, (pid_type, root_stages)
        # One trip of the KV loop (64 of 64) or two: the loop runs 3 deep.
        for block_n in (64, 32):
            code = _render(
                _attention,
                attention,
                "gfx950",
                block_sizes=[32, block_n],
                pid_type=pid_type,
                **four,
            )
            persistent, inner = ranges(code)
            assert "num_stages" not in persistent, (pid_type, block_n)
            assert "num_stages=3" in inner, (pid_type, block_n)
            assert _kernel_stages(code) == 3, (pid_type, block_n)
        code = _render(
            _attention_root_then_in_place,
            (*whole, torch.zeros(64)),
            "gfx950",
            block_sizes=[32, 32],
            pid_type=pid_type,
            **four,
        )
        assert "num_stages" not in ranges(code)[0], pid_type
        assert _kernel_stages(code) == 3, pid_type
        # A device loop of another root that shares the first root's grid
        # block (and so its range_num_stages slot) is lowered; the
        # persistent range, which takes that block's option, is not.
        code = _render(
            _copy_then_attention_sharing_its_block,
            (torch.randn(128), *attention, torch.zeros(2, 64)),
            "gfx950",
            block_sizes=[32, 32],
            pid_type=pid_type,
            **four,
        )
        persistent, inner = ranges(code)
        assert "num_stages" not in persistent, (pid_type, persistent)
        assert "num_stages=3" in inner, pid_type
        assert _kernel_stages(code) == 3, pid_type
        code = _render(
            _matmul,
            matmul,
            "gfx950",
            block_sizes=[32, 32, 32],
            pid_type=pid_type,
            **four,
        )
        assert _kernel_stages(code) == 4, pid_type
        assert "num_stages" not in ranges(code)[0], pid_type
    flat = _render(_attention_root, whole, "gfx950", block_sizes=[32], **four)
    assert _kernel_stages(flat) == 4
    for arch, current, stages in (
        ("gfx90a", None, 4),
        (None, None, 4),
        # The compile device decides, not the process's current GPU.
        ("gfx950", "gfx90a", 3),
        ("gfx90a", "gfx950", 4),
    ):
        code = _render(
            _attention_root,
            whole,
            arch,
            block_sizes=[32],
            pid_type="persistent_blocked",
            current_arch=current,
            **four,
        )
        assert _kernel_stages(code) == stages, (arch, current)


@skipIfRefEager("checks generated code")
def test_chained_dot_loop_is_pipelined_three_deep_under_four_stages():
    """Under a kernel ``num_stages`` of 4, Triton gives a gfx942 or gfx950
    loop of two chained dots pipelined 4 deep its block-pingpong schedule,
    which races on gfx950; such a loop is emitted 3 deep, also when code
    generation keeps the second dot from a branch on a block size or from a
    loop it unrolls.  A loop pinned for triton#8259 gets no per-loop
    ``num_stages``: the kernel's becomes 3 instead.  Other depths, a loop of
    one dot and other architectures keep the config's stages."""
    bf16 = torch.bfloat16
    attention = (
        torch.randn(2, 64, 32, dtype=bf16),
        torch.randn(2, 64, 32, dtype=bf16),
        torch.randn(2, 64, 32, dtype=bf16),
    )
    matmul = (torch.randn(64, 64, dtype=bf16), torch.randn(64, 64, dtype=bf16))
    grid_weights = torch.randn(32, 2, 32, 32, dtype=bf16)
    four = {"num_stages": 4}
    # (kernel, inputs, arch, config, the loop's option, the kernel's stages)
    cases = [
        (_attention, attention, "gfx950", four, "num_stages=3", 4),
        (
            _attention,
            attention,
            "gfx950",
            {**four, "range_num_stages": [0, 4]},
            "num_stages=3",
            4,
        ),
        (
            _attention,
            attention,
            "gfx950",
            {**four, "range_num_stages": [0, 2]},
            "num_stages=2",
            4,
        ),
        (_attention_branch, attention, "gfx950", four, "num_stages=3", 4),
        (
            _attention_static,
            attention,
            "gfx950",
            {**four, "static_ranges": [True]},
            "num_stages=3",
            4,
        ),
        # A one-trip loop is folded into the body as well.
        (
            _attention_static,
            attention,
            "gfx950",
            {**four, "static_ranges": [False]},
            "num_stages=3",
            4,
        ),
        # A nested loop of two trips, unrolled or not (conservatively), with
        # a carried dot.
        (
            _carried_static,
            (attention[0], torch.randn(2, 32, 32, dtype=bf16)),
            "gfx950",
            {**four, "static_ranges": [True]},
            "num_stages=3",
            4,
        ),
        (
            _carried_static,
            (attention[0], torch.randn(2, 32, 32, dtype=bf16)),
            "gfx950",
            {**four, "static_ranges": [False]},
            "num_stages=3",
            4,
        ),
        # The same through the inner axis of a 2-D device loop: the first
        # axis's loop holds the second's.
        (
            _carried_grid,
            (attention[0], grid_weights),
            "gfx950",
            {**four, "static_ranges": [True]},
            "num_stages=3",
            4,
        ),
        (
            _carried_grid,
            (attention[0], grid_weights),
            "gfx950",
            {**four, "static_ranges": [False]},
            "num_stages=3",
            4,
        ),
        (_attention_step, attention, "gfx950", four, "num_stages=3", 4),
        # A carried dot chains across the trips that the loop's unroll
        # factor puts in one body.
        (
            _carried_loop,
            (attention[0], torch.randn(2, 4, 32, 32, dtype=bf16)),
            "gfx950",
            {**four, "range_unroll_factors": [0, 2]},
            "num_stages=3",
            4,
        ),
        (
            _carried_loop,
            (attention[0], torch.randn(2, 4, 32, 32, dtype=bf16)),
            "gfx950",
            four,
            None,
            4,
        ),
        # ``hl.inline_triton`` and ``hl.triton_kernel`` are opaque: a dot in
        # a snippet, two dots in one, or a carried operand passed through
        # one, counts, and the kernel's num_stages, at which the loops of
        # their code run, is lowered too.
        (_attention_inline_dot, attention, "gfx950", four, "num_stages=3", 3),
        (_attention_inline_both, attention, "gfx950", four, "num_stages=3", 3),
        (
            _carried_inline,
            (attention[0], torch.randn(2, 4, 32, 32, dtype=bf16)),
            "gfx950",
            {**four, "range_unroll_factors": [0, 2]},
            "num_stages=3",
            3,
        ),
        # The first ``tl.range`` is the helper's, which takes no option.
        (_attention_helper, attention, "gfx950", four, None, 3),
        (_attention_helper, attention, "gfx90a", four, None, 4),
        (_attention_atomic, (*attention, torch.zeros(2, 64)), "gfx950", four, None, 3),
        (_attention, attention, "gfx950", {"num_stages": 3}, None, 3),
        (_attention, attention, "gfx942", four, "num_stages=3", 4),
        (_attention, attention, "gfx90a", four, None, 4),
        (_matmul, matmul, "gfx950", four, None, 4),
    ]
    for fn, args, arch, config, option, kernel_stages in cases:
        block_sizes = {_matmul: [32, 32, 32], _attention_helper: [32]}.get(
            fn,
            [32] if fn in (_carried_loop, _carried_inline, _carried_grid) else [32, 32],
        )
        code = _render(fn, args, arch, block_sizes=block_sizes, **config)
        line = _inner_range(code)
        if option is None:
            assert "num_stages" not in line, (fn.__name__, arch, config, line)
        else:
            assert option in line, (fn.__name__, arch, config, line)
        assert _kernel_stages(code) == kernel_stages, (fn.__name__, arch, config)
    # A chained-dot loop whose block (2, the KV loop's) lost its slot takes
    # no per-loop option either: the kernel's num_stages is lowered.
    code = _render(
        _attention,
        attention,
        "gfx950",
        without_range_slot=2,
        block_sizes=[32, 32],
        **four,
    )
    assert "num_stages" not in _inner_range(code)
    assert _kernel_stages(code) == 3
    # Each axis of a 2-D device loop is a ``tl.range`` of its own; the KV
    # axis (block 3) without a slot lowers the kernel's num_stages too.
    for without, kv_option, kernel_stages in ((None, "num_stages=3", 4), (3, None, 3)):
        code = _render(
            _attention_2d_loop,
            attention,
            "gfx950",
            without_range_slot=without,
            block_sizes=[32, 32],
            **four,
        )
        (kv_line,) = [line for line in code.splitlines() if "tl.range(0, 64" in line]
        if kv_option is None:
            assert "num_stages" not in kv_line, kv_line
        else:
            assert kv_option in kv_line, kv_line
        assert _kernel_stages(code) == kernel_stages, without
    # Only the loops of the axes that hold another axis's loop chain the
    # carried dot: the innermost axis's keeps the kernel's stages, also
    # under the other loop order, and the first axis's unroll factor does
    # not reach it.
    for config, outer, inner in (
        ({}, "offset_3 in tl.range(0, 32", "offset_4 in tl.range(0, 2"),
        (
            {"loop_orders": [[0, 1], [1, 0]]},
            "offset_4 in tl.range(0, 2",
            "offset_3 in tl.range(0, 32",
        ),
        (
            {"range_unroll_factors": [0, 2, 0]},
            "offset_3 in tl.range(0, 32",
            "offset_4 in tl.range(0, 2",
        ),
    ):
        code = _render(
            _carried_grid,
            (attention[0], grid_weights),
            "gfx950",
            block_sizes=[32],
            **four,
            **config,
        )
        (outer_line,) = [line for line in code.splitlines() if outer in line]
        (inner_line,) = [line for line in code.splitlines() if inner in line]
        assert "num_stages=3" in outer_line, (config, outer_line)
        assert "num_stages" not in inner_line, (config, inner_line)
        assert _kernel_stages(code) == 4, config


def _unit_tile_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    b, m, d = q.shape
    out = torch.empty([b, m, d], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m]):
        acc = hl.zeros([tile_b, tile_m, d], dtype=torch.float32)
        for tile_n in hl.tile(k.size(1)):
            qk = torch.bmm(q[tile_b, tile_m, :], k[tile_b, tile_n, :].transpose(1, 2))
            acc = torch.baddbmm(acc, qk.to(v.dtype), v[tile_b, tile_n, :])
        # Not a matmul operand: keeps its rank.
        out[tile_b, tile_m, :] = acc + q[tile_b, tile_m, :].float()
    return out


def _loop_unit_tile_bmm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A one-wide tile of a device loop indexes the batch of both operands."""
    nb, m, _ = x.shape
    n = y.size(2)
    out = torch.zeros([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_b in hl.tile(nb):
            acc = acc + torch.bmm(x[tile_b, tile_m, :], y[tile_b, :, tile_n]).sum(0)
        out[tile_m, tile_n] = acc
    return out


def _jagged_rows_bmm(
    x: torch.Tensor, lengths: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """``x[tile_m, tile_b, :]``: a jagged row tile beside the one-wide
    batch tile."""
    m, nb, _ = x.shape
    out = torch.zeros([nb, m, w.size(2)], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(nb):
        row_lengths = lengths[tile_b]
        for tile_m in hl.jagged_tile(row_lengths):
            a = x[tile_m, tile_b, :]
            out[tile_b, tile_m, :] = torch.bmm(a.permute(1, 0, 2), w[tile_b, :, :])
    return out


def _broadcast_rows_bmm(
    q: torch.Tensor, r: torch.Tensor, k: torch.Tensor
) -> torch.Tensor:
    """``r[tile_b, tile_m, :]`` over a size-1 row dim: the row tile
    broadcasts it."""
    b, m, _ = q.shape
    n = k.size(1)
    out = torch.empty([b, m, n], dtype=torch.float32, device=q.device)
    for tile_b, tile_m in hl.tile([b, m]):
        qk = torch.bmm(r[tile_b, tile_m, :], k[tile_b, :, :].transpose(1, 2))
        out[tile_b, tile_m, :] = qk + q[tile_b, tile_m, 0:1].float()
    return out


def _loads(code: str) -> list[tuple[str, bool]]:
    """(tensor, squeezed) for each load, in order."""
    return [
        (line.split("tl.load(")[1].split(" ")[0], "tl.reshape(tl.load(" in line)
        for line in code.splitlines()
        if "tl.load(" in line
    ]


@skipIfRefEager("checks generated code")
def test_unit_tile_loads_drop_their_size_one_dims():
    """On gfx950 a matmul operand's load that a tile of block size 1 indexes
    reads the tile without that dim (its index is the tile's offset) and
    reshapes the result back: a ``[1, N, D]`` load feeding a unit-batch
    ``tl.dot`` is copied to LDS two elements at a time.  Other loads, wider
    tiles and other targets keep the full-rank load."""
    args = (torch.randn(4, 64, 32), torch.randn(4, 48, 32), torch.randn(4, 48, 32))
    code = _render(_unit_tile_attention, args, "gfx950", block_sizes=[1, 32, 16])
    # q and k for the first dot and v for the second, inside the loop; the
    # residual's q after it, which no matmul reads.
    assert _loads(code) == [("q", True), ("k", True), ("v", True), ("q", False)]
    for name in ("k", "v"):
        # The tile's offset indexes the batch; the rows and the head dim are
        # a 2-D tile, put back to rank 3.
        assert (
            f"= tl.reshape(tl.load({name} + (offset_0 * 1536 + indices_2[:, None]"
            in code
        )
    assert ", [_BLOCK_SIZE_0, _BLOCK_SIZE_2, _RDIM_SIZE_3])" in code
    for block_sizes, arch in (([2, 32, 16], "gfx950"), ([1, 32, 16], "gfx942")):
        code = _render(_unit_tile_attention, args, arch, block_sizes=block_sizes)
        assert "tl.reshape(tl.load(" not in code, (block_sizes, arch)
    code = _render(_unit_tile_attention, args, None, block_sizes=[1, 32, 16])
    assert "tl.reshape(tl.load(" not in code


@skipIfRefEager("checks generated code")
def test_unit_tile_load_forms_that_keep_their_rank():
    """The squeezed index is the tile's scalar offset, promoted with the
    index dtype as the full-rank index is; a load keeps its rank beside a
    jagged tile (whose mask has the full rank) and over a dynamic size-1 dim
    that a wider tile broadcasts."""
    bf16 = torch.bfloat16
    # A device loop over literal bounds counts in int32: the offset takes the
    # index dtype's promotion before the stride multiplies it.
    bmm = (torch.randn(3, 32, 16, dtype=bf16), torch.randn(3, 16, 32, dtype=bf16))
    code = _render(
        _loop_unit_tile_bmm,
        bmm,
        "gfx950",
        settings={"index_dtype": torch.int64},
        block_sizes=[32, 32, 1],
    )
    assert "tl.load(x + ((offset_2 + tl.zeros([], tl.int64)) * 512 + " in code
    code = _render(
        _loop_unit_tile_bmm,
        bmm,
        "gfx950",
        settings={"index_dtype": torch.uint32},
        block_sizes=[32, 32, 1],
    )
    assert "tl.load(x + ((offset_2 + tl.zeros([], tl.uint32)) * 512 + " in code
    code = _render(_loop_unit_tile_bmm, bmm, "gfx950", block_sizes=[32, 32, 1])
    assert "tl.reshape(tl.load(x + (offset_2 * 512 + " in code
    jagged = (
        torch.randn(32, 2, 16, dtype=bf16),
        torch.tensor([32, 20]),
        torch.randn(2, 16, 16, dtype=bf16),
    )
    code = _render(_jagged_rows_bmm, jagged, "gfx950", block_sizes=[1, 32])
    assert ("x", False) in _loads(code)
    broadcast = (
        torch.randn(3, 40, 32, dtype=bf16),
        torch.randn(3, 1, 32, dtype=bf16),
        torch.randn(3, 16, 32, dtype=bf16),
    )
    code = _render(
        _broadcast_rows_bmm,
        broadcast,
        "gfx950",
        settings={"static_shapes": False},
        block_sizes=[1, 32],
    )
    loads = _loads(code)
    assert ("r", False) in loads
    assert ("k", True) in loads


@skipIfRefEager("interprets generated code")
def test_fp64_atomic_xchg_preserves_bits(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def exchange(x, values, live):
        old = torch.empty_like(x[1])
        for tile in hl.tile(x.size(1)):
            hl.atomic_xchg(x, [0, tile], 0.1)
            old[tile] = hl.atomic_xchg(
                x, [1, tile], values[tile], sem="acq_rel", extra_mask=live[tile]
            )
        return old

    x = torch.tensor(
        [[-1.0] * 5, [-0.0, 1.0, 0.3, 2.0, float("nan")]], dtype=torch.float64
    )
    values = torch.tensor([1.5, 2.5, -0.0, 3.5, -4.5], dtype=torch.float32)
    live = torch.tensor([True, False, True, False, True])
    args = (x, values, live)
    code = _render(exchange, args, "gfx950", block_sizes=[8])
    # A floating buffer swap aborts AMD LLVM, even if its result is unused.
    assert code.count("tl.atomic_xchg(x.to(tl.pointer_type(tl.int64))") == 2
    assert "sem='acq_rel'" in code
    before = x[1].clone()
    old = interpret_triton_selection(code, args, tmp_path / "exchange.py", monkeypatch)
    assert isinstance(old, torch.Tensor)
    assert torch.equal(old[live].view(torch.int64), before[live].view(torch.int64))
    assert torch.equal(x[0], torch.full_like(x[0], 0.1))
    expected = torch.where(live, values.double(), before)
    assert torch.equal(x[1].view(torch.int64), expected.view(torch.int64))
