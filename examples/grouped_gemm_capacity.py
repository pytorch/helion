"""
Capacity-Dispatched Grouped GEMM (MoE) Example
==============================================

This example covers the *capacity-dispatched* grouped-GEMM regime used by
Mixture-of-Experts (MoE) layers: a router packs ``total_M`` token rows into
``A_packed`` (sorted by expert, boundaries given by ``group_offsets``) and
guarantees every expert receives at most ``cap`` rows, where ``cap`` is known
on the host.  Each expert ``g`` has its own weight matrix ``W[g]`` stored as
one tensor ``W`` with shape ``[E, N, K]`` (the ``torch.nn.Linear`` weight
convention) or ``[E, K, N]``.  The example provides the forward pass, the
input-grad (dx) pass, and the weight-grad (dW) pass, wired through
``torch.autograd``.

Key idea — the padded-capacity formulation
------------------------------------------

Because the dispatcher bounds every group by a host-known ``cap``, we can
*pretend every expert received exactly ``cap`` rows*.  The row space becomes
dense (``E * cap`` rows), so one ordinary 2-D tile space covers all experts:
the group id of a tile is exact scalar arithmetic (``tile_m.begin // cap``,
valid because the M block size divides ``cap``), and ragged group ends are
handled with a per-row gather plus a validity mask.  The launch grid scales
with the whole padded problem — one program per output tile.

This shape matters because the "natural" nested formulation::

    for e in hl.grid(E):
        for tile_m in hl.tile(start, end):  # start/end from device memory
            ...

launches only ``E`` programs: a tile loop nested under ``hl.grid`` collapses
to an in-kernel sequential loop (pytorch/helion#2148).
That measured 9.5-20x slower than the flat formulation below on MI350X;
see docs/grouped_gemm_capacity.md for the data and the tuning notes.

Correctness preconditions (enforced by :func:`grouped_gemm_capacity`)
---------------------------------------------------------------------

The padded formulation is correct *only if*:

1. every group's count is ``<= cap`` — an over-capacity group's overflow
   rows would be silently dropped, producing plausible-but-wrong numbers;
2. the M block size divides ``cap`` (for dW: the N block size divides ``N``)
   — otherwise ``tile.begin // cap`` is not constant within a tile and the
   outputs are garbage;
3. ``group_offsets[0] == 0``, the offsets are nondecreasing, and
   ``group_offsets[E] == total_M``.

Check 2 is enforced structurally: the block sizes are pinned on the host
below, so no autotuned configuration can violate them.  Checks 1 and 3 must
read device memory (one host synchronization per call); they are on by
default and can be skipped with ``check_capacity=False`` on hot paths whose
dispatcher already guarantees the bound.

Only eager autograd mode is supported (the compiled kernels travel through
the autograd context, which ``torch.compile``/export do not trace).
"""

# %%
# Imports
# -------

# %%
from __future__ import annotations

import functools
import itertools
from typing import Any

import torch

import helion
from helion._testing import DEVICE
from helion._testing import run_example
import helion.language as hl

# %%
# Kernels
# -------
#
# All three kernels have the same generated shape: one top-level tile space
# becomes the launch grid, a scalar group id per tile indexes the expert
# weights, masked loads/stores absorb the ragged group ends, and the only
# inner loop is a single reduction.  That is Helion's canonical matmul
# codegen (grid axes + one dynamic reduction loop), which also keeps the
# backend pipeliner happy.


# %%
@helion.kernel(static_shapes=False)
def gg_capacity_fwd(
    A: torch.Tensor,  # [total_M, K] packed token rows (fwd) or dOut rows (dx)
    W: torch.Tensor,  # [E, N, K] (trans_b) or [E, K, N] expert weights
    group_offsets: torch.Tensor,  # [E+1] cumulative counts, [0] == 0
    cap: int,  # dispatcher capacity per group
    block_m: int,  # M block size, pinned by the caller to divide cap
    trans_b: bool,  # W is [E, N, K] (True) or [E, K, N] (False)
) -> torch.Tensor:
    """Grouped GEMM over the padded row space ``[E * cap, N]``.

    Forward: ``out[rows] = A[rows] @ W[g]`` (with ``trans_b=True`` reading
    ``W[g]`` as ``[N, K]``, the Linear convention).  Input-grad reuses this
    kernel with ``A = dOut`` and the opposite ``trans_b`` flag:
    ``dA[rows] = dOut[rows] @ W[g]`` (or ``@ W[g].T`` for ``[E, K, N]``
    weights).  Tiles landing entirely in a group's padded tail compute
    against masked-out loads and store nothing.
    """
    total_M, K = A.shape
    E = group_offsets.size(0) - 1
    N = W.size(1) if trans_b else W.size(2)
    assert cap % block_m == 0, (
        f"block_m ({block_m}) must divide cap ({cap}); the tile-space "
        "group id `tile_m.begin // cap` is only constant within a tile "
        "when it does"
    )
    out = torch.empty(
        [total_M, N],
        dtype=torch.promote_types(A.dtype, W.dtype),
        device=A.device,
    )
    for tile_m, tile_n in hl.tile([E * cap, N], block_size=[block_m, None]):
        # Scalar group id, uniform within the tile since block_m divides cap.
        g = tile_m.begin // cap
        start = group_offsets[g]
        end = group_offsets[g + 1]
        # Padded row -> packed row within group g.  ``tile_m.index`` runs
        # over the whole padded space, so subtract this tile's slab offset.
        # Padded tail rows read past the group's real rows and are masked.
        rows = start + tile_m.index - g * cap
        m_ok = rows < end
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K):
            if trans_b:
                b_blk = hl.load(W, [g, tile_n, tile_k]).transpose(-2, -1)
            else:
                b_blk = hl.load(W, [g, tile_k, tile_n])
            a_blk = hl.load(A, [rows, tile_k], extra_mask=m_ok[:, None])
            acc = torch.addmm(acc, a_blk, b_blk)
        hl.store(out, [rows, tile_n], acc.to(out.dtype), extra_mask=m_ok[:, None])
    return out


# %%
@helion.kernel(static_shapes=False)
def gg_capacity_dw(
    dOut: torch.Tensor,  # [total_M, N]
    A: torch.Tensor,  # [total_M, K]
    group_offsets: torch.Tensor,  # [E+1]
    block_n: int,  # N block size, pinned by the caller to divide N
) -> torch.Tensor:
    """Weight gradients ``dW[g] = dOut[g].T @ A[g]`` over a flat [E*N, K] space.

    One output tile per (expert, N block, K block).  The M reduction runs
    over the group's *real* token count (a device scalar read from
    ``group_offsets``), so padded tail rows never enter the reduction.  An
    empty group takes one fully masked iteration, which accumulates exact
    zeros without a scalar branch on unbacked bounds.
    """
    total_M, N = dOut.shape
    K = A.size(1)
    E = group_offsets.size(0) - 1
    assert N % block_n == 0, (
        f"block_n ({block_n}) must divide the weight rows N ({N}); the "
        "flat-space expert id `tile_n.begin // N` is only constant "
        "within a tile when it does"
    )
    dW = torch.empty(
        [E, N, K],
        dtype=torch.promote_types(dOut.dtype, A.dtype),
        device=dOut.device,
    )
    for tile_n, tile_k in hl.tile([E * N, K], block_size=[block_n, None]):
        # Scalar expert id, uniform within the tile since block_n divides N.
        g = tile_n.begin // N
        # Real column indices within group g's [N, K] weight block.
        n = tile_n.index - tile_n.begin + (tile_n.begin % N)
        start = group_offsets[g]
        end = group_offsets[g + 1]
        count = end - start
        acc = hl.zeros([tile_n, tile_k], dtype=torch.float32)
        # clamp(..., min=1): an empty group runs one fully masked iteration
        # and stores exact zeros.
        for tile_m in hl.tile(torch.clamp(count, min=1)):
            rows = start + tile_m.index
            m_ok = rows < end
            # Zero the masked M rows explicitly rather than relying on the
            # masked-load fill: every row of the loaded tile multiplies into
            # every output element of this reduction, so a garbage row would
            # poison the whole weight tile.  Only the M axis is masked here;
            # the K and N tail tiles of both kernels (and the fwd kernel)
            # rely on the documented masked-load zero fill, which is what
            # every matmul example in `examples/` relies on.  This recipe is
            # validated on the CUDA and ROCm Triton backends.
            g_blk = hl.load(dOut, [rows, n], extra_mask=m_ok[:, None])
            g_blk = torch.where(m_ok[:, None], g_blk, 0.0).transpose(-2, -1)
            a_blk = hl.load(A, [rows, tile_k], extra_mask=m_ok[:, None])
            a_blk = torch.where(m_ok[:, None], a_blk, 0.0)
            acc = torch.addmm(acc, g_blk, a_blk)
        hl.store(dW, [g, n, tile_k], acc.to(dW.dtype))
    return dW


# %%
# Host-side guards and block-size pinning
# ---------------------------------------


def _pin_block_size(total: int, candidates: tuple[int, ...]) -> int:
    """Largest candidate block size that divides ``total``."""
    for size in candidates:
        if total % size == 0:
            return size
    raise ValueError(
        f"no candidate block size {candidates} divides {total}; the "
        "padded-capacity formulation needs a block size that divides it "
        "(e.g. pick a power-of-two capacity / a padded N)."
    )


def validate_capacity(group_offsets: torch.Tensor, cap: int, total_M: int) -> None:
    """Raise if the padded formulation's data preconditions are violated.

    Reads ``group_offsets`` onto the host (one device->host sync per call).
    An over-capacity group is fatal here because the kernel would silently
    drop its overflow rows; ``docs/grouped_gemm_capacity.md`` explains why
    this cannot be checked cheaply inside the kernel on all backends.
    """
    offsets = group_offsets.tolist()
    if offsets[0] != 0 or any(b < a for a, b in itertools.pairwise(offsets)):
        raise ValueError(f"group_offsets must be nondecreasing from 0, got {offsets}")
    if offsets[-1] != total_M:
        raise ValueError(
            f"group_offsets[-1] ({offsets[-1]}) must equal the packed row "
            f"count total_M ({total_M}); offsets beyond the row count would "
            "make the kernel read out of bounds"
        )
    counts = [b - a for a, b in itertools.pairwise(offsets)]
    if counts and max(counts) > cap:
        raise ValueError(
            f"the largest group holds {max(counts)} rows but capacity is "
            f"{cap}: the padded-capacity formulation would silently drop "
            "the overflow rows. Raise cap, or validate token counts in the "
            "dispatcher before calling this kernel."
        )


# %%
# Differentiable entry point
# --------------------------


def grouped_gemm_capacity(
    A: torch.Tensor,  # [total_M, K]
    W: torch.Tensor,  # [E, N, K] (Linear convention) or [E, K, N]
    group_offsets: torch.Tensor,  # [E+1] cumulative counts, [0] == 0
    cap: int,
    trans_b: bool = True,
    check_capacity: bool = True,
    config: helion.Config | None = None,
) -> torch.Tensor:
    """``out[rows] = A[rows] @ W[g]`` for the expert ``g`` owning each row.

    Differentiable wrapper around :func:`gg_capacity_fwd` (forward and dx)
    and :func:`gg_capacity_dw` (weight grads); the module docstring covers
    the formulation and preconditions.

    Args:
        A: Packed token rows sorted by expert, ``[total_M, K]``.
        W: Expert weights, ``[E, N, K]`` with ``trans_b=True`` (the
            ``torch.nn.Linear`` convention) or ``[E, K, N]``.
        group_offsets: ``[E+1]`` cumulative token counts with
            ``group_offsets[0] == 0``; group ``g``'s rows are
            ``A[group_offsets[g]:group_offsets[g + 1]]``.
        cap: Dispatcher capacity; every group must hold at most ``cap``
            rows.  Keep it close to the mean group size: padding rows
            still cost real MMA work.
        trans_b: Whether ``W`` is ``[E, N, K]`` (True) or ``[E, K, N]``.
        check_capacity: Run :func:`validate_capacity` first (one host sync
            per call); set ``False`` on hot paths whose dispatcher already
            guarantees the capacity bound.
        config: Optional pinned ``helion.Config`` for deterministic
            performance; the default runs the autotuner.

    Returns:
        ``out`` of shape ``[total_M, N]``; call ``.backward(dOut)`` with
        ``A``/``W`` requiring grad to get dx/dW through the same kernels.
    """
    if check_capacity:
        validate_capacity(group_offsets, cap, A.size(0))
    block_m = _pin_block_size(cap, (128, 64, 32))
    # dW's flat tile space spans the first operand's columns: N when the
    # weights are [E, N, K] (dW = dOut^T @ A), K when they are [E, K, N]
    # (dW = A^T @ dOut).  The block must divide that dimension.
    dw_cols = W.size(1) if trans_b else A.size(1)
    block_n = _pin_block_size(dw_cols, (128, 64, 32))
    fwd_kernel, dw_kernel = _configured_kernels(config)
    return _GroupedGemmCapacity.apply(  # pyrefly: ignore[no-matching-overload]
        A, W, group_offsets, cap, trans_b, block_m, block_n, fwd_kernel, dw_kernel
    )


@functools.cache
def _configured_kernels(
    config: helion.Config | None,
) -> tuple[helion.Kernel, helion.Kernel]:
    """Return the fwd/dW kernels, rebuilt with a pinned config when given."""
    if config is None:
        return gg_capacity_fwd, gg_capacity_dw
    return (
        helion.kernel(  # pyrefly: ignore[no-matching-overload]
            config=config, static_shapes=False
        )(gg_capacity_fwd.fn),
        helion.kernel(  # pyrefly: ignore[no-matching-overload]
            config=config, static_shapes=False
        )(gg_capacity_dw.fn),
    )


class _GroupedGemmCapacity(torch.autograd.Function):
    """Forward / input-grad / weight-grad via the padded-capacity kernels."""

    @staticmethod
    def forward(  # pyrefly: ignore[no-matching-overload]
        ctx: Any,  # noqa: ANN401
        A: torch.Tensor,
        W: torch.Tensor,
        group_offsets: torch.Tensor,
        cap: int,
        trans_b: bool,
        block_m: int,
        block_n: int,
        fwd_kernel: helion.Kernel,
        dw_kernel: helion.Kernel,
    ) -> torch.Tensor:
        out = fwd_kernel(A, W, group_offsets, cap, block_m, trans_b)
        ctx.save_for_backward(A, W)
        ctx.group_offsets = group_offsets
        ctx.cap = cap
        ctx.trans_b = trans_b
        ctx.block_m = block_m
        ctx.block_n = block_n
        ctx.fwd_kernel = fwd_kernel
        ctx.dw_kernel = dw_kernel
        return out

    @staticmethod
    def backward(  # type: ignore[override]
        ctx: Any,  # noqa: ANN401
        dOut: torch.Tensor,
    ) -> tuple[Any, ...]:
        A, W = ctx.saved_tensors
        # dA = dOut @ W[g] or dOut @ W[g].T, whichever undoes the forward:
        # the fwd kernel's trans_b flag selects which W layout it reads, so
        # dx needs the opposite flag of the forward pass.
        dA = (
            ctx.fwd_kernel(
                dOut, W, ctx.group_offsets, ctx.cap, ctx.block_m, not ctx.trans_b
            )
            if ctx.needs_input_grad[0]
            else None
        )
        # dW has W's own layout: dOut^T @ A gives [E, N, K] when trans_b,
        # A^T @ dOut gives [E, K, N] otherwise (same kernel, swapped input
        # roles: the first operand supplies the reduced columns).
        dW = (
            (
                ctx.dw_kernel(dOut, A, ctx.group_offsets, ctx.block_n)
                if ctx.trans_b
                else ctx.dw_kernel(A, dOut, ctx.group_offsets, ctx.block_n)
            )
            if ctx.needs_input_grad[1]
            else None
        )
        return dA, dW, None, None, None, None, None, None, None


# %%
# Verification
# ------------


def _reference_grouped_gemm_capacity(
    A: torch.Tensor,
    W: torch.Tensor,
    group_offsets: torch.Tensor,
    trans_b: bool,
) -> torch.Tensor:
    offsets = group_offsets.tolist()
    outs = []
    for g in range(len(offsets) - 1):
        w_g = W[g].transpose(-2, -1) if trans_b else W[g]
        outs.append(A[offsets[g] : offsets[g + 1]].float() @ w_g.float())
    return torch.cat(outs, 0).to(A.dtype)


def main() -> None:
    """Check forward and dx/dW against fp32 references on a skewed batch."""
    device = DEVICE
    dtype = torch.bfloat16
    torch.manual_seed(0)
    E, K, N = 8, 512, 256
    # Include an empty expert, two full-capacity experts, and counts that
    # are not multiples of 8.
    counts = [64, 0, 40, 37, 64, 19, 55, 3]
    cap = 64
    offsets = [0]
    for count in counts:
        offsets.append(offsets[-1] + count)
    total_M = offsets[-1]
    group_offsets = torch.tensor(offsets, device=device, dtype=torch.int32)
    A = torch.randn(total_M, K, device=device, dtype=dtype)
    W = torch.randn(E, N, K, device=device, dtype=dtype) * 0.05
    dOut = torch.randn(total_M, N, device=device, dtype=dtype)

    print("Testing capacity-dispatched grouped GEMM...")
    run_example(
        lambda a, w, go: grouped_gemm_capacity(a, w, go, cap),
        lambda a, w, go: _reference_grouped_gemm_capacity(a, w, go, True),
        (A, W, group_offsets),
        rtol=1e-2,
        atol=1e-2,
    )
    print("✓ forward passed")

    A_grad = A.clone().requires_grad_(True)
    W_grad = W.clone().requires_grad_(True)
    grouped_gemm_capacity(A_grad, W_grad, group_offsets, cap).backward(dOut)
    ref_A = A.detach().clone().requires_grad_(True)
    ref_W = W.detach().clone().requires_grad_(True)
    _reference_grouped_gemm_capacity(ref_A, ref_W, group_offsets, True).backward(dOut)
    torch.testing.assert_close(A_grad.grad, ref_A.grad, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(W_grad.grad, ref_W.grad, rtol=2e-2, atol=2e-2)
    print("✓ dx/dW passed")

    try:
        grouped_gemm_capacity(A_grad, W_grad, group_offsets, cap - 1)
    except ValueError as exc:
        print(f"✓ over-capacity guard raised: {exc}")
    else:
        raise AssertionError("over-capacity input did not raise")

    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
