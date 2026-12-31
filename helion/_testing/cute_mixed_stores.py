"""Matmul epilogues whose output stores differ in element type or skip the accumulator.

``bmm_three_stores`` is the store set Inductor emits for ``bmm`` followed by
``out1 = aux.float()`` and ``out2 = (acc + out1).bfloat16()``: an FP32 store
of the accumulator, an FP32 copy of an auxiliary input that never reads the
accumulator (an "aux-only" store) and a BF16 store of their sum into a
permuted view. ``mm_mixed_stores`` is its rank-2, aux-only-free core: an FP32
accumulator store beside a BF16 ``acc + aux`` store. ``mm_and_copy`` puts an
aux-only ``2 * aux`` store first or last, where it waits for or releases the
accumulator. ``mm_reread_output`` copies an output the epilogue writes
itself, which the epilogue must not adopt. ``mm_two_stores_in_a_branch``
computes and stores the first 128 rows only, ``mm_two_stores_in_a_loop`` does it
with all rows in each of three passes, and ``mm_add_in_a_loop`` adds to its
output in each pass. ``mm_momentum``, ``mm_weight_decay`` and ``mm_exchange``
update two inputs in place, where the second store needs the value that the first
one overwrites. No store order serves the last two. ``mm_three_updates`` needs its
last store first. ``mm_and_decay`` reads an input and then scales it in place,
without the accumulator. ``mm_store_twice`` stores one value in two tensors.
``mm_reload_copy`` loads a copy again after storing it.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def bmm_three_stores(
    a: torch.Tensor,
    b: torch.Tensor,
    aux: torch.Tensor,
    acc_out: torch.Tensor,
    aux_out: torch.Tensor,
    sum_out: torch.Tensor,
) -> None:
    batch, m, k = a.shape
    n = b.shape[2]
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        aux_f32 = aux[tile_b, tile_m, tile_n].to(torch.float32)
        acc_out[tile_b, tile_m, tile_n] = acc
        aux_out[tile_b, tile_m, tile_n] = aux_f32
        sum_out[tile_b, tile_m, tile_n] = (acc + aux_f32).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_mixed_stores(
    a: torch.Tensor,
    b: torch.Tensor,
    aux: torch.Tensor,
    acc_out: torch.Tensor,
    sum_out: torch.Tensor,
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        acc_out[tile_m, tile_n] = acc
        sum_out[tile_m, tile_n] = (acc + aux[tile_m, tile_n].to(torch.float32)).to(
            torch.bfloat16
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_and_copy(
    a: torch.Tensor,
    b: torch.Tensor,
    aux: torch.Tensor,
    acc_out: torch.Tensor,
    aux_out: torch.Tensor,
    copy_first: hl.constexpr,
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        if copy_first:
            aux_out[tile_m, tile_n] = aux[tile_m, tile_n].to(torch.float32) * 2.0
            acc_out[tile_m, tile_n] = acc
        else:
            acc_out[tile_m, tile_n] = acc
            aux_out[tile_m, tile_n] = aux[tile_m, tile_n].to(torch.float32) * 2.0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_reread_output(
    a: torch.Tensor, b: torch.Tensor, acc_out: torch.Tensor, copy_out: torch.Tensor
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        acc_out[tile_m, tile_n] = acc.to(torch.bfloat16)
        copy_out[tile_m, tile_n] = acc_out[tile_m, tile_n]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_two_stores_in_a_branch(
    a: torch.Tensor, b: torch.Tensor, acc_out: torch.Tensor, twice_out: torch.Tensor
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        if tile_m.begin < 128:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            acc_out[tile_m, tile_n] = acc
            twice_out[tile_m, tile_n] = acc * 2.0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_two_stores_in_a_loop(
    a: torch.Tensor, b: torch.Tensor, acc_out: torch.Tensor, twice_out: torch.Tensor
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        for _ in hl.tile(3, block_size=1):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            acc_out[tile_m, tile_n] = acc
            twice_out[tile_m, tile_n] = acc * 2.0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_add_in_a_loop(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        for _ in hl.tile(3, block_size=1):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = out[tile_m, tile_n] + acc


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_and_products_in_a_loop(
    a: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    total: torch.Tensor,
    store_first: hl.constexpr,
) -> None:
    """Store a product ahead of a loop that adds another one, or behind it."""
    m, k = a.shape
    n = b.shape[1]
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    block_k = hl.register_block_size(k)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        if store_first:
            out[tile_m, tile_n] = acc
        for _pass in hl.tile(3, block_size=1):
            again = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k, block_size=block_k):
                again = torch.addmm(again, a[tile_m, tile_k], b[tile_k, tile_n])
            total[tile_m, tile_n] += again
        if not store_first:
            out[tile_m, tile_n] = acc


def bmm_three_stores_args(
    batch: int, m: int, n: int, k: int, *, device: str, random: bool
) -> tuple[torch.Tensor, ...]:
    """``bmm_three_stores`` operands; ``sum_out`` is the ``(batch, m, n)``
    view of a row-major ``(m, batch, n)`` buffer, as Inductor permutes it."""
    bf16 = torch.bfloat16

    def tensor(*shape: int, dtype: torch.dtype = bf16) -> torch.Tensor:
        if random:
            return torch.randn(shape, device=device).to(dtype)
        return torch.empty(shape, device=device, dtype=dtype)

    return (
        tensor(batch, m, k),
        tensor(batch, k, n),
        tensor(batch, m, n),
        torch.empty((batch, m, n), device=device, dtype=torch.float32),
        torch.empty((batch, m, n), device=device, dtype=torch.float32),
        torch.empty((m, batch, n), device=device, dtype=bf16).permute(1, 0, 2),
    )


def mm_mixed_stores_args(
    m: int, n: int, k: int, *, device: str, random: bool
) -> tuple[torch.Tensor, ...]:
    bf16 = torch.bfloat16

    def tensor(*shape: int) -> torch.Tensor:
        if random:
            return torch.randn(shape, device=device).to(bf16)
        return torch.empty(shape, device=device, dtype=bf16)

    return (
        tensor(m, k),
        tensor(k, n),
        tensor(m, n),
        torch.empty((m, n), device=device, dtype=torch.float32),
        torch.empty((m, n), device=device, dtype=bf16),
    )


def mm_and_copy_args(
    m: int, n: int, k: int, *, device: str, random: bool
) -> tuple[torch.Tensor, ...]:
    """``mm_and_copy`` operands, without its ``copy_first`` flag."""
    a, b, aux, acc_out, _sum_out = mm_mixed_stores_args(
        m, n, k, device=device, random=random
    )
    return a, b, aux, acc_out, torch.empty_like(acc_out)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_momentum(
    a: torch.Tensor, b: torch.Tensor, buf: torch.Tensor, param: torch.Tensor
) -> None:
    """Inductor's kernel for ``buf.mul_(0.5).add_(a @ b); param.sub_(buf / 4)``."""
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        old = param[tile_m, tile_n]
        new = buf[tile_m, tile_n] * 0.5 + acc
        buf[tile_m, tile_n] = new
        param[tile_m, tile_n] = old - new * 0.25


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_weight_decay(
    a: torch.Tensor, b: torch.Tensor, buf: torch.Tensor, param: torch.Tensor
) -> None:
    """Inductor's kernel for ``buf.mul_(0.5).add_(a @ b + param / 2);
    param.sub_(buf / 4)``."""
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        old = param[tile_m, tile_n]
        new = buf[tile_m, tile_n] * 0.5 + (acc + old * 0.5)
        buf[tile_m, tile_n] = new
        param[tile_m, tile_n] = old - new * 0.25


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_weight_decay_and_sums(
    a: torch.Tensor,
    b: torch.Tensor,
    buf: torch.Tensor,
    param: torch.Tensor,
    sums: torch.Tensor,
    between: hl.constexpr,
) -> None:
    """``mm_weight_decay`` and a sum over each row of the product, between the
    two stores or behind them."""
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        old = param[tile_m, tile_n]
        new = buf[tile_m, tile_n] * 0.5 + (acc + old * 0.5)
        buf[tile_m, tile_n] = new
        if between:
            hl.atomic_add(sums, [tile_m], acc.sum(-1))
        param[tile_m, tile_n] = old - new * 0.25
        if not between:
            hl.atomic_add(sums, [tile_m], acc.sum(-1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_exchange(
    a: torch.Tensor, b: torch.Tensor, h: torch.Tensor, c: torch.Tensor
) -> None:
    """Each update reads the old value of the other tensor."""
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        old_h, old_c = h[tile_m, tile_n], c[tile_m, tile_n]
        h[tile_m, tile_n] = acc + old_c
        c[tile_m, tile_n] = acc - old_h


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.TensorOperationInWrapper],
)
def mm_exchange_through_a_view(
    a: torch.Tensor,
    b: torch.Tensor,
    h: torch.Tensor,
    c: torch.Tensor,
    rest: torch.Tensor,
) -> None:
    """``mm_exchange`` with the old h read through a view of ``rest``, the part of
    a buffer behind h."""
    start = rest.as_strided(h.shape, h.stride(), 0)
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        old_h, old_c = start[tile_m, tile_n], c[tile_m, tile_n]
        h[tile_m, tile_n] = acc + old_c
        c[tile_m, tile_n] = acc - old_h


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_three_updates(
    a: torch.Tensor,
    b: torch.Tensor,
    h: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """h reads the old c and out the old h: the order is out, h, c."""
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        old_h, old_c = h[tile_m, tile_n], c[tile_m, tile_n]
        h[tile_m, tile_n] = acc + old_c
        c[tile_m, tile_n] = acc * 0.5
        out[tile_m, tile_n] = acc - old_h


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_and_decay(
    a: torch.Tensor, b: torch.Tensor, h: torch.Tensor, out: torch.Tensor
) -> None:
    """Inductor's kernel for ``out = a @ b + h; h.mul_(0.5)``."""
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        old = h[tile_m, tile_n]
        out[tile_m, tile_n] = acc + old
        h[tile_m, tile_n] = old * 0.5


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_store_twice(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    """Inductor's kernel for ``out = (a @ b) * c; c.copy_(out)``."""
    for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.size(1)):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        t = acc * c[tile_m, tile_n]
        out[tile_m, tile_n] = t
        c[tile_m, tile_n] = t


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def mm_reload_copy(
    a: torch.Tensor,
    b: torch.Tensor,
    aux: torch.Tensor,
    acc_out: torch.Tensor,
    aux_out: torch.Tensor,
    sum_out: torch.Tensor,
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        acc_out[tile_m, tile_n] = acc
        aux_out[tile_m, tile_n] = aux[tile_m, tile_n].to(torch.float32)
        sum_out[tile_m, tile_n] = (acc + aux_out[tile_m, tile_n]).to(torch.bfloat16)
