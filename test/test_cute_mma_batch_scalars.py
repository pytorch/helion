"""A batched GEMM names its batch by a scalar of the batch tile.

The tensor-core lowerings of a batched contraction address a batch at the
begin of its batch tile, for the operands and for every store.  A source may
name another batch than the tile's own: ``a[batch.end]`` is the next batch,
``out[batch.count]`` the batch behind the last.  ``subscript_tile_info``
takes every scalar of a tile for the tile, so a tensor-core lowering would
load or store the tile's own batch there.  The batch tile itself, its begin
and its id (the begin, in tiles one batch wide) keep the tensor-core
lowerings.

A contraction that names a batch off its tile's begin, in an operand or in a
store of its value, stays the candidate of the tcgen05 search that it is,
and the lowerings that would address the tile's own batch refuse it: the
tcgen05 pipeline's planner and the register-MMA family.  A config under
which no tensor-core lowering takes the contraction keeps the generic
lowering, which loads and stores what the source names: a batch tile wider
than one batch, block sizes that no pipeline takes, a target without
tcgen05.

A stored value that reads one entry of a table at a scalar of a tile,
``(acc * scale[batch.end]).to(out.dtype)``, ends the bind with an error of
its own, and a load at an integer that is no scalar of a tile,
``scale[batch.begin + 1]``, leaves its kernel a candidate that is refused
under each config: the fragment epilogue requires a qualifying split-panel
program for these loads, and the kernels here have none.

The rows named ``_pin`` hold what KNOWN_GAPS.md records for these kernels:
a contraction under a device branch
(cute-persistent-tcgen05-contraction-under-an-if), a subscript that is the
tile's block size (tile-block-size-subscript-read-as-the-tile), and the
right programs that do not compile under their own default config
(cute-batch-tile-scalars-refused).

The width of the batch tile is a dimension of these rows.  The tensor-core
lowerings take a batch tile of one batch alone: over a wider tile no plan is
asked and the generic lowering is the kernel's code.  ``_over_a_tile_of``
holds the cases of this module over a tile of one batch, of the config's
width, of two batches and of an argument's width, and ``_OVER_WIDTHS`` what
each comes to under each.
"""

from __future__ import annotations

import functools
import re
from types import SimpleNamespace

import pytest
import sympy
import torch

import helion
from helion._compiler.compile_environment import _symint_expr
from helion._compiler.cute import cute_mma
from helion._compiler.indexing_strategy import exact_tile_block_ids
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_codegen import tcgen05_mma_support
from helion.autotuner.config_generation import ConfigGeneration
import helion.language as hl
from helion.language import memory_ops

pytestmark = pytest.mark.cpu_only

BATCHES, M, K, N = 4, 512, 256, 512


@helion.kernel(backend="cute", static_shapes=True)
def _batch_root(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[d] = a[e] @ w[e]`` over a root of the operands' batches, in
    tiles one batch wide.  ``form`` is ``operands/store/value``: the scalar
    of the batch tile that ``e`` is, the one that ``d`` is (``block size``:
    the tile's block size, batch 1 on every tile; ``count``: the number of
    tiles in the loop, the batch behind the last on every tile), and
    ``compared`` for a stored value that holds a comparison.  ``out`` has a
    batch more than the operands, so a store at the tile's end or at its
    count stays inside it."""
    operands, store, value = form.split("/")
    batches = a.shape[0]
    for batch, tile_m, tile_n in hl.tile(
        [batches, a.shape[1], w.shape[2]], block_size=[1, None, None]
    ):
        e = batch.begin
        if operands == "id":
            e = batch.id
        d = batch.begin
        if store == "id":
            d = batch.id
        elif store == "end":
            d = batch.end
        elif store == "count":
            d = batch.count
        elif store == "block size":
            d = batch.block_size
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, tile_m, tile_k], w[e, tile_k, tile_n])
        if value == "compared":
            out[d, tile_m, tile_n] = (acc * (acc > 2).float()).to(out.dtype)
        else:
            out[d, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _batch_root_from_one(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[d] = a[e] @ w[e]`` over a batch root that starts at batch 1.
    ``e`` and ``d`` are the tile's begin, but for what ``form`` names: the
    operands at the tile's end (the next batch), the store there, or neither
    (``at the begin``).  A tile runs where its end is a batch, which keeps
    each form inside the tensors: the contraction runs under a branch that
    the device decides.  By its range alone the root runs a batch behind
    the operands."""
    batches = a.shape[0]
    for batch, tile_m, tile_n in hl.tile(
        [1, 0, 0], [batches + 1, a.shape[1], w.shape[2]], block_size=[1, None, None]
    ):
        if batch.end < batches:
            e = batch.begin
            d = batch.begin
            if form == "operands at the end":
                e = batch.end
            elif form == "store at the end":
                d = batch.end
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(a.shape[2]):
                acc = torch.addmm(acc, a[e, tile_m, tile_k], w[e, tile_k, tile_n])
            out[d, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _marked_in_a_second_loop(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor, marks: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[d] = a[e] @ w[e]`` with ``d`` and ``e`` the batch tile's begin,
    but for what ``form`` names: the store at the tile's end (``end``) or
    the operands there (``operands at the end``, whose last tile reads
    behind them).  Behind the product's loop is one of its own,
    ``marks[tile.index - 128] = 1``: an access outside the product through
    an index that may be negative (in reference mode the first 128 wrap to
    the last).  Bound and rendered, never run."""
    batches, m, k = a.shape
    n = w.shape[2]
    for batch, tile_m, tile_n in hl.tile([batches, m, n], block_size=[1, None, None]):
        e = batch.begin
        if form == "operands at the end":
            e = batch.end
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[e, tile_m, tile_k], w[e, tile_k, tile_n])
        if form == "end":
            out[batch.end, tile_m, tile_n] = acc.to(out.dtype)
        else:
            out[batch.begin, tile_m, tile_n] = acc.to(out.dtype)
    for tile in hl.tile(n):
        marks[tile.index - 128] = 1.0
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _operands_at_the_end_spelled(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[batch.begin] = a[batch.end] @ w[batch.end]`` in the other
    spellings of a batched product that the contraction's matcher takes
    with a scalar for the batch, as ``form`` names them: a left operand of
    rank 2 that the batches share, and ``hl.dot``.  The last tile reads
    behind the operands: bound and rendered, never run."""
    batches = w.shape[0]
    m, k = a.shape[-2:]
    n = out.shape[2]
    for batch, tile_m, tile_n in hl.tile([batches, m, n], block_size=[1, None, None]):
        e = batch.end
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            if form == "a shared left operand":
                acc = torch.addmm(acc, a[tile_m, tile_k], w[e, tile_k, tile_n])
            else:
                acc = hl.dot(a[e, tile_m, tile_k], w[e, tile_k, tile_n], acc=acc)
        out[batch.begin, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _batch_tile(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[batch] = a[batch] @ w[batch]`` by the batch tile itself."""
    batches, m, k = a.shape
    for batch, tile_m, tile_n in hl.tile(
        [batches, m, w.shape[2]], block_size=[1, None, None]
    ):
        acc = hl.zeros([batch, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(acc, a[batch, tile_m, tile_k], w[batch, tile_k, tile_n])
        out[batch, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scaled_by_a_table(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[e] = (a[batch.begin] @ w[batch.begin]) * exp(scale[row, column
    group])`` into an output the kernel allocates, with a batch more than
    the operands, and ``e`` the batch tile's ``begin`` or its ``end``.  The
    stored value reads the table at a computed address, which the epilogue's
    store chains do not take: the store analysis asks the fragment
    epilogue's region, whose plans store into a destination of the
    contraction's batches and refuse this one of a batch more."""
    batches, m, k = a.shape
    n = w.shape[2]
    groups = scale.numel() // m
    out = torch.empty([batches + 1, m, n], dtype=a.dtype, device=a.device)
    for batch, tile_m, tile_n in hl.tile([batches, m, n], block_size=[1, None, None]):
        e = batch.end if form == "end" else batch.begin
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[batch.begin, tile_m, tile_k], w[batch.begin, tile_k, tile_n]
            )
        group = tile_n.index // (n // groups)
        address = tile_m.index[:, None] * groups + group[None, :]
        out[e, tile_m, tile_n] = (acc * torch.exp(scale[address])).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scaled_with_operands_at_the_end(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """``out[batch.begin] = (a[batch.end] @ w[batch.end]) * exp(scale[row,
    column group])``: operands that name the batch off their tile's begin
    under the fragment epilogue's value (the table at a computed address)
    over an accumulator of rank 2.  The last tile reads behind the operands,
    as the source says: the kernel is bound and rendered, never run."""
    batches, m, k = a.shape
    n = w.shape[2]
    groups = scale.numel() // m
    out = torch.empty([batches, m, n], dtype=a.dtype, device=a.device)
    for batch, tile_m, tile_n in hl.tile([batches, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[batch.end, tile_m, tile_k], w[batch.end, tile_k, tile_n]
            )
        group = tile_n.index // (n // groups)
        address = tile_m.index[:, None] * groups + group[None, :]
        out[batch.begin, tile_m, tile_n] = (acc * torch.exp(scale[address])).to(
            out.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _dot_of_rank_three(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[batch] = hl.dot(a[e], w[batch], acc) * exp(scale[row, column
    group])``: a broadcasting ``hl.dot`` whose left operand names its batch
    by a scalar of the batch tile, the tile's ``begin`` or its ``end``, over
    an accumulator of rank 3, a rank that the fragment epilogue plans.
    At the end the last tile reads behind ``a``: bound and rendered, never
    run."""
    batches, k, n = w.shape
    m = a.shape[1]
    groups = scale.numel() // m
    out = torch.empty([batches, m, n], dtype=a.dtype, device=a.device)
    for batch, tile_m, tile_n in hl.tile([batches, m, n], block_size=[1, None, None]):
        e = batch.end if form == "end" else batch.begin
        acc = hl.zeros([batch, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(a[e, tile_m, tile_k], w[batch, tile_k, tile_n], acc=acc)
        group = tile_n.index // (n // groups)
        address = tile_m.index[:, None] * groups + group[None, :]
        out[batch, tile_m, tile_n] = (acc * torch.exp(scale[address])[None]).to(
            out.dtype
        )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _small_dot(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[batch] = hl.dot(a[e], w[batch], acc)`` over a batch tile of the
    config's width, with ``e`` the batch tile itself (``tile``) or its
    ``end``: a product small enough for the register-MMA family, which
    lowers a batched GEMM over a tile of one batch.  At the end the last
    tile reads behind ``a``: bound and rendered, never run."""
    batches, k, n = w.shape
    m = a.shape[1]
    for batch, tile_m, tile_n in hl.tile([batches, m, n]):
        acc = hl.zeros([batch, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            if form == "end":
                acc = hl.dot(
                    a[batch.end, tile_m, tile_k], w[batch, tile_k, tile_n], acc=acc
                )
            else:
                acc = hl.dot(
                    a[batch, tile_m, tile_k], w[batch, tile_k, tile_n], acc=acc
                )
        out[batch, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _from_below_zero(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """The table-scaled value over a root that starts one batch below zero,
    with the operands and the store at the tile's end: a batch of the
    operands on every tile, so each load and store is inside its tensor."""
    batches, m, k = a.shape
    n = w.shape[2]
    groups = scale.numel() // m
    out = torch.empty([batches, m, n], dtype=a.dtype, device=a.device)
    for batch, tile_m, tile_n in hl.tile(
        [-1, 0, 0], [batches - 1, m, n], block_size=[1, None, None]
    ):
        at = batch.end
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[at, tile_m, tile_k], w[at, tile_k, tile_n])
        group = tile_n.index // (n // groups)
        address = tile_m.index[:, None] * groups + group[None, :]
        out[at, tile_m, tile_n] = (acc * torch.exp(scale[address])).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _over_a_tile_of(
    a: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    form: str,
    size: int,
    extent: int,
) -> torch.Tensor:
    """The cases of this module over a batch tile whose width is ``size``:
    a number, or None for the config's width, that the bind reads as written
    in the source (``hl.constexpr``), or an argument of the kernel.

    ``a product`` stores ``a[batch.begin] @ w[batch.begin]`` at the tile's
    begin; ``a product of the operands at the end`` reads its operands at
    ``batch.end`` and ``a product stored at the end`` stores at
    ``out[batch.end]``, into a batch more; ``a product stored at the end of
    its output`` does so into the operands' batches, so that the last tile
    stores behind the output, and ``a product stored at the end, into an
    argument's batches`` into ``extent`` batches, no static size.  ``an entry
    at the begin`` and ``an entry at begin + 1`` scale the product of the
    batch tile by one entry of ``scale``.  Bound and rendered on a CPU, never
    run."""
    batches, m, k = a.shape
    n = w.shape[2]
    if form == "a product stored at the end":
        out_batches = batches + 1
    elif form == "a product stored at the end, into an argument's batches":
        out_batches = extent
    else:
        out_batches = batches
    out = torch.empty([out_batches, m, n], dtype=a.dtype, device=a.device)
    for batch, tile_m, tile_n in hl.tile(
        [batches, m, n], block_size=[size, None, None]
    ):
        if form.startswith("a product"):
            at = (
                batch.end
                if form == "a product of the operands at the end"
                else batch.begin
            )
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[at, tile_m, tile_k], w[at, tile_k, tile_n])
            if form.startswith("a product stored at the end"):
                out[batch.end, tile_m, tile_n] = acc.to(out.dtype)
            else:
                out[batch.begin, tile_m, tile_n] = acc.to(out.dtype)
        else:
            acc3 = hl.zeros([batch, tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc3 = torch.baddbmm(
                    acc3, a[batch, tile_m, tile_k], w[batch, tile_k, tile_n]
                )
            if form == "an entry at the begin":
                out[batch, tile_m, tile_n] = (acc3 * scale[batch.begin]).to(out.dtype)
            else:
                out[batch, tile_m, tile_n] = (acc3 * scale[batch.begin + 1]).to(
                    out.dtype
                )
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scaled_by_an_entry(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[batch.begin] = (a[batch.begin] @ w[batch.begin]) * scale[e]``:
    the stored value reads one entry of a table, at the scalar of the batch
    tile that ``form`` names (its begin or its end).  ``end, stored at the
    block size`` stores at ``out[batch.block_size]``, batch 1 on every tile.
    ``scale`` has an entry more than the operands have batches."""
    batches, m, k = a.shape
    for batch, tile_m, tile_n in hl.tile(
        [batches, m, w.shape[2]], block_size=[1, None, None]
    ):
        e = batch.begin
        if form in ("end", "end, stored at the block size"):
            e = batch.end
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[batch.begin, tile_m, tile_k], w[batch.begin, tile_k, tile_n]
            )
        if form == "end, stored at the block size":
            out[batch.block_size, tile_m, tile_n] = (acc * scale[e]).to(out.dtype)
        else:
            out[batch.begin, tile_m, tile_n] = (acc * scale[e]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _table_scaled(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, form: str
) -> torch.Tensor:
    """``out[batch] = (a[batch] @ w[batch]) * exp(scale[row, column group])``
    over an accumulator of rank 3, the value that the fragment epilogue
    plans, into an output the kernel allocates.  ``form`` names the store:
    ``the tile`` stores at the batch tile by assignment and ``a call at the
    tile`` by ``hl.store``, as ``a call at the id`` does at ``batch.id``,
    the begin of a tile one batch wide.  ``a call at the end`` is ``hl.store(out,
    [batch.end, tile_m, tile_n], value)``, which takes the value of rank 3
    (an assignment there is a rank mismatch); the output has the operands'
    batches, so the last tile stores behind it: bound and rendered, never
    run."""
    batches, m, k = a.shape
    n = w.shape[2]
    groups = scale.numel() // m
    out = torch.empty([batches, m, n], dtype=a.dtype, device=a.device)
    for batch, tile_m, tile_n in hl.tile([batches, m, n], block_size=[1, None, None]):
        acc3 = hl.zeros([batch, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc3 = torch.baddbmm(
                acc3, a[batch, tile_m, tile_k], w[batch, tile_k, tile_n]
            )
        group = tile_n.index // (n // groups)
        address = tile_m.index[:, None] * groups + group[None, :]
        value = (acc3 * torch.exp(scale[address])[None]).to(out.dtype)
        if form == "a call at the tile":
            hl.store(out, [batch, tile_m, tile_n], value)
        elif form == "a call at the id":
            hl.store(out, [batch.id, tile_m, tile_n], value)
        elif form == "a call at the end":
            hl.store(out, [batch.end, tile_m, tile_n], value)
        else:
            out[batch, tile_m, tile_n] = value
    return out


@helion.kernel(backend="cute", static_shapes=False)
def _end_through_a_size(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out[batch.end + size - 5] = a[batch.begin] @ w[batch.begin]``, where
    ``size`` is the output's batch count, 5.  Under dynamic shapes the size
    is a symbol, and the subscript an expression of it and the tile's end."""
    batches, m, k = a.shape
    size = out.size(0)
    for batch, tile_m, tile_n in hl.tile(
        [batches, m, w.shape[2]], block_size=[1, None, None]
    ):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[batch.begin, tile_m, tile_k], w[batch.begin, tile_k, tile_n]
            )
        out[batch.end + size - 5, tile_m, tile_n] = acc.to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _grid_batch(a: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[b] = a[b] @ w[b]`` with the batch the index of an ``hl.grid``
    loop around the tiles of M and N."""
    batches, m, k = a.shape
    for b in hl.grid(batches):
        for tile_m, tile_n in hl.tile([m, w.shape[2]]):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[b, tile_m, tile_k], w[b, tile_k, tile_n])
            out[b, tile_m, tile_n] = acc.to(out.dtype)
    return out


def _operands(device: torch.device | str = "cpu") -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator(device=device).manual_seed(11)
    a = torch.randn((BATCHES, M, K), generator=generator, device=device)
    w = torch.randn((BATCHES, K, N), generator=generator, device=device) * 0.25
    return a.bfloat16(), w.bfloat16()


# The spellings of ``_operands_at_the_end_spelled``.
_SPELLINGS = ["a shared left operand", "hl.dot"]

# The cases of the CPU rows: a kernel, its form and the batches of its output.
_CASES: dict[str, tuple[helion.Kernel, str | None, int]] = {
    "the tile": (_batch_tile, None, BATCHES),
    "the begin": (_batch_root, "begin/begin/cast", BATCHES + 1),
    "the id": (_batch_root, "id/id/cast", BATCHES + 1),
    "store at the end": (_batch_root, "begin/end/cast", BATCHES + 1),
    "store at the end into four batches": (_batch_root, "begin/end/cast", BATCHES),
    "compared value stored at the end": (
        _batch_root,
        "begin/end/compared",
        BATCHES + 1,
    ),
    "store at the count": (_batch_root, "begin/count/cast", BATCHES + 1),
    "store at the block size": (_batch_root, "begin/block size/cast", BATCHES + 1),
    "the begin from batch 1": (_batch_root_from_one, "at the begin", BATCHES),
    "operands at the end from batch 1": (
        _batch_root_from_one,
        "operands at the end",
        BATCHES,
    ),
    "store at the end from batch 1": (
        _batch_root_from_one,
        "store at the end",
        BATCHES,
    ),
    **{
        f"operands at the end, {form}": (_operands_at_the_end_spelled, form, BATCHES)
        for form in _SPELLINGS
    },
    "store at the end, a marked loop behind": (
        _marked_in_a_second_loop,
        "end",
        BATCHES + 1,
    ),
    "operands at the end, a marked loop behind": (
        _marked_in_a_second_loop,
        "operands at the end",
        BATCHES,
    ),
    "table-scaled value stored at the begin": (
        _scaled_by_a_table,
        "begin",
        BATCHES + 1,
    ),
    "table-scaled value stored at the end": (_scaled_by_a_table, "end", BATCHES + 1),
    "table-scaled, operands at the end": (
        _scaled_with_operands_at_the_end,
        None,
        BATCHES,
    ),
    "a dot of rank three, its operand at the end": (
        _dot_of_rank_three,
        "end",
        BATCHES,
    ),
    "table-scaled at the end, from a root below zero": (
        _from_below_zero,
        None,
        BATCHES,
    ),
    "scaled by the entry at the begin": (_scaled_by_an_entry, "begin", BATCHES),
    "scaled by the entry at the end": (_scaled_by_an_entry, "end", BATCHES),
    "scaled by the entry at the end, stored at the block size": (
        _scaled_by_an_entry,
        "end, stored at the block size",
        BATCHES,
    ),
    "table-scaled at the tile": (_table_scaled, "the tile", BATCHES),
    "table-scaled, stored by a call at the tile": (
        _table_scaled,
        "a call at the tile",
        BATCHES,
    ),
    "table-scaled, stored by a call at the id": (
        _table_scaled,
        "a call at the id",
        BATCHES,
    ),
    "table-scaled, stored by a call at the end": (
        _table_scaled,
        "a call at the end",
        BATCHES,
    ),
}


def _scales(device: torch.device | str = "cpu") -> torch.Tensor:
    """The table of the kernels scaled by one entry: an entry a batch and
    one more."""
    return torch.linspace(0.5, 1.5, BATCHES + 1, device=device)


def _table(device: torch.device | str = "cpu") -> torch.Tensor:
    """The table of the table-scaled kernels: eight column groups a row."""
    generator = torch.Generator(device=device).manual_seed(13)
    return torch.randn([M * 8], generator=generator, device=device) * 0.25


def _args(case: str) -> tuple[object, ...]:
    """The arguments of the kernel of ``case``, on the CPU."""
    a, w = _operands()
    kernel, form, batches = _CASES[case]
    out = torch.empty([batches, M, N], dtype=a.dtype)
    if kernel in (_scaled_with_operands_at_the_end, _from_below_zero):
        return (a, w, _table())
    if kernel in (_scaled_by_a_table, _table_scaled, _dot_of_rank_three):
        return (a, w, _table(), form)
    if kernel is _scaled_by_an_entry:
        return (a, w, _scales(), out, form)
    if kernel is _marked_in_a_second_loop:
        return (a, w, out, torch.empty([N]), form)
    if kernel is _operands_at_the_end_spelled:
        assert form is not None
        if "shared left" in form:
            a = a[0]
        return (a, w, out, form)
    if form is None:
        return (a, w, out)
    return (a, w, out, form)


@functools.cache
def _default(case: str) -> tuple[bool, str]:
    """Whether the kernel of ``case`` is a candidate of the tcgen05 search on
    a target with tcgen05, and the source of its default config."""
    require_cute_codegen()
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _CASES[case][0]._bind_isolated(_args(case))
        spec = bound.config_spec
        code = bound.to_code(spec.default_config(), output_origin_lines=False)
    return spec.tcgen05.search_enabled, code


def _assert_pipeline_takes_the_batch_at_the_begin(code: str) -> None:
    """``code`` is the tcgen05 pipeline, and the operands' TMA boxes and the
    store box take their batch from the begin of the batch tile."""
    assert "nvgpu.tcgen05" in code
    assert "indices_0 = tile_offset_0\n" in code
    for operand in ("tma_tensor_a", "tma_tensor_b"):
        assert re.search(
            rf"local_tile\({operand}, .*, cutlass\.Int32\(indices_0\)\)\)", code
        )
    assert re.search(
        r"local_tile\(tcgen05_tma_store_tensor, .*, "
        r"cutlass\.Int32\(tile_offset_0\)\)\)",
        code,
    )


@pytest.mark.parametrize("case", ["the tile", "the begin", "the id"])
def test_a_batch_at_its_tile_keeps_the_pipeline(case: str) -> None:
    """A batched GEMM that names its batch by the batch tile, by the tile's
    begin or by its id is a candidate of the tcgen05 search, and its default
    config renders the pipeline, which takes the batch of the operands' TMA
    boxes and of the store box from the begin of the batch tile."""
    candidate, code = _default(case)
    assert candidate
    _assert_pipeline_takes_the_batch_at_the_begin(code)


# Block sizes of one tile of a pipeline, under the flat pid type.
_BLOCKS = helion.Config(block_sizes=[128, 128, 64])

# What each tensor's batch coordinate reads in the generic lowering: the
# tile's begin or its end clamped to the root's, in the index dtype.
_INT = r"cutlass\.Int(?:32|64)"
_BEGIN = rf"{_INT}\(tile_offset_0\) \*"
_END = rf"{_INT}\({_INT}\(tile_offset_0 \+ _BLOCK_SIZE_0\) if "


_OFF_ITS_BEGIN = "at a scalar of its batch tile other than the tile's begin"
_OWNERSHIP = "thread-local epilogue ownership proof rejected this config"

# A batched GEMM that names a batch off its tile's begin, in a store of the
# epilogue's chains or in an operand, where each load and store of the
# source is inside its tensor and no two tiles store one batch: the right
# programs that are refused.
_REFUSED_INSIDE = [
    "store at the end",
    "compared value stored at the end",
    "operands at the end from batch 1",
    "store at the end from batch 1",
]

# A store at the tile's count, the number of tiles in the loop: inside an
# output of a batch more, but one batch for every tile, so the tiles race
# for it and which product it holds is not defined.
_REFUSED_RACING = ["store at the count"]

# The same where the source itself leaves a tensor on the last tile: a store
# of the epilogue's chains, an operand, and the store of the fragment
# epilogue's region.
_REFUSED_LEAVING = [
    "store at the end into four batches",
    "operands at the end, a shared left operand",
    "operands at the end, hl.dot",
    "a dot of rank three, its operand at the end",
    "table-scaled, stored by a call at the end",
]


# Ten cases on one axis: each is a way to name a batch off its tile's begin
# that the contraction's matcher takes (a store at the end or at the count, by
# assignment or by a call, plain or compared or under a branch; an operand in
# three spellings).
@pytest.mark.parametrize(
    "case", [*_REFUSED_INSIDE, *_REFUSED_RACING, *_REFUSED_LEAVING]
)
def test_a_batch_off_its_tiles_begin_is_refused_pin(case: str) -> None:
    """A batched GEMM that names a batch off its tile's begin is a candidate
    of the tcgen05 search, as on ``main``, where the tensor-core lowering of
    its default config loads or stores the tile's own batch (for the kernels
    from batch 1, a flat config's; their default ends in an internal error
    there).  Here that lowering refuses: the default config with the batch's
    own text, the first seed of the search and a flat config of a pipeline's
    tile with that text or with the plan's (a config that the fragment
    epilogue does not plan).

    The rows of ``_REFUSED_INSIDE`` are right programs, which KNOWN_GAPS.md
    records (cute-batch-tile-scalars-refused): a store at the tile's end
    into an output of a batch more, plain and with a compared value; and the
    two kernels from batch 1, which run their
    contraction under a branch that keeps every load and store inside
    (``if batch.end < batches``).  The store at the tile's count
    (``_REFUSED_RACING``) is inside that output as well, but the count is
    the number of tiles in the loop, the same on every tile: the tiles race
    for one batch, and refusing the kernel loses no defined result.  In the
    others the source itself leaves a tensor on the last tile: a store at
    the end into the operands' own batches, by assignment and, under a value of
    rank 3 that the fragment epilogue plans, by ``hl.store``; and an operand
    at the end in each spelling that the matcher takes with a scalar for the
    batch (a left operand that the batches share, ``hl.dot``, a
    broadcasting ``hl.dot`` of rank 3).  The
    every-seed count is in the commit's message."""
    require_cute_codegen()
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _CASES[case][0]._bind_isolated(_args(case))
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled
        default = spec.default_config()
        with pytest.raises(helion.exc.BackendUnsupported, match=_OFF_ITS_BEGIN):
            bound.to_code(default)
        seeds = [
            seed for _flat, seed in ConfigGeneration(spec).seed_flat_config_pairs()
        ]
        flat = helion.Config(
            block_sizes=[128, 128, 64, 128][: len(default.block_sizes)]
        )
        for config in (*seeds[:1], flat):
            with pytest.raises(
                helion.exc.BackendUnsupported, match=f"{_OFF_ITS_BEGIN}|{_OWNERSHIP}"
            ):
                bound.to_code(config)


def _assert_a_candidate_that_the_plan_refuses(case: str) -> None:
    """The kernel of ``case`` is a candidate of the tcgen05 search by its
    region, and the plan refuses its default config and a flat config of a
    pipeline's tile."""
    require_cute_codegen()
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _CASES[case][0]._bind_isolated(_args(case))
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled
        for config in (spec.default_config(), _BLOCKS):
            with pytest.raises(helion.exc.BackendUnsupported, match=_OWNERSHIP):
                bound.to_code(config)


@pytest.mark.parametrize(
    "case",
    [
        "table-scaled value stored at the begin",
        "table-scaled value stored at the end",
        "table-scaled at the end, from a root below zero",
    ],
    ids=["at the begin", "at the end", "from a root below zero"],
)
def test_a_table_scaled_value_of_rank_two_is_refused_by_its_plan_pin(case: str) -> None:
    """KNOWN_GAPS.md, cute-batch-tile-scalars-refused: the table-scaled
    value of an accumulator of rank 2, a right program in each row: stored
    at the tile's begin and at its end into an output of a batch more, and
    loaded and stored at the end of a tile over a root from one batch below
    zero.  Each is a candidate of the tcgen05 search by the fragment
    epilogue's region, on ``main`` as here, and the region's plan refuses
    its default config and a flat config of a pipeline's tile: on ``main``
    it reads accumulators of rank 3 alone, and here it stores at a tile's
    begin, into a destination of the contraction's batches."""
    _assert_a_candidate_that_the_plan_refuses(case)


@pytest.mark.parametrize(
    "case",
    [
        "table-scaled at the tile",
        "table-scaled, stored by a call at the tile",
        "table-scaled, stored by a call at the id",
    ],
    ids=["by assignment", "by a call", "by a call at the id"],
)
def test_a_region_stored_at_its_batch_tile_keeps_the_fused_epilogue(case: str) -> None:
    """The table-scaled value of rank 3, stored at the batch tile by
    assignment and by ``hl.store``, and by ``hl.store`` at the tile's id,
    keeps the fragment epilogue: the kernel is a candidate and its default
    config renders the pipeline.  The store of the region is asked for a
    scalar off its tile's begin, and neither the batch tile nor the id of a
    tile one batch wide is one."""
    candidate, code = _default(case)
    assert candidate
    assert "nvgpu.tcgen05" in code


@pytest.mark.parametrize("end", ["out", "a"], ids=["the store", "the operands"])
def test_a_batch_off_its_tiles_begin_beside_a_loop_keeps_the_generic_lowering(
    end: str,
) -> None:
    """Beside a loop of its own a batched GEMM never takes the tcgen05
    pipeline: the launch that the loops share has no warp for each role.  The
    default config renders the generic lowering, which loads or stores the
    batch that the source names."""
    case = "store at the end" if end == "out" else "operands at the end"
    _, code = _default(f"{case}, a marked loop behind")
    assert "nvgpu.tcgen05" not in code and "cute.gemm(" not in code
    batches = {"a": _BEGIN, "w": _BEGIN, "out": _BEGIN}
    for tensor in ("out",) if end == "out" else ("a", "w"):
        batches[tensor] = _END
    for tensor, batch in batches.items():
        assert re.search(rf"\({tensor}\.iterator \+ {batch}", code), tensor


def test_a_refused_kernel_keeps_the_generic_lowering_under_other_block_sizes() -> None:
    """The refusal of a batch off its tile's begin is the tensor-core
    lowering's own: under block sizes that no pipeline takes, the store at
    the tile's end into an output of a batch more renders the generic
    lowering, which loads the operands at the tile's begin and stores at its
    end, as on ``main``."""
    case = "store at the end"
    require_cute_codegen()
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _CASES[case][0]._bind_isolated(_args(case))
        code = bound.to_code(
            helion.Config(block_sizes=[512, 512, 64]), output_origin_lines=False
        )
    assert "nvgpu.tcgen05" not in code and "cute.gemm(" not in code
    for tensor, batch in (("a", _BEGIN), ("w", _BEGIN), ("out", _END)):
        assert re.search(rf"\({tensor}\.iterator \+ {batch}", code), tensor


# The targets without tcgen05: warp MMA alone, the universal MMA alone, and
# no tensor cores.
_WITHOUT_TCGEN05 = {
    "warp MMA": SimpleNamespace(
        universal=True, warp_f16bf16=True, tcgen05_f16bf16=False
    ),
    "universal MMA": SimpleNamespace(
        universal=True, warp_f16bf16=False, tcgen05_f16bf16=False
    ),
    "no MMA": SimpleNamespace(
        universal=False, warp_f16bf16=False, tcgen05_f16bf16=False
    ),
}


@pytest.mark.parametrize("target", _WITHOUT_TCGEN05)
def test_a_refused_kernel_keeps_the_generic_lowering_where_no_tensor_core_takes_it(
    target: str,
) -> None:
    """The refusal of a batch off its tile's begin is the tensor-core
    lowering's own: a config whose text on ``main`` is the generic
    lowering's keeps that text.  ``out[batch.begin] = hl.dot(a[batch.end],
    w[batch.end])``, which a target with tcgen05 refuses
    (test_a_batch_off_its_tiles_begin_is_refused_pin), on a target with
    warp MMA alone, with the universal MMA alone and without tensor cores:
    the kernel is no candidate of the tcgen05 search, and its default config
    and the block sizes of a pipeline's tile render the generic lowering,
    which loads the operands at the tile's end and stores at its begin, as
    on ``main``."""
    case = "operands at the end, hl.dot"
    require_cute_codegen()
    with cpu_render_target(mma_support=_WITHOUT_TCGEN05[target]):
        bound = _CASES[case][0]._bind_isolated(_args(case))
        spec = bound.config_spec
        assert not spec.tcgen05.search_enabled
        for config in (spec.default_config(), _BLOCKS):
            code = bound.to_code(config, output_origin_lines=False)
            assert "nvgpu.tcgen05" not in code and "cute.gemm(" not in code
            for tensor, batch in (("a", _END), ("w", _END), ("out", _BEGIN)):
                assert re.search(rf"\({tensor}\.iterator \+ {batch}", code), tensor


def test_the_register_mma_family_refuses_a_batch_off_its_tiles_begin_pin() -> None:
    """The refusal in the register-MMA family
    (``cute_matmul_family="warp_mma"``).  The family lowers a batched GEMM
    over a tile of one batch and walks the batch of the operands and of the
    output by its own tile (``wm_pb``).  A small product whose left operand
    names the batch tile's end is admitted to the family like the same
    product at the batch tile.  Under the family's config its detector
    refuses it with the tensor-core lowerings' text, where ``main`` renders
    the family's kernel with A at the tile's own batch; the product at the
    batch tile keeps the family's kernel."""
    require_cute_codegen()
    a = torch.empty([BATCHES, 64, 128], dtype=torch.float16)
    w = torch.empty([BATCHES, 128, 128], dtype=torch.float16)
    out = torch.empty([BATCHES, 64, 128], dtype=torch.float16)
    config = helion.Config(
        block_sizes=[1, 64, 8, 128],
        cute_matmul_family="warp_mma",
        cute_warp_mma_warps=4,
    )
    support = SimpleNamespace(
        universal=True, warp_f16bf16=True, tcgen05_f16bf16=True, tcgen05_f8=True
    )
    with cpu_render_target(
        mma_support=support,
        forbid_native=False,
        fake_device_sm_count=148,
        reduction_smem_budget_bytes=232448,
    ):
        at_the_tile = _small_dot._bind_isolated((a, w, out, "tile"))
        code = at_the_tile.to_code(config, output_origin_lines=False)
        assert "_helion_warp_mma.mma_f16(" in code
        assert re.search(
            r"wm_a_g = a\.iterator\.toint\(\) \+ cutlass\.Int\d+\(wm_pb\) \*", code
        )
        at_the_end = _small_dot._bind_isolated((a, w, out, "end"))
        assert at_the_end.config_spec.tcgen05.warp_mma_admitted
        with pytest.raises(helion.exc.BackendUnsupported, match=_OFF_ITS_BEGIN):
            at_the_end.to_code(config)


def test_a_scalar_of_the_tile_is_read_with_its_specialized_sizes() -> None:
    """``exact_tile_block_ids`` reads a subscript with the sizes that the bind
    specialized replaced by their values, so ``out[batch.end + size - 5]``
    is the batch tile to it where ``size`` is specialized to 5 (here by
    ``torch._dynamo.mark_static``, after the subscript was traced as an
    expression).  The question whether the scalar is off the tile's begin
    reads it the same way."""
    require_cute_codegen()
    a, w = _operands()
    out = torch.empty([BATCHES + 1, M, N], dtype=a.dtype)
    for tensor in (a, w, out):
        for dim in range(tensor.ndim):
            torch._dynamo.mark_static(tensor, dim)
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _end_through_a_size._bind_isolated((a, w, out))
        with bound.env, bound.host_function:
            (store,) = (
                node
                for graph_info in bound.host_function.device_ir.graphs
                for node in graph_info.graph.nodes
                if node.target is memory_ops.store
            )
            subscript = store.args[1]
            expr = _symint_expr(subscript[0].meta["val"])
            assert isinstance(expr, sympy.Add)
            assert exact_tile_block_ids(bound.env, subscript) is not None
            assert cute_mma._is_tile_scalar_off_its_begin(subscript[0])


def test_the_index_of_a_grid_loop_is_no_scalar_off_its_begin() -> None:
    """The index of an ``hl.grid`` loop is its begin.  A batched product
    whose batch is such an index, in its loads and in its store, names no
    batch off a tile's begin, and its default config keeps the generic
    lowering, which loads and stores at the index."""
    require_cute_codegen()
    a, w = _operands()
    out = torch.empty([BATCHES, M, N], dtype=a.dtype)
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _grid_batch._bind_isolated((a, w, out))
        with bound.env, bound.host_function:
            leading = [
                node.args[1][0]
                for graph_info in bound.host_function.device_ir.graphs
                for node in graph_info.graph.nodes
                if node.target in (memory_ops.load, memory_ops.store)
            ]
            assert len(leading) == 3
            assert not any(map(cute_mma._is_tile_scalar_off_its_begin, leading))
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    assert "nvgpu.tcgen05" not in code and "cute.gemm(" not in code


@pytest.mark.parametrize(
    "case",
    ["scaled by the entry at the begin", "scaled by the entry at the end"],
    ids=["the begin", "the end"],
)
def test_a_load_of_one_entry_at_a_tiles_scalar_ends_the_bind_pin(case: str) -> None:
    """KNOWN_GAPS.md, cute-batch-tile-scalars-refused: a stored value
    that reads one entry of a table at a scalar of the batch tile,
    ``(acc * scale[batch.end]).to(out.dtype)``, at the tile's begin as at
    its end.  The fragment epilogue takes such a load at the tile's begin
    from a qualifying split-panel program and declines it at the tile's
    end. This kernel has no such program: the bind ends in
    ``BackendUnsupported`` with the load's own text, where ``main`` ends it
    in an IndexError, on a target with tcgen05 as on one without tensor
    cores."""
    require_cute_codegen()
    for support in (tcgen05_mma_support(), _WITHOUT_TCGEN05["no MMA"]):
        with (
            cpu_render_target(mma_support=support),
            pytest.raises(
                helion.exc.BackendUnsupported,
                match="a load of one entry at a scalar of a tile",
            ),
        ):
            _CASES[case][0]._bind_isolated(_args(case))


def test_a_load_at_no_scalar_of_a_tile_is_refused_by_the_plan_pin() -> None:
    """KNOWN_GAPS.md, cute-batch-tile-scalars-refused: the product of
    the batch tile scaled by the entry at ``batch.begin + 1``, an integer
    that is no tile and no scalar of one.  The kernel is a candidate of the
    tcgen05 search, as on ``main``, where rendering its default config ends
    in ``list index out of range``.  Here the fragment epilogue takes such a
    load from a qualifying split-panel program: this kernel
    stays the candidate it is, and its default config and a flat config of
    a pipeline's tile are refused with the plan's text."""
    require_cute_codegen()
    a, w = _operands()
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _over_a_tile_of._bind_isolated(
            (a, w, _scales(), "an entry at begin + 1", hl.constexpr(1), N)
        )
        spec = bound.config_spec
        assert spec.tcgen05.search_enabled
        for config in (spec.default_config(), _BLOCKS):
            with pytest.raises(helion.exc.BackendUnsupported, match=_OWNERSHIP):
                bound.to_code(config)


# The widths of the batch tile that ``_over_a_tile_of`` takes for its
# ``size``: a number, or None for the config's width, which the bind reads
# as written in the source, and an argument of the kernel, bound with 1 and
# with 4.
_WIDTHS: dict[str, object] = {
    "one batch": hl.constexpr(1),
    "the config's width": hl.constexpr(None),
    "two batches": hl.constexpr(2),
    "an argument bound with 1": 1,
    "an argument bound with 4": 4,
}

# What each case comes to over each width of ``_WIDTHS``, in its order, on a
# target with tcgen05: ``P`` a candidate of the tcgen05 search whose default
# config renders a tensor-core pipeline, ``R`` a candidate whose default is
# refused, ``G`` a candidate whose default renders the generic lowering, and
# ``-`` a bind that is refused.  Over the config's width a second letter is
# a config of two batches.  Both axes are needed: the tensor-core lowerings
# take a batch tile of one batch alone, so a refusal is one of that width,
# and over every wider tile a kernel keeps the generic lowering of ``main``.
# The launch is planned before an argument is known to be 1, so a tile of that
# width runs in an ordinary launch and keeps the generic lowering, too.
_OVER_WIDTHS = [
    ("a product", "P GG G G G"),
    ("a product of the operands at the end", "R GG G G G"),
    ("a product stored at the end", "R GG G G G"),
    ("a product stored at the end of its output", "R GG G G G"),
    ("a product stored at the end, into an argument's batches", "R GG G G G"),
    ("an entry at the begin", "- - - - -"),
    ("an entry at begin + 1", "R RG G R G"),
]


def _outcome_over(form: str, width: str) -> str:
    """The letters of ``_OVER_WIDTHS`` for one cell."""
    require_cute_codegen()
    a, w = _operands()
    extent = BATCHES + 1 if "an argument's batches" in form else N
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        try:
            bound = _over_a_tile_of._bind_isolated(
                (a, w, _scales(), form, _WIDTHS[width], extent)
            )
        except helion.exc.BackendUnsupported:
            return "-"
        spec = bound.config_spec
        default = spec.default_config()
        configs = [default]
        if width == "the config's width":
            configs.append(helion.Config(block_sizes=[2, *default.block_sizes[1:]]))
        letters = ""
        for config in configs:
            try:
                code = bound.to_code(config, output_origin_lines=False)
            except helion.exc.BackendUnsupported:
                letter = "r"
            else:
                letter = "p" if "nvgpu.tcgen05" in code else "g"
            letters += letter.upper() if spec.tcgen05.search_enabled else letter
    return letters


# 35 cells: seven cases over five widths.  A case is a way to name the batch
# (the control, an operand, three stores, two loads of one entry), and what
# it comes to depends on the width of the batch tile.
@pytest.mark.parametrize(
    ("form", "width", "letters"),
    [
        pytest.param(form, width, letters, id=f"{form}; {width}")
        for form, row in _OVER_WIDTHS
        for width, letters in zip(_WIDTHS, row.split(), strict=True)
    ],
)
def test_a_batch_off_its_tiles_begin_over_every_width_of_the_batch_tile(
    form: str, width: str, letters: str
) -> None:
    """Each case over a batch tile of one batch, of the config's width, of
    two batches and of an argument's width.  The product at the tile's begin
    keeps the pipeline over a tile of one batch.  A product that names a
    batch off its tile's begin is refused under its default config over a
    tile of one batch, where ``main`` renders the pipeline with the tile's
    own batch, and keeps the generic lowering of ``main`` over a wider tile
    or one that an argument sizes, where no plan is asked.  A load of one
    entry at the tile's begin ends
    the bind under every width, where ``main`` ends it in an IndexError, and
    one at ``begin + 1`` is refused by the plan over a tile of one batch."""
    assert _outcome_over(form, width) == letters


@helion.kernel(backend="cute", static_shapes=True)
def _row_sums_of_a_batch(
    a: torch.Tensor, w: torch.Tensor, part: torch.Tensor, form: str
) -> torch.Tensor:
    """The row sums of ``a[e] @ w[e]`` over each N tile, and no store of the
    product: an epilogue of row-reduction sinks alone.  ``form`` is the
    scalar of the batch tile that ``e`` is; at the end the last tile reads a
    batch that the operands do not have.  Bound and rendered on a CPU, never
    run: the sums' destination has no batch, so the batch tiles would store
    the same partials."""
    for batch, tile_m, tile_n in hl.tile(
        [a.shape[0], a.shape[1], w.shape[2]], block_size=[1, None, None]
    ):
        e = batch.begin
        if form == "end":
            e = batch.end
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, tile_m, tile_k], w[e, tile_k, tile_n])
        part[tile_m, tile_n.id] = torch.sum(acc, dim=-1)
    return part


def test_row_sums_alone_keep_the_mark_of_a_batch_off_its_begin() -> None:
    """A batched contraction whose only store is a row sum of its
    accumulator stores no tile, and its operands name their batch all the
    same.  At the tile's begin the default config renders the pipeline with
    the sums' walk and the operands' TMA boxes at the begin of the batch
    tile; at the tile's end, where that pipeline would load the tile's own
    batch, the config is refused like a contraction that stores its tile."""
    require_cute_codegen()
    a, w = _operands()
    part = torch.empty([M, N], dtype=torch.float32)
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _row_sums_of_a_batch._bind_isolated((a, w, part, "begin"))
        assert bound.config_spec.tcgen05.search_enabled
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
        off = _row_sums_of_a_batch._bind_isolated((a, w, part, "end"))
        assert off.config_spec.tcgen05.search_enabled
        with pytest.raises(helion.exc.BackendUnsupported, match=_OFF_ITS_BEGIN):
            off.to_code(off.config_spec.default_config())
    assert "nvgpu.tcgen05" in code and "tcgen05_red_tAcc = " in code
    assert "tcgen05_tma_store_tensor" not in code
    assert "indices_0 = tile_offset_0\n" in code
    for operand in ("tma_tensor_a", "tma_tensor_b"):
        assert re.search(
            rf"local_tile\({operand}, .*, cutlass\.Int32\(indices_0\)\)\)", code
        )


def test_a_branch_around_a_batched_contraction_is_refused_under_its_default_pin() -> (
    None
):
    """KNOWN_GAPS.md, cute-persistent-tcgen05-contraction-under-an-if: the
    kernel over a root from batch 1 runs its contraction under a branch on
    the batch tile's end, which the device decides.  With its batch at the
    tile's begin it is a candidate of the tcgen05 search like the same loop
    without the branch, its default config names a persistent pid type, and
    that config is refused by name: a persistent tcgen05 kernel runs a
    product whose K loop is a statement of its tile loop.  A flat config of
    a pipeline's tile renders the pipeline under the branch, with the batch
    at the begin of the batch tile, which starts at the root's."""
    require_cute_codegen()
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        bound = _batch_root_from_one._bind_isolated(_args("the begin from batch 1"))
        spec = bound.config_spec
        default = spec.default_config()
        assert spec.tcgen05.search_enabled
        assert default.config["pid_type"] in (
            "persistent_blocked",
            "persistent_interleaved",
        )
        code = bound.to_code(_BLOCKS, output_origin_lines=False)
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="has the K loop inside another loop or a branch",
        ):
            bound.to_code(default)
    assert "tile_offset_0 = begin_0 + pid_0\n" in code
    _assert_pipeline_takes_the_batch_at_the_begin(code)


def test_a_block_size_subscript_stores_the_tiles_own_batch_pin() -> None:
    """KNOWN_GAPS.md, tile-block-size-subscript-read-as-the-tile:
    ``out[batch.block_size]`` names batch 1 on every tile of a root in tiles
    one batch wide.  The trace hands the lowerings the tile's own symbol for
    it, and each stores the tile's own batch: the pipeline of the default
    config, and the generic lowering on a target without tensor cores."""
    candidate, code = _default("store at the block size")
    assert candidate
    _assert_pipeline_takes_the_batch_at_the_begin(code)
    no_tensor_cores = SimpleNamespace(
        universal=False, warp_f16bf16=False, tcgen05_f16bf16=False
    )
    with cpu_render_target(mma_support=no_tensor_cores):
        bound = _batch_root._bind_isolated(_args("store at the block size"))
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    assert "nvgpu.tcgen05" not in code and "cute.gemm(" not in code
    assert "indices_0 = tile_offset_0\n" in code
    assert re.search(rf"\(out\.iterator \+ {_INT}\(indices_0\) \*", code)


def test_a_block_size_subscript_under_a_scaled_value_ends_the_bind_pin() -> None:
    """KNOWN_GAPS.md, tile-block-size-subscript-read-as-the-tile: the store
    at ``out[batch.block_size]`` of a value scaled by ``scale[batch.end]``.
    The load of one entry at the tile's end ends the bind
    (test_a_load_of_one_entry_at_a_tiles_scalar_ends_the_bind_pin), so
    under CuTe the kernel does not reach the store."""
    case = "scaled by the entry at the end, stored at the block size"
    require_cute_codegen()
    with (
        cpu_render_target(mma_support=tcgen05_mma_support()),
        pytest.raises(
            helion.exc.BackendUnsupported,
            match="a load of one entry at a scalar of a tile",
        ),
    ):
        _CASES[case][0]._bind_isolated(_args(case))


def _launch(kernel: helion.Kernel, *args: object) -> None:
    """Launch ``kernel`` and wait for it where the interpreter is released,
    so that the test's timeout ends a launch that never returns."""
    kernel(*args)
    torch.cuda.synchronize()


# A device case takes 5 to 20 s; a launch that never returns fails here.
# The timeout's thread method ends a test whose main thread is blocked in the
# driver, which the signal method (the default of a plain pytest run) cannot.
_DEVICE_TIMEOUT = 120


def _require_blackwell() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell datacenter tensor cores")


# A case and the batch of the operands that each output batch holds (None:
# the sentinel).
_ON_DEVICE = [
    ("the begin", (0, 1, 2, 3, None)),
    ("the id", (0, 1, 2, 3, None)),
]


@pytest.mark.cuda
@pytest.mark.timeout(_DEVICE_TIMEOUT, method="thread")
@pytest.mark.parametrize(
    ("case", "holds"), _ON_DEVICE, ids=[case for case, _holds in _ON_DEVICE]
)
def test_a_batched_gemm_stores_the_batches_it_names_on_device(
    case: str, holds: tuple[int | None, ...]
) -> None:
    """On a device, into an output that starts as a sentinel: each output
    batch holds the product of the operands' batch that the source names for
    it, and the batch the source does not store keeps the sentinel."""
    _require_blackwell()
    source, form, batches = _CASES[case]
    assert form is not None and len(holds) == batches
    a, w = _operands(DEVICE)
    products = torch.bmm(a.float(), w.float())
    kernel = helion.kernel(
        source.fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    out = torch.full((batches, M, N), 7.0, dtype=a.dtype, device=DEVICE)
    _launch(kernel, a, w, out, form)
    for batch, held in enumerate(holds):
        if held is None:
            assert bool((out[batch] == 7.0).all()), batch
            continue
        torch.testing.assert_close(
            out[batch].float(),
            products[held].to(a.dtype).float(),
            rtol=2.0**-6,
            atol=2.0**-6,
            msg=f"output batch {batch}",
        )
