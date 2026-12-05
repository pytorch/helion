"""Grouped tcgen05 worklists whose stored value is a program of the accumulator.

``plain`` is the device-offset worklist as it has always been written: a
rank-three weight, rows ``offsets[g] + m`` of the group, the rounded
accumulator stored at them (``plain_fresh`` into an output the kernel
allocates).  ``gated`` stores the gate of paired columns of
that accumulator instead (``cute_epilogue.gate``): it splits the tile's
columns into panels of two packets of eight, which no other lowering
compiles, so the worklist's lanes run it.  ``plain`` followed by
``cute_epilogue.gate_rows`` is ``gated`` as two kernels, ``gated_fresh``
is ``gated`` into an output of its own and ``gated_selected`` into the one
of two tensors that a host ``if`` selects.  Their ``"quartered"`` gate divides
its first operand by a constant in one PTX instruction, as a source does to
fix the rounding of an operation.

``pointwise`` stores an activation of every element: a kernel that the
generic lowering compiles, and keeps, as ``pointwise_beside`` does with a
print of its own beside the store.  ``far_pairs`` pairs columns that no
lane of the epilogue holds together, ``departing`` stores values no lane
of a worklist computes, and ``gated_beside`` has a statement of its own
beside the gate.

``gated_saved`` is the gate with stores of the product it gates, its gate
columns in one half of a tensor and its up columns in the other
(``gated_saved_fresh`` into tensors the kernel allocates: its tiles are
independent, whatever their order).
``gated_saved_window`` is that kernel with the saved product in rows of a
flat buffer, at a place the device reads from a field (a planner's arena,
whose fields another kernel lays out); ``saved_window_named`` is its stores
of the saved product, its tensors under names of the lanes' code, and
``window_layouts`` the same stores over the other two forms of a layout: the
groups' offsets with a start clamped at row 0, and the groups' sizes.
``gated_product`` is the gate with a store of the whole rounded product at
the tile's own columns, and one subscript of the kernel written as the
tile or as the tile's index tensor.  ``window_selected`` stores the gate in
rows of a flat buffer, the buffer and the field of its position being the
ones a host ``if`` selects.

``plain_view``, ``plain_fresh_view`` and ``gated_view`` are ``plain``,
``plain_fresh`` and ``gated`` on a weight that stays as a layer stores it,
the gate rows in its first half and the rows they multiply in its second:
the kernels name the stored row of every row of the operand
(``paired_rows``), a permuted view that the operand's descriptor reads.  The
kernels of the stored order on ``paired(weight)``, a copy in that order, are
the same kernels on an operand read as stored.  ``plain_rows`` is
``plain_view`` on the rows one of ``VIEW_ROWS`` names: other orders of a
view's digits.
"""

from __future__ import annotations

from typing import Annotated
from typing import Any

import torch

from .cute_epilogue import gate
import helion
import helion.language as hl

# The trace-time check the program epilogue of a worklist renders.
WORKLIST_PROGRAM = "_helion_tc_prog.lanes_hold("
# The two-CTA worklist: 256 columns by 224 rows of the group per tile (N,M),
# or 256 rows by ``tcgen05_grouped_worklist_mma_n`` columns (M,N).
GROUPED: dict[str, object] = {
    "block_sizes": [256, 128, 64],
    "l2_groupings": [1],
    "loop_orders": [[0, 1, 2]],
    "num_stages": 4,
    "num_warps": 8,
    "pid_type": "persistent_interleaved",
    "tcgen05_grouped_mode": "worklist_nm",
    "tcgen05_cluster_m": 2,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 4,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
}


def _quartered(value: torch.Tensor, pure: bool) -> torch.Tensor:
    """``value / 4`` in one instruction over single lanes, its constant a
    filled tensor: what a source writes to fix an operation's rounding (a
    division by a constant is otherwise a product with its reciprocal).
    ``pure`` is what the call declares of the instruction."""
    return hl.inline_asm_elementwise(
        "div.rn.f32 $0, $1, $2;",
        "=f,f,f",
        [value, torch.full_like(value, 4.0)],
        torch.float32,
        pure,
        1,
    )


def _gate(x: torch.Tensor, y: torch.Tensor, activation: str) -> torch.Tensor:
    """``cute_epilogue.gate``, and as ``"quartered"`` the SwiGLU gate of
    ``x / 4`` and ``y`` with the division as one instruction, which
    ``"quartered_undeclared"`` does not declare pure."""
    if activation in ("quartered", "quartered_undeclared"):
        return gate(_quartered(x, activation == "quartered"), y, "swiglu")
    return gate(x, y, activation)


def worklist_config(orientation: str = "nm", **overrides: object) -> helion.Config:
    """A two-CTA worklist in the N,M orientation (224 rows per tile) or in
    M,N (256 rows by 224 columns)."""
    settings = dict(GROUPED)
    if orientation == "mn":
        settings.update(
            {
                "tcgen05_grouped_worklist_orientation": "mn",
                "tcgen05_grouped_worklist_source_m_tile": 256,
                "tcgen05_grouped_worklist_mma_n": 224,
                "tcgen05_grouped_full_allocation_a": False,
                "tcgen05_grouped_d_shift": False,
            }
        )
    settings.update(overrides)
    return helion.Config(**settings)  # type: ignore[arg-type]


def operands(
    experts: int = 4, rows: int = 1024, n: int = 512, k: int = 128, width: int = 0
) -> tuple[torch.Tensor, ...]:
    """(a [R, K], weight [E, N, K], offsets [E + 1], out [R, width or N])."""
    bf16 = torch.bfloat16
    return (
        torch.empty([rows, k], dtype=bf16),
        torch.empty([experts, n, k], dtype=bf16),
        torch.empty([experts + 1], dtype=torch.int64),
        torch.empty([rows, width or n], dtype=bf16),
    )


# The settings of every kernel here.  Their tests pin generated text, which
# is that of 32-bit row indices: the kernels state the type, so that
# ``HELION_INDEX_DTYPE`` does not choose another one for them.
_KERNEL: dict[str, Any] = {
    "backend": "cute",
    "static_shapes": True,
    "fast_math": False,
    "index_dtype": torch.int32,
}


@helion.kernel(**_KERNEL)
def plain(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """out[offsets[g] + m] = a[offsets[g] + m] @ weight[g].T, rounded."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def paired_rows(index: torch.Tensor, half: int) -> torch.Tensor:
    """The stored row of every row ``index`` of an operand that keeps a gate
    row beside the row it multiplies: operand row ``16 j + 8 h + i`` is row
    ``h * half + 8 j + i`` of a weight whose first ``half`` rows are the gate
    rows."""
    return (index // 8 % 2) * half + index // 16 * 8 + index % 8


def paired(weight: torch.Tensor) -> torch.Tensor:
    """A copy of ``weight`` [E, N, K] with its rows in the order of
    ``paired_rows``."""
    experts, rows, reduction = weight.shape
    return (
        weight.view(experts, 2, rows // 16, 8, reduction)
        .permute(0, 2, 1, 3, 4)
        .reshape(experts, rows, reduction)
        .contiguous()
    )


@helion.kernel(**_KERNEL)
def plain_view(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``plain`` on the rows ``paired_rows`` names: column ``n`` of ``out`` is
    the product with stored row ``paired_rows(n)`` of the group's weight."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        stored = paired_rows(tn.index, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def strand_rows(index: torch.Tensor, half: int) -> torch.Tensor:
    """Rows that alternate between the halves of the weight: operand row
    ``2 j + h`` is stored row ``h * half + j``.  Two digits, the faster one
    half a tensor apart."""
    return (index % 2) * half + index // 2


def quad_rows(index: torch.Tensor, half: int) -> torch.Tensor:
    """``paired_rows`` in blocks of four rows: operand row ``8 j + 4 h + i``
    is stored row ``h * half + 4 j + i``."""
    return (index // 4 % 2) * half + index // 8 * 4 + index % 4


def reversed_rows(index: torch.Tensor, half: int) -> torch.Tensor:
    """Three digits in the reverse of the stored order: operand row
    ``16 j + 2 e + h`` is stored row ``h * half + e * (half // 8) + j``, the
    halves fastest and single rows slowest."""
    return (index % 2) * half + (index // 2 % 8) * (half // 8) + index // 16


# The stored row of every operand row, by the name ``plain_rows`` takes.
VIEW_ROWS = {
    "paired": paired_rows,
    "strands": strand_rows,
    "quads": quad_rows,
    "reversed": reversed_rows,
}


@helion.kernel(**_KERNEL)
def plain_rows(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    form: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``plain_view`` on the rows ``VIEW_ROWS[form]`` names."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        if form == "strands":
            stored = strand_rows(tn.index, width // 2)
        elif form == "quads":
            stored = quad_rows(tn.index, width // 2)
        elif form == "reversed":
            stored = reversed_rows(tn.index, width // 2)
        else:
            stored = paired_rows(tn.index, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_KERNEL)
def plain_fresh_view(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """``plain_view`` into an output of its own: the pure worklist, whose
    inputs may keep one immutable descriptor each."""
    experts, width, reduction = weight.shape
    out = torch.empty([a.size(0), width], dtype=a.dtype, device=a.device)
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        stored = paired_rows(tn.index, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_KERNEL)
def plain_fresh(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """``plain`` into an output of its own: the pure worklist. Rows past a
    group's live ones are not written."""
    experts, width, reduction = weight.shape
    out = torch.empty([a.size(0), width], dtype=a.dtype, device=a.device)
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_KERNEL)
def gated(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """The worklist of ``plain`` storing the gate of its paired columns:
    column ``8 j + i`` of ``out`` [R, N // 2] is the gate of the rounded
    columns ``16 j + i`` and ``16 j + 8 + i`` of the product."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols],
            _gate(x, y, activation).to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def gated_fresh(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``gated`` into an output of its own, which a one-CTA worklist
    needs."""
    experts, width, reduction = weight.shape
    out = torch.empty([a.size(0), width // 2], dtype=a.dtype, device=a.device)
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols],
            _gate(x, y, activation).to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def gated_fresh_window(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    field: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``gated_fresh`` whose output is a flat buffer of its own: rows of
    ``width // 2`` elements from element ``(field[0] // 16) * 8`` on.  One
    store into a tensor the kernel allocates, as ``gated_fresh`` has, and
    that store a window."""
    experts, width, reduction = weight.shape
    buffer = torch.empty([2 * a.size(0) * width], dtype=a.dtype, device=a.device)
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        base = (field[0] // 16) * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            buffer,
            [base + row[:, None] * (width // 2) + cols],
            _gate(x, y, activation).to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return buffer


@helion.kernel(**_KERNEL)
def gated_selected(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    first: torch.Tensor,
    second: torch.Tensor,
    flag: bool,
) -> torch.Tensor:
    """``gated`` into ``first`` or ``second``, as a host ``if`` selects: the
    kernel is traced with one tensor for both, which has sizes and strides
    of its own."""
    if flag:
        out = first
    else:
        out = second
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def gated_view(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``gated`` on a weight read as stored: column ``c`` of ``out``
    [R, N // 2] is the gate of the rounded products with stored rows ``c``
    and ``N // 2 + c`` (``paired_rows`` puts them 8 columns apart in a
    tile)."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        stored = paired_rows(tn.index, width // 2)
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, stored, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols],
            gate(x, y, activation).to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def pointwise(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The worklist of ``plain`` storing an activation of every element."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = torch.tanh(acc) * 0.5
        hl.store(out, [row, tn], value.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(**_KERNEL)
def pointwise_beside(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    kept: torch.Tensor,
) -> torch.Tensor:
    """``pointwise`` with a print of the tile's columns of ``kept`` [N]
    beside its store."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = torch.tanh(acc) * 0.5
        hl.store(out, [row, tn], value.to(out.dtype), extra_mask=active[:, None])
        hl.device_print("column ", kept[tn])
    return out


@helion.kernel(**_KERNEL)
def departing(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    form: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``gated`` storing a value no lane of a worklist computes: ``form``
    names it.  ``tile_begin`` adds the column tile's origin to the integer
    part of every gate (integer arithmetic takes an integer that is uniform
    over a tile as an operand), ``tile_end`` and ``tile_id`` the tile's end
    and its number, ``instruction_of_columns`` divides the gate by the
    columns of its tile in one instruction over single lanes, ``loaded``
    multiplies the gate by the element it
    overwrites, which the lanes would have to load, and ``joined`` stores
    the gate and its negative side by side in ``out`` [R, N], which of the
    two an output is depending on its column.  Three forms store the gate
    itself at columns the planner does not take for the tile's: written from
    the tile's end (``columns_end``) or its number (``columns_id``), which
    name the same columns on whole tiles, and in 8-bit integers
    (``columns_narrow``), which wrap past column 127."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        gated_value = gate(x, y, "swiglu")
        if form in ("tile_begin", "tile_end", "tile_id"):
            cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
            if form == "tile_begin":
                shifted = gated_value.to(torch.int32) + tn.begin
            elif form == "tile_end":
                shifted = gated_value.to(torch.int32) + tn.end
            else:
                shifted = gated_value.to(torch.int32) + tn.id
            hl.store(
                out,
                [row[:, None], cols],
                shifted.to(out.dtype),
                extra_mask=active[:, None],
            )
        elif form in ("columns_end", "columns_id", "columns_narrow"):
            half = tn.block_size // 2
            if form == "columns_end":
                cols = tn.end // 2 - half + hl.arange(half)
            elif form == "columns_id":
                cols = tn.id * half + hl.arange(half)
            else:
                cols = tn.begin // 2 + hl.arange(half, dtype=torch.int8)
            hl.store(
                out,
                [row[:, None], cols],
                gated_value.to(out.dtype),
                extra_mask=active[:, None],
            )
        elif form == "instruction_of_columns":
            # ``_quartered`` with the columns of the tile for its divisor.
            cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
            divided = hl.inline_asm_elementwise(
                "div.rn.f32 $0, $1, $2;",
                "=f,f,f",
                [
                    gated_value,
                    hl.arange(tn.block_size // 2).float().expand_as(gated_value),
                ],
                torch.float32,
                True,
                1,
            )
            hl.store(
                out,
                [row[:, None], cols],
                divided.to(out.dtype),
                extra_mask=active[:, None],
            )
        elif form == "loaded":
            cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
            kept = hl.load(out, [row[:, None], cols], extra_mask=active[:, None])
            hl.store(
                out,
                [row[:, None], cols],
                (gated_value * kept.float()).to(out.dtype),
                extra_mask=active[:, None],
            )
        else:
            pair = hl.join(gated_value, -gated_value)
            pair = pair.reshape(tm.block_size, tn.block_size)
            cols = tn.begin + hl.arange(tn.block_size)
            hl.store(
                out,
                [row[:, None], cols],
                pair.to(out.dtype),
                extra_mask=active[:, None],
            )
    return out


@helion.kernel(**_KERNEL)
def gated_beside(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    kept: torch.Tensor,
    other: torch.Tensor,
    beside: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``gated`` (SwiGLU) with a statement of the kernel's own, which reads
    no node of the gate: ``beside`` names it.  It stands beside the gate in
    the tile's body, on the int32 vectors ``kept`` and ``other`` [N], and
    has an effect, except ``"pure_assembly"`` (an instruction declared pure,
    whose result nothing reads) and ``"random"`` (numbers nothing reads,
    which leave no statement in the kernel's graph)."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
        if beside == "store":
            kept[tn] = other[tn]
        elif beside == "print":
            hl.device_print("column ", kept[tn])
        elif beside == "prefetch":
            hl.prefetch(kept, [tn])
        elif beside == "atomic":
            hl.atomic_add(kept, [tn], other[tn])
        elif beside == "assert":
            torch._assert_async(torch.all(kept[tn] >= 0))
        elif beside == "random":
            torch.rand_like(other[tn], dtype=torch.float32)
        elif beside in ("assembly", "pure_assembly"):
            hl.inline_asm_elementwise(
                "mov.b32 $0, $1;",
                "=r,r",
                [kept[tn]],
                torch.int32,
                beside == "pure_assembly",
                1,
            )
    return out


@helion.kernel(**_KERNEL)
def far_pairs(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The gate of ``gated`` over the two halves of each 128-column tile:
    operands 64 columns apart, which no lane of the epilogue holds together.
    (Its panels are split as ``gated``'s are, so no other lowering compiles
    it either.)"""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        panels = acc.reshape(tm.block_size, 2, tn.block_size // 16, 8)
        x, y = hl.split(panels.permute(0, 2, 3, 1))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def near_pairs(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The gate of ``gated`` over panels of four columns: operands four
    columns apart, which a lane of the M,N orientation holds together and
    no lane of N,M does (its registers are columns eight apart)."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        panels = acc.reshape(tm.block_size, tn.block_size // 8, 2, 4)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def near_pairs_padded(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``near_pairs`` into a destination with eight columns of padding
    behind every 112 it stores: a column's place repeats every 224 source
    columns, so of an M,N worklist's column tiles that width alone holds
    the program."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        panels = acc.reshape(tm.block_size, tn.block_size // 8, 2, 4)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols + 8 * (cols // 112)],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def near_pairs_window(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, field: torch.Tensor
) -> torch.Tensor:
    """``near_pairs`` into a flat buffer of its own: rows of ``width // 2``
    elements from element ``(field[0] // 16) * 8`` on.  A program that only
    an M,N lane holds and that keeps the source's first row of every group
    in shared memory, as every program does that stores into such rows."""
    experts, width, reduction = weight.shape
    buffer = torch.empty([2 * a.size(0) * width], dtype=a.dtype, device=a.device)
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        base = (field[0] // 16) * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        panels = acc.reshape(tm.block_size, tn.block_size // 8, 2, 4)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            buffer,
            [base + row[:, None] * (width // 2) + cols],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return buffer


@helion.kernel(**_KERNEL)
def shared_pairs(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``near_pairs`` over one weight [K, N] that every group shares: the
    worklist's heuristic seeds weights of rank 3, a matrix a group."""
    reduction, width = weight.shape
    experts = offsets.size(0) - 1
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[tk, tn])
        panels = acc.reshape(tm.block_size, tn.block_size // 8, 2, 4)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            out,
            [row[:, None], cols],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def gated_saved(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    saved: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
    form: Annotated[str, hl.constexpr] = "idiom",
) -> torch.Tensor:
    """``gated`` with two more stores: the rounded product it gates, its
    gate columns ``16 j + i`` at columns ``8 j + i`` of ``saved`` [R, N] and
    its up columns ``16 j + 8 + i`` at columns ``N // 2 + 8 j + i``
    (``form`` ``same_columns``: at the gate columns' own)."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        up_cols = cols if form == "same_columns" else cols + width // 2
        hl.store(saved, [row[:, None], cols], x, extra_mask=active[:, None])
        hl.store(saved, [row[:, None], up_cols], y, extra_mask=active[:, None])
        hl.store(
            out,
            [row[:, None], cols],
            gate(x.float(), y.float(), activation).to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def gated_saved_fresh(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
) -> tuple[torch.Tensor, torch.Tensor]:
    """``gated_saved`` with both destinations allocated by the kernel: every
    store of the program goes to storage no tile reads, so a group's tiles
    may be walked in any order (a panel of column tiles), on stored weights
    and on the transposed view of stored ones."""
    experts, width, reduction = weight.shape
    out = torch.empty([a.size(0), width // 2], dtype=a.dtype, device=a.device)
    saved = torch.empty([a.size(0), width], dtype=a.dtype, device=a.device)
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(saved, [row[:, None], cols], x, extra_mask=active[:, None])
        hl.store(
            saved, [row[:, None], cols + width // 2], y, extra_mask=active[:, None]
        )
        hl.store(
            out,
            [row[:, None], cols],
            gate(x.float(), y.float(), activation).to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out, saved


@helion.kernel(**_KERNEL)
def gated_saved_window(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    buffer: torch.Tensor,
    field: torch.Tensor,
    activation: Annotated[str, hl.constexpr],
    form: Annotated[str, hl.constexpr] = "idiom",
) -> torch.Tensor:
    """``gated_saved`` whose saved product goes to rows of the flat
    ``buffer``: rows of N elements from element ``(field[0] // 16) * 8`` on,
    whole 16-byte units of a byte position that another kernel chose.
    ``form`` selects the idiom, one departure from it, another unit of its
    position (``wide_unit``: eight elements for four of the field), or
    another order of its stores: ``window_first`` stores the saved product
    ahead of the gate and ``window_only`` stores nothing else.  ``band`` is
    ``window_only`` with rows of 16 more elements than the product has
    columns, whose elements lie from the ninth of a row on."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        base = (field[0] // 16) * 8
        if form == "unscaled":
            base = field[0] + 8
        if form == "wide_unit":
            base = (field[0] // 4) * 8
        if form == "negative_divisor":
            base = (field[0] // -16) * 8
        if form == "no_unit":
            base = (field[0] // 16) * 0
        pitch = width + 16 if form == "band" else width
        up_base = (field[1] // 16) * 8 if form == "elsewhere" else base
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        x_cols, y_cols = cols, cols + width // 2
        if form == "band":
            x_cols, y_cols = cols + 8, cols + (8 + width // 2)
        if form not in ("window_first", "window_only", "band"):
            hl.store(
                out,
                [row[:, None], cols],
                gate(x.float(), y.float(), activation).to(torch.bfloat16),
                extra_mask=active[:, None],
            )
        hl.store(
            buffer,
            [base + row[:, None] * pitch + x_cols],
            x,
            extra_mask=active[:, None],
        )
        hl.store(
            buffer,
            [up_base + row[:, None] * pitch + y_cols],
            y,
            extra_mask=active[:, None],
        )
        if form == "window_first":
            hl.store(
                out,
                [row[:, None], cols],
                gate(x.float(), y.float(), activation).to(torch.bfloat16),
                extra_mask=active[:, None],
            )
    return out


@helion.kernel(**_KERNEL)
def saved_window_named(
    a: torch.Tensor,
    tcgen05_program_round: torch.Tensor,
    tcgen05_program_subtile: torch.Tensor,
    tcgen05_program_position: torch.Tensor,
    tcgen05_program_index: torch.Tensor,
) -> torch.Tensor:
    """The two stores of ``gated_saved_window``'s saved product alone, with
    its tensors under the names that the lanes' code gives its own variables
    unless it asks the kernel for its names: the buffer and the field under
    those of a window's position and of the index of an element, the weights
    and the offsets under those of the rounds and the subtiles a walk loops
    over."""
    experts, width, reduction = tcgen05_program_round.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = tcgen05_program_subtile[expert]
        size = tcgen05_program_subtile[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        base = (tcgen05_program_index[0] // 16) * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, tcgen05_program_round[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            tcgen05_program_position,
            [base + row[:, None] * width + cols],
            x,
            extra_mask=active[:, None],
        )
        hl.store(
            tcgen05_program_position,
            [base + row[:, None] * width + (cols + width // 2)],
            y,
            extra_mask=active[:, None],
        )
    return tcgen05_program_position


@helion.kernel(**_KERNEL)
def window_selected(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    buffer: torch.Tensor,
    other_buffer: torch.Tensor,
    field: torch.Tensor,
    other_field: torch.Tensor,
    flag: bool,
) -> torch.Tensor:
    """The gate in rows of a flat buffer, N // 2 elements each, from
    element ``(field[0] // 16) * 8`` on (``gated_saved_window``'s place),
    with the buffer and the field that a host ``if`` selects."""
    if flag:
        into = buffer
        position = field
    else:
        into = other_buffer
        position = other_field
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        base = (position[0] // 16) * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            into,
            [base + row[:, None] * (width // 2) + cols],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return into


@helion.kernel(**_KERNEL)
def gated_product(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    out: torch.Tensor,
    saved: torch.Tensor,
    spelling: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """``gated`` (SwiGLU) with a store of the rounded product it gates at
    the tile's own columns of ``saved`` [R, N].  ``spelling`` names the one
    subscript written with the tile's index tensor (``x[rows[:, None],
    tile.index]``) where the others name the tile (``x[rows, tile]``):
    ``"saved"`` the columns of that store, ``"load"`` and ``"weight"`` an
    operand of the contraction; ``"tile"`` writes none so."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        start = offsets[expert]
        size = offsets[expert + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            if spelling == "load":
                x = hl.load(a, [row[:, None], tk.index], extra_mask=active[:, None])
            else:
                x = hl.load(a, [row, tk], extra_mask=active[:, None])
            if spelling == "weight":
                w = weight[expert, tn.index[:, None], tk.index]
            else:
                w = weight[expert, tn, tk]
            acc = torch.addmm(acc, x, w.T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2).float()
        y = y.reshape(tm.block_size, tn.block_size // 2).float()
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        if spelling == "saved":
            hl.store(saved, [row[:, None], tn.index], value, extra_mask=active[:, None])
        else:
            hl.store(saved, [row, tn], value, extra_mask=active[:, None])
        hl.store(
            out,
            [row[:, None], cols],
            gate(x, y, "swiglu").to(torch.bfloat16),
            extra_mask=active[:, None],
        )
    return out


@helion.kernel(**_KERNEL)
def window_layouts(
    a: torch.Tensor,
    weight: torch.Tensor,
    layout: torch.Tensor,
    buffer: torch.Tensor,
    field: torch.Tensor,
    form: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """The two stores of ``gated_saved_window``'s saved product alone, the
    rows of a group written in another form of the ``layout``.
    ``clamped_start``: the groups' offsets, a group's start clamped at row 0
    and its size less the rows that clamp takes away, as a source writes it
    whose layout may start ahead of its operand.  ``split_sizes``: the sizes
    of four groups, a group starting behind the rows of those ahead of it."""
    experts, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([experts, a.size(0), width], block_size=[1, bm, bn]):
        expert = group.index.sum()
        if form == "clamped_start":
            first = layout[expert]
            start = torch.clamp_min(first, 0)
            size = torch.clamp_min(
                torch.clamp_min(layout[expert + 1] - first, 0)
                + torch.clamp_max(first, 0),
                0,
            )
        else:
            start = (
                torch.where(expert > 0, layout[0], 0)
                + torch.where(expert > 1, layout[1], 0)
                + torch.where(expert > 2, layout[2], 0)
            )
            size = layout[expert]
        row = start + tm.index
        active = tm.index < size
        base = (field[0] // 16) * 8
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[expert, tn, tk].T)
        value = acc.to(torch.bfloat16)
        panels = value.reshape(tm.block_size, tn.block_size // 16, 2, 8)
        x, y = hl.split(panels.permute(0, 1, 3, 2))
        x = x.reshape(tm.block_size, tn.block_size // 2)
        y = y.reshape(tm.block_size, tn.block_size // 2)
        cols = tn.begin // 2 + hl.arange(tn.block_size // 2)
        hl.store(
            buffer,
            [base + row[:, None] * width + cols],
            x,
            extra_mask=active[:, None],
        )
        hl.store(
            buffer,
            [base + row[:, None] * width + (cols + width // 2)],
            y,
            extra_mask=active[:, None],
        )
    return buffer
