"""Spell out the loops of the 16-bit atomics, which ptxas gets wrong.

Role: one of the last AST passes over the kernel.  The GPU has atomics of 32-bit words
and of packed pairs of 16-bit floats, but none of one 16-bit element.  Of the PTX

    atom.global.add.noftz.bf16 %rs3, [%rd21], %rs2;

ptxas makes a loop that compares and swaps the word around the element, and can get
the code behind that loop wrong.  In

    for rows in hl.tile(x.size(0)):
        total = hl.zeros([rows, 63])
        for picked in hl.tile(x.size(1)):
            v = x[rows, picked, :].to(torch.float32)
            y[rows, picked, :] = v.sum(-1)[:, :, None] - v
            hl.atomic_add(out, [ids[rows], picked, :], v.to(torch.bfloat16))
            total = total + v.sum(1)

the loop over the 63 columns has two of these in a trip.  Only behind the first one do
the threads of a warp wait for each other (``BSYNC``), but they count the columns in
one register for the whole warp::

    BSSY B0, ...  ATOMG.CAS ...  @P1 BRA ...  BSYNC B0      # the first
                  ATOMG.CAS ...  @P1 BRA ...                # the second
    UIADD3 UR4, UR4, 0x2                                    # the count of the columns

The threads part in such a loop where two of them change one word.  Each group that
leaves the second loop on its own counts once more: the kernel skips columns, or it
runs past the last one into memory that is not its own.

This pass names one of Helion's helpers for such an atomic::

    cute.arch.atomic_add((out.iterator + ...).llvm_ptr, val=v, sem="relaxed")
    _cute_atomic_add_bf16((out.iterator + ...).llvm_ptr, val=v, sem="relaxed")

The helper has the same loop, but spelled out in the PTX (``atomic_helpers.py``).  Behind
that one ptxas lets the threads wait.

One add of the pair that holds the element needs no loop, and is faster::

    atom.global.add.noftz.bf16x2 %r3, [%rd21], %r2;

But it also adds to the other element.  Even -0.0, which leaves each number as it is,
makes 0x7fff of every NaN there, and ``hl.atomic_cas`` can tell one NaN from another.

PTX has adds of bf16 from sm_90 on.  Below, the kernel keeps its atomic, and ptxas
refuses it.
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

from ._ast_pass_utils import call_path_str

if TYPE_CHECKING:
    from collections.abc import Mapping

HALF_ADD_HELPERS = {
    torch.float16: "_cute_atomic_add_f16",
    torch.bfloat16: "_cute_atomic_add_bf16",
}
HALF_CAS_HELPER = "_cute_atomic_cas_b16"
# The generated module's import of each helper.
HELPER_IMPORTS = {
    name: (
        "from helion._compiler.cute.atomic_helpers import "
        f"{name.removeprefix('_cute_')} as {name}"
    )
    for name in (*HALF_ADD_HELPERS.values(), HALF_CAS_HELPER)
}
_BF16_ADD_MIN_CAPABILITY = (9, 0)


def _target(pointer: ast.expr) -> str | None:
    """``out`` of ``(out.iterator + ...).llvm_ptr``, whatever the offset reads."""
    if isinstance(pointer, ast.Attribute) and pointer.attr == "llvm_ptr":
        pointer = pointer.value
    while isinstance(pointer, ast.BinOp):
        pointer = pointer.left
    if (
        isinstance(pointer, ast.Attribute)
        and pointer.attr == "iterator"
        and isinstance(pointer.value, ast.Name)
    ):
        return pointer.value.id
    return None


def lower_half_atomics(
    body: list[ast.stmt],
    tensors: Mapping[str, torch.Tensor],
    capability: tuple[int, int] | None,
) -> None:
    """Rename the atomics of 16-bit elements in ``body``, whose tensor parameters are
    ``tensors``, for a GPU of ``capability``."""
    halves = {name: t.dtype for name, t in tensors.items() if t.dtype.itemsize == 2}
    adds = dict(HALF_ADD_HELPERS)
    if capability is None or capability < _BF16_ADD_MIN_CAPABILITY:
        del adds[torch.bfloat16]
    for statement in body if halves else ():
        for call in ast.walk(statement):
            if not isinstance(call, ast.Call) or not call.args:
                continue
            dtype = halves.get(_target(call.args[0]) or "")
            path = call_path_str(call.func)
            if path == "cute.arch.atomic_add" and dtype in adds:
                helper, names = adds[dtype], ["val"]
            elif path == "cute.arch.atomic_cas" and dtype is not None:
                helper, names = HALF_CAS_HELPER, ["cmp", "val"]
            else:
                continue
            call.func = ast.copy_location(ast.Name(helper, ast.Load()), call.func)
            # The DSL's names of the operands depend on its version.
            operands = [k for k in call.keywords if k.arg not in ("sem", "scope")]
            for operand, name in zip(operands, names, strict=False):
                operand.arg = name
