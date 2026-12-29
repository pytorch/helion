"""Which elements of each ``matmul2d`` cooperative tensor a lane holds.

MPP's register operands (``mpp_registers``) run a matmul on
``mpp::tensor_ops::matmul2d`` at ``execution_simdgroup`` scope with each
computed operand a cooperative tensor every lane fills in registers,
element by element.  Which elements a lane holds is implementation defined
("the layout of cooperative_tensor depends on operation, data type, number
of threads in opscope", MPPTensorOpsMatMul2d.h): an M4 lays each operand
out as the 8x8 blocks of ``simdgroup_matrix``, two adjacent elements of
each per lane, while the M5's neural accelerators use another layout
(MLX's M5 GEMM fragments, rows ``{fm, fm + 8}`` by columns ``fn .. fn + 3``
per lane).

Helion writes a kernel's MSL on the GPU that runs it, so the first kernel
that needs a layout reads it there (:func:`probe`): a tiny kernel writes
``get_multidimensional_index`` of every element of every lane, once per
process for each op (descriptor, element types and which inputs are
device tensors).  Where no GPU runs the kernel (codegen bound on CPU
tensors), the M4's layout stands in (:func:`blocked_layout`), so the
generated code is deterministic there.

Each operand's coordinates are split into a per-lane base and a
per-element offset where that is exact (:func:`factor`): an element's
position is then its lane's base, a name the fold (``affine_fold``) knows
the range and the multiple of, plus a constant, and its index arithmetic
folds as a fragment element's does over ``_fm`` and ``_fn``.  A base that
is a sum of the lane index's bits is computed from them; another is read
from a table.  An operand that doesn't factor reads each element's
coordinates from ``get_multidimensional_index`` at run time: correct, but
its index arithmetic can't fold.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import math
import platform
import re
from typing import TYPE_CHECKING

import torch
from torch._subclasses.fake_tensor import unset_fake_temporarily

from ._constants import SIMD_WIDTH
from .affine_fold import Fact
from .mpp_support import mpp_preamble

if TYPE_CHECKING:
    from collections.abc import Sequence

#: The three cooperative tensors of an op, in ``get_*_cooperative_tensor``
#: order.  Each element's position is ``(row, col)`` in the op's
#: coordinates: the left input's ``(m, k)``, the right input's ``(k, n)`` and
#: the destination's ``(m, n)``.
OPERANDS = ("left", "right", "dest")


@dataclasses.dataclass(frozen=True)
class Atom:
    """One ``matmul2d`` op at SIMD-group scope: its M x N x K, the MSL
    element types of its left and right inputs and its destination, and,
    for each input, whether it is a device tensor (a view the op reads)
    rather than a cooperative tensor, and the descriptor's transpose flag.
    A cooperative input is filled element by element, so its flag decides
    only the order of ``get_multidimensional_index``'s coordinates
    (innermost dimension first) and the layout the implementation picks:
    the left input is M x K and the right N x K (transposed), as the
    hand-written quantized matmuls give them; a device input's flag is its
    view's."""

    m: int
    n: int
    k: int
    left: str
    right: str
    dest: str
    left_device: bool = False
    right_device: bool = False
    transpose_left: bool = False
    transpose_right: bool = True

    def descriptor(self) -> str:
        """The op's ``matmul2d_descriptor``: multiply-accumulate, without
        relaxed precision."""
        flags = ", ".join(
            str(f).lower() for f in (self.transpose_left, self.transpose_right, False)
        )
        return (
            f"matmul2d_descriptor({self.m}, {self.n}, {self.k}, {flags}, "
            "matmul2d_descriptor::mode::multiply_accumulate)"
        )

    def op_type(self) -> str:
        return f"matmul2d<{self.descriptor()}, execution_simdgroup>"

    def device_tensor(self, operand: str) -> str:
        """The MSL type of a device input, as the destination's type names
        it: its element type over static extents, the innermost first."""
        if operand == "left":
            dtype = self.left
            extents = (self.m, self.k) if self.transpose_left else (self.k, self.m)
        else:
            dtype = self.right
            extents = (self.k, self.n) if self.transpose_right else (self.n, self.k)
        return (
            f"tensor<device {dtype}, extents<int32_t, {extents[0]}, {extents[1]}>, "
            "tensor_inline>"
        )

    def tensor(self, op: str, operand: str) -> str:
        """The expression that makes ``operand``'s cooperative tensor of the
        op object ``op``."""
        types = f"{self.left}, {self.right}, {self.dest}"
        if operand != "dest":
            return f"{op}.get_{operand}_input_cooperative_tensor<{types}>()"
        inputs = [
            self.device_tensor(side)
            if device
            else (
                f"metal::remove_addrspace_t<decltype({op}.get_{side}_input_"
                f"cooperative_tensor<{types}>())>"
            )
            for side, device in (
                ("left", self.left_device),
                ("right", self.right_device),
            )
        ]
        return (
            f"{op}.get_destination_cooperative_tensor<{inputs[0]}, {inputs[1]}, "
            f"{self.dest}>()"
        )


#: An operand's elements: ``coords[lane][element] = (row, col)``.
Coords = tuple[tuple[tuple[int, int], ...], ...]


@dataclasses.dataclass(frozen=True)
class Layout:
    """The elements each lane holds of an atom's three cooperative tensors,
    by operand (:data:`OPERANDS`)."""

    left: Coords
    right: Coords
    dest: Coords

    def of(self, operand: str) -> Coords:
        return getattr(self, operand)


def blocked_layout(atom: Atom) -> Layout:
    """The layout of an M4 (Apple GPU family 9), as probed: every operand,
    ``rows x cols``, is a grid of 8x8 ``simdgroup_matrix`` blocks in
    row-major order, and lane ``l`` holds elements ``(fm, fn)`` and ``(fm,
    fn + 1)`` of each, ``fm = ((l / 4) & 4) + ((l / 2) % 4)`` and ``fn = ((l
    / 4) & 2) * 2 + (l % 2) * 2``."""

    def operand(rows: int, cols: int) -> Coords:
        lanes = []
        for lane in range(SIMD_WIDTH):
            fm = ((lane // 4) & 4) + ((lane // 2) % 4)
            fn = ((lane // 4) & 2) * 2 + (lane % 2) * 2
            lanes.append(
                tuple(
                    (8 * r + fm, 8 * c + fn + j)
                    for r in range(rows // 8)
                    for c in range(cols // 8)
                    for j in range(2)
                )
            )
        return tuple(lanes)

    def device(present: bool, coords: Coords) -> Coords:
        return coords if present else tuple(() for _ in range(SIMD_WIDTH))

    return Layout(
        device(not atom.left_device, operand(atom.m, atom.k)),
        device(not atom.right_device, operand(atom.k, atom.n)),
        operand(atom.m, atom.n),
    )


_PROBE = r"""
#include <metal_stdlib>
using namespace metal;
{preamble}
template <typename T>
void _helion_coop_write(thread T& t, device int* o, ushort slots) {{
    o[0] = t.get_capacity();
    for (ushort i = 0; i < slots; i++) {{
        int a0 = -1, a1 = -1;
        if (i < t.get_capacity() && t.is_valid_element(i)) {{
            auto x = t.get_multidimensional_index(i); a0 = x[0]; a1 = x[1];
        }}
        o[1 + 2 * i] = a0; o[2 + 2 * i] = a1;
    }}
}}
kernel void _helion_coop_layout(
    device int* out [[buffer(0)]],
    uint lane [[thread_index_in_simdgroup]]
) {{
    constexpr auto desc = {descriptor};
    matmul2d<desc, execution_simdgroup> op;
    device int* o = out + lane * {stride};
{writes}
}}
"""


def op_position(atom: Atom, operand: str, index: tuple[int, int]) -> tuple[int, int]:
    """An element's ``(row, col)`` from ``get_multidimensional_index``, which
    lists the operand's innermost dimension first: an untransposed left
    input's K (M x K), a transposed right input's K (N x K) and the
    destination's N."""
    i0, i1 = index
    if operand == "left":
        return (i0, i1) if atom.transpose_left else (i1, i0)
    if operand == "right":
        return (i0, i1) if atom.transpose_right else (i1, i0)
    return (i1, i0)


#: The coordinates of an element that isn't valid on its lane.
INVALID = (-1, -1)


@functools.cache
def probe(atom: Atom) -> Layout:
    """The layout of ``atom`` on this process's Metal GPU, read by running
    a kernel that writes it; an element that isn't valid on its lane is at
    :data:`INVALID` (its operand then doesn't factor).  A device input has
    no elements: its coordinates are empty."""
    slots = max(atom.m * atom.k, atom.k * atom.n, atom.m * atom.n) // SIMD_WIDTH * 2
    block = 1 + 2 * slots
    stride = 3 * block
    op = "op"
    writes = []
    for o, operand in enumerate(OPERANDS):
        if (atom.left_device, atom.right_device, False)[o]:
            continue
        writes += [
            f"    auto t{o} = {atom.tensor(op, operand)};",
            f"    _helion_coop_write(t{o}, o + {o * block}, {slots});",
        ]
    source = _PROBE.format(
        preamble="\n".join(mpp_preamble()),
        descriptor=atom.descriptor(),
        stride=stride,
        writes="\n".join(writes),
    )
    # Codegen may ask under its fake tensor mode; the probe runs for real.
    with unset_fake_temporarily():
        lib = torch.mps.compile_shader(source)  # type: ignore[attr-defined]
        out = torch.full((SIMD_WIDTH * stride,), -1, dtype=torch.int32, device="mps")
        lib._helion_coop_layout(out, threads=SIMD_WIDTH, group_size=SIMD_WIDTH)
        rows = out.cpu().view(SIMD_WIDTH, stride).tolist()
    operands: list[Coords] = []
    for o, operand in enumerate(OPERANDS):
        lanes = []
        for row in rows:
            base = o * block
            capacity = max(row[base], 0)
            # Every lane holds as many elements (capacity is the tensor's
            # storage, one per lane).
            assert capacity <= slots and capacity == max(rows[0][base], 0), (
                atom,
                operand,
            )
            index = [
                (row[base + 1 + 2 * i], row[base + 2 + 2 * i]) for i in range(capacity)
            ]
            lanes.append(
                tuple(
                    INVALID if p[0] < 0 else op_position(atom, operand, p)
                    for p in index
                )
            )
        operands.append(tuple(lanes))
    return Layout(*operands)


@dataclasses.dataclass(frozen=True)
class DestinationOp:
    """A ``matmul2d`` op on device or threadgroup tensors at the scope of a
    threadgroup's SIMD groups (``mpp_matmul``'s cooperative op): its M x N
    x K, transpose flags, the MSL types of its left and right tensors, as
    its destination's type names them, its accumulator's element type and
    its ``matmul2d_descriptor::mode``, which every probe of its layouts
    builds the op in."""

    m: int
    n: int
    k: int
    transpose_left: bool
    transpose_right: bool
    left: str
    right: str
    acc: str
    mode: str = "multiply_accumulate"

    @staticmethod
    def of_acc(
        tile: tuple[int, int, int],
        dtypes: tuple[str, str, str],
        transposed: tuple[bool, bool],
        staged: tuple[bool, bool],
        mode: str = "multiply_accumulate",
    ) -> DestinationOp:
        """The op of an ``_helion_mpp_acc`` marker (``mpp_matmul``): its M x N
        x K, its operands' and accumulator's element types, transpose flags
        and whether each operand is a staged (threadgroup) tile rather than a
        device view, its tensors typed as ``msl_ast_walker`` declares them."""
        m, n, k = tile
        lhs_t, rhs_t = transposed
        lhs_extents = f"{m}, {k}" if lhs_t else f"{k}, {m}"
        rhs_extents = f"{k}, {n}" if rhs_t else f"{n}, {k}"
        spaces = ["threadgroup" if s else "device" for s in staged]
        lhs = (
            f"tensor<{spaces[0]} {dtypes[0]}, extents<int32_t, {lhs_extents}>, "
            "tensor_inline>"
        )
        rhs = (
            f"tensor<{spaces[1]} {dtypes[1]}, extents<int32_t, {rhs_extents}>, "
            "tensor_inline>"
        )
        return DestinationOp(m, n, k, lhs_t, rhs_t, lhs, rhs, dtypes[2], mode)


_DEST_PROBE = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void _helion_dest_layout(
    device int* out [[buffer(0)]],
    uint t [[thread_index_in_threadgroup]]
) {{
    constexpr auto desc = matmul2d_descriptor({m}, {n}, {k}, {tl}, {tr}, false,
        matmul2d_descriptor::mode::{mode});
    matmul2d<desc, execution_simdgroups<{simdgroups}>> op;
    auto a = op.get_destination_cooperative_tensor<{left}, {right}, {acc}>();
    auto b = op.get_destination_cooperative_tensor<{left}, {right}, {dest}>();
    int same = a.get_capacity() == b.get_capacity();
    for (ushort i = 0; same && i < a.get_capacity(); i++) {{
        bool va = a.is_valid_element(i);
        same = va == b.is_valid_element(i);
        if (same && va) {{
            auto x = a.get_multidimensional_index(i);
            auto y = b.get_multidimensional_index(i);
            same = x[0] == y[0] && x[1] == y[1];
        }}
    }}
    out[t] = same;
}}
"""


def macos_major() -> int:
    """This process's macOS major version, 0 off macOS.  Read from the
    platform, not ``torch.backends.mps.is_macos_or_newer``, which answers
    false for versions its build doesn't know (27 for torch 2.16)."""
    release = platform.mac_ver()[0]
    return int(release.split(".")[0]) if release else 0


def mpp_4bit_formats(on_gpu: bool) -> bool:
    """Whether the Metal compiler that builds the kernel has MPP's
    ``int4b_format`` and ``uint4b_format`` (``mpp_matmul._nibble_view``):
    macOS 27's does (MPP's headers gate them on
    ``__TENSOR_OPS_SUPPORT_DEPLOYMENT_TARGET_27_0``), macOS 26's, CI's M2
    job's, doesn't, and the codes stay a computed operand there.  Where no
    GPU runs the kernel (codegen bound on CPU tensors), they are taken to
    exist, so the generated code is deterministic there."""
    return not on_gpu or macos_major() >= 27


_INT_BITS_PROBE = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void _helion_int_bits(
    device int* out [[buffer(0)]],
    uint t [[thread_index_in_threadgroup]]
) {{
    constexpr auto desc = matmul2d_descriptor(32, 32, 64, false, true, false,
        matmul2d_descriptor::mode::{mode});
    matmul2d<desc, execution_simdgroups<{simdgroups}>> op;
    auto d = op.get_destination_cooperative_tensor<
        tensor<device int8_t, extents<int32_t, 64, 32>, tensor_inline>,
        tensor<device {right}, extents<int32_t, 64, 32>, tensor_inline>, int>();
    int same = 1;
    for (ushort i = 0; i < d.get_capacity(); i++) {{
        if (d.is_valid_element(i)) {{
            float f = (0.1f + float(t * 64u + i) * 0x1p-10f) * (i % 2 ? -1.0f : 1.0f);
            d[i] = as_type<int>(f);
        }}
    }}
    // A loop-carried update, as a fold's element loop makes after each op.
    // Its products are exact, so a fused and an unfused evaluation agree.
    for (ushort step = 0; step < 3; step++) {{
        for (ushort i = 0; i < d.get_capacity(); i++) {{
            if (d.is_valid_element(i)) {{
                d[i] = as_type<int>(as_type<float>(int(d[i])) * 2.0f - 0.25f);
            }}
        }}
    }}
    for (ushort i = 0; i < d.get_capacity(); i++) {{
        if (d.is_valid_element(i)) {{
            float f = (0.1f + float(t * 64u + i) * 0x1p-10f) * (i % 2 ? -1.0f : 1.0f);
            for (ushort step = 0; step < 3; step++) {{
                f = f * 2.0f - 0.25f;
            }}
            same &= as_type<float>(int(d[i])) == f;
        }}
    }}
    out[t] = same;
}}
"""


def int_destination_keeps_bits(on_gpu: bool) -> bool:
    """Whether the int32 destination cooperative tensors of int8 ops keep
    any 32-bit pattern, such as a float32's bits, through a loop-carried
    update (``mpp_matmul._plan_fold``'s ``bits_of``).  On macOS 26, CI's
    M2 job, a float carry held so came out up to 8e-5 off, where macOS 27
    on an M4 Pro and an M5 keeps it exactly; whether the OS or the M2
    changes the bits is not established, so both macOS 27 and a probe on
    the GPU that runs the kernel are required (:func:`_probe_int_bits`,
    over the ops a fold takes: int8 by int8 on one and four SIMD groups,
    and int8 by 4-bit codes where the formats exist, in either mode a
    fold's op takes: ``multiply_accumulate`` as a register atom,
    ``multiply`` as an op over the launch's SIMD groups,
    ``mpp_matmul._op_mode``).  Where no GPU runs the kernel (codegen bound
    on CPU tensors), the bits are taken to be kept, so the generated code
    is deterministic there."""
    if not on_gpu:
        return True
    if macos_major() < 27:
        return False
    rights = ["int8_t", *(["int4b_format"] if mpp_4bit_formats(True) else [])]
    return all(
        _probe_int_bits(right, simdgroups, mode)
        for right in rights
        for simdgroups in (1, 4)
        for mode in ("multiply_accumulate", "multiply")
    )


@functools.cache
def _probe_int_bits(right: str, simdgroups: int, mode: str) -> bool:
    """:func:`int_destination_keeps_bits` for one op on this process's
    Metal GPU: a kernel writes float32 bits of both signs into the int32
    destination tensor of an int8 by ``right`` op in ``mode`` on
    ``simdgroups`` SIMD groups, updates them three times as float32 and
    reads them back."""
    threads = simdgroups * SIMD_WIDTH
    source = _INT_BITS_PROBE.format(right=right, simdgroups=simdgroups, mode=mode)
    with unset_fake_temporarily():
        lib = torch.mps.compile_shader(source)  # type: ignore[attr-defined]
        out = torch.zeros(threads, dtype=torch.int32, device="mps")
        lib._helion_int_bits(out, threads=threads, group_size=threads)
        return bool(out.all().item())


def same_destination_layout(
    op: DestinationOp, dest: str, simdgroups: int, on_gpu: bool
) -> bool:
    """Whether ``op``'s destination cooperative tensor of element type
    ``dest`` holds every element at the slot its accumulator does, on every
    thread, so that converting slot by slot gives the result in ``dest``
    (``msl_ast_walker._coop_tile_store``).  MPP leaves the layout to the
    implementation ("depends on operation, data type, number of threads in
    opscope", MPPTensorOpsMatMul2d.h), so it is read on the GPU that runs the
    kernel (:func:`_probe_destination`); where none runs it (codegen bound on
    CPU tensors), the slots are taken to agree, as the M5 Max's do for half,
    bfloat and float destinations, so the generated code is deterministic
    there."""
    if dest == op.acc or not on_gpu:
        return True
    return _probe_destination(op, dest, simdgroups)


@functools.cache
def _probe_destination(op: DestinationOp, dest: str, simdgroups: int) -> bool:
    """:func:`same_destination_layout` on this process's Metal GPU, read by a
    kernel that compares the two tensors' slots on each thread."""
    source = _DEST_PROBE.format(
        m=op.m,
        n=op.n,
        k=op.k,
        tl=str(op.transpose_left).lower(),
        tr=str(op.transpose_right).lower(),
        simdgroups=simdgroups,
        left=op.left,
        right=op.right,
        acc=op.acc,
        dest=dest,
        mode=op.mode,
    )
    threads = simdgroups * SIMD_WIDTH
    # Codegen may ask under its fake tensor mode; the probe runs for real.
    with unset_fake_temporarily():
        lib = torch.mps.compile_shader(source)  # type: ignore[attr-defined]
        out = torch.zeros(threads, dtype=torch.int32, device="mps")
        lib._helion_dest_layout(out, threads=threads, group_size=threads)
        return bool(out.all().item())


_TG_PROBE = r"""
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MPPTensorOpsMatMul2d.h>
using namespace metal;
using namespace mpp::tensor_ops;
kernel void _helion_tg_layout(
    device int* out [[buffer(0)]],
    uint t [[thread_index_in_threadgroup]]
) {{
    constexpr auto desc = matmul2d_descriptor({m}, {n}, {k}, {tl}, {tr}, false,
        matmul2d_descriptor::mode::{mode});
    matmul2d<desc, execution_simdgroups<{simdgroups}>> op;
    auto c = op.get_destination_cooperative_tensor<{left}, {right}, {acc}>();
    device int* o = out + t * {stride};
    o[0] = c.get_capacity();
    for (ushort i = 0; i < {slots}; i++) {{
        int a0 = -1, a1 = -1;
        if (i < c.get_capacity() && c.is_valid_element(i)) {{
            auto x = c.get_multidimensional_index(i); a0 = x[0]; a1 = x[1];
        }}
        o[1 + 2 * i] = a0; o[2 + 2 * i] = a1;
    }}
}}
"""


def destination_elements(op: DestinationOp, simdgroups: int, on_gpu: bool) -> Coords:
    """The ``(row, col)`` of each element each thread of the threadgroup
    holds of ``op``'s destination at the scope of its ``simdgroups`` SIMD
    groups, by thread index in the threadgroup: probed on the GPU when
    ``on_gpu`` (:func:`_probe_threadgroup`), else the M5 Max's layout of a
    tile whose rows every SIMD group holds (:func:`_shared_rows_layout`),
    so the generated code is deterministic there; empty where that model
    has no layout for the tile."""
    if on_gpu:
        return _probe_threadgroup(op, simdgroups)
    return _shared_rows_layout(op.m, op.n, simdgroups)


@functools.cache
def _probe_threadgroup(op: DestinationOp, simdgroups: int) -> Coords:
    """:func:`destination_elements` on this process's Metal GPU, read by a
    kernel that writes ``get_multidimensional_index`` of every element of
    every thread; an element that isn't valid on its thread is at
    :data:`INVALID`."""
    threads = simdgroups * SIMD_WIDTH
    slots = max(8, -(-op.m * op.n // threads)) * 2
    stride = 1 + 2 * slots
    source = _TG_PROBE.format(
        m=op.m,
        n=op.n,
        k=op.k,
        tl=str(op.transpose_left).lower(),
        tr=str(op.transpose_right).lower(),
        simdgroups=simdgroups,
        left=op.left,
        right=op.right,
        acc=op.acc,
        mode=op.mode,
        stride=stride,
        slots=slots,
    )
    # Codegen may ask under its fake tensor mode; the probe runs for real.
    with unset_fake_temporarily():
        lib = torch.mps.compile_shader(source)  # type: ignore[attr-defined]
        out = torch.full((threads * stride,), -1, dtype=torch.int32, device="mps")
        lib._helion_tg_layout(out, threads=threads, group_size=threads)
        rows = out.cpu().view(threads, stride).tolist()
    coords = []
    for row in rows:
        capacity = row[0]
        assert 0 <= capacity <= slots, (op, simdgroups, capacity)
        # The multidimensional index lists the column first.
        coords.append(
            tuple(
                INVALID if row[1 + 2 * i] < 0 else (row[2 + 2 * i], row[1 + 2 * i])
                for i in range(capacity)
            )
        )
    return tuple(coords)


def _shared_rows_layout(m: int, n: int, simdgroups: int) -> Coords:
    """The M5 Max's layout of an ``m x n`` destination whose rows every SIMD
    group holds, as it lays out a tile of 16 or 32 rows whose SIMD groups
    each take a multiple of 16 columns, at least as many as the tile's
    rows: SIMD group ``s`` holds the 16-column blocks ``s, s + simdgroups,
    ...``, and in each 16 x 16 block lane ``l`` holds rows ``fm`` and ``fm +
    8``, ``fm = bits 1, 2 and 4 of l``, at the four columns from ``4 * (l &
    1) + 8 * (bit 3 of l)``, in that order within a 16-row block, each
    16-row block's elements before the next's, as on half and bfloat
    operands (on float ones the rows lie so, the elements in another
    order).  Empty for any other tile: the M5 Max splits the rows of a
    taller tile, or one with fewer columns per SIMD group, between its SIMD
    groups."""
    if m not in (16, 32) or n % (16 * simdgroups) or n // simdgroups < m:
        return ()
    coords = []
    for t in range(simdgroups * SIMD_WIDTH):
        s, lane = divmod(t, SIMD_WIDTH)
        fm = (lane >> 1 & 1) + (lane >> 2 & 1) * 2 + (lane >> 4 & 1) * 4
        fn = (lane & 1) * 4 + (lane >> 3 & 1) * 8
        elements = []
        for atom in range(m // 16):
            for block in range(s, n // 16, simdgroups):
                for row in (fm, fm + 8):
                    elements += [
                        (16 * atom + row, 16 * block + fn + j) for j in range(4)
                    ]
        coords.append(tuple(elements))
    return tuple(coords)


@dataclasses.dataclass(frozen=True)
class RowLayout:
    """Where a destination's rows lie over the threadgroup's threads, when
    each thread can keep a value per row it holds in registers
    (``fragment_lines``' lines over an MPP op): thread ``t``, lane ``l`` of
    SIMD group ``s``, holds the rows ``base + offsets[r]`` for its ``rows``
    row slots ``r``, ``base`` the sum of ``lane_weights[b]`` over the bits
    ``b`` set in ``l`` plus ``group_base[s]``.  The lanes holding a row
    differ only in the bits of ``combine``; ``peers`` SIMD groups hold each
    row, SIMD group ``s`` the ``rank[s]``-th of them, and they hold the same
    rows, the others none of them.  ``op_rows`` is the op's M, past every
    row."""

    rows: int
    offsets: tuple[int, ...]
    lane_weights: tuple[int, ...]
    group_base: tuple[int, ...]
    combine: int
    peers: int
    rank: tuple[int, ...]
    op_rows: int

    def row_expr(self, slot: int, lane: str, group: str, group_table: str) -> str:
        """MSL for slot ``slot``'s row on the lane ``lane`` of SIMD group
        ``group``; ``group_table`` names a ``constant`` table of
        ``group_base`` when its entries aren't all 0."""
        terms = [lane_expr(lane, self.lane_weights)]
        if any(self.group_base):
            terms.append(f"{group_table}[{group}]")
        if self.offsets[slot]:
            terms.append(str(self.offsets[slot]))
        return " + ".join(t for t in terms if t != "0") or "0"


@dataclasses.dataclass(frozen=True)
class RowElements:
    """A destination's elements by row slot (:class:`RowLayout`): every
    thread holds ``capacity`` element slots, element ``e`` in row slot
    ``slots[e]`` on every thread, or on none (None)."""

    capacity: int
    slots: tuple[int | None, ...]

    def of_slot(self, slot: int) -> list[int]:
        """The elements in row slot ``slot``."""
        return [e for e, s in enumerate(self.slots) if s == slot]


def row_layout(
    coords: Coords, simdgroups: int, op_rows: int
) -> tuple[RowLayout, RowElements] | None:
    """The rows of a destination whose elements each thread holds at
    ``coords`` (:func:`destination_elements`), or None when its rows don't
    lie as a :class:`RowLayout` describes: every thread holds the same
    element slots, each in one row slot on every thread; a thread's rows
    are its base plus per-slot offsets, the base a sum of lane-bit weights
    plus its SIMD group's; lanes sharing a row differ only in the lane bits
    of weight 0, and SIMD groups sharing a row share all their rows, as
    many of them for every row; and no element is on two threads."""
    threads = simdgroups * SIMD_WIDTH
    if len(coords) != threads or not coords[0]:
        return None
    capacity = len(coords[0])
    if any(len(c) != capacity for c in coords):
        return None
    valid = [coords[0][e] != INVALID for e in range(capacity)]
    if not any(valid) or any(
        (c[e] != INVALID) != valid[e] for c in coords for e in range(capacity)
    ):
        return None
    live = [e for e in range(capacity) if valid[e]]
    held = [c[e] for c in coords for e in live]
    if len(set(held)) != len(held):
        # An element on two threads would count twice in a row's fold.
        return None
    base = [min(c[e][0] for e in live) for c in coords]
    offset = [coords[0][e][0] - base[0] if valid[e] else 0 for e in range(capacity)]
    if any(
        c[e][0] != b + offset[e]
        for c, b in zip(coords, base, strict=True)
        for e in live
    ):
        return None
    offsets = tuple(sorted({offset[e] for e in live}))
    slots = tuple(
        offsets.index(offset[e]) if valid[e] else None for e in range(capacity)
    )
    group_base = tuple(base[s * SIMD_WIDTH] for s in range(simdgroups))
    lane_base = [base[lane] - group_base[0] for lane in range(SIMD_WIDTH)]
    if any(
        base[s * SIMD_WIDTH + lane] != group_base[s] + lane_base[lane]
        for s in range(simdgroups)
        for lane in range(SIMD_WIDTH)
    ):
        return None
    weights = lane_bits(lane_base)
    if weights is None:
        return None
    combine = sum(1 << b for b, w in enumerate(weights) if w == 0)
    lane_rows = [frozenset(b + o for o in offsets) for b in lane_base]
    # Lanes that share a row must hold the same rows and differ only in the
    # combine bits, which every lane of a row folds over.
    for a, b in itertools.combinations(range(SIMD_WIDTH), 2):
        if lane_rows[a] & lane_rows[b] and (a ^ b) & ~combine:
            return None
    group_rows = [
        frozenset(group_base[s] + r for rows in lane_rows for r in rows)
        for s in range(simdgroups)
    ]
    holders: dict[int, list[int]] = {}
    for s, b in enumerate(group_base):
        holders.setdefault(b, []).append(s)
    if len({len(h) for h in holders.values()}) != 1:
        return None
    for a, b in itertools.combinations(holders.values(), 2):
        if group_rows[a[0]] & group_rows[b[0]]:
            return None
    if max(max(rows) for rows in group_rows) >= op_rows:
        return None
    rank = tuple(holders[group_base[s]].index(s) for s in range(simdgroups))
    layout = RowLayout(
        len(offsets),
        offsets,
        weights,
        group_base,
        combine,
        len(next(iter(holders.values()))),
        rank,
        op_rows,
    )
    return layout, RowElements(capacity, slots)


#: Whether an Apple GPU family's matrix units run ``matmul2d`` on half
#: inputs over twice as fast as on float, the affine split's break-even
#: (``mpp_registers.affine_split_enabled``: two half ops replace one
#: half-by-float op).  The M1 to M4 run both at their ``simdgroup_matrix``
#: rate (15.89 vs 15.85 TFLOP/s measured on an M4 Max).  The M5's neural
#: accelerators are taken to, unmeasured here: the generation MLX gates its
#: kernels for them on (``metal::is_nax_available``, architecture
#: generation 17).  A family not listed is off.
FAST_HALF_FAMILIES = {
    "M1": False,
    "M2": False,
    "M3": False,
    "M4": False,
    "M5": True,
    "M6": True,
}


def gpu_family() -> str | None:
    """The Apple GPU family of this process's Metal device, ``"M4"`` for an
    ``"Apple M4 Max"``, or None when its name gives none (a paravirtual
    device)."""
    name = torch._C._mps_get_name()  # type: ignore[attr-defined]
    match = re.match(r"Apple (M\d+)\b", name)
    return match.group(1) if match else None


# The M5 Max accumulates int8 exactly past 2**24. Assume this also holds
# for the rest of the M5 family and for M6.
EXACT_INT8_FAMILIES = ("M5", "M6")


def exact_int8_accumulation(on_gpu: bool) -> bool:
    """CPU renders and unknown devices use the portable two-part carry."""
    return on_gpu and gpu_family() in EXACT_INT8_FAMILIES


def fast_half_inputs() -> bool:
    """Whether this process's Metal GPU runs ``matmul2d`` on half inputs
    over twice as fast as on float (:data:`FAST_HALF_FAMILIES`), on macOS
    26.2 or newer, which MLX requires for its kernels on the GPUs' neural
    accelerators."""
    family = gpu_family()
    return (
        family is not None
        and FAST_HALF_FAMILIES.get(family, False)
        and torch.backends.mps.is_macos_or_newer(26, 2)
    )


def layout(atom: Atom, on_gpu: bool) -> Layout:
    """``atom``'s layout where the kernel runs: probed on the GPU when
    ``on_gpu``, else the M4's (:func:`blocked_layout`)."""
    return probe(atom) if on_gpu else blocked_layout(atom)


def _runs(values: Sequence[int]) -> int:
    """How many runs of consecutive integers ``values`` form."""
    ordered = sorted(set(values))
    return 1 + sum(b != a + 1 for a, b in itertools.pairwise(ordered))


def k_order(layout: Layout, k: int) -> tuple[int, ...]:
    """A relabelling of the op's K positions, ``order[kappa]``, that the left
    and right inputs both use, chosen so each lane's elements of an operand
    row lie in as few runs of adjacent positions as it can: the permutation
    of the K index's bits with the fewest runs per lane and row of either
    input, the identity on a tie.  Any relabelling both inputs share gives
    the same product.  Over a register run's steps, the tile's K position of
    op position ``kappa`` at step ``s`` is ``steps * order[kappa] + s``, so a
    lane's run of ``r`` positions is ``r * steps`` adjacent elements of a
    weight row: on an M4, whose lanes hold K ``fm`` and ``fm + 8`` of the
    right input, the order that interleaves the halves reads one run of
    words per row instead of two, which lets a 6-bit code's 48 bits (8
    positions) fill three words exactly."""
    bits = k.bit_length() - 1
    assert 1 << bits == k, k
    if any(
        element == INVALID
        for coords in (layout.left, layout.right)
        for lane in coords
        for element in lane
    ):
        return tuple(range(k))
    groups: list[list[int]] = []
    for coords, row, col in ((layout.left, 0, 1), (layout.right, 1, 0)):
        for lane in coords:
            by_row: dict[int, list[int]] = {}
            for element in lane:
                by_row.setdefault(element[row], []).append(element[col])
            groups += by_row.values()

    def score(order: Sequence[int]) -> int:
        return sum(_runs([order[kappa] for kappa in group]) for group in groups)

    best = tuple(range(k))
    best_score = score(best)
    for perm in itertools.permutations(range(bits)):
        order = tuple(
            sum(((kappa >> i) & 1) << perm[i] for i in range(bits))
            for kappa in range(k)
        )
        if (value := score(order)) < best_score:
            best, best_score = order, value
    return best


@dataclasses.dataclass(frozen=True)
class Factored:
    """One coordinate of an operand's elements, factored: element ``e`` of
    lane ``l`` lies at ``base[l] + offset[e]``, ``min(base) == 0``."""

    base: tuple[int, ...]
    offset: tuple[int, ...]

    def constant(self) -> bool:
        """Whether every lane's base is 0: the coordinate is the offset."""
        return not any(self.base)


def factor(coords: Coords, d: int) -> Factored | None:
    """Coordinate ``d`` (0: row, 1: col) of an operand's elements as a
    per-lane base plus a per-element offset, or None when it isn't one."""
    if any(element == INVALID for lane in coords for element in lane):
        return None
    base = [lane[0][d] for lane in coords]
    least = min(base)
    base = [b - least for b in base]
    offset = [coords[0][e][d] - base[0] for e in range(len(coords[0]))]
    for b, lane in zip(base, coords, strict=True):
        if any(lane[e][d] != b + o for e, o in enumerate(offset)):
            return None
    return Factored(tuple(base), tuple(offset))


def lane_bits(base: Sequence[int]) -> tuple[int, ...] | None:
    """The weight of each bit of the lane index when ``base[l]`` is the sum
    of the weights of the bits set in ``l``, else None."""
    weights = tuple(base[1 << i] - base[0] for i in range(SIMD_WIDTH.bit_length() - 1))
    if base[0] != 0:
        return None
    for lane, b in enumerate(base):
        if b != sum(w for i, w in enumerate(weights) if lane >> i & 1):
            return None
    return weights


def lane_expr(lane: str, weights: Sequence[int]) -> str:
    """MSL that sums ``weights[i]`` over the bits ``i`` set in ``lane``."""
    terms = []
    for i, w in enumerate(weights):
        if not w:
            continue
        bit = f"(({lane} >> {i}) & 1)" if i else f"({lane} & 1)"
        terms.append(bit if w == 1 else f"{bit} * {w}")
    return " + ".join(terms) or "0"


def base_fact(base: Sequence[int]) -> Fact:
    """What the fold knows of a lane base: the gcd of its values, its least
    and its greatest."""
    return Fact(math.gcd(*base) or 1, min(base), max(base))
