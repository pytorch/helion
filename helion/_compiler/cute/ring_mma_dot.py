"""Trace-time rewrite of a GEMV's scalar dot fallback onto a cp.async ring
feeding ``mma.sync`` (``cute_dot_ring_mma``).

``hl.dot(lhs[m, k], rhs[k, 1])`` with 16-bit operands lowers to the scalar
fallback: the rows of a CTA's tile are a rolled lane loop, each row walks K
in device-loop chunks, and inside a chunk every thread loads its 16-bit
packets of the row and of the vector, folds the products in fp32 and the
threads combine through a reduction::

    for lane_0 in range(R):                       # row lane loop
        indices_0 = tile_offset_0 + lane_0
        acc = cutlass.Float32(0.0)
        ... row prologue (a gathered row index, say) ...
        for tile_offset_1 in range(0, K, BK):     # K device loop
            _helion_vfold_acc_0 = cutlass.Float32(0)
            for lane_1 in range(L):               # K lane loop
                lane_base_1 = tile_offset_1 + thread_idx()[0] * V + lane_1 * V
                ... row index statements ...
                row packet = <load>(w.iterator + ROW * stride[0] + lane_base_1 * stride[1] ...)
                vec packet = <load>(x.iterator + lane_base_1 * stride[0] ...)
                for vec_lane_1 in range_constexpr(V): fold
            dot = <reduce>(_helion_vfold_acc_0, ...)
            acc = acc + dot
        out[indices_0] = acc

Every byte in flight from DRAM then sits in a register of the thread that
loaded it, which caps the bytes in flight per SM (gather_gemv (8, 8192, 2)
on a power-capped B200: scalar fallback 53 us, register fragments 52,
helion-triton's TMA/cp.async ring + tl.dot 49, the memory floor 45-47).

With ``cute_dot_ring_mma`` on a ``(T, 1, 1)`` thread block the pass replaces
the row lane loop by the structure Triton's pipeliner builds for that
kernel: the CTA's ``R x BK`` row tile streams through a ``STAGES``-deep
``cp.async.cg`` ring in shared memory (register-free bytes in flight), the
vector chunk rides along in the ring, and the warps consume each chunk with
``ldmatrix.x4`` + ``mma.sync.m16n8k16`` (B holds the vector in every column
so each D column is the row's dot; N is padded to 8 the way Triton pads
``tl.dot`` to 16).  ``cute_dot_ring_split`` says whether the warps split
the chunk's K steps (``k``: a shared-memory sum of the warps' partials at
the end) or the tile's 16-row atoms (``m``).  The row prologue and the row
index statements are re-instantiated per row the thread issues or stores,
so any row index expression (a gather, a modulus) is supported; the K tail
beyond the last whole chunk is zero-filled by cp.async's ``src-size``.  A
row that its load masks off streams row 0 in its place, which the matcher
requires the row operand to hold: a valid program can mask every row of an
empty one.  That is all a row needs that fails the mask of its own tile (the
stores carry it: the row is never stored) or the load's bound on its row
index (a gathered index outside its table is no valid program: eager
PyTorch raises, and the row stores what row 0 gives); a row that any other
mask takes out (an ``extra_mask``) is stored, and takes the value of a row
of zeros there.  The matcher reads the index arithmetic in its 32-bit or its
64-bit casts (``index_dtype``, a tensor of 2**31 elements).  The ring's own
address arithmetic is 64-bit where an extent needs it: the row index and
the row stride where the row operand has 2**31 rows or a row stride of
2**31 elements or more, and a chunk's byte offset where an operand has
2**31 bytes or more along K.

Rows of signed bytes that the kernel converts to the vector's dtype
(``w[m, k].to(x.dtype)``, the int8 weights of TritonBench's gather_gemv)
stream as bytes: the row tile takes half the shared memory and half the
cp.async packets of a 16-bit tile, and no ``ldmatrix`` reads it.  A lane
loads the word of its four bytes of rows ``g`` and ``g + 8`` of an atom, and
the exact packed conversion of ``fragment_mma_dot``
(``_BYTE_ROW_CONVERSIONS``) makes its two fragment words of each.  A K
step's fragments then hold its 16 K positions in another order than a
16-bit tile's, and the lane reads the vector's words in that order.  The K
lane packet of the lowering it replaces is a packed integer of 2, 4 or 8
bytes or the four words of 16, and a byte's own select under a row or K
tail repeats its packet's guard.  A ring reads where the code without it
does not: a 16-bit row that fails its predicate streams row 0 of the row
operand, and a masked gather reads its tensor's first element.  Rows of
bytes had no ring before this one, and theirs adds no such read to a
launch, whatever the extents of the trace stand for in the call at hand.  A
byte row that fails its predicate streams bytes of the vector, which every
row of the code without the ring reads.  A masked gather is taken only
where the first row of the launch -- block 0, lane 0 -- makes that load by
its position (``_made_by_the_first_row``): the first element then lies at
or before one that the launch reads anyway.  (gather_gemv on a power-capped B200,
rested interleaved readings at S = 2048 / 4096 / 8192 / 16384: 2.7 / 6.4 /
18.4 / 78.7 us, helion-triton 4.3 / 8.3 / 22.8 / 80.0, the scalar fallback
3.9 / 9.6 / 33.2 / 126.7.)

The kernel's dependents (``cute_pdl``) are released after the ring's last
MMA whatever ``cute_pdl_release`` says (the normalizer pins the key to its
default under the ring): released at entry, the dependents' CTAs take the
slots the ring leaves free and the kernel reads 55 us instead of 46.

Products are exact in fp32 and accumulated in fp32 (``tl.dot``'s numerics
for the same kernel).  The pass fires only on the complete pattern and
reports whether it did so the caller can regenerate with the knob off
(``RingMmaNotApplied``): the knob alone never changes the code.
"""

from __future__ import annotations

import ast
import collections
import dataclasses
import logging
import textwrap
from typing import TYPE_CHECKING

import torch

from ... import exc
from ...runtime.config import Config
from ..ast_extension import expr_from_string
from ..ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from ..ast_read_writes import ReadWrites
from . import target_facts
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import flatten_addition
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import resolve_alias
from .cute_warp_mma_gemm import _swizzled_chunk
from .emitters.lane_packets import _CUTE_BYTE_PACK_TYPE
from .emitters.lane_packets import _cute_unroll_vec_extract
from .fragment_mma_dot import _BYTE_ELEMENT
from .fragment_mma_dot import _BYTE_PACKET_ELEMENTS
from .fragment_mma_dot import _BYTE_ROW_CONVERSIONS
from .fragment_mma_dot import _CROSS_LANE_MARKERS
from .fragment_mma_dot import _MMA_HELPERS
from .fragment_mma_dot import _PREDICATED_BYTE_PACKET_LOAD
from .fragment_mma_dot import _constexpr_extent
from .fragment_mma_dot import _converted_byte
from .fragment_mma_dot import _Extraction
from .fragment_mma_dot import _extraction
from .fragment_mma_dot import _fold_operands
from .fragment_mma_dot import _is_lane_loop
from .fragment_mma_dot import _is_load_call
from .fragment_mma_dot import _is_pure_assignment
from .fragment_mma_dot import _packet_predicate
from .fragment_mma_dot import _plain_range_extent

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Sequence


RING_MMA_KEY = "cute_dot_ring_mma"
RING_STAGES_KEY = "cute_dot_ring_stages"
RING_SPLIT_KEY = "cute_dot_ring_split"
RING_STAGE_CHOICES: tuple[int, ...] = (2, 3, 4, 6, 8)
RING_SPLIT_CHOICES: tuple[str, ...] = ("k", "m")
RING_DEFAULT_STAGES = 3
RING_DEFAULT_SPLIT = "k"
RING_MIN_ROWS = 16
RING_MAX_ROWS = 256
RING_MIN_THREADS = 32
RING_MAX_THREADS = 512
# Shared memory a CTA may stage on a B200 (its 227 KB opt-in limit): the
# budget of a caller that names none.  ``ring_mma_smem_budget`` is the
# target's.
RING_SMEM_BUDGET = 227 * 1024
# The K lane loop must load 16-bit packets (a width of 1 is a scalar load).
RING_MIN_K_WIDTH = 2
# Row pointers a thread keeps in registers (one 64-bit pointer and one
# shared-memory offset per packet row it issues).
RING_MAX_ROWS_PER_THREAD = 32
_PACKET_BYTES = 16
_ATOM_ROWS = 16
_K_STEP = 16
_INT32_MAX = 2**31 - 1
# Bytes of an element of the vector operand (fp16 or bf16) and of the row
# operands the ring streams: the vector's dtype, or signed bytes that the
# kernel converts to it (``fragment_mma_dot._BYTE_ROW_CONVERSIONS``).
_VECTOR_ELEM_BYTES = 2
RING_ROW_ELEM_BYTES = (1, 2)
log = logging.getLogger(__name__)


def _no(reason: str) -> None:
    """Decline the match with ``reason`` (logged at debug level)."""
    log.debug("cute_dot_ring_mma: no match: %s", reason)
    return None


class RingMmaNotApplied(exc.Base):
    """``cute_dot_ring_mma`` asked for the ring rewrite but no dot took it.

    The knob must not change the code by itself, so ``generate_ast``
    generates the kernel again with the knob off (``ring_mma_off_config``).
    """


def ring_mma_off_config(config: Config) -> Config:
    """``config`` with the ring MMA off."""
    return Config.from_dict({**config.config, RING_MMA_KEY: False})


def ring_mma_smem_budget(
    device: torch.device | None, capability: tuple[int, int] | None
) -> int:
    """Shared memory one CTA may stage on ``device`` for a target of
    ``capability``: what one block may allocate statically, which the ring's
    stages are (``target_facts.max_smem_per_block``: the opt-in per-block
    capacity, or the maximum of the capability's parts when the device
    cannot be queried, as in CPU code generation, and no more than the
    48 KiB libNVVM compiles below sm_90).  The final check of a kernel's
    shared memory reads the same figure (``smem_footprint.check_smem_budget``),
    so a ring the search admits is one the kernel compiles."""
    return target_facts.max_smem_per_block(
        torch.device("cpu") if device is None else device, capability
    )


def ring_mma_smem_bytes(
    *, rows: int, chunk: int, stages: int, threads: int, split: str, elem_bytes: int
) -> int:
    """Shared memory of the ring: ``stages`` row tiles (``elem_bytes`` per
    row element) and 16-bit vector chunks plus the warps' partial sums of a
    K split."""
    stage = rows * chunk * elem_bytes + chunk * _VECTOR_ELEM_BYTES
    reduce = threads // 32 * rows * 4 if split == "k" else 0
    return stages * stage + reduce


def ring_mma_geometry_reason(
    *,
    rows: int,
    chunk: int,
    threads: int,
    stages: int,
    split: str,
    elem_bytes: int,
    k_width: int | None,
    smem_budget: int = RING_SMEM_BUDGET,
) -> str | None:
    """Why ``rows x chunk`` on ``threads`` threads with ``stages`` ring slots
    and the warp ``split`` cannot run the ring (None: it can).  Shared by the
    pass and the config normalizer so no admitted config fails late.
    ``k_width`` is the K vector width of the config (None when the caller does
    not know it): the K lane loop must be one packet per thread per chunk
    (``chunk == threads * k_width``), the layout whose lane base is the plain
    K position the matcher streams.  ``elem_bytes`` is the size of a row
    element in memory: 2, or 1 for signed bytes converted in the kernel."""
    if elem_bytes not in RING_ROW_ELEM_BYTES:
        return "needs fp16, bf16 or signed byte rows"
    if k_width is not None and k_width < RING_MIN_K_WIDTH:
        return f"needs K packets of at least {RING_MIN_K_WIDTH} elements"
    if k_width is not None and chunk != threads * k_width:
        return "needs one K packet per thread per chunk (block_k == num_threads * vector width)"
    if threads % 32 or not RING_MIN_THREADS <= threads <= RING_MAX_THREADS:
        return f"needs a whole number of warps, {RING_MIN_THREADS}-{RING_MAX_THREADS} threads"
    if rows % _ATOM_ROWS or not RING_MIN_ROWS <= rows <= RING_MAX_ROWS:
        return f"needs a row block that is a multiple of {_ATOM_ROWS} in [{RING_MIN_ROWS}, {RING_MAX_ROWS}]"
    if chunk % _K_STEP or chunk * elem_bytes % _PACKET_BYTES:
        return f"needs a K block that is a multiple of {_K_STEP}"
    packets_per_row = chunk * elem_bytes // _PACKET_BYTES
    if (rows * packets_per_row) % threads:
        return "the row tile's 16-byte packets must split evenly over the threads"
    if threads % packets_per_row and packets_per_row % threads:
        return "the threads must divide or be a multiple of a row's 16-byte packets"
    rows_per_thread = (
        rows * packets_per_row // threads if threads % packets_per_row == 0 else rows
    )
    if rows_per_thread > RING_MAX_ROWS_PER_THREAD:
        return f"a thread would hold more than {RING_MAX_ROWS_PER_THREAD} row pointers"
    if stages not in RING_STAGE_CHOICES:
        return f"{RING_STAGES_KEY} must be one of {RING_STAGE_CHOICES}"
    warps = threads // 32
    if split == "k":
        if (chunk // _K_STEP) % warps:
            return "a K split needs the chunk's MMA steps to divide over the warps"
    elif split == "m":
        if (rows // _ATOM_ROWS) % warps:
            return "an M split needs the tile's 16-row atoms to divide over the warps"
    else:
        return f"{RING_SPLIT_KEY} must be one of {RING_SPLIT_CHOICES}"
    smem = ring_mma_smem_bytes(
        rows=rows,
        chunk=chunk,
        stages=stages,
        threads=threads,
        split=split,
        elem_bytes=elem_bytes,
    )
    if smem > smem_budget:
        return f"the ring stages {smem} B of shared memory, over {smem_budget}"
    return None


# ---------------------------------------------------------------------------
# matching


def _reads(node: ast.AST) -> set[str]:
    return set(ReadWrites.from_ast(node).reads)


def _mentions_thread(node: ast.AST) -> bool:
    return "cute.arch.thread_idx" in ast.unparse(node)


def _has_cross_lane(node: ast.AST) -> bool:
    for sub in ast.walk(node):
        if isinstance(sub, ast.Call):
            name = ast.unparse(sub.func).lower()
            if any(marker in name for marker in _CROSS_LANE_MARKERS):
                return True
    return False


def _is_store_call(node: ast.AST) -> bool:
    return (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "store"
    )


# The cross-thread sums the scalar dot fallback emits (``matmul_fallback.py``
# and the one-warp ``warp_reduction_sum`` of ``backend.py``); the first
# positional argument is the folded value, the grouped forms name the
# operation as their second argument.
_WARP_SUM = "cute.arch.warp_reduction_sum"
_GROUPED_SUMS = (
    "_cute_grouped_reduce_warp",
    "_cute_grouped_reduce_shared_two_stage",
    "_cute_grouped_reduce_shared_tree",
)


def _is_sum_reduction(call: ast.Call, folded: str) -> bool:
    """Whether ``call`` is the fallback's cross-thread sum of ``folded``."""
    if not (
        call.args and isinstance(call.args[0], ast.Name) and call.args[0].id == folded
    ):
        return False
    func = ast.unparse(call.func)
    if func == _WARP_SUM:
        return True
    return (
        func in _GROUPED_SUMS
        and len(call.args) >= 2
        and isinstance(call.args[1], ast.Constant)
        and call.args[1].value == "sum"
    )


def _is_zero_float(expr: ast.AST) -> bool:
    return ast.unparse(expr) in ("cutlass.Float32(0)", "cutlass.Float32(0.0)")


# The casts of the kernel's index arithmetic: 32-bit, or 64-bit for a tensor
# of 2**31 elements or more (and under ``index_dtype=torch.int64``).
_INDEX_CASTS = ("cutlass.Int32", "cutlass.Int64")


def _int32_const(expr: ast.AST) -> int | None:
    """``<index cast>(N)`` or ``N`` -> N."""
    if (
        isinstance(expr, ast.Call)
        and ast.unparse(expr.func) in _INDEX_CASTS
        and len(expr.args) == 1
        and not expr.keywords
    ):
        expr = expr.args[0]
    if isinstance(expr, ast.Constant) and isinstance(expr.value, int):
        return expr.value
    return None


def _strip_int32(expr: ast.expr) -> ast.expr:
    """``expr`` without the index casts around it."""
    while (
        isinstance(expr, ast.Call)
        and ast.unparse(expr.func) in _INDEX_CASTS
        and len(expr.args) == 1
        and not expr.keywords
    ):
        expr = expr.args[0]
    return expr


@dataclasses.dataclass
class _DeviceLoop:
    loop: ast.For
    var: str
    start: int
    stop: int


def _match_device_loop(
    stmt: ast.AST, k_block_var: str | None, chunk: int
) -> _DeviceLoop | None:
    """``for KOFF in range(cutlass.Int32(a), cutlass.Int32(b), cutlass.Int32(BK))``."""
    if not (
        isinstance(stmt, ast.For)
        and isinstance(stmt.target, ast.Name)
        and not stmt.orelse
        and isinstance(stmt.iter, ast.Call)
        and ast.unparse(stmt.iter.func) == "range"
        and len(stmt.iter.args) == 3
        and not stmt.iter.keywords
    ):
        return None
    start = _int32_const(stmt.iter.args[0])
    stop = _int32_const(stmt.iter.args[1])
    step = _strip_int32(stmt.iter.args[2])
    if start is None or stop is None:
        return None
    if isinstance(step, ast.Name):
        if k_block_var is None or step.id != k_block_var:
            return None
    elif not (isinstance(step, ast.Constant) and step.value == chunk):
        return None
    return _DeviceLoop(stmt, stmt.target.id, start, stop)


@dataclasses.dataclass
class _Packet:
    stmt: ast.Assign
    name: str
    width: int
    address: ast.expr
    predicate: ast.expr | None
    # One-byte elements: a packed integer of 2, 4 or 8 bytes, or the four
    # 32-bit words of 16.
    byte_words: bool = False


# Packed-integer carrier of a byte packet -> its elements (``cutlass.Uint32``
# -> 4): ``emitters/lane_packets.py``.
_BYTE_PACK_WIDTHS = {
    carrier: width for width, carrier in _CUTE_BYTE_PACK_TYPE.items() if width > 1
}


def _packet_load(stmt: ast.AST) -> _Packet | None:
    """``NAME = <load>(ADDR [if PRED else ADDR0], ir.VectorType.get([V],
    cutlass.Uint16.mlir_type))``, or a packet of one-byte elements: the same
    load of a packed integer (``cutlass.Uint32`` for four bytes), or of the
    ``[4]`` ``cutlass.Uint32`` words of 16 bytes, plain or predicated
    (``_cute_load_v16b_if(ADDR, PRED, <type>[, hint])``)."""
    name = assigned_name(stmt)
    if name is None:
        return None
    assert isinstance(stmt, ast.Assign)
    call = stmt.value
    if not (isinstance(call, ast.Call) and not call.keywords):
        return None
    predicate: ast.expr | None = None
    if ast.unparse(call.func) == _PREDICATED_BYTE_PACKET_LOAD and len(call.args) in (
        3,
        4,
    ):
        predicate = call.args[1]
        vector_type = call.args[2]
    elif _is_load_call(call) and len(call.args) == 2:
        vector_type = call.args[1]
    else:
        return None
    packed = _BYTE_PACK_WIDTHS.get(ast.unparse(vector_type))
    if packed is not None and predicate is None:
        address = call.args[0]
        if isinstance(address, ast.IfExp):
            predicate = address.test
            address = address.body
        return _Packet(stmt, name, packed, address, predicate, True)
    if not (
        isinstance(vector_type, ast.Call)
        and ast.unparse(vector_type.func) == "ir.VectorType.get"
        and len(vector_type.args) == 2
        and isinstance(vector_type.args[0], ast.List)
        and len(vector_type.args[0].elts) == 1
        and isinstance(vector_type.args[0].elts[0], ast.Constant)
        and isinstance(vector_type.args[0].elts[0].value, int)
    ):
        return None
    count = vector_type.args[0].elts[0].value
    carrier = ast.unparse(vector_type.args[1])
    address = call.args[0]
    byte_words = (
        carrier == "cutlass.Uint32.mlir_type" and count == _BYTE_PACKET_ELEMENTS // 4
    )
    if not byte_words and (
        predicate is not None or carrier != "cutlass.Uint16.mlir_type"
    ):
        return None
    if predicate is None and isinstance(address, ast.IfExp):
        predicate = address.test
        address = address.body
    width = _BYTE_PACKET_ELEMENTS if byte_words else count
    return _Packet(stmt, name, width, address, predicate, byte_words)


def _packed_byte_extraction(
    stmt: ast.AST, vec_var: str, width: int
) -> _Extraction | None:
    """``NAME = <signed byte VEC of the packed integer PKT> [if PRED else
    cutlass.Int8(0)]``, the byte spelled as the lane emitter spells it."""
    name = assigned_name(stmt)
    if name is None:
        return None
    assert isinstance(stmt, ast.Assign)
    value = stmt.value
    predicate: ast.expr | None = None
    if isinstance(value, ast.IfExp):
        if ast.unparse(value.orelse) != f"{_BYTE_ELEMENT}(0)":
            return None
        predicate = value.test
        value = value.body
    packets = {
        node.id
        for node in ast.walk(value)
        if isinstance(node, ast.Name) and node.id not in (vec_var, "cutlass")
    }
    if len(packets) != 1:
        return None
    (packet,) = packets
    spelled = _cute_unroll_vec_extract(packet, vec_var, torch.int8, width)
    if ast.unparse(value) != ast.unparse(expr_from_string(spelled)):
        return None
    return _Extraction(name, packet, _BYTE_ELEMENT, predicate)


@dataclasses.dataclass
class _Address:
    tensor: str
    terms: list[tuple[ast.expr, int]]  # (coordinate, dim)


def _parse_address(expr: ast.expr) -> _Address | None:
    """``T.iterator + cutlass.Int32(E0) * cutlass.Int32(T.layout.stride[0]) + ...``."""
    parts = flatten_addition(expr)
    if not parts:
        return None
    base = parts[0]
    if not (
        isinstance(base, ast.Attribute)
        and base.attr == "iterator"
        and isinstance(base.value, ast.Name)
    ):
        return None
    tensor = base.value.id
    terms: list[tuple[ast.expr, int]] = []
    for part in parts[1:]:
        if not (isinstance(part, ast.BinOp) and isinstance(part.op, ast.Mult)):
            return None
        stride = _strip_int32(part.right)
        if not (
            isinstance(stride, ast.Subscript)
            and ast.unparse(stride.value) == f"{tensor}.layout.stride"
            and isinstance(stride.slice, ast.Constant)
            and isinstance(stride.slice.value, int)
        ):
            return None
        terms.append((_strip_int32(part.left), stride.slice.value))
    return _Address(tensor, terms)


def _conjuncts(expr: ast.expr | None) -> list[ast.expr]:
    if expr is None:
        return []
    if isinstance(expr, ast.BoolOp) and isinstance(expr.op, ast.And):
        result: list[ast.expr] = []
        for value in expr.values:
            result.extend(_conjuncts(value))
        return result
    return [expr]


def _conjunction(parts: list[ast.expr]) -> ast.expr | None:
    if not parts:
        return None
    if len(parts) == 1:
        return parts[0]
    return ast.BoolOp(op=ast.And(), values=parts)


def _lane_base_axis(
    value: ast.expr, *, k_var: str, lane_var: str, width: int
) -> int | None:
    """The thread axis of the plain K lane base ``KOFF + thread_idx()[a] * V +
    lane * V`` (the packet's own K position), or None for any other form."""
    parts = flatten_addition(value)
    if len(parts) != 3:
        return None
    seen_k = seen_lane = False
    axis: int | None = None
    for part in parts:
        bare = _strip_int32(part)
        if isinstance(bare, ast.Name) and bare.id == k_var:
            seen_k = True
            continue
        if not (
            isinstance(part, ast.BinOp)
            and isinstance(part.op, ast.Mult)
            and isinstance(part.right, ast.Constant)
            and part.right.value == width
        ):
            return None
        factor = _strip_int32(part.left)
        if isinstance(factor, ast.Name) and factor.id == lane_var:
            seen_lane = True
        elif (
            isinstance(factor, ast.Subscript)
            and ast.unparse(factor.value) == "cute.arch.thread_idx()"
            and isinstance(factor.slice, ast.Constant)
            and isinstance(factor.slice.value, int)
        ):
            axis = factor.slice.value
        else:
            return None
    return axis if seen_k and seen_lane and axis is not None else None


def _k_bound(conjunct: ast.expr, lane_base: str) -> int | None:
    """``LANE_BASE < N`` (the generic K bounds mask) -> N."""
    if (
        isinstance(conjunct, ast.Compare)
        and len(conjunct.ops) == 1
        and isinstance(conjunct.ops[0], ast.Lt)
        and len(conjunct.comparators) == 1
    ):
        left = _strip_int32(conjunct.left)
        bound = _int32_const(conjunct.comparators[0])
        if isinstance(left, ast.Name) and left.id == lane_base and bound is not None:
            return bound
    return None


def _is_row_bound(conjunct: ast.expr, row_index: ast.expr, rows: object) -> bool:
    """``ROW_INDEX < N`` with N the rows of the row operand: the load's own
    bound on the row index (of a gathered row, say)."""
    if not (
        isinstance(conjunct, ast.Compare)
        and len(conjunct.ops) == 1
        and isinstance(conjunct.ops[0], ast.Lt)
        and len(conjunct.comparators) == 1
    ):
        return False
    bound = _int32_const(conjunct.comparators[0])
    return (
        bound is not None
        and isinstance(rows, int)
        and bound == rows
        and ast.dump(_strip_int32(conjunct.left)) == ast.dump(row_index)
    )


# The calls that the generic lowering spells integer arithmetic and
# comparisons with.
_FIRST_ROW_CALLS: dict[str, type[ast.operator | ast.cmpop]] = {
    "_cute_python_mod": ast.Mod,
    "operator.add": ast.Add,
    "operator.sub": ast.Sub,
    "operator.mul": ast.Mult,
    "operator.floordiv": ast.FloorDiv,
    "operator.mod": ast.Mod,
    "operator.lt": ast.Lt,
    "operator.le": ast.LtE,
    "operator.gt": ast.Gt,
    "operator.ge": ast.GtE,
    "operator.eq": ast.Eq,
    "operator.ne": ast.NotEq,
}

# The deepest walk of the first-row evaluation: a level for each operation
# and cast of an expression, and for each name that leads to its definition.
# The walk recurses once a level, and the row prologues that the lowering
# emits are far shallower.
_FIRST_ROW_DEPTH = 100


def _first_row_value(
    expr: ast.expr,
    definitions: dict[str, ast.expr],
    pending: frozenset[str] = frozenset(),
    known: dict[str, int | None] | None = None,
    depth: int = 0,
) -> int | None:
    """The value of ``expr`` at the first row of the launch: block 0, lane 0
    of the row loop.  ``definitions`` holds the lane variable and the row
    tile's block size as constants, beside the ``NAME = value`` of the names
    that the kernel assigns once.

    The value is an integer (an ``int``) or a truth value (a ``bool``), and
    the two are kept apart.  Arithmetic and comparisons read integers and
    give an integer and a truth value; ``not``, ``and`` and ``or`` read
    truth values and give one; an index cast is read through for an integer.
    What the DSL makes of a truth value in arithmetic, in a comparison or in
    a cast, and of an integer under ``and`` or ``or``, follows its own rules
    of promotion and selection (``_binary_op_type_promote``,
    ``__dsl_and__``), which this evaluation does not model: None there.
    Every constant and every result has to fit in 32 bits, since a cast
    narrows a wider value to another one.

    None as well for whatever is no such expression of those names (a loaded
    value, an argument, a thread index, a K position) and for an expression
    that nests names and operations deeper than ``_FIRST_ROW_DEPTH`` (the
    level of this call is ``depth``).  ``known`` holds the names that were
    evaluated, each of which is evaluated once."""
    if known is None:
        known = {}
    if depth > _FIRST_ROW_DEPTH:
        return None
    below = depth + 1
    uncast = _strip_int32(expr)
    if uncast is not expr:
        value = _first_row_value(uncast, definitions, pending, known, below)
        return value if type(value) is int else None
    if isinstance(expr, ast.Constant):
        constant = expr.value
        if type(constant) is bool:
            return constant
        if type(constant) is int and -(2**31) <= constant < 2**31:
            return constant
        return None
    if isinstance(expr, ast.Name):
        if expr.id in known:
            return known[expr.id]
        definition = definitions.get(expr.id)
        if definition is None or expr.id in pending:
            return None
        known[expr.id] = _first_row_value(
            definition, definitions, pending | {expr.id}, known, below
        )
        return known[expr.id]
    if isinstance(expr, ast.Subscript):
        return 0 if ast.unparse(expr.value) == "cute.arch.block_idx()" else None
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.Not):
        operand = _first_row_value(expr.operand, definitions, pending, known, below)
        return (not operand) if type(operand) is bool else None
    if isinstance(expr, ast.BoolOp):
        values = [
            _first_row_value(v, definitions, pending, known, below) for v in expr.values
        ]
        if any(type(value) is not bool for value in values):
            return None
        return all(values) if isinstance(expr.op, ast.And) else any(values)
    operation: ast.AST
    if isinstance(expr, ast.BinOp):
        operation, operands = expr.op, [expr.left, expr.right]
    elif isinstance(expr, ast.Compare) and len(expr.ops) == 1:
        operation, operands = expr.ops[0], [expr.left, expr.comparators[0]]
    elif (
        isinstance(expr, ast.Call)
        and ast.unparse(expr.func) in _FIRST_ROW_CALLS
        and len(expr.args) == 2
        and not expr.keywords
    ):
        operation = _FIRST_ROW_CALLS[ast.unparse(expr.func)]()
        operands = list(expr.args)
    else:
        return None
    left = _first_row_value(operands[0], definitions, pending, known, below)
    right = _first_row_value(operands[1], definitions, pending, known, below)
    if left is None or right is None or type(left) is bool or type(right) is bool:
        return None
    if isinstance(operation, ast.Lt):
        return left < right
    if isinstance(operation, ast.LtE):
        return left <= right
    if isinstance(operation, ast.Gt):
        return left > right
    if isinstance(operation, ast.GtE):
        return left >= right
    if isinstance(operation, ast.Eq):
        return left == right
    if isinstance(operation, ast.NotEq):
        return left != right
    value = None
    if isinstance(operation, ast.Add):
        value = left + right
    elif isinstance(operation, ast.Sub):
        value = left - right
    elif isinstance(operation, ast.Mult):
        value = left * right
    elif isinstance(operation, (ast.FloorDiv, ast.Mod)):
        # Only where the rounding of a negative quotient cannot matter.
        if left >= 0 and right > 0:
            value = (
                left // right if isinstance(operation, ast.FloorDiv) else left % right
            )
    if value is None or not -(2**31) <= value < 2**31:
        return None
    return value


def _made_by_the_first_row(
    predicate: list[ast.expr], definitions: dict[str, ast.expr]
) -> bool:
    """Whether the first row of the launch makes a load under the conjuncts
    of ``predicate``: each of them holds there by the row's position alone
    (``_first_row_value``), whatever the row's data, the call's arguments
    and the extents that the trace has for the load's tensor."""
    known: dict[str, int | None] = {}
    return all(
        _first_row_value(part, definitions, known=known) is True for part in predicate
    )


def _gathers_with_guards(
    stmts: Sequence[ast.stmt], under: tuple[ast.expr, ...] = ()
) -> Iterator[tuple[tuple[ast.expr, ...] | None, ast.IfExp, _Address]]:
    """Each masked gather of ``stmts`` (``_masked_gather``, without the
    address expression) after the conjuncts of the ``if`` tests that it runs
    under, or after None where it runs under anything else: an ``else``, a
    loop."""
    for stmt in stmts:
        gather = _masked_gather(stmt)
        if gather is not None:
            yield under, gather[0], gather[2]
        elif isinstance(stmt, ast.If):
            yield from _gathers_with_guards(stmt.body, (*under, *_conjuncts(stmt.test)))
            for _, value, address in _gathers_with_guards(stmt.orelse):
                yield None, value, address
        else:
            for node in ast.walk(stmt):
                gather = _masked_gather(node)
                if gather is not None:
                    yield None, gather[0], gather[2]


def _once_assigned(
    body: list[ast.stmt],
    position: int,
    candidate: ast.stmt,
    rename: dict[str, str],
) -> dict[str, ast.expr]:
    """``NAME = value`` of the names that the kernel ``body`` assigns once,
    as they will print (``rename``): those of the statements before the row
    loop, which is statement ``position`` of the body, and those of
    ``candidate``, the renamed copy of that loop.  Such a name stands for
    its value wherever the loop reads it."""
    # A plain copy, whose names carry their contexts whatever built the
    # kernel's nodes.
    printed = ast.parse("\n".join(ast.unparse(stmt) for stmt in body)).body
    assert len(printed) == len(body)
    renamer = _Renamer(rename)
    for stmt in printed:
        renamer.visit(stmt)
    stores = collections.Counter(
        node.id
        for stmt in printed
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    )
    found: dict[str, ast.expr] = {}
    for node in (*printed[:position], *ast.walk(candidate)):
        assignment = name_assignment(node)
        if assignment is not None:
            found[assignment[0]] = assignment[1]
    return {name: value for name, value in found.items() if stores[name] == 1}


def _only_reads(stmt: ast.stmt) -> bool:
    """An assignment of a name whose value computes and reads, no more: its
    calls are ``cutlass`` and ``operator`` functions (casts, arithmetic)
    and loads."""
    if not (
        isinstance(stmt, ast.Assign)
        and len(stmt.targets) == 1
        and isinstance(stmt.targets[0], ast.Name)
    ):
        return False
    for node in ast.walk(stmt.value):
        if isinstance(node, ast.Call):
            name = ast.unparse(node.func)
            if not (
                name.startswith(("cutlass.", "operator."))
                or name.endswith(".load")
                or _is_load_call(node)
            ):
                return False
    return True


def _effects_under(stmts: list[ast.stmt], conjunct: str) -> tuple[bool, bool]:
    """``(every effect sits under a test of conjunct, a test of it exists)``
    for ``stmts``: an effect is a store, an atomic, any call the pass does
    not know to only read, and a test of ``conjunct`` (an ``ast.dump``) is
    an ``if`` without ``else`` whose condition holds it."""
    found = False
    for stmt in stmts:
        if isinstance(stmt, ast.If):
            if not stmt.orelse and conjunct in {
                ast.dump(part) for part in _conjuncts(stmt.test)
            }:
                found = True
                continue
            for branch in (stmt.body, stmt.orelse):
                covered, inner = _effects_under(branch, conjunct)
                if not covered:
                    return False, False
                found = found or inner
        elif not _only_reads(stmt):
            return False, False
    return True, found


def _guards_every_effect(stmts: list[ast.stmt], conjunct: str) -> bool:
    """Whether the effects of ``stmts`` all sit under an ``if`` that tests
    ``conjunct``: nothing then observes a row that fails it.  Statements
    without such an ``if`` do not say that (the row's value flows on)."""
    return all(_effects_under(stmts, conjunct))


@dataclasses.dataclass
class _Match:
    row_loop: ast.For
    row_var: str
    pre: list[ast.stmt]  # the row prologue without the accumulator init
    acc: str
    k_loop: _DeviceLoop
    post: list[ast.stmt]
    row_index_slice: list[ast.stmt]
    row_index: ast.expr
    row_predicate: ast.expr | None
    # The conjuncts of ``row_predicate`` that a valid program can fail for a
    # row it stores: such a row is stored as a row of zeros.
    row_mask: ast.expr | None
    w_name: str
    w_row_dim: int
    w_k_dim: int
    x_name: str
    x_k_dim: int
    element: str
    k_width: int
    # Bytes of a row element in memory: 2, or 1 for signed bytes that the
    # element loop converts to ``element``.
    row_bytes: int = _VECTOR_ELEM_BYTES
    # The row operand has 2**31 rows or a row stride of 2**31 elements or
    # more (or an extent that is not known): 32 bits do not hold them.
    wide_rows: bool = False


def _closure(
    seeds: set[str], definitions: dict[str, ast.expr], stop: set[str]
) -> set[str]:
    """Names reachable from ``seeds`` through ``definitions`` (``stop`` names
    are not expanded)."""
    pending = set(seeds)
    seen: set[str] = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        if name in stop:
            continue
        if name in definitions:
            pending |= _reads(definitions[name])
    return seen


def _match_row_loop(
    stmt: ast.AST,
    *,
    rows: int,
    chunk: int,
    k_block_var: str | None,
    tensors: dict[str, torch.Tensor],
    aligned: set[str],
    nonempty: set[str],
    first_row: dict[str, ast.expr] | None,
    thread_axis: int,
    capability: tuple[int, int] | None = None,
) -> _Match | None:
    if not (_is_lane_loop(stmt) and isinstance(stmt, ast.For)):
        return _no("not a lane loop")
    if _plain_range_extent(stmt) != rows or not isinstance(stmt.target, ast.Name):
        return _no(
            "if _plain_range_extent(stmt) != rows or not isinstance(stmt.target, as..."
        )
    row_var = stmt.target.id
    k_loops = [
        (index, loop)
        for index, body_stmt in enumerate(stmt.body)
        if (loop := _match_device_loop(body_stmt, k_block_var, chunk)) is not None
    ]
    if len(k_loops) != 1:
        return _no("the row loop must hold exactly one K device loop")
    k_index, k_loop = k_loops[0]
    pre = stmt.body[:k_index]
    post = stmt.body[k_index + 1 :]
    # The row prologue: single-name assignments (gathers allowed), nothing
    # cross-lane, nothing per thread, no stores.
    for pre_stmt in pre:
        if assigned_name(pre_stmt) is None:
            return _no("a row prologue statement is not a single-name assignment")
        if _has_cross_lane(pre_stmt) or _mentions_thread(pre_stmt):
            return _no("a row prologue statement is per thread or cross-lane")
        if any(_is_store_call(node) for node in ast.walk(pre_stmt)):
            return _no("a row prologue statement stores")
    # ---- the K loop body: the K lane loop, with the fold's zero init before
    # it (chunked form) or in the row prologue (running-sum form, which also
    # reduces inside the lane loop), and the reduce + sum after the lane loop
    # or at the end of its body.
    body = k_loop.loop.body
    lane_positions = [i for i, s in enumerate(body) if _is_lane_loop(s)]
    if len(lane_positions) != 1:
        return _no("the K loop must hold one lane loop")
    lane_position = lane_positions[0]
    lane_loop = body[lane_position]
    assert isinstance(lane_loop, ast.For) and isinstance(lane_loop.target, ast.Name)
    if _plain_range_extent(lane_loop) is None:
        return _no("the K lane loop must have a static trip count")
    lane_var = lane_loop.target.id
    inits = body[:lane_position]
    trailing = list(body[lane_position + 1 :])
    if len(inits) > 1:
        return _no("more than one statement before the K lane loop")
    init_name = assigned_name(inits[0]) if inits else None
    if inits and (init_name is None or not _is_zero_float(inits[0].value)):  # type: ignore[union-attr]
        return _no("the statement before the K lane loop is not a zero init")
    # ---- the lane body: packets, the element loop, the row index statements
    # before it, the reduce + sum (running-sum form) after it.
    packets: list[_Packet] = []
    vec_loop: ast.For | None = None
    lane_defs: dict[str, ast.expr] = {}
    lane_stmts: list[ast.stmt] = []
    lane_tail: list[ast.stmt] = []
    for lane_stmt in lane_loop.body:
        if vec_loop is not None:
            lane_tail.append(lane_stmt)
            continue
        packet = _packet_load(lane_stmt)
        if packet is not None:
            packets.append(packet)
            continue
        if isinstance(lane_stmt, ast.For) and _constexpr_extent(lane_stmt) is not None:
            vec_loop = lane_stmt
            continue
        name = assigned_name(lane_stmt)
        if name is None or not _is_pure_assignment(lane_stmt):
            return _no("an impure lane body statement before the element loop")
        assert isinstance(lane_stmt, ast.Assign)
        lane_defs[name] = lane_stmt.value
        lane_stmts.append(lane_stmt)
    if vec_loop is None or len(packets) != 2:
        return _no("the lane body needs two 16-bit packet loads and the element loop")
    width = _constexpr_extent(vec_loop)
    assert width is not None
    if width < RING_MIN_K_WIDTH or any(p.width != width for p in packets):
        return _no("the K packets must hold at least two elements")
    assert isinstance(vec_loop.target, ast.Name)
    vec_var = vec_loop.target.id
    extractions = {}
    fold = None
    fold_acc = None
    definitions: dict[str, ast.expr] = {}
    for vec_stmt in vec_loop.body:
        extraction = _extraction(vec_stmt, vec_var) or _packed_byte_extraction(
            vec_stmt, vec_var, width
        )
        if extraction is not None:
            if extraction.name in extractions:
                return _no("an element is extracted twice")
            extractions[extraction.name] = extraction
            continue
        folded = _fold_operands(vec_stmt, definitions)
        if folded is not None:
            if fold is not None:
                return _no("two folds in the element loop")
            fold_acc, fold = folded
            continue
        if not _is_pure_assignment(vec_stmt):
            return _no("an impure element loop statement")
        assert isinstance(vec_stmt, ast.Assign)
        definitions[vec_stmt.targets[0].id] = vec_stmt.value  # type: ignore[union-attr]
    if fold is None or fold_acc is None or len(extractions) != 2:
        return _no("the element loop is not the two-operand fold")
    vfold = fold_acc
    if init_name is not None and init_name != vfold:
        return _no("the zero init before the lane loop is not the fold's")
    if init_name is None and not any(
        assigned_name(s) == vfold and _is_zero_float(s.value)  # type: ignore[union-attr]
        for s in pre
    ):
        return _no("the fold accumulator is not zeroed before the K loop")
    # A row of signed bytes reaches the fold through its conversion to the
    # vector's element type (``w[m, k].to(x.dtype)``).
    converted_to: dict[str, str] = {}
    operand_names: list[str] = []
    for operand in fold:
        converted = _converted_byte(operand, definitions, extractions)
        if converted is not None:
            byte, byte_element = converted
            converted_to[byte.name] = byte_element
            operand = byte.name
        operand_names.append(operand)
    lhs_name, rhs_name = operand_names
    if lhs_name not in extractions or rhs_name not in extractions:
        return _no("the fold operands are not the extracted elements")
    lhs, rhs = extractions[lhs_name], extractions[rhs_name]
    element = converted_to.get(lhs.name, lhs.element)
    if element != converted_to.get(rhs.name, rhs.element) or (
        element not in _MMA_HELPERS
    ):
        return _no("the operands are not one fp16/bf16 dtype")
    if len(converted_to) > 1 or any(
        operand.element == _BYTE_ELEMENT and operand.name not in converted_to
        for operand in (lhs, rhs)
    ):
        return _no("a byte operand is not one row converted to the vector's dtype")
    by_name = {p.name: p for p in packets}
    if (
        lhs.packet not in by_name
        or rhs.packet not in by_name
        or lhs.packet == rhs.packet
    ):
        return _no("the extracted elements do not come from the two packets")
    # ---- K-dependent names: the lane variable, the chunk offset, anything
    # read from the thread index, and what depends on them.
    row_names = {row_var} | {name for s in pre if (name := assigned_name(s))}
    k_dependent = {lane_var, k_loop.var}
    changed = True
    while changed:
        changed = False
        for name, value in lane_defs.items():
            if name in k_dependent:
                continue
            if _mentions_thread(value) or _reads(value) & k_dependent:
                k_dependent.add(name)
                changed = True

    def depends_on_row(packet: _Packet) -> bool:
        seeds = _reads(packet.address)
        if packet.predicate is not None:
            seeds |= _reads(packet.predicate)
        return bool(_closure(seeds, lane_defs, set()) & row_names)

    def depends_on_k(expr: ast.expr) -> bool:
        return bool(_closure(_reads(expr), lane_defs, set()) & k_dependent)

    # The lane base: the one lane name of the plain K position
    # ``KOFF + thread_idx()[axis] * V + lane * V``; any other K indexing (a
    # shift, a stride, a reversal) is not the ring's streaming order.
    lane_bases = [
        name
        for name, value in lane_defs.items()
        if _lane_base_axis(value, k_var=k_loop.var, lane_var=lane_var, width=width)
        == thread_axis
    ]
    if len(lane_bases) != 1:
        return _no("the lane body needs one plain K lane base on the thread axis")
    lane_base = lane_bases[0]

    def is_lane_base(coordinate: ast.expr) -> bool:
        bare = _strip_int32(coordinate)
        return isinstance(bare, ast.Name) and bare.id == lane_base

    lhs_packet, rhs_packet = by_name[lhs.packet], by_name[rhs.packet]
    if depends_on_row(lhs_packet) and not depends_on_row(rhs_packet):
        row_packet, vec_packet = lhs_packet, rhs_packet
    elif depends_on_row(rhs_packet) and not depends_on_row(lhs_packet):
        row_packet, vec_packet = rhs_packet, lhs_packet
    else:
        return _no("exactly one packet must depend on the row")
    row_operand = lhs if row_packet is lhs_packet else rhs
    row_is_bytes = row_operand.name in converted_to
    if (
        row_packet.byte_words != row_is_bytes
        or vec_packet.byte_words
        or (converted_to and not row_is_bytes)
    ):
        return _no("only the row operand may be signed bytes, in a word packet")
    if row_is_bytes:
        minimum = _BYTE_ROW_CONVERSIONS[element][1]
        if capability is None or capability < minimum:
            return _no("the device lacks the packed byte conversion")
        # A byte's own select is its packet's guard, per element: the row's
        # predicate, and the element's K bound, which a K of whole packets
        # decides at packet level.  The checks below resolve the guard.
        select, lifted = _packet_predicate(
            row_operand.predicate, definitions, vec_var, width
        )
        guard = {ast.unparse(part) for part in _conjuncts(row_packet.predicate)}
        if not lifted or any(
            ast.unparse(part) not in guard for part in _conjuncts(select)
        ):
            return _no("a byte's select is not its packet's guard")
    w_address = _parse_address(row_packet.address)
    x_address = _parse_address(vec_packet.address)
    if w_address is None or x_address is None or len(w_address.terms) != 2:
        return _no("the packet addresses are not base + coordinate * stride sums")
    w_row_term = w_k_term = None
    for coordinate, dim in w_address.terms:
        if is_lane_base(coordinate):
            if w_k_term is not None:
                return _no("the row packet address has two K coordinates")
            w_k_term = (coordinate, dim)
        elif depends_on_k(coordinate):
            return _no("a row packet coordinate depends on K but is not the K position")
        else:
            w_row_term = (coordinate, dim)
    if w_row_term is None or w_k_term is None:
        return _no("the row packet address needs one row and one K coordinate")
    x_k_dim = None
    for coordinate, dim in x_address.terms:
        if is_lane_base(coordinate):
            if x_k_dim is not None:
                return _no("the vector address has two K coordinates")
            x_k_dim = dim
        elif depends_on_k(coordinate):
            return _no("a vector coordinate depends on K but is not the K position")
        elif _int32_const(coordinate) != 0:
            return _no("the vector address has a non-zero column coordinate")
    if x_k_dim is None:
        return _no("the vector address has no K coordinate")
    w_fake = tensors.get(w_address.tensor)
    x_fake = tensors.get(x_address.tensor)
    if w_fake is None or x_fake is None:
        return _no("the packet tensors are not kernel arguments")
    if x_fake.dtype.itemsize != _VECTOR_ELEM_BYTES or (
        w_fake.dtype != torch.int8 if row_is_bytes else x_fake.dtype != w_fake.dtype
    ):
        return _no("the operand tensors are not one 16-bit dtype (or int8 rows)")
    if w_fake.stride(w_k_term[1]) != 1 or x_fake.stride(x_k_dim) != 1:
        return _no("the operands are not K-contiguous")
    # 16-byte packets: the row stride and both bases must be 16-byte aligned.
    if (w_fake.stride(w_row_term[1]) * w_fake.dtype.itemsize) % _PACKET_BYTES:
        return _no("the row stride is not 16-byte aligned")
    if w_address.tensor not in aligned or x_address.tensor not in aligned:
        return _no("an operand base is not provably 16-byte aligned")
    if any(
        (k_loop.start * fake.dtype.itemsize) % _PACKET_BYTES
        for fake in (w_fake, x_fake)
    ):
        return _no("the K loop does not start at a 16-byte boundary")
    # The K bounds masks: every K-dependent conjunct of the row packet and
    # every conjunct of the vector packet must be ``LANE_BASE < K_stop``,
    # the K loop's own extent, which the ring's zero-filled tail reproduces;
    # an operand without a mask must hold the whole K range.  So must a row
    # operand whose rows a predicate can take out, with or without a K mask:
    # the ring streams the K range of row 0 in the place of such a 16-bit
    # row, and a valid program can mask every row of a table narrower than
    # that.  (Byte rows stream the vector's bytes there and are held to the
    # same extents.)
    row_predicate_parts: list[ast.expr] = []
    k_bounds: dict[str, list[int]] = {"row": [], "vector": []}
    for part in _conjuncts(row_packet.predicate):
        if depends_on_k(part):
            bound = _k_bound(part, lane_base)
            if bound is None:
                return _no("a K-dependent row packet mask is not the plain K bound")
            k_bounds["row"].append(bound)
        else:
            row_predicate_parts.append(part)
    for part in _conjuncts(vec_packet.predicate):
        bound = _k_bound(part, lane_base)
        if bound is None:
            return _no("a vector packet mask is not the plain K bound")
        k_bounds["vector"].append(bound)
    for role, fake, dim in (
        ("row", w_fake, w_k_term[1]),
        ("vector", x_fake, x_k_dim),
    ):
        if any(bound != k_loop.stop for bound in k_bounds[role]):
            return _no(f"the {role} packet's K bound is not the K loop's extent")
        if not k_bounds[role] or (role == "row" and row_predicate_parts):
            size = fake.size(dim)
            if not isinstance(size, int) or size < k_loop.stop:
                return _no(f"the {role} operand does not hold the K range")
    row_predicate = _conjunction(row_predicate_parts)
    # A row that fails its predicate streams other bytes in its place (row
    # 0, or the vector's for byte rows).  Two kinds of conjunct need no more
    # than that: one that every store carries (the
    # row tile's own mask: the row is never stored), and the load's bound on
    # the row index, which only an index outside the operand fails (not a
    # valid program: eager PyTorch raises).  A row that fails any other (an
    # ``extra_mask``) is stored, as a row of zeros.
    row_mask = _conjunction(
        [
            part
            for part in row_predicate_parts
            if not (
                _is_row_bound(part, w_row_term[0], w_fake.size(w_row_term[1]))
                or _guards_every_effect(post, ast.dump(part))
            )
        ]
    )
    seeds = _reads(w_row_term[0])
    if row_predicate is not None:
        seeds |= _reads(row_predicate)
    needed = _closure(seeds, lane_defs, set())
    if needed & k_dependent:
        return _no("the row index depends on K")
    row_index_slice = [s for s in lane_stmts if assigned_name(s) in needed]
    # A masked load reads without its branch: a 16-bit row that fails its
    # predicate streams row 0 of the row operand, and a masked gather of the
    # row's statements reads its tensor's first element (``_AddressSelect``).
    # A valid program can mask every element of an empty tensor, so each of
    # these tensors must hold one: by its static extents, and in every call
    # that the code serves (``nonempty``: code that runs without the
    # binding's dispatch guards can meet a static extent that came from a
    # size only the binding fixes).  The row operand of byte rows is held to
    # the same, though their failing rows read the vector.
    unmasked = {w_address.tensor} if row_predicate is not None else set()
    for row_stmt in (*pre, *row_index_slice, *post):
        for node in ast.walk(row_stmt):
            gather = _masked_gather(node)
            if gather is not None:
                unmasked.add(gather[2].tensor)
    for name in sorted(unmasked):
        fake = tensors.get(name)
        if (
            fake is None
            or name not in nonempty
            or not all(isinstance(size, int) and size >= 1 for size in fake.size())
        ):
            return _no(
                f"a masked load reads the first element of {name}, which may be empty"
            )
    if row_is_bytes:
        # Rows of bytes had no ring before this one, and with it they read
        # nothing that the code without the ring does not reach.  A row that
        # fails its predicate streams bytes of the vector in its place
        # (``_emit_ring``).  A masked gather of the row's statements still
        # reads its tensor's first element where its mask fails, so the
        # first row of the launch -- block 0, lane 0 -- has to make that
        # load by its position: the first element then lies at or before
        # one that the launch reads anyway, whatever the extents of the
        # trace stand for in the call at hand.  A mask that the first row
        # can fail (on data, on an argument, the bound of a loaded index)
        # shows no such load, and neither does a row loop that is not a
        # statement of the kernel itself, which block 0 need not run
        # (``first_row`` is None): there the rows keep the code without the
        # ring.
        gathers: list[tuple[list[ast.expr], _Address]] = []
        for under, value, address in _gathers_with_guards(
            (*pre, *row_index_slice, *post)
        ):
            if under is None:
                return _no(
                    f"a masked gather of {address.tensor} in a ring over byte "
                    "rows runs under an else or a loop"
                )
            gathers.append(([*under, *_conjuncts(value.test)], address))
        if gathers and first_row is None:
            return _no("a masked gather of a ring over byte rows is in a nested loop")
        at_first_row = {**(first_row or {}), row_var: ast.Constant(value=0)}
        for predicate, address in gathers:
            if not _made_by_the_first_row(predicate, at_first_row):
                return _no(
                    f"a masked gather of {address.tensor} in a ring over byte "
                    "rows is not one that the launch's first row makes"
                )
    # ---- the reduce of the fold and ``ACC = ACC + DOT``: the statements
    # after the element loop (in the lane body and after the lane loop).
    tail = [*lane_tail, *trailing]
    aliases: dict[str, str] = {}
    for pre_stmt in pre:
        if isinstance(pre_stmt, ast.Assign) and isinstance(pre_stmt.value, ast.Name):
            name = assigned_name(pre_stmt)
            if name is not None:
                aliases[name] = pre_stmt.value.id
    reduce_target: str | None = None
    if not tail:
        return _no("no statements after the element loop")
    for t_stmt in tail[:-1]:
        name = assigned_name(t_stmt)
        if name is None:
            return _no("a statement after the element loop is not an assignment")
        assert isinstance(t_stmt, ast.Assign)
        value = t_stmt.value
        if isinstance(value, ast.Call) and _is_sum_reduction(value, vfold):
            if reduce_target is not None:
                return _no("two reductions of the fold")
            reduce_target = name
            continue
        if isinstance(value, ast.Name):
            aliases[name] = value.id
            continue
        if not _is_pure_assignment(t_stmt):
            return _no("an impure statement after the element loop")
    acc_stmt = tail[-1]
    acc = assigned_name(acc_stmt)
    if (
        acc is None
        or reduce_target is None
        or not isinstance(acc_stmt, ast.Assign)
        or not isinstance(acc_stmt.value, ast.BinOp)
        or not isinstance(acc_stmt.value.op, ast.Add)
    ):
        return _no("the chunk does not end with ACC = ACC + DOT")

    value = acc_stmt.value
    if not (isinstance(value.left, ast.Name) and isinstance(value.right, ast.Name)):
        return _no("the accumulate operands are not names")
    operands = {
        resolve_alias(value.left.id, aliases),
        resolve_alias(value.right.id, aliases),
    }
    if operands != {acc, reduce_target}:
        return _no("the accumulate is not ACC + the reduced fold")
    # The accumulator starts in the row prologue (any pure value: it is added
    # to the ring's dot at the end) and is stored after the K loop.
    if not any(assigned_name(s) == acc for s in pre):
        return _no("the accumulator is not initialized in the row prologue")
    if not post or not any(acc in _reads(s) for s in post):
        return _no("the accumulator is not read after the K loop")
    # The stores may read the accumulator (the epilogue provides it) but no
    # other value the K loop computed (those are gone with the loop).
    forbidden = {k_loop.var, *_assigned_names(k_loop.loop.body)} - {acc}
    for post_stmt in post:
        if not isinstance(post_stmt, (ast.Assign, ast.Expr, ast.If)):
            return _no("a statement after the K loop is not an assignment, call or if")
        if _has_cross_lane(post_stmt) or _mentions_thread(post_stmt):
            return _no("a statement after the K loop communicates across lanes")
        if _reads(post_stmt) & forbidden:
            return _no("a statement after the K loop reads the K loop's values")
        for node in ast.walk(post_stmt):
            if isinstance(node, (ast.For, ast.While)):
                return _no("a loop after the K loop")
    return _Match(
        row_loop=stmt,
        row_var=row_var,
        pre=pre,
        acc=acc,
        k_loop=k_loop,
        post=post,
        row_index_slice=row_index_slice,
        row_index=w_row_term[0],
        row_predicate=row_predicate,
        row_mask=row_mask,
        w_name=w_address.tensor,
        w_row_dim=w_row_term[1],
        w_k_dim=w_k_term[1],
        x_name=x_address.tensor,
        x_k_dim=x_k_dim,
        element=element,
        k_width=width,
        row_bytes=w_fake.dtype.itemsize,
        wide_rows=not all(
            isinstance(extent, int) and abs(extent) <= _INT32_MAX
            for extent in (
                w_fake.size(w_row_term[1]),
                w_fake.stride(w_row_term[1]),
            )
        ),
    )


# ---------------------------------------------------------------------------
# rewriting


class _Renamer(ast.NodeTransformer):
    """Rename the names of ``mapping`` in place (the nodes stay what they are:
    the kernel's own statements carry source locations)."""

    def __init__(self, mapping: dict[str, str]) -> None:
        self.mapping = mapping

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.mapping:
            node.id = self.mapping[node.id]
        return node


_PDL_WAIT = "cute.arch.griddepcontrol_wait"
_PDL_RELEASE = "cute.arch.griddepcontrol_launch_dependents"


def _is_call_statement(stmt: ast.AST, name: str) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and ast.unparse(stmt.value.func) == name
    )


def _uses_pdl(body: Sequence[ast.stmt]) -> bool:
    return any(
        isinstance(node, ast.Call) and ast.unparse(node.func) == _PDL_WAIT
        for stmt in body
        for node in ast.walk(stmt)
    )


def _without_entry_release(body: list[ast.stmt]) -> list[ast.stmt]:
    """``body`` without the generic early release of the dependents: the
    plain ``griddepcontrol_launch_dependents()`` after the kernel's wait
    (``cute_pdl_release`` entry) or ahead of it (``launch``), or the
    last-wave guard around it.  The
    ring releases after its last MMA instead (as the warp_mma family does):
    released at entry, the dependents' CTAs take the slots the ring's CTAs
    leave free and the kernel reads 55 us instead of 46 on gather_gemv
    (8, 8192, 2) with 7 CTAs per SM."""
    result: list[ast.stmt] = []
    for stmt in body:
        if _is_call_statement(stmt, _PDL_RELEASE):
            continue
        if (
            isinstance(stmt, ast.If)
            and len(stmt.body) == 1
            and _is_call_statement(stmt.body[0], _PDL_RELEASE)
            and all(isinstance(s, ast.Pass) for s in stmt.orelse)
        ):
            continue
        result.append(stmt)
    return result


def _masked_gather(stmt: ast.AST) -> tuple[ast.IfExp, ast.expr, _Address] | None:
    """``(value, ADDR, the parsed address)`` of
    ``X = (ADDR).load() if COND else ZERO`` with an indexed address (None:
    another statement)."""
    if not isinstance(stmt, ast.Assign):
        return None
    value = stmt.value
    if not (
        isinstance(value, ast.IfExp)
        and isinstance(value.body, ast.Call)
        and isinstance(value.body.func, ast.Attribute)
        and value.body.func.attr == "load"
        and not value.body.args
        and not value.body.keywords
        and isinstance(value.orelse, ast.Call)
        and len(value.orelse.args) == 1
        and isinstance(value.orelse.args[0], ast.Constant)
        and value.orelse.args[0].value == 0
    ):
        return None
    pointer = value.body.func.value
    address = _parse_address(pointer)
    if address is None or not address.terms:
        return None
    return value, pointer, address


class _AddressSelect(ast.NodeTransformer):
    """``X = (ADDR).load() if COND else ZERO`` ->
    ``T = (ADDR if COND else BASE).load(); X = T if COND else ZERO``.

    The row prologue's gathers are masked on the value, which the DSL lowers
    to a branch around the load; the rewrite loads unconditionally from the
    masked address (the tensor's own base with zero offsets, in bounds for a
    tensor that holds an element, which the matcher requires of these:
    ``_match_row_loop``) and keeps the value select, so every mask -- the
    bounds mask and an ``extra_mask`` alike -- yields exactly what the
    lowering yielded, and the prologue is straight-line."""

    def __init__(self, new_var: Callable[[str], str]) -> None:
        self.new_var = new_var

    def visit_Assign(self, node: ast.Assign) -> ast.AST | list[ast.AST]:
        gather = _masked_gather(node)
        if gather is None:
            return node
        value, pointer, address = gather
        base = f"{address.tensor}.iterator" + "".join(
            f" + cutlass.Int32(0) * cutlass.Int32({address.tensor}.layout.stride[{dim}])"
            for _, dim in address.terms
        )
        safe = ast.parse(base, mode="eval").body
        loaded = self.new_var("_ring_gather")
        load = ast.Assign(
            targets=[ast.Name(id=loaded, ctx=ast.Store())],
            value=ast.Call(
                func=ast.Attribute(
                    value=ast.IfExp(test=value.test, body=pointer, orelse=safe),
                    attr="load",
                    ctx=ast.Load(),
                ),
                args=[],
                keywords=[],
            ),
            lineno=node.lineno,
        )
        node.value = ast.IfExp(
            test=value.test,
            body=ast.Name(id=loaded, ctx=ast.Load()),
            orelse=value.orelse,
        )
        return [load, node]


def _copy_statement(stmt: ast.stmt) -> ast.stmt:
    """A plain-AST copy of ``stmt`` (through its source text; the kernel's
    extended nodes are not deep-copyable)."""
    return ast.parse(ast.unparse(stmt)).body[0]


def _instantiate(
    statements: Sequence[ast.stmt],
    mapping: dict[str, str],
    indent: str,
    new_var: Callable[[str], str],
) -> list[str]:
    lines: list[str] = []
    renamer = _Renamer(mapping)
    select = _AddressSelect(new_var)
    for stmt in statements:
        module = ast.Module(body=[_copy_statement(stmt)], type_ignores=[])
        module = select.visit(module)
        for copied in module.body:
            renamer.visit(copied)
            for line in ast.unparse(copied).split("\n"):
                lines.append(indent + line)
    return lines


def _rename_expr(expr: ast.expr, mapping: dict[str, str]) -> str:
    copied = ast.parse(ast.unparse(expr), mode="eval").body
    return ast.unparse(_Renamer(mapping).visit(copied))


def _assigned_names(statements: Sequence[ast.stmt]) -> list[str]:
    names: list[str] = []
    for stmt in statements:
        for node in ast.walk(stmt):
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
                if node.id not in names:
                    names.append(node.id)
    return names


def _emit_ring(
    match: _Match,
    *,
    rows: int,
    chunk: int,
    stages: int,
    split: str,
    threads: int,
    thread_axis: int,
    pdl: bool,
    new_var: Callable[[str], str],
) -> tuple[list[ast.stmt], list[ast.stmt]]:
    """``(prologue, replacement)``: the kernel-level shared-memory allocation
    and the statements that replace the row lane loop (``pdl``: the kernel
    is a programmatic dependent and releases its own dependents after the
    ring's last MMA)."""
    # The row index and the row stride are read in 32 bits where the row
    # operand's extents fit them (their product is 64-bit either way), and
    # in 64 bits where it has 2**31 rows or a row stride of 2**31 elements
    # or more.
    ix = "cutlass.Int64" if match.wide_rows else "cutlass.Int32"
    # Bytes of an element, of a chunk and 16-byte packets of a chunk: of a
    # row (``es``, ``bkb``, ``cpr``) and of the 16-bit vector (``xes``,
    # ``xkb``, ``xcpr``).  Byte rows (``es == 1``) convert on the way from
    # the ring to the fragments.
    es = match.row_bytes
    xes = _VECTOR_ELEM_BYTES
    byte_rows = es == 1
    warps = threads // 32
    bkb = chunk * es
    xkb = chunk * xes
    cpr = bkb // _PACKET_BYTES
    xcpr = xkb // _PACKET_BYTES
    pk = rows * cpr
    pt = pk // threads
    ks = chunk // _K_STEP
    am = rows // _ATOM_ROWS
    a_stage = rows * bkb
    x_stage = xkb
    x_off = stages * a_stage
    red_off = x_off + stages * x_stage
    k0, k1 = match.k_loop.start, match.k_loop.stop
    k_extent = k1 - k0
    nchunk = -(-k_extent // chunk)
    k_bytes = k_extent * es
    xk_bytes = k_extent * xes
    if split == "k":
        ksw = ks // warps
        atoms = list(range(am))
    else:
        ksw = ks
        atoms = list(range(am // warps))
    helper = _MMA_HELPERS[match.element]
    v = new_var
    smem, sb = v("_ring_smem"), v("_ring_sb")
    tidx, warp, lane = v("_ring_tidx"), v("_ring_warp"), v("_ring_lane")
    g, c, l8, lq = v("_ring_g"), v("_ring_c"), v("_ring_l8"), v("_ring_lq")
    wg, xg, wrb = v("_ring_wg"), v("_ring_xg"), v("_ring_wrb")
    smem_bytes = ring_mma_smem_bytes(
        rows=rows,
        chunk=chunk,
        stages=stages,
        threads=threads,
        split=split,
        elem_bytes=es,
    )
    prologue = [
        f"{smem} = cute.arch.alloc_smem(cutlass.Uint8, {smem_bytes}, alignment=128)",
        f"{sb} = cutlass.Int32({smem}.toint())",
    ]
    L: list[str] = []
    emit = L.append
    emit(f"{tidx} = cutlass.Int32(cute.arch.thread_idx()[{thread_axis}])")
    if warps > 1:
        emit(f"{warp} = cute.arch.make_warp_uniform(cute.arch.warp_idx())")
    else:
        emit(f"{warp} = cutlass.Int32(0)")
    emit(f"{lane} = {tidx} % 32")
    emit(f"{g} = {lane} // 4")
    emit(f"{c} = {lane} % 4")
    emit(f"{l8} = {lane} % 8")
    emit(f"{lq} = {lane} // 8")
    emit(f"{wg} = {match.w_name}.iterator.toint()")
    emit(f"{xg} = {match.x_name}.iterator.toint()")
    emit(
        f"{wrb} = cutlass.Int64({ix}({match.w_name}.layout.stride[{match.w_row_dim}])) * {es}"
    )
    sync = "cute.arch.barrier()" if warps > 1 else "cute.arch.sync_warp()"
    # ---- the thread's packets: packet ``p = tidx + j * threads`` is row
    # ``p // cpr``, 16-byte column ``p % cpr`` (a warp instruction reads one
    # row's contiguous bytes).  With whole rows per pass the column is one
    # per thread and the rows sit at immediate offsets; with whole passes per
    # row the rows are constants.
    r0, pc0 = v("_ring_r0"), v("_ring_pc0")
    emit(f"{r0} = {tidx} // {cpr}")
    emit(f"{pc0} = {tidx} % {cpr}")
    if threads % cpr == 0:
        rpp = threads // cpr
        row_exprs = [f"({r0} + {j * rpp})" if j else r0 for j in range(pt)]
        col_exprs = [pc0] * pt
    else:
        q = cpr // threads
        row_exprs = [str(j // q) for j in range(pt)]
        col_exprs = [
            f"({tidx} + {(j % q) * threads})" if j % q else tidx for j in range(pt)
        ]
    # ---- the row pointers: the row prologue and the row index statements
    # instantiated once per distinct packet row of the thread.  A row that
    # its load masks off streams row 0's bytes, which the matcher saw the
    # operand holds; where such a row is stored, the epilogue gives it the
    # value of the zeros the load reads (``row_mask``).  A byte row streams
    # bytes of the vector there instead: as many as the row's K range has,
    # from the start of the vector's own K range, whose 16-bit elements
    # every row lane of the code without the ring reads under no mask but
    # the K bound.  The launch reads those bytes in either code.  The
    # trace's extents of the row operand vouch for nothing in a call that
    # the binding's key does not tell apart (KNOWN_GAPS.md,
    # dispatch-does-not-key-guarded-values), and rows of bytes had no ring,
    # and no read of row 0, before this one.  The base alone is selected:
    # the index of such a row is 0, and the vector's base carries what its
    # K range starts later than the row's, in bytes.
    slice_names = _assigned_names([*match.pre, *match.row_index_slice])
    rowptr_of: dict[str, str] = {}
    for jr, row in enumerate(dict.fromkeys(row_exprs)):
        mapping = {name: v(f"{name}_p{jr}") for name in slice_names}
        mapping[match.row_var] = v(f"_ring_prow{jr}")
        emit(f"{mapping[match.row_var]} = {row}")
        L.extend(_instantiate([*match.pre, *match.row_index_slice], mapping, "", v))
        rowidx = v(f"_ring_rowidx{jr}")
        index_text = _rename_expr(match.row_index, mapping)
        base = wg
        if match.row_predicate is not None:
            pred_text = _rename_expr(match.row_predicate, mapping)
            emit(f"{rowidx} = {ix}({index_text}) if {pred_text} else {ix}(0)")
            if byte_rows:
                x_base_of_rows = xg
                if k0:
                    x_base_of_rows = f"{xg} + cutlass.Int64({k0 * (xes - es)})"
                base = f"({wg} if {pred_text} else {x_base_of_rows})"
        else:
            emit(f"{rowidx} = {ix}({index_text})")
        rowptr = v(f"_ring_rowptr{jr}")
        emit(
            f"{rowptr} = {base} + cutlass.Int64({rowidx}) * {wrb} + cutlass.Int64({k0 * es})"
        )
        rowptr_of[row] = rowptr
    soffs: list[str] = []
    for j in range(pt):
        soff = v(f"_ring_soff{j}")
        swz = _swizzled_chunk(row_exprs[j], col_exprs[j], cpr)
        emit(f"{soff} = {row_exprs[j]} * {bkb} + {swz} * {_PACKET_BYTES}")
        soffs.append(soff)
    xpt = -(-xcpr // threads)
    xidx: list[tuple[str, bool]] = []
    for jx in range(xpt):
        name = v(f"_ring_xi{jx}")
        emit(f"{name} = {tidx} + {jx * threads}" if jx else f"{name} = {tidx}")
        xidx.append((name, jx * threads + threads > xcpr))
    x_base = v("_ring_xbase")
    emit(f"{x_base} = {xg} + cutlass.Int64({k0 * xes})")

    def k_offset(
        chunk_text: str, chunk_bytes: int, extent_bytes: int, packet: str
    ) -> str:
        """The byte offset along K of ``packet`` of a chunk, as an Int64.
        Where the operand has 2**31 bytes or more along K (``extent_bytes``)
        the product of the chunk index and its bytes does not fit in 32
        bits: the index is widened before the multiplication."""
        if extent_bytes > _INT32_MAX:
            return (
                f"(cutlass.Int64({chunk_text}) * {chunk_bytes} "
                f"+ cutlass.Int64({packet} * {_PACKET_BYTES}))"
            )
        return f"cutlass.Int64(({chunk_text}) * {chunk_bytes} + {packet} * {_PACKET_BYTES})"

    def issue(
        chunk_text: str, slot: int, indent: str, static_chunk: int | None
    ) -> None:
        # Bytes of the chunk inside K (the last chunk may be partial), of a
        # row and of the vector.
        remaining = x_remaining = None
        if static_chunk is not None:
            remaining = min(bkb, k_bytes - static_chunk * bkb)
            x_remaining = min(xkb, xk_bytes - static_chunk * xkb)
        partial = remaining is not None and remaining < bkb
        for j in range(pt):
            col = col_exprs[j]
            dst = f"{sb} + {slot * a_stage} + {soffs[j]}"
            src = (
                f"{rowptr_of[row_exprs[j]]} + {k_offset(chunk_text, bkb, k_bytes, col)}"
            )
            if partial:
                assert remaining is not None
                nbytes = (
                    f"(cutlass.Int32({_PACKET_BYTES}) if {col} * {_PACKET_BYTES} + {_PACKET_BYTES} <= {remaining} "
                    f"else (cutlass.Int32({remaining}) - {col} * {_PACKET_BYTES} "
                    f"if {col} * {_PACKET_BYTES} < {remaining} else cutlass.Int32(0)))"
                )
                emit(f"{indent}_cute_ring_cp_async_16_zfill({dst}, {src}, {nbytes})")
            else:
                emit(f"{indent}_cute_ring_cp_async_16({dst}, {src})")
        for name, guard in xidx:
            inner = indent
            if guard:
                emit(f"{indent}if {name} < {xcpr}:")
                inner = indent + "    "
            dst = f"{sb} + {x_off + slot * x_stage} + {name} * {_PACKET_BYTES}"
            src = f"{x_base} + {k_offset(chunk_text, xkb, xk_bytes, name)}"
            if partial:
                assert x_remaining is not None
                nbytes = (
                    f"(cutlass.Int32({_PACKET_BYTES}) if {name} * {_PACKET_BYTES} + {_PACKET_BYTES} <= {x_remaining} "
                    f"else (cutlass.Int32({x_remaining}) - {name} * {_PACKET_BYTES} "
                    f"if {name} * {_PACKET_BYTES} < {x_remaining} else cutlass.Int32(0)))"
                )
                emit(f"{inner}_cute_ring_cp_async_16_zfill({dst}, {src}, {nbytes})")
            else:
                emit(f"{inner}_cute_ring_cp_async_16({dst}, {src})")
        emit(f"{indent}cute.arch.cp_async_commit_group()")

    # ---- accumulators and fragment lane terms.
    accs = {a: [v(f"_ring_acc{a}_{i}") for i in range(4)] for a in atoms}
    for a in atoms:
        emit("; ".join(f"{name} = cutlass.Float32(0.0)" for name in accs[a]))
    # The lane's row of an atom: the ldmatrix row of a 16-bit tile, or the
    # fragment's own row group for byte rows, which a lane reads as the
    # words of its rows ``g`` and ``g + 8``.
    arow, achunk = v("_ring_arow"), v("_ring_achunk")
    if byte_rows:
        emit(f"{arow} = {g}")
    else:
        emit(f"{arow} = {l8} + 8 * ({lq} % 2)")
        emit(f"{achunk} = {lq} // 2")
    aoffs: dict[int, str] = {}
    kst0 = wam0 = ""
    if split == "k":
        kst0 = v("_ring_kst0")
        emit(f"{kst0} = {warp} * {ksw}")
        for a in atoms:
            aoffs[a] = v(f"_ring_aoff{a}")
            emit(f"{aoffs[a]} = ({a * _ATOM_ROWS} + {arow}) * {bkb}")
    else:
        wam0 = v("_ring_wam0")
        emit(f"{wam0} = {warp} * {len(atoms)}")
        for a in atoms:
            aoffs[a] = v(f"_ring_aoff{a}")
            emit(f"{aoffs[a]} = (({wam0} + {a}) * {_ATOM_ROWS} + {arow}) * {bkb}")
    # The column swizzle depends on the lane row only (atom rows are
    # multiples of 16, and rows ``g`` and ``g + 8`` swizzle alike): one term
    # per K step of the warp.  A K step is two packets of a 16-bit row, the
    # ldmatrix chunk choosing between them, and one packet of a byte row.
    swzs: list[str] = []
    for st in range(ksw):
        st_expr = f"({kst0} + {st})" if split == "k" else str(st)
        name = v(f"_ring_swz{st}")
        column = st_expr if byte_rows else f"(2 * {st_expr} + {achunk})"
        emit(f"{name} = {_swizzled_chunk(arow, column, cpr)} * {_PACKET_BYTES}")
        swzs.append(name)
    # The lane's share of a K step: columns ``2c, 2c + 1`` and ``2c + 8,
    # 2c + 9`` of the fragments.  A 16-bit tile holds them where ldmatrix
    # reads them, and the vector's words sit at ``4c`` and ``16 + 4c``.  A
    # byte row gives the lane the word of its bytes ``4c .. 4c + 3``, so the
    # vector's words are those of elements ``4c .. 4c + 3``, at ``8c`` and
    # ``8c + 4``: one permutation of the step's K for both operands.
    boff = v("_ring_boff")
    emit(f"{boff} = {c} * 4")
    xoff, x_second = boff, 16
    if byte_rows:
        xoff = v("_ring_xoff")
        emit(f"{xoff} = {c} * 8")
        x_second = 4
    a_regs = [v(f"_ring_a{i}") for i in range(4)]
    b0, b1 = v("_ring_b0"), v("_ring_b1")
    w_lo, w_hi = v("_ring_wlo"), v("_ring_whi")
    convert = _BYTE_ROW_CONVERSIONS[match.element][0] if byte_rows else ""

    def compute(slot: int, indent: str) -> None:
        a_slot = f"{sb} + {slot * a_stage}"
        x_slot = f"{sb} + {x_off + slot * x_stage}"
        for st in range(ksw):
            if split == "k":
                b_base = f"{x_slot} + ({kst0} + {st}) * 32 + {xoff}"
            else:
                b_base = f"{x_slot} + {st * 32} + {xoff}"
            emit(f"{indent}{b0} = _cute_ring_lds_b32({b_base})")
            emit(f"{indent}{b1} = _cute_ring_lds_b32({b_base} + {x_second})")
            for a in atoms:
                if byte_rows:
                    word = f"{a_slot} + {aoffs[a]} + {swzs[st]} + {boff}"
                    emit(f"{indent}{w_lo} = _cute_ring_lds_b32({word})")
                    emit(f"{indent}{w_hi} = _cute_ring_lds_b32({word} + {8 * bkb})")
                    emit(f"{indent}{a_regs[0]}, {a_regs[2]} = {convert}({w_lo})")
                    emit(f"{indent}{a_regs[1]}, {a_regs[3]} = {convert}({w_hi})")
                else:
                    emit(
                        f"{indent}{', '.join(a_regs)} = _cute_ring_ldmatrix_x4("
                        f"{a_slot} + {aoffs[a]} + {swzs[st]})"
                    )
                acc = ", ".join(accs[a])
                emit(
                    f"{indent}{acc} = {helper}({', '.join(a_regs)}, {b0}, {b1}, {acc})"
                )

    # ---- the ring: STAGES - 1 chunks ahead, a dynamic loop over whole groups
    # of STAGES chunks, then a peeled tail with static slot indices.
    for s in range(stages - 1):
        if s < nchunk:
            issue(str(s), s, "", s)
        else:
            emit("cute.arch.cp_async_commit_group()")
    tail = stages + (nchunk - stages) % stages if nchunk >= stages else nchunk
    main = nchunk - tail
    if main > 0:
        i = v("_ring_i")
        emit(
            f"for {i} in range(cutlass.Int32(0), cutlass.Int32({main}), cutlass.Int32({stages})):"
        )
        for s in range(stages):
            emit(f"    cute.arch.cp_async_wait_group({stages - 2})")
            emit(f"    {sync}")
            issue(f"{i} + {s + stages - 1}", (s + stages - 1) % stages, "    ", None)
            compute(s, "    ")
    for s in range(tail):
        ch = main + s
        emit(f"cute.arch.cp_async_wait_group({stages - 2})")
        emit(sync)
        if ch + stages - 1 < nchunk:
            issue(str(ch + stages - 1), (s + stages - 1) % stages, "", ch + stages - 1)
        else:
            emit("cute.arch.cp_async_commit_group()")
        compute(s % stages, "")
    if pdl:
        # The last MMA is issued: let the next kernel launch while this CTA
        # runs its epilogue (its own wait orders it after our stores).
        emit(f"{_PDL_RELEASE}()")
    # ---- epilogue: every row's value through the row prologue (which sets
    # the accumulator's start) and the stores.
    # The stores need the accumulator's start and whatever row prologue
    # values they read (the row index, a bias): that backward slice of the
    # prologue, not the row gather the packets needed.  A row with a mask
    # needs the mask as well, through the row index statements it reads: the
    # row is decided here, where it is stored, so that the ring carries no
    # per-row state.
    epilogue_stmts = list(match.pre)
    epilogue_seeds = {match.acc} | {
        name for stmt in match.post for name in _reads(stmt)
    }
    if match.row_mask is not None:
        epilogue_stmts += match.row_index_slice
        epilogue_seeds |= _reads(match.row_mask)
    needed_by_post = _closure(
        epilogue_seeds,
        {
            name: stmt.value  # type: ignore[attr-defined]
            for stmt in epilogue_stmts
            if (name := assigned_name(stmt)) is not None
        },
        set(),
    )
    epilogue_pre = [
        stmt for stmt in epilogue_stmts if assigned_name(stmt) in needed_by_post
    ]
    post_names = _assigned_names([*epilogue_pre, *match.post])

    def zero_row_dot(value: str, mask: str, tag: str, indent: str) -> None:
        # ``value`` holds the dot of row 0, which the row streamed.  A row
        # that fails ``mask`` reads as zeros, whose dot with the vector
        # is +0.0, or NaN where the vector holds an infinity or a NaN (zero
        # times it).  ``value - value`` is that wherever the dot of row 0 is
        # finite, since the vector then is.  A dot that is not finite says
        # nothing about the vector (row 0 can hold an infinity or a NaN, and
        # finite bf16 operands can overflow fp32): it is settled by the
        # products of zero with the vector's elements, up to the first that
        # is not finite.
        kz = v(f"_ring_kz_{tag}")
        emit(f"{indent}if not ({mask}):")
        emit(f"{indent}    {value} = {value} - {value}")
        emit(f"{indent}    if {value} != {value}:")
        emit(f"{indent}        {value} = cutlass.Float32(0.0)")
        emit(f"{indent}        {kz} = cutlass.Int32({k0})")
        emit(f"{indent}        while {kz} < {k1}:")
        element = (
            f"({match.x_name}.iterator + cutlass.Int32({kz}) "
            f"* cutlass.Int32({match.x_name}.layout.stride[{match.x_k_dim}])).load()"
        )
        emit(
            f"{indent}            {value} = {value} + cutlass.Float32(0.0) * cutlass.Float32({element})"
        )
        emit(
            f"{indent}            {kz} = {kz} + 1 if {value} == {value} else cutlass.Int32({k1})"
        )

    def epilogue(row_text: str, acc_text: str, tag: str, indent: str) -> None:
        mapping = {name: v(f"{name}_{tag}") for name in post_names}
        mapping[match.row_var] = v(f"_ring_row_{tag}")
        emit(f"{indent}{mapping[match.row_var]} = {row_text}")
        L.extend(_instantiate(epilogue_pre, mapping, indent, v))
        acc_name = mapping[match.acc]
        if match.row_mask is not None:
            # A row that its load masks off by an ``extra_mask`` is stored
            # all the same.
            value = v(f"_ring_val_{tag}")
            emit(f"{indent}{value} = {acc_text}")
            zero_row_dot(value, _rename_expr(match.row_mask, mapping), tag, indent)
            acc_text = value
        emit(f"{indent}{acc_name} = {acc_name} + {acc_text}")
        L.extend(_instantiate(match.post, mapping, indent, v))

    if split == "k":
        red = v("_ring_red")
        emit(f"{red} = {sb} + {red_off} + {warp} * {rows * 4}")
        emit(f"if {c} == 0:")
        for a in atoms:
            emit(
                f"    _cute_ring_sts_f32({red} + ({a * _ATOM_ROWS} + {g}) * 4, {accs[a][0]})"
            )
            emit(
                f"    _cute_ring_sts_f32({red} + ({a * _ATOM_ROWS + 8} + {g}) * 4, {accs[a][2]})"
            )
        emit(sync)
        for jr in range(-(-rows // threads)):
            row = f"({tidx} + {jr * threads})" if jr else tidx
            indent = ""
            if jr * threads + threads > rows:
                emit(f"if {row} < {rows}:")
                indent = "    "
            tot = v(f"_ring_tot{jr}")
            emit(f"{indent}{tot} = _cute_ring_lds_f32({sb} + {red_off} + {row} * 4)")
            for w in range(1, warps):
                emit(
                    f"{indent}{tot} = {tot} + _cute_ring_lds_f32({sb} + {red_off + w * rows * 4} + {row} * 4)"
                )
            epilogue(row, tot, f"e{jr}", indent)
    else:
        emit(f"if {c} == 0:")
        for a in atoms:
            row_lo = f"(({wam0} + {a}) * {_ATOM_ROWS} + {g})"
            epilogue(row_lo, accs[a][0], f"e{a}lo", "    ")
            epilogue(f"({row_lo} + 8)", accs[a][2], f"e{a}hi", "    ")
    prologue_stmts = ast.parse("\n".join(prologue)).body
    body_stmts = ast.parse(textwrap.dedent("\n".join(L))).body
    return prologue_stmts, body_stmts


def _candidate_row_loops(
    statements: list[ast.stmt], *, rows: int, chunk: int, k_block_var: str | None
) -> list[tuple[list[ast.stmt], int]]:
    """``(parent list, index)`` of every lane loop of ``rows`` trips holding a
    K device loop of ``chunk`` steps (a structural scan that touches nothing)."""
    found: list[tuple[list[ast.stmt], int]] = []
    for index, stmt in enumerate(statements):
        if (
            _is_lane_loop(stmt)
            and isinstance(stmt, ast.For)
            and _plain_range_extent(stmt) == rows
            and any(
                _match_device_loop(inner, k_block_var, chunk) is not None
                for inner in stmt.body
            )
        ):
            found.append((statements, index))
            continue
        if isinstance(stmt, (ast.For, ast.While, ast.If, ast.With)):
            for field in ("body", "orelse"):
                nested = getattr(stmt, field, None)
                if nested:
                    found.extend(
                        _candidate_row_loops(
                            nested, rows=rows, chunk=chunk, k_block_var=k_block_var
                        )
                    )
    return found


def _attributed_copy(stmt: ast.stmt) -> ast.stmt | None:
    """A plain-AST copy of ``stmt`` carrying the lane-loop markers of its
    loops (the kernel's extended nodes are not deep-copyable; the match works
    on the copy so a declined candidate is never touched)."""
    copied = ast.parse(ast.unparse(stmt)).body[0]
    originals = [node for node in ast.walk(stmt) if isinstance(node, ast.For)]
    copies = [node for node in ast.walk(copied) if isinstance(node, ast.For)]
    if len(originals) != len(copies):
        return None
    for original, copy_node in zip(originals, copies, strict=True):
        if ast.unparse(original.target) != ast.unparse(copy_node.target):
            return None
        marker = getattr(original, HELION_LANE_LOOP_VAR_ATTR, None)
        if marker:
            setattr(copy_node, HELION_LANE_LOOP_VAR_ATTR, marker)
    return copied


def ring_mma_dot(
    body: list[ast.stmt],
    *,
    thread_block_dims: tuple[int, int, int] | None,
    rows: int | None,
    chunk: int | None,
    stages: int,
    split: str,
    k_block_var: str | None,
    tensors: dict[str, torch.Tensor],
    aligned: set[str],
    nonempty: set[str],
    new_var: Callable[[str], str],
    rows_block_var: str | None = None,
    rename_groups: dict[str, str] | None = None,
    smem_budget: int = RING_SMEM_BUDGET,
    target_device_capability: tuple[int, int] | None = None,
) -> tuple[list[ast.stmt], bool]:
    """Rewrite the matching GEMV row loop of ``body`` onto the cp.async ring;
    ``(body, fired)``.  Declines (``fired`` False, ``body`` untouched) when
    the thread block is not ``(T, 1, 1)``, when the geometry cannot run the
    ring, when the body does not hold exactly one candidate row loop or when
    that loop does not match.  ``tensors`` maps the kernel's tensor argument
    names to their fake tensors, ``aligned`` names those whose base is
    provably 16-byte aligned, ``nonempty`` those that hold an element in
    every call the code serves, ``rows_block_var`` is the variable of the row
    tile's block size, ``rename_groups`` maps variable names to the canonical
    names the final print gives them and ``smem_budget`` is the device's
    per-CTA shared memory."""
    if thread_block_dims is None or rows is None or chunk is None:
        return body, False
    # The K threads are the one non-unit thread axis (the generic lowering
    # drops unit axes, so a ``num_threads`` of ``[1, T]`` is a ``(T, 1, 1)``
    # block, but the rewrite also takes the axis where it stands).
    axes = [i for i, dim in enumerate(thread_block_dims) if dim != 1]
    if len(axes) > 1:
        return body, False
    thread_axis = axes[0] if axes else 0
    threads = thread_block_dims[thread_axis]
    candidates = _candidate_row_loops(
        body, rows=rows, chunk=chunk, k_block_var=k_block_var
    )
    if len(candidates) != 1:
        _no(f"{len(candidates)} candidate row loops")
        return body, False
    parent, index = candidates[0]
    candidate = _attributed_copy(parent[index])
    if candidate is None:
        return body, False
    if rename_groups:
        # The final print maps every variable to its rename group's canonical
        # name; the match reads the names as they will print.
        _Renamer(rename_groups).visit(candidate)
    # What the kernel's names stand for at block 0, lane 0 of the row loop,
    # where that is a row which every launch runs: the loop is a statement of
    # the kernel itself.
    first_row: dict[str, ast.expr] | None = None
    if parent is body:
        first_row = _once_assigned(body, index, candidate, rename_groups or {})
        if rows_block_var is not None:
            first_row[rows_block_var] = ast.Constant(value=rows)
    match = _match_row_loop(
        candidate,
        rows=rows,
        chunk=chunk,
        k_block_var=k_block_var,
        tensors=tensors,
        aligned=aligned,
        nonempty=nonempty,
        first_row=first_row,
        thread_axis=thread_axis,
        capability=target_device_capability,
    )
    if match is None:
        return body, False
    # The geometry of the row elements the match found (16-bit, or bytes).
    reason = ring_mma_geometry_reason(
        rows=rows,
        chunk=chunk,
        threads=threads,
        stages=stages,
        split=split,
        elem_bytes=match.row_bytes,
        k_width=match.k_width,
        smem_budget=smem_budget,
    )
    if reason is not None:
        _no(reason)
        return body, False
    pdl = _uses_pdl(body)
    smem_stmts, replacement = _emit_ring(
        match,
        rows=rows,
        chunk=chunk,
        stages=stages,
        split=split,
        threads=threads,
        thread_axis=thread_axis,
        pdl=pdl,
        new_var=new_var,
    )
    # The match holds: only now is anything rewritten.  The kernel's own
    # list is copied; a nested parent list is spliced in place.
    rewritten = _without_entry_release(list(body)) if pdl else list(body)
    target = parent[index]
    if parent is body:
        position = next(i for i, stmt in enumerate(rewritten) if stmt is target)
        rewritten[position : position + 1] = replacement
    else:
        parent[index : index + 1] = replacement
    return [*smem_stmts, *rewritten], True
