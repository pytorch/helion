"""Prove a grouped GEMM whose reduction walks each group's row range.

The natural source of a per-group Gram-style contraction (the weight gradient
``dW[g] = X[rows_g].T @ dY[rows_g]`` of a grouped linear layer) is

    for g, m, n in hl.tile([groups, M, N], block_size=[1, bm, bn]):
        start = offsets[g.begin]
        count = offsets[g.begin + 1] - start
        acc = hl.zeros([m, n], dtype=torch.float32)
        for r in hl.tile(count, block_size=bk):
            row = start + r.index
            acc = torch.addmm(acc, lhs[row, m].T, rhs[row, n])
        out[g.begin, m, n] = acc.to(out.dtype)

Both operands are row-major ``[rows, features]`` matrices read in place: the
reduction (K) axis is the row axis, its extent the group's row count, so each
operand is an M/N-major GEMM operand and nothing has to be packed.  The proof
below pins that program exactly, in the plain subscripts above: a load with
an explicit mask (``hl.load(..., extra_mask=...)``) checks every element
against its tensor's bounds, a contract a TensorMap box does not have, and
keeps the ordinary lowering.  The lowering is in ``ragged_k_gemm_codegen.py``.

One operand may instead be a window of a flat buffer whose position is
device data (rows saved in an arena another kernel laid out):

    base = (field[0] // 16) * 8                 # elements; whole 16-byte units
    ...
            x = arena[base + row[:, None] * pitch + n.index[None, :]]
            acc = torch.addmm(acc, lhs[row, m].T, x)

The window is read in place as well: the loaded base, which the source keeps
on a TensorMap (16-byte) boundary, lays the source's rows on the buffer.

A descriptor holds whole rows: the kernel reads a row of a group that the
buffer's first or last element cuts as zeros, where the source reads the
elements of it that the buffer holds.  Which row a position cuts is device
data.  A buffer on which no position cuts a row is read like a matrix
(``window_can_cut_a_row``).  On any other buffer the lowering is the
caller's to ask for and is not the autotuner's to pick: it gets no seed and
no search field there, and an explicit ``cute_ragged_k_gemm=True`` takes it
under the precondition that every row of a group lies whole in the buffer
(KNOWN_GAPS.md, ``cute-ragged-k-gemm-reads-a-cut-row-as-zeros``).

No operand's extent takes a row out of a group.  A group's K is its run
from the first of its rows that some operand holds to the last one, and
every operand, a matrix as a buffer, is read through a descriptor of the
rows it holds itself: a row outside them is filled with zeros beside the
other operand's row, so a NaN there stays one, as it does in the source's
ordinary lowering, which masks a read past a tensor's end to zero
(``rewrite_operands``).  A group no operand holds a row of has no row, and
its plane is zeros.  One operand at most is a window, under a 32-bit index
type: the buffer's rows then lie at most a 32-bit position from the
matrix's, where the kernel's 32-bit row starts name them.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from dataclasses import field
import itertools
import math
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import _tracing_ops
from ...language import creation_ops
from ...language import memory_ops
from ...language import tile_ops
from ...language import view_ops
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..compile_environment import FixedBlockSizeSource
from ..device_ir import ForLoopGraphInfo
from .analysis.match_common import node_tensor
from .analysis.match_common import root_grid_origin_is_canonical
from .cute_mma import _host_function_tma_proof_scope
from .memory_ops import tensor_has_specialized_tma_alignment
from .pipeline_smem import deepest_fitting_ab_stages
from .ragged_k_gemm_config import STAGES_DEFAULT
from .ragged_k_gemm_config import STAGES_KEY
from .ragged_k_gemm_config import STAGES_MAX
from .ragged_k_gemm_config import STORE_ROWS_CHOICES
from .ragged_k_gemm_config import STORE_ROWS_KEY
from .ragged_k_gemm_config import STORE_STAGES_CHOICES
from .ragged_k_gemm_config import STORE_STAGES_KEY
from .ragged_k_gemm_config import RaggedKFacts
from .split_k_workspace import _exact_axis
from .split_k_workspace import _getitem
from .split_k_workspace import _is_call
from .split_k_workspace import _output
from .split_k_workspace import _shape
from .split_k_workspace import _static
from .split_k_workspace import _strides
from .split_k_workspace import _strip_new_vars
from .state import cute_env_state
from .tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from .tensormap_fetch_window import fetch_window_elements

if TYPE_CHECKING:
    from torch.fx import Node

    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..host_function import HostFunction

# (bm, bn, bk) tiles of the lowering: ``bm`` output rows per CTA pair's N
# operand tile, ``bn`` output columns over the two-CTA M tile, ``bk`` rows of
# the operands per pipeline stage.
RAGGED_K_TILES: tuple[tuple[int, int, int], ...] = ((256, 256, 64),)
_OPERAND_DTYPES = (torch.float16, torch.bfloat16)
_OFFSET_DTYPES = (torch.int32, torch.int64)


@dataclass(frozen=True)
class RaggedKWindow:
    """An operand stored as rows of ``pitch`` elements in a flat buffer of
    ``elements``, its first row at element ``(field[index] // divisor) *
    scale``: a device-read position in whole 16-byte units."""

    field: torch.Tensor
    field_expression: str
    index: int
    divisor: int
    scale: int
    pitch: int
    elements: int

    def rows(self, features: int) -> int:
        """Rows of ``features`` elements the buffer holds at this pitch: the
        last one need not fill its pitch."""
        return (self.elements - features) // self.pitch + 1


@dataclass(frozen=True)
class RaggedKGemmProof:
    """``out[g] = lhs[rows_g].T @ rhs[rows_g]`` for ``rows_g = [offsets[g],
    offsets[g + 1])``: ``lhs`` is ``[lhs_rows, m]``, ``rhs`` ``[rhs_rows, n]``,
    ``out`` a dense ``[groups, m, n]`` and ``offsets`` ``[groups + 1]``."""

    lhs: torch.Tensor
    rhs: torch.Tensor
    offsets: torch.Tensor
    output: torch.Tensor
    lhs_expression: str
    rhs_expression: str
    offsets_expression: str
    output_expression: str
    groups: int
    m: int
    n: int
    # The fewest rows a matrix operand holds: what the seeds take a binding's
    # K from.  The rows of a group are bounded by ``lhs_rows``/``rhs_rows``.
    rows: int
    m_block_id: int
    n_block_id: int
    k_block_id: int
    # Set for an operand that is a window of a flat buffer.
    lhs_window: RaggedKWindow | None = None
    rhs_window: RaggedKWindow | None = None
    # Rows each operand holds: a matrix's, and the whole rows a flat buffer
    # holds from its first element.  A group's K runs from its first row
    # that some operand holds to its last (``rewrite_in_place``).
    lhs_rows: int = field(kw_only=True)
    rhs_rows: int = field(kw_only=True)
    # Elements from one row of an operand to the next: a matrix's row stride
    # as it was bound, a flat buffer's pitch.
    lhs_pitch: int = field(kw_only=True)
    rhs_pitch: int = field(kw_only=True)


@dataclass(frozen=True)
class RaggedKRefusal:
    """A proved program the lowering cannot run: the reason, as a sentence
    for the error of a config that asks for the lowering."""

    reason: str


@dataclass(frozen=True)
class RaggedKGemmSchedule:
    bm: int
    bn: int
    bk: int
    stages: int
    # The epilogue: output rows per stored box, and boxes in the store ring.
    store_rows: int = STORE_ROWS_CHOICES[0]
    store_stages: int = STORE_STAGES_CHOICES[0]


def _host_tensor(node: object) -> tuple[torch.Tensor, str] | None:
    if (
        not _is_call(node, _tracing_ops._host_tensor)
        or not isinstance(node, torch.fx.Node)
        or len(node.args) != 1
        or not isinstance(node.args[0], str)
        or not node.args[0].isidentifier()
    ):
        return None
    tensor = node_tensor(node)
    return None if tensor is None else (tensor, node.args[0])


def _is_tile_op(
    env: CompileEnvironment, node: object, target: object, block_id: int
) -> bool:
    return (
        _is_call(node, target)
        and isinstance(node, torch.fx.Node)
        and len(node.args) == 1
        and _exact_axis(env, node.args[0]) == block_id
    )


def _offset_load(
    env: CompileEnvironment, node: object, group_block_id: int, shift: int
) -> tuple[torch.Tensor, str] | None:
    """``offsets[g.begin + shift]`` as an unmasked scalar load."""
    if (
        not _is_call(node, memory_ops.load)
        or not isinstance(node, torch.fx.Node)
        or len(node.args) != 4
        or node.args[2:] != (None, None)
        or not isinstance(node.args[1], (list, tuple))
        or len(node.args[1]) != 1
    ):
        return None
    index = node.args[1][0]
    if shift:
        if (
            not _is_call(index, operator.add)
            or not isinstance(index, torch.fx.Node)
            or len(index.args) != 2
            or type(index.args[1]) is not int
            or index.args[1] != shift
        ):
            return None
        index = index.args[0]
    if not _is_tile_op(env, index, tile_ops.tile_begin, group_block_id):
        return None
    return _host_tensor(node.args[0])


def _row_index(
    env: CompileEnvironment,
    row: object,
    start: Node,
    k_block_id: int,
    matched: set[Node],
) -> bool:
    """``start + r.index``: the rows of one reduction tile."""
    if (
        not _is_call(row, torch.ops.aten.add.Tensor)
        or not isinstance(row, torch.fx.Node)
        or len(row.args) != 2
        or not _is_tile_op(env, row.args[1], tile_ops.tile_index, k_block_id)
    ):
        return False
    local: set[Node] = set()
    if _strip_new_vars(row.args[0], local) is not start:
        return False
    matched.update(local)
    matched.update((row, cast("Node", row.args[1])))
    return True


def _row_load(
    env: CompileEnvironment,
    node: object,
    start: Node,
    k_block_id: int,
    matched: set[Node],
) -> tuple[torch.Tensor, str, int] | None:
    """``operand[start + r.index, tile]``: the operand, its host expression
    and the block id of its feature tile.

    The plain subscript alone.  The mask of ``hl.load(operand, [...],
    extra_mask=...)`` is a value of its own, which this proof does not read:
    that form is not this program and keeps its ordinary lowering."""
    if (
        not _is_call(node, memory_ops.load)
        or not isinstance(node, torch.fx.Node)
        or len(node.args) != 4
        or node.args[2:] != (None, None)
        or not isinstance(node.args[1], (list, tuple))
        or len(node.args[1]) != 2
    ):
        return None
    operand = _host_tensor(node.args[0])
    row, feature = node.args[1]
    feature_axis = _exact_axis(env, feature)
    local: set[Node] = set()
    if (
        operand is None
        or feature_axis is None
        or not _row_index(env, row, start, k_block_id, local)
    ):
        return None
    matched.update(local)
    matched.add(node)
    return operand[0], operand[1], feature_axis


def _constant(env: CompileEnvironment, value: object) -> int | None:
    """An integer the source names: a literal, or a symbol the binding
    specialized (a static shape)."""
    if isinstance(value, torch.fx.Node):
        value = value.meta.get("val")
    return _static(env, value)


def _unsqueezed(node: object, index: list[object]) -> Node | None:
    """The tensor a ``[:, None]`` / ``[None, :]`` subscript broadcasts (the
    tracer records it as a subscript of a value and a load of a tile index)."""
    if (
        isinstance(node, torch.fx.Node)
        and (
            (_is_call(node, view_ops.subscript) and list(node.args[1:]) == [index])
            or (
                _is_call(node, memory_ops.load)
                and list(node.args[1:]) == [index, None, None]
            )
        )
        and isinstance(node.args[0], torch.fx.Node)
    ):
        return node.args[0]
    return None


def _window_load(
    env: CompileEnvironment,
    node: object,
    start: Node,
    k_block_id: int,
    matched: set[Node],
) -> tuple[torch.Tensor, str, int, Node, int] | None:
    """``buffer[base + (start + r.index)[:, None] * pitch + tile.index[None,
    :]]``: the flat buffer, its host expression, the block id of the feature
    tile, the loop's ``base`` value and the row pitch.

    The plain subscript alone.  ``hl.load(buffer, [...], extra_mask=...)``
    checks every element it loads against the buffer's bounds and reads the
    ones outside as zeros, so a row the buffer ends inside keeps the
    elements in front of the end; the kernel's descriptor holds whole rows
    or none of a row (``rewrite_operands``).  That form is not this program
    and keeps its ordinary lowering."""
    if (
        not _is_call(node, memory_ops.load)
        or not isinstance(node, torch.fx.Node)
        or len(node.args) != 4
        or node.args[2:] != (None, None)
        or not isinstance(node.args[1], (list, tuple))
        or len(node.args[1]) != 1
    ):
        return None
    operand = _host_tensor(node.args[0])
    index = node.args[1][0]
    if (
        operand is None
        or not _is_call(index, torch.ops.aten.add.Tensor)
        or not isinstance(index, torch.fx.Node)
        or len(index.args) != 2
    ):
        return None
    rows, feature = index.args
    feature_index = _unsqueezed(feature, [None, slice(None, None, None)])
    if (
        feature_index is None
        or not _is_call(feature_index, tile_ops.tile_index)
        or len(feature_index.args) != 1
        or not _is_call(rows, torch.ops.aten.add.Tensor)
        or not isinstance(rows, torch.fx.Node)
        or len(rows.args) != 2
    ):
        return None
    feature_axis = _exact_axis(env, feature_index.args[0])
    scaled = rows.args[1]
    if (
        feature_axis is None
        or not _is_call(scaled, torch.ops.aten.mul.Tensor)
        or not isinstance(scaled, torch.fx.Node)
        or len(scaled.args) != 2
    ):
        return None
    pitch = _constant(env, scaled.args[1])
    if pitch is None:
        return None
    local: set[Node] = set()
    row = _unsqueezed(scaled.args[0], [slice(None, None, None), None])
    base = _strip_new_vars(rows.args[0], local)
    if (
        row is None
        or not isinstance(base, torch.fx.Node)
        or base.op != "placeholder"
        or not _row_index(env, row, start, k_block_id, local)
    ):
        return None
    matched.update(local)
    matched.update(
        (node, index, rows, scaled, cast("Node", scaled.args[0]), feature_index)
    )
    matched.add(cast("Node", feature))
    return operand[0], operand[1], feature_axis, base, pitch


def _window_base(
    env: CompileEnvironment, node: object, matched: set[Node]
) -> tuple[torch.Tensor, str, int, int, int] | None:
    """``(field[index] // divisor) * scale`` (the division optional) of the
    root graph: the field, its host expression and the three constants."""
    local: set[Node] = set()
    node = _strip_new_vars(node, local)
    if (
        not _is_call(node, torch.ops.aten.mul.Tensor)
        or not isinstance(node, torch.fx.Node)
        or len(node.args) != 2
    ):
        return None
    scale = _constant(env, node.args[1])
    local.add(node)
    value = node.args[0]
    divisor: int | None = 1
    if (
        isinstance(value, torch.fx.Node)
        and value.op == "call_function"
        and value.target is torch.ops.aten.div.Tensor_mode
        and value.kwargs == {"rounding_mode": "floor"}
        and len(value.args) == 2
    ):
        divisor = _constant(env, value.args[1])
        local.add(value)
        value = value.args[0]
    if (
        not _is_call(value, memory_ops.load)
        or not isinstance(value, torch.fx.Node)
        or len(value.args) != 4
        or value.args[2:] != (None, None)
        or not isinstance(value.args[1], (list, tuple))
        or len(value.args[1]) != 1
    ):
        return None
    field = _host_tensor(value.args[0])
    index = _constant(env, value.args[1][0])
    if (
        field is None
        or index is None
        or scale is None
        or divisor is None
        or scale <= 0
        or divisor <= 0
    ):
        return None
    local.add(value)
    matched.update(local)
    return field[0], field[1], index, divisor, scale


def _row_major(
    env: CompileEnvironment,
    tensor: torch.Tensor,
    window: RaggedKWindow | None,
    features: int,
) -> int | None:
    """The rows of ``features`` contiguous elements a matrix holds, or a flat
    buffer at ``window``'s pitch.  A buffer's pitch and position are the
    source's constants, in whole 16-byte TensorMap units; whether a matrix's
    rows lie a whole number of them apart is the bound tensor's, which
    ``tma_alignment_refusal`` names.  The position vector is read at its own
    stride.

    A descriptor has no empty axis, so an operand holds a row: a buffer a
    whole row behind every element its descriptor may start at.  That is an
    element of the buffer's first row that device data chooses, any 16-byte
    unit of it (``rewrite_operands``): the last such unit lies ``pitch -
    unit`` elements in.

    A matrix holds two rows at least.  The index of a dimension of one
    element is no index in the ordinary lowering, which reads the one row
    for every row index below one, the ones below zero among them, and
    reference mode reads the edge row there as well: for the rows in front
    of a one-row matrix the source has a result of that row, which no
    descriptor gives (a descriptor cannot repeat a row; it fills a row the
    operand does not hold with zeros).  A matrix of two rows or more has no
    such rows: an index in front of it is out of bounds in the ordinary
    lowering, with no one value."""
    shape, strides = _shape(env, tensor), _strides(env, tensor)
    if shape is None or strides is None or not strides or strides[-1] != 1:
        return None
    if window is not None:
        field = window.field
        unit = 16 // tensor.element_size()
        if (
            tensor.ndim != 1
            # The row stride of a descriptor is 32-bit.
            or not features <= window.pitch < 1 << 31
            or window.pitch * tensor.element_size() % 16
            or window.scale * tensor.element_size() % 16
            or shape[0] < window.pitch - unit + features
            or field.dtype not in _OFFSET_DTYPES
            or field.ndim != 1
            or not 0 <= window.index < (_shape(env, field) or (0,))[0]
        ):
            return None
        return window.rows(features)
    if (
        tensor.ndim != 2
        or shape[0] < 2
        or shape[1] != features
        or strides[0] < features
        # The elements in front of a matrix's last row, at its row stride,
        # are counted in 32 bits.
        or shape[0] * strides[0] >= 1 << 31
    ):
        return None
    return shape[0]


def _pitch(
    env: CompileEnvironment, tensor: torch.Tensor, window: RaggedKWindow | None
) -> int:
    """Elements from one row of an operand to the next: a flat buffer's
    pitch, or a matrix's row stride."""
    if window is not None:
        return window.pitch
    strides = _strides(env, tensor)
    assert strides is not None
    return strides[0]


def window_can_cut_a_row(proof: RaggedKGemmProof) -> bool:
    """Whether some position of a flat buffer of ``proof`` may put a row
    across the buffer's first or last element: a conservative test, False
    only where none does.

    A descriptor holds whole rows, so the kernel reads such a row as zeros,
    where the source reads the elements of it that the buffer holds: for a
    group that has the row the kernel's result is not the source's.  No
    position cuts a row where
    - the position is a whole number of rows: its scale is a multiple of the
      pitch, and the pitch divides the 2**32 elements that the source's
      32-bit position wraps by (a power of two), so a wrapped position is one
      too;
    - the buffer ends with a row's features or in the padding behind them.
    These conditions are sufficient and not necessary: rows of 256 features
    512 elements apart at a position counted in 256 elements are cut by no
    position and answer True.  Where the answer is True, which row is cut,
    and whether a group has it, is device data, which neither a bind nor a
    launch reads (a compiled function replayed in a CUDA graph runs no host
    code).  There the lowering is not offered to the autotuner
    (``RaggedKFacts.offered``), and tuning data collected on another shape
    is not applied (``ragged_k_config_is_offered``): only a config that the
    caller names takes it, under the precondition that every row of a group
    lies whole in the buffer."""
    for window, features in (
        (proof.lhs_window, proof.m),
        (proof.rhs_window, proof.n),
    ):
        if window is None:
            continue
        pitch = window.pitch
        if (
            window.scale % pitch
            or (1 << 32) % pitch
            or (window.elements - features) % pitch > pitch - features
        ):
            return True
    return False


def fetch_window_refusal(proof: RaggedKGemmProof) -> str | None:
    """Why the lowering reads no operand of ``proof``'s size, as a sentence
    for the config's error, or None.

    An operand's descriptor starts at the operand's first row for every
    group (``rewrite_operands``), so the device's fetch window behind it
    (``tensormap_fetch_window``) is the operand's own memory wherever the
    operand holds the window from there.

    A matrix's descriptor is built for the tensor of each launch and starts
    at its first element.  The device judges a descriptor by what its rows
    span at their distance, not by the elements they hold (on a GB300, 16
    rows of 3584 two-byte features that lie two rows apart, 114,688 bytes
    of elements, read the window): a matrix of rows that lie apart may span
    the window and end before the window does, and is refused.  One of
    contiguous rows spans what it holds.

    A buffer's descriptor is built for the plan's static rows and starts in
    the buffer's first row.  Where it starts in that row is device data, on
    a 16-byte unit (the position is one, and so is the pitch), so a buffer
    that has the window has to hold it behind every such unit of its first
    row: behind the last of them, ``pitch - unit`` elements in.  A buffer
    has the window where it holds as many elements, and where its rows span
    as many at their pitch, as a matrix's do (the padding behind the last
    row counts in a span and is no element of the buffer).  One that
    neither holds nor spans the window has no fetch window."""
    window = fetch_window_elements(proof.lhs.element_size())
    unit = 16 // proof.lhs.element_size()
    for expression, operand, rows, pitch, features in (
        (
            proof.lhs_expression,
            proof.lhs_window,
            proof.lhs_rows,
            proof.lhs_pitch,
            proof.m,
        ),
        (
            proof.rhs_expression,
            proof.rhs_window,
            proof.rhs_rows,
            proof.rhs_pitch,
            proof.n,
        ),
    ):
        if operand is None:
            ends = (rows - 1) * pitch + features
            if rows * pitch >= window > ends:
                return (
                    f"the matrix {expression} of {rows} rows that lie {pitch} "
                    f"elements apart spans the device's fetch window of {window} "
                    f"elements and ends {ends} elements behind its first; the "
                    f"lowering reads a matrix that spans fewer than {window} "
                    "elements or holds at least as many behind its first"
                )
            continue
        held = window + operand.pitch - unit
        if max(operand.elements, rows * pitch) >= window and operand.elements < held:
            return (
                f"the flat buffer {expression} of {operand.elements} elements, "
                f"{rows} rows that lie {pitch} elements apart, does not hold the "
                f"device's fetch window of {window} elements behind every "
                "16-byte unit of its first row, where its descriptor may start; "
                "the lowering reads a buffer that neither holds nor spans "
                f"{window} elements, or one of at least {held} elements"
            )
    return None


def tma_alignment_refusal(
    env: CompileEnvironment, host: HostFunction, proof: RaggedKGemmProof
) -> str | None:
    """Why the lowering does not take the tensors ``proof``'s kernel was
    bound with, as a sentence for the config's error, or None.

    The kernel reads both operands and stores its output through TensorMaps,
    and code generation refuses a tensor whose base or row stride is off
    16-byte boundaries (``generate_ragged_k_gemm``): a matrix that starts
    off one, or whose rows lie other than whole 16-byte units apart (the
    proof takes any row stride that holds the features).  No config of the
    lowering renders for a binding of such a tensor, so the binding is
    offered none.  The alignment of an argument is the bound kernel's
    specialization, which the runtime records after the seeds are
    registered: the proof runs over the active runtime arguments, as the
    direct-entry seed gate's does
    (``host_function_matmul_operands_tma_provable``)."""
    with _host_function_tma_proof_scope(env, host):
        for tensor, expression in (
            (proof.lhs, proof.lhs_expression),
            (proof.rhs, proof.rhs_expression),
            (proof.output, proof.output_expression),
        ):
            if not tensor_has_specialized_tma_alignment(env, tensor):
                return (
                    f"{expression} has no TensorMap alignment proof: the "
                    "lowering reads its operands and stores its output through "
                    "descriptors, which need the base and the row stride of "
                    "the bound tensor on 16-byte boundaries"
                )
    return None


def analyze_ragged_k_gemm(
    env: CompileEnvironment, ir: DeviceIR
) -> RaggedKGemmProof | None:
    """The program of the module docstring, as the kernel's whole device
    loop, on a tcgen05 target; ``None`` for anything else, and for a proved
    program the lowering refuses (``prove_ragged_k_gemm`` names the reason)."""
    proved = prove_ragged_k_gemm(env, ir)
    return proved if isinstance(proved, RaggedKGemmProof) else None


def prove_ragged_k_gemm(
    env: CompileEnvironment, ir: DeviceIR
) -> RaggedKGemmProof | RaggedKRefusal | None:
    """The proof of the module docstring's program, the reason the lowering
    refuses a program it proved, or ``None`` for anything else."""
    host = ir.host_function
    capability = env.config_spec.target_device_capability
    if (
        env.backend_name != "cute"
        or host is None
        or env._is_distributed
        or cute_env_state(env).fission_plan is not None
        or len(ir.root_ids) != 1
        or len(ir.graphs) != 2
        or len(ir.grid_block_ids[0]) != 3
        # The kernel numbers the grid's tiles from zero, and the proof
        # compares an axis's extent, not its begin, with the output's.
        or not root_grid_origin_is_canonical(ir)
        or capability is None
        or capability[0] != 10
    ):
        return None
    if (
        sum(
            isinstance(statement, ast.For)
            and isinstance(statement, ExtendedAST)
            and statement._loop_type is LoopType.GRID
            for statement in host.body
        )
        != 1
    ):
        return None
    root = ir.graphs[ir.root_ids[0]]
    calls = [
        node
        for info in ir.graphs
        for node in info.graph.nodes
        if node.op == "call_function"
    ]
    stores = [node for node in calls if node.target is memory_ops.store]
    contractions = [
        node for node in calls if node.target is torch.ops.aten.addmm.default
    ]
    loops = [node for node in root.graph.nodes if node.target is _tracing_ops._for_loop]
    if (
        len(stores) != 1
        or len(contractions) != 1
        or len(loops) != 1
        or _output(root) is not None
    ):
        return None
    store, mm, loop = stores[0], contractions[0], loops[0]
    if (
        store.graph is not root.graph
        or store.users
        or store.kwargs
        or len(store.args) != 4
        or store.args[3] is not None
        or not isinstance(store.args[1], (tuple, list))
        or len(store.args[1]) != 3
        or loop.kwargs
        or len(loop.args) != 4
        or type(loop.args[0]) is not int
        or mm.kwargs
        or len(mm.args) != 3
    ):
        return None
    destination = _host_tensor(store.args[0])
    if destination is None:
        return None
    output, output_expression = destination
    group_index, m_index, n_index = store.args[1]
    m_axis, n_axis = _exact_axis(env, m_index), _exact_axis(env, n_index)
    grid = ir.grid_block_ids[0]
    if m_axis is None or n_axis is None or m_axis == n_axis:
        return None
    group_axes = [axis for axis in grid if axis not in (m_axis, n_axis)]
    if len(group_axes) != 1 or {m_axis, n_axis} - set(grid):
        return None
    (group_axis,) = group_axes
    group_source = env.block_sizes[group_axis].block_size_source
    if (
        not isinstance(group_source, FixedBlockSizeSource)
        or _static(env, group_source.value) != 1
        or not _is_tile_op(env, group_index, tile_ops.tile_begin, group_axis)
    ):
        return None
    inner = ir.graphs[loop.args[0]]
    if (
        not isinstance(inner, ForLoopGraphInfo)
        or len(inner.block_ids) != 1
        or mm.graph is not inner.graph
    ):
        return None
    (k_axis,) = inner.block_ids
    if k_axis in grid:
        return None
    # The row loop: ``for r in hl.tile(count)`` carrying the accumulator.
    begin, end, carried = loop.args[1:]
    if (
        not isinstance(begin, (list, tuple))
        or not isinstance(end, (list, tuple))
        or not isinstance(carried, (list, tuple))
        or len(begin) != 1
        or len(end) != 1
        or _static(env, begin[0]) != 0
        or list(carried) != list(inner.node_args)
    ):
        return None
    count = end[0]
    if (
        not _is_call(count, torch.ops.aten.sub.Tensor)
        or not isinstance(count, torch.fx.Node)
        or len(count.args) != 2
    ):
        return None
    stop, start = count.args
    first = _offset_load(env, start, group_axis, 0)
    last = _offset_load(env, stop, group_axis, 1)
    if first is None or last is None or first[1] != last[1]:
        return None
    assert isinstance(start, torch.fx.Node) and isinstance(stop, torch.fx.Node)
    offsets, offsets_expression = first
    initials = [
        node
        for node in carried
        if _is_call(node, creation_ops.full) and isinstance(node, torch.fx.Node)
    ]
    if len(initials) != 1:
        return None
    initial = initials[0]
    # Anything else the loop carries is the base of an operand's window.
    bases = [
        node
        for node in carried
        if node is not count and node is not start and node is not initial
    ]
    if (
        len(initial.args) != 4
        or type(initial.args[1]) not in (int, float)
        or initial.args[1] != 0
        or math.copysign(1, initial.args[1]) != 1
        or initial.args[2:] != (torch.float32, None)
        or not isinstance(initial.args[0], (list, tuple))
        or tuple(_exact_axis(env, size) for size in initial.args[0]) != (m_axis, n_axis)
    ):
        return None
    placeholders = tuple(inner.graph.find_nodes(op="placeholder"))
    if len(placeholders) != len(carried):
        return None
    inner_values = dict(zip(carried, placeholders, strict=True))
    matched: set[Node] = {store, mm, loop, initial, count, start, stop}
    # The index operands of the two offset loads (``g.begin`` and
    # ``g.begin + 1``, with the latter's own ``g.begin``).
    indices = [cast("list[object]", node.args[1])[0] for node in (start, stop)]
    matched.update(index for index in indices if isinstance(index, torch.fx.Node))
    shifted = indices[1]
    if (
        isinstance(shifted, torch.fx.Node)
        and shifted.args
        and isinstance(shifted.args[0], torch.fx.Node)
    ):
        matched.add(shifted.args[0])
    matched.add(cast("Node", group_index))
    # ``acc = addmm(acc, lhs[row, m].T, rhs[row, n])``.
    transposed = mm.args[1]
    if (
        _strip_new_vars(mm.args[0], matched) is not inner_values[initial]
        or _output(inner) != [mm]
        or not _is_call(transposed, torch.ops.aten.permute.default)
        or not isinstance(transposed, torch.fx.Node)
        or len(transposed.args) != 2
        or list(cast("list[int]", transposed.args[1])) != [1, 0]
        or start not in inner_values
    ):
        return None
    matched.add(transposed)
    root_values = {
        placeholder: value
        for value, placeholder in inner_values.items()
        if isinstance(value, torch.fx.Node)
    }
    operands: list[tuple[torch.Tensor, str, int, RaggedKWindow | None]] = []
    windowed: list[object] = []
    for load in (transposed.args[0], mm.args[2]):
        dense = _row_load(env, load, inner_values[start], k_axis, matched)
        if dense is not None:
            operands.append((*dense, None))
            continue
        flat = _window_load(env, load, inner_values[start], k_axis, matched)
        if flat is None:
            return None
        tensor, expression, axis, base, pitch = flat
        position = _window_base(env, root_values.get(base), matched)
        elements = _shape(env, tensor)
        if position is None or elements is None or len(elements) != 1:
            return None
        windowed.append(root_values[base])
        window = RaggedKWindow(*position, pitch, elements[0])
        operands.append((tensor, expression, axis, window))
    lhs, rhs = operands
    if (
        lhs[2] != m_axis
        or rhs[2] != n_axis
        or len(windowed) != len(bases)
        or any(node not in windowed for node in bases)
    ):
        return None
    # The stored value: the loop's accumulator cast to the output's dtype.
    value = _strip_new_vars(store.args[2], matched)
    if (
        not _is_call(value, torch.ops.prims.convert_element_type.default)
        or not isinstance(value, torch.fx.Node)
        or len(value.args) != 2
        or value.args[1] is not output.dtype
    ):
        return None
    matched.add(value)
    loop_value = _strip_new_vars(value.args[0], matched)
    if (
        not _is_call(loop_value, _tracing_ops._phi)
        or not isinstance(loop_value, torch.fx.Node)
        or len(loop_value.args) != 2
        or loop_value.args[0] is not initial
        or not _getitem(loop_value.args[1], loop, 0, matched)
    ):
        return None
    matched.add(loop_value)
    metadata_calls = {
        _tracing_ops._host_tensor,
        _tracing_ops._get_symnode,
        torch.ops.aten.sym_size.int,
    }
    if any(node not in matched and node.target not in metadata_calls for node in calls):
        return None
    a, a_expression, _, a_window = lhs
    b, b_expression, _, b_window = rhs
    out_shape, out_strides = _shape(env, output), _strides(env, output)
    offsets_shape, offsets_strides = _shape(env, offsets), _strides(env, offsets)
    windows = [window for window in (a_window, b_window) if window is not None]
    if (
        out_shape is None
        or offsets_shape is None
        or a.dtype not in _OPERAND_DTYPES
        or b.dtype is not a.dtype
        or output.dtype is not a.dtype
        or offsets.dtype not in _OFFSET_DTYPES
        # The grouped worklist lowering the kernel is compiled through has
        # no schedule for offsets narrower than the kernel's index type.
        or env.index_dtype not in _OFFSET_DTYPES
        or offsets.dtype.itemsize < env.index_dtype.itemsize
        or output.ndim != 3
        or offsets.ndim != 1
        or offsets_strides != (1,)
        # One operand at most is a window, under a 32-bit index type
        # (module docstring): 64-bit rows of a buffer may lie anywhere, and
        # the kernel's row starts are 32-bit.
        or len(windows) > 1
        or (windows and env.index_dtype.itemsize == 8)
    ):
        return None
    groups, m, n = out_shape
    a_rows = _row_major(env, a, a_window, m)
    b_rows = _row_major(env, b, b_window, n)
    expressions = [output_expression, a_expression, b_expression, offsets_expression]
    if (
        a_rows is None
        or b_rows is None
        or offsets_shape != (groups + 1,)
        or out_strides != (m * n, n, 1)
        or n * output.element_size() % 16
        or len(set(expressions)) != 4
        or any(window.field_expression in expressions[:3] for window in windows)
        # A grid axis bounded by a value on the device has no static size.
        or _static(env, env.block_sizes[group_axis].size) != groups
        or _static(env, env.block_sizes[m_axis].size) != m
        or _static(env, env.block_sizes[n_axis].size) != n
    ):
        return None
    rows = min(
        count
        for count, window in ((a_rows, a_window), (b_rows, b_window))
        if window is None
    )
    # The kernel's row starts and a tile's row coordinates are 32-bit.  A
    # group's rows lie among the rows some operand holds, and a tile's
    # coordinates run to the end of its last K tile.  The rows of a buffer
    # start at most ``away`` rows from row 0 on either side, the rows a
    # 32-bit position counts (the index type is 32-bit where there is a
    # window), and a coordinate on the buffer adds that distance again.
    k_tile = max(tile[2] for tile in RAGGED_K_TILES)
    if max(a_rows + k_tile, b_rows + k_tile, groups * m * n) >= 1 << 31 or any(
        a_rows + b_rows + 2 * ((1 << 31) // window.pitch + 1) + k_tile >= 1 << 31
        for window in windows
    ):
        return None
    # The source's rows are tile indices: ``start + r.index`` has the kernel's
    # index type whatever the offsets' type (a tensor with dimensions sets the
    # type over one without), and so has a row's product with a window's
    # pitch, which wraps where 32 bits do not hold it.  The kernel reads a
    # row the buffer holds at the 64-bit position of its elements: the
    # source's elements while 32 bits hold that position, whatever the
    # product wrapped to on the way (the source's sum is that position
    # modulo 2**32).  A row of the matrix that the buffer does not hold must
    # not wrap back into the buffer: the product of every row the matrix
    # has stays inside 32 bits.  Every row the buffer holds lies at a 32-bit
    # position, behind the matrix's rows as inside them: a tensor of 2**31
    # elements or more has no 32-bit index type (a fixed one is refused at
    # bind, and the automatic one is 64-bit, where a window is declined).
    # The offsets can still name a row that neither operand holds and whose
    # product wraps into the buffer (row 2**24 at a pitch of 256).  The
    # source's ordinary lowering bounds the wrapped index and reads the
    # buffer there (``KNOWN_GAPS.md``, index-tensor-out-of-bounds), and
    # reference mode wraps the same way.  The kernel names rows by their
    # numbers: a row that neither operand holds by its number is no row of
    # a group, whatever its flat index wraps to.  This lowering's choice.
    if any(rows * window.pitch >= 1 << 31 for window in windows):
        return None
    if any(
        env.tensor_input_source(tensor) is None
        for tensor in (a, b, offsets, output, *(window.field for window in windows))
    ):
        return None
    proof = RaggedKGemmProof(
        a,
        b,
        offsets,
        output,
        a_expression,
        b_expression,
        offsets_expression,
        output_expression,
        groups,
        m,
        n,
        rows,
        m_axis,
        n_axis,
        k_axis,
        a_window,
        b_window,
        lhs_rows=a_rows,
        rhs_rows=b_rows,
        lhs_pitch=_pitch(env, a, a_window),
        rhs_pitch=_pitch(env, b, b_window),
    )
    refusal = fetch_window_refusal(proof)
    return proof if refusal is None else RaggedKRefusal(refusal)


def ragged_k_smem_bytes(
    tile: tuple[int, int, int],
    stages: int,
    epilogue: tuple[int, int],
    *,
    groups: int,
    itemsize: int,
) -> int:
    """Shared memory a CTA of the kernel allocates: what the grouped worklist
    the kernel is compiled from allocates for ``groups`` groups (its two-CTA
    M tile is ``bn`` output columns, its N tile ``bm`` output rows; the
    worklist keeps every group's sizes and start beside its pipelines), with
    the ``(store rows, store stages)`` epilogue ring the rewrite gives it."""
    bm, bn, bk = tile
    store_rows, store_stages = epilogue
    return tcgen05_grouped_worklist_smem_bytes(
        group_count=groups,
        device_split_sizes=True,
        sched_stage_count=1,
        bm=bn,
        bn=bm,
        bk=bk,
        dtype_bytes=itemsize,
        ab_stages=stages,
        acc_stages=2,
        c_stages=store_stages,
        cluster_m=2,
        orientation="nm",
        # A CTA stores its 128-column half of the two-CTA tile.
        epi_tile_shape=(128, store_rows),
    )


def max_ragged_k_stages(
    tile: tuple[int, int, int],
    capacity_bytes: int,
    epilogue: tuple[int, int] = (STORE_ROWS_CHOICES[0], STORE_STAGES_CHOICES[0]),
    *,
    groups: int,
    itemsize: int = 2,
) -> int:
    """Operand stages of one ``(bm, bn, bk)`` tile, at most ``STAGES_MAX``,
    that fit a CTA's shared memory beside the ``(store rows, store stages)``
    epilogue ring and the metadata of ``groups`` groups; 0 when none does."""
    return deepest_fitting_ab_stages(
        lambda stages: ragged_k_smem_bytes(
            tile, stages, epilogue, groups=groups, itemsize=itemsize
        ),
        capacity_bytes,
        max_stages=STAGES_MAX,
    )


def ragged_k_facts(
    proof: RaggedKGemmProof, env: CompileEnvironment, *, capacity_bytes: int
) -> RaggedKFacts | None:
    """The tiles of the lowering this kernel can take (whole output tiles
    inside its registered block-size ranges) with their pipeline limits;
    ``None`` when it has none."""
    spec = env.config_spec
    positions: dict[int, int] = {}
    ranges: dict[int, tuple[int, int]] = {}
    for index, item in enumerate(spec.block_sizes):
        if len(item.block_ids) != 1:
            return None
        fragment = item._fragment(spec)
        positions[item.block_id] = index
        ranges[item.block_id] = (fragment.low, fragment.high)
    blocks = (proof.m_block_id, proof.n_block_id, proof.k_block_id)
    if capacity_bytes <= 0 or any(block not in positions for block in blocks):
        return None
    limits = []
    epilogue_limits = []
    default = (STORE_ROWS_CHOICES[0], STORE_STAGES_CHOICES[0])
    sizes = {"groups": proof.groups, "itemsize": proof.lhs.element_size()}
    for tile in RAGGED_K_TILES:
        if (
            proof.m % tile[0]
            or proof.n % tile[1]
            or any(
                not ranges[block][0] <= size <= ranges[block][1]
                for block, size in zip(blocks, tile, strict=True)
            )
        ):
            continue
        limit = max_ragged_k_stages(tile, capacity_bytes, **sizes)
        if limit < 1:
            continue
        limits.append((tile, limit))
        for epilogue in itertools.product(STORE_ROWS_CHOICES, STORE_STAGES_CHOICES):
            limit = max_ragged_k_stages(tile, capacity_bytes, epilogue, **sizes)
            if epilogue != default and limit >= 1:
                epilogue_limits.append((tile, epilogue, limit))
    if not limits:
        return None
    return RaggedKFacts(
        cast("tuple[int, int, int]", tuple(positions[block] for block in blocks)),
        tuple(limits),
        tuple(epilogue_limits),
        tuple(tile for tile, _ in limits if proof.rows <= proof.groups * tile[2]),
    )


def ragged_k_schedule(
    proof: RaggedKGemmProof,
    env: CompileEnvironment,
    config: Config,
    *,
    capacity_bytes: int,
) -> RaggedKGemmSchedule | None:
    """The tile and pipeline depth ``config`` asks for, if the lowering has
    them: whole tiles in both output dimensions and a depth that fits."""
    blocks = tuple(
        env.config_spec.block_sizes.config_get(config.block_sizes, axis)
        for axis in (proof.m_block_id, proof.n_block_id, proof.k_block_id)
    )
    stages = config.get(STAGES_KEY, STAGES_DEFAULT)
    store_rows = config.get(STORE_ROWS_KEY, STORE_ROWS_CHOICES[0])
    store_stages = config.get(STORE_STAGES_KEY, STORE_STAGES_CHOICES[0])
    if (
        blocks not in RAGGED_K_TILES
        or type(stages) is not int
        or store_rows not in STORE_ROWS_CHOICES
        or store_stages not in STORE_STAGES_CHOICES
    ):
        return None
    bm, bn, bk = cast("tuple[int, int, int]", blocks)
    epilogue = (cast("int", store_rows), cast("int", store_stages))
    if (
        proof.m % bm
        or proof.n % bn
        or not 1
        <= stages
        <= max_ragged_k_stages(
            (bm, bn, bk),
            capacity_bytes,
            epilogue,
            groups=proof.groups,
            itemsize=proof.lhs.element_size(),
        )
    ):
        return None
    return RaggedKGemmSchedule(bm, bn, bk, stages, *epilogue)


def ragged_k_graph(ir: DeviceIR) -> GraphInfo:
    """The root graph the lowering replaces."""
    return ir.graphs[ir.root_ids[0]]
