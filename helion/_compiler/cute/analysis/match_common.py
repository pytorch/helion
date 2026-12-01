"""Analysis: the FX graph-walk primitives shared by the attention matchers.

Role: analysis.  Leaf helper module of ``cute/analysis/attention_match`` (dense, causal
and score-modified attention), ``cute/flex_match`` / ``cute/flex_bwd_match``
(FlexAttention forward / backward), ``cute/cute_flash_gated`` and
``cute/cute_flash_bwd`` (the dense backward), and of the FX-level admission
analyses (``binary_pair``, ``node_tensor``).  Every helper reads one FX node
(or one block-size entry, or the root grids of a device IR) and returns a
plain value; none mutates a graph or reads the compile environment.  The
host-scalar readers (``symnode_expr``, ``symnode_sympy``, ``scale_operand``,
``split_scale``) return the traced SymInt / SymFloat's sympy expression so
symbol identity survives to codegen (``DeviceFunction.sympy_expr`` lifts it
as the kernel argument it came from).

Literal acceptance differs per family and is explicit here: the dense
matchers accept Python numbers and ``aten.scalar_tensor(c)`` only
(``scalar_value(node)``); the flex matchers also accept a 0-d
``aten.full([], c)`` / ``hl.full([], c)`` (``allow_full=True``).  The dense
family keeps its narrower acceptance: widening it would admit kernels to the
tcgen05 flash lowering that it was never validated on.  ``constant_fill``
reads a whole constant tile instead (the value a loop-carried statistic
starts from).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING
from typing import NamedTuple
from typing import cast

import sympy
import torch

from ..dtypes import round_scalar

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Container

    from ...compile_environment import CompileEnvironment
    from ...device_ir import DeviceIR

_aten = torch.ops.aten


def is_call(node: object, *targets: object) -> bool:
    """``node`` is a ``call_function`` of one of ``targets`` (by identity)."""
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target in targets
    )


class MatchFailure(Exception):
    """A required FX dataflow or memory fact is absent."""


def require_match(test: object) -> None:
    if not test:
        raise MatchFailure


def match_args(node: object, target: object, arity: int) -> tuple[object, ...]:
    require_match(is_call(node, target))
    call = cast("torch.fx.Node", node)
    require_match(len(call.args) == arity and not call.kwargs)
    return call.args


def input_closure(output: torch.fx.Node) -> set[torch.fx.Node]:
    """All FX inputs required to produce one value, including the value itself."""
    live = {output}
    pending = [output]
    while pending:
        for source in pending.pop().all_input_nodes:
            if source not in live:
                live.add(source)
                pending.append(source)
    return live


def binary_pair(
    node: object, targets: Container[object]
) -> tuple[object, object] | None:
    """The two operands of an exactly-binary ``call_function`` (no keywords)
    whose target is in ``targets``; None for anything else."""
    if (
        not isinstance(node, torch.fx.Node)
        or node.op != "call_function"
        or node.target not in targets
        or len(node.args) != 2
        or node.kwargs
    ):
        return None
    return node.args[0], node.args[1]


def node_tensor(node: object) -> torch.Tensor | None:
    """The fake tensor (``meta["val"]``) of an FX node; None for a non-node
    or a non-tensor value."""
    if isinstance(node, torch.fx.Node):
        value = node.meta.get("val")
        if isinstance(value, torch.Tensor):
            return value
    return None


def new_var_source(node: torch.fx.Node) -> torch.fx.Node | None:
    """The node one ``_new_var`` wrapper renames; None for any other node."""
    from ....language._tracing_ops import _new_var

    if node.op != "call_function" or node.target is not _new_var:
        return None
    if not node.args or not isinstance(node.args[0], torch.fx.Node):
        return None
    return node.args[0]


def strip_new_var(node: object) -> object:
    """``node`` with every ``_new_var`` wrapper removed (the core helper
    ``node_masking.skip_copies``)."""
    from ...node_masking import skip_copies

    return skip_copies(node)


def strip_k_mask(node: object) -> object:
    """``node`` without the ``_mask_to(x, 0)`` that zeroes an ``hl.dot``
    operand past its K tile, which ``node_masking`` keeps where the
    operand's lanes there may not be finite.  A plan reads an operand through
    it only where its own code leaves no such lane in the contraction."""
    from ....language._tracing_ops import _mask_to

    if is_call(node, _mask_to) and node.args[1] == 0:  # type: ignore[union-attr]
        return node.args[0]  # type: ignore[union-attr]
    return node


def is_k_mask(node: object) -> bool:
    """Whether ``node`` is a ``_mask_to(x, 0)`` read only as a matrix of
    ``hl.dot`` or ``hl.dot_scaled`` calls: the mask ``strip_k_mask`` reads
    through."""
    from ....language.matmul_ops import dot_operand_indices

    if not isinstance(node, torch.fx.Node) or strip_k_mask(node) is node:
        return False
    for user in node.users:
        indices = dot_operand_indices(user)
        if indices is None or node not in (user.args[i] for i in indices):
            return False
        if any(arg is node for i, arg in enumerate(user.args) if i not in indices):
            return False
    return bool(node.users)


def host_tensor_name(node: object) -> str | None:
    """The name of a ``_host_tensor(name)`` node; None for anything else."""
    from ....language._tracing_ops import _host_tensor

    if is_call(node, _host_tensor):
        assert isinstance(node, torch.fx.Node)
        name = node.args[0] if node.args else None
        return name if isinstance(name, str) else None
    return None


def scalar_value(node: object, *, allow_full: bool = False) -> float | None:
    """A Python number (``bool`` included) or ``aten.scalar_tensor(c)`` as a
    float; with ``allow_full`` also a 0-d ``aten.full([], c)`` /
    ``hl.full([], c)``. None for anything else."""
    if isinstance(node, (int, float)):
        return float(node)
    if is_call(node, _aten.scalar_tensor.default):
        assert isinstance(node, torch.fx.Node)
        value = node.args[0] if node.args else None
        return float(value) if isinstance(value, (int, float)) else None
    if not allow_full:
        return None
    from ....language import creation_ops

    if is_call(node, _aten.full.default, creation_ops.full):
        assert isinstance(node, torch.fx.Node)
        if len(node.args) < 2 or node.args[0] not in ([], ()):
            return None
        value = node.args[1]
        return float(value) if isinstance(value, (int, float)) else None
    return None


def is_neg_inf(node: object, *, allow_full: bool = False) -> bool:
    """``node`` is the literal ``-inf`` (see :func:`scalar_value`)."""
    value = scalar_value(node, allow_full=allow_full)
    return value is not None and value == float("-inf")


def constant_fill(node: object) -> float | None:
    """The constant ``c`` of a floating-point tensor that holds one value
    throughout, in the forms kernels spell such a tile: ``hl.full(shape, c)``
    / ``aten.full(shape, c)`` of any shape (``hl.zeros``, ``torch.full_like``
    and ``torch.zeros_like`` trace to them), and one such fill of zero plus
    or minus a constant (``hl.zeros(shape) - float("inf")``, ``hl.zeros(shape)
    + 1.0``: exact, since ``0 + x`` is ``x``), through ``_new_var`` copies.
    The sum is read one level deep: its operands are fills and numbers, not
    sums of their own, so a start is read off at most three nodes.

    Every element of the tensor is ``c`` rounded to the tensor's dtype, and
    that rounded value is the one returned: an infinity stays one, a number
    at or below half the dtype's smallest subnormal is 0 (``1e-50`` in fp32,
    ``1e-10`` in fp16), and a finite literal beyond the dtype's range, which
    rounds to an infinity, is not read. None for anything else: a fill by a
    runtime scalar, a NaN, any other arithmetic, a loaded tile.
    """
    from ....language import creation_ops

    node = strip_new_var(node)
    value = node_tensor(node)
    if value is None or not value.dtype.is_floating_point:
        return None
    dtype = value.dtype
    limit = torch.finfo(dtype).max

    def literal(operand: object) -> float | None:
        """``operand`` as the tensor's dtype holds it."""
        if not isinstance(operand, (int, float)) or operand != operand:
            return None
        if operand in (math.inf, -math.inf):
            return float(operand)
        if not -limit <= operand <= limit:
            return None
        return round_scalar(operand, dtype)

    def fill(operand: object) -> float | None:
        """The literal of a number, or of a ``full`` of the tensor's dtype."""
        if not isinstance(operand, torch.fx.Node):
            return literal(operand)
        operand = strip_new_var(operand)
        operand_value = node_tensor(operand)
        if (
            operand_value is None
            or operand_value.dtype != dtype
            or not is_call(operand, _aten.full.default, creation_ops.full)
        ):
            return None
        assert isinstance(operand, torch.fx.Node)
        return literal(operand.args[1]) if len(operand.args) >= 2 else None

    if is_call(node, _aten.full.default, creation_ops.full):
        return fill(node)
    operands = binary_pair(node, (_aten.add.Tensor, _aten.sub.Tensor))
    if operands is None:
        return None
    assert isinstance(node, torch.fx.Node)
    lhs, rhs = (fill(operand) for operand in operands)
    if lhs is None or rhs is None:
        return None
    if rhs == 0:
        return lhs
    if lhs == 0:
        return -rhs if node.target is _aten.sub.Tensor else rhs
    return None


def unit_fixed_block(env: CompileEnvironment, block_id: int) -> bool:
    """``block_id`` is pinned to one element: ``hl.tile(..., block_size=1)``
    or a scalar root ``hl.grid`` axis. Width alone does not prove the grid's
    logical begin or stride. An autotuned block's ``tile.begin``
    is its first row only, so a scalar index of it does not address the
    tile."""
    from ...compile_environment import FixedBlockSizeSource

    source = env.block_sizes[block_id].block_size_source
    return (
        isinstance(source, FixedBlockSizeSource)
        and isinstance(source.value, int)
        and source.value == 1
    )


def host_tensor_load(
    node: object, *, index_len: int
) -> tuple[str, torch.fx.Node] | None:
    """Match ``load(_host_tensor(name), [block, (:,)?], None, None)``: a host
    tensor read at one block index (``index_len`` 1) or at a block index and
    the full last dim (``index_len`` 2).

    Returns (host tensor name, block-index node) or None.
    """
    from ....language import memory_ops

    if not is_call(node, memory_ops.load):
        return None
    assert isinstance(node, torch.fx.Node)
    name = host_tensor_name(node.args[0])
    index = node.args[1]
    if name is None or not isinstance(index, (list, tuple)) or len(index) != index_len:
        return None
    if index_len == 2 and index[1] != slice(None):
        return None
    block = index[0]
    if not isinstance(block, torch.fx.Node):
        return None
    return name, block


def symnode_expr(node: object) -> str | None:
    """The expression text of a ``_get_symnode(text)`` node; None otherwise."""
    from ....language._tracing_ops import _get_symnode

    if is_call(node, _get_symnode):
        assert isinstance(node, torch.fx.Node)
        expr = node.args[0]
        if isinstance(expr, str):
            return expr
    return None


def symnode_sympy(node: object) -> sympy.Expr | None:
    """The traced SymInt / SymFloat's sympy expression behind an FX node
    (its ``meta["val"]``), or None."""
    if not isinstance(node, torch.fx.Node):
        return None
    value = node.meta.get("val")
    if not isinstance(value, (torch.SymInt, torch.SymFloat)):
        return None
    expr = value._sympy_()
    return expr if isinstance(expr, sympy.Expr) else None


def scale_operand(node: object) -> tuple[sympy.Expr | float, str] | None:
    """A runtime scale operand: a traced host SymFloat (its sympy expression
    and host expression text) or a Python number baked into the graph."""
    if isinstance(node, (int, float)) and not isinstance(node, bool):
        return float(node), repr(float(node))
    text = symnode_expr(node)
    sym = symnode_sympy(node)
    if text is None or sym is None:
        return None
    return sym, text


def split_scale(
    node: object,
) -> tuple[object, tuple[sympy.Expr | float, str]] | None:
    """``mul(x, scale)`` -> (x, scale operand); any other node is ``x * 1``."""
    if is_call(node, _aten.mul.Tensor):
        assert isinstance(node, torch.fx.Node)
        scale = scale_operand(node.args[1])
        if scale is None:
            return None
        return node.args[0], scale
    return node, (1.0, "1.0")


class FlattenedRowOffset(NamedTuple):
    """``tile.begin // rows_per_group * group_stride`` of block ``block_id``:
    the row offset of a tile's group in a tensor whose groups lie
    ``group_stride`` rows apart.  A kernel that tiles ``B*H*M`` query rows on
    one axis reads its batch head's ``N`` key rows of a ``[B*H*N, D]`` tensor
    at ``tile_n.index + tile_m.begin // M * N``."""

    block_id: int
    rows_per_group: int
    group_stride: int


def flattened_row_offset(
    node: object, tile_begin_block: Callable[[sympy.Symbol], int | None]
) -> FlattenedRowOffset | None:
    """The folded ``tile.begin // M * N`` behind a ``_get_symnode`` node: the
    host traces it as ``N*FloorDiv(u, M)`` with ``u`` a tile-begin symbol,
    which ``tile_begin_block`` maps to its block id (None for any other
    symbol).  None for any other expression."""
    from torch.utils._sympy.functions import FloorDiv

    expr = symnode_sympy(node)
    if expr is None:
        return None
    stride, quotient = expr.as_coeff_Mul()
    if not (
        isinstance(stride, sympy.Integer)
        and isinstance(quotient, FloorDiv)
        and len(quotient.args) == 2
    ):
        return None
    begin, rows = quotient.args
    if not (isinstance(begin, sympy.Symbol) and isinstance(rows, sympy.Integer)):
        return None
    block_id = tile_begin_block(begin)
    if block_id is None:
        return None
    return FlattenedRowOffset(block_id, int(rows), int(stride))


# The packed two-operand fp32 multiply ``hl.inline_asm_elementwise(...,
# pack=2)`` spells as PTX (``examples/blackwell_attention.py``): both fp32
# pairs are moved into 64-bit registers, multiplied by one ``mul.f32x2``
# (round-to-nearest, like ``aten.mul``) and unpacked.  Whitespace-normalized.
_PACKED_F32X2_MULTIPLY_ASM = (
    "{ .reg .b64 ra, rb, rc; mov.b64 ra, { $2, $3 }; mov.b64 rb, { $4, $5 }; "
    "mul.f32x2 rc, ra, rb; mov.b64 { $0, $1 }, rc; }"
)
_PACKED_F32X2_BINARY_CONSTRAINTS = "=r,=r,r,r,r,r"


def packed_f32x2_multiply(node: object) -> tuple[torch.fx.Node, torch.fx.Node] | None:
    """The two tensor operands of a pure, packed-by-two fp32
    ``inline_asm_elementwise`` whose asm is the ``mul.f32x2`` idiom: an
    elementwise ``aten.mul.Tensor`` under another spelling.  None for any
    other call."""
    from ....language.inline_asm_ops import inline_asm_elementwise

    if not is_call(node, inline_asm_elementwise):
        return None
    assert isinstance(node, torch.fx.Node)
    if len(node.args) < 6:
        return None
    asm, constraints, operands, dtype, is_pure, pack = node.args[:6]
    if not (
        isinstance(asm, str)
        and constraints == _PACKED_F32X2_BINARY_CONSTRAINTS
        and dtype is torch.float32
        and is_pure is True
        and pack == 2
        and " ".join(asm.split()) == _PACKED_F32X2_MULTIPLY_ASM
    ):
        return None
    if not isinstance(operands, (list, tuple)) or len(operands) != 2:
        return None
    lhs, rhs = operands
    if not (isinstance(lhs, torch.fx.Node) and isinstance(rhs, torch.fx.Node)):
        return None
    return lhs, rhs


def root_grid_origin_is_canonical(device_ir: DeviceIR) -> bool:
    """Whether every root grid axis of ``device_ir`` has a canonical task
    origin: it starts at the literal 0 in steps of 1
    (``device_ir.noncanonical_task_origin_block_ids``, which counts a range
    the call does not spell out, ``hl.tile(*ranges)``, as non-canonical).
    The fused attention bodies number the root grid's work items from 0 in
    steps of 1 (they decode an axis as ``pid // div % extent`` and never add
    its begin), so a kernel whose grid starts elsewhere or strides
    (``hl.tile([1, 0], ...)``, ``hl.grid(1, n)``, ``hl.grid(0, n, 2)``)
    stays on the general path."""
    noncanonical = device_ir.noncanonical_task_origin_block_ids
    return not any(
        block_id in noncanonical
        for block_ids in device_ir.grid_block_ids
        for block_id in block_ids
    )
