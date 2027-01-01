"""Whitelisted chain detector for tcgen05 fused epilogues.

A user-level epilogue lambda over a tcgen05 matmul result, e.g.

    out[tile_m, tile_n] = relu(acc).to(x.dtype)
    out[tile_m, tile_n] = (acc + residual[tile_m, tile_n]).to(x.dtype)

is structurally an *identity-style* store the role-local tcgen05 epilogue
*could* emit if we splice the chain inline at the per-thread T2R
register. The reachability check
(``reach_tcgen05_matmul_anchors`` in :mod:`cute_fx_walk`) only proves
*reachability* — that the value depends on a tcgen05-registered matmul
fx_node — and is the loud-failure backstop. This module owns the epilogue
classifier that produces a renderable inline expression over per-thread
``cute.TensorSSA`` fragments:

- Fast-path peephole matchers run first to preserve packed ``f32x2`` math
  templates (``silu``, ``tanh``, ``gelu``, ``sigmoid``), promoted rowvec
  staging, and fanout prefix sharing for common unary, scalar-binary,
  auxiliary-binary, and ``where`` select forms.
- General pure-pointwise FX DAG fallback (:mod:`tcgen05.pointwise_epilogue`):
  any acyclic elementwise FX node whose ``meta["lowering"]`` is an Inductor
  :class:`PointwiseLowering` — including arbitrary depth, multi-use carrier
  diamonds, kwarg-bearing forms (``add(..., alpha=k)``), ``clamp`` / ``pow`` /
  trig / rounding / ``expm1`` / ``log1p`` / ``rsqrt`` / ``isnan`` / ``isinf`` /
  ``copysign`` / ``sign``, and intermediate ``int8`` / ``int32`` / FP8 casts —
  lowers directly to verified ``cute.TensorSSA`` mini-SSA statements while
  reusing all existing TMA/SIMT/rowvec auxiliary loaders and
  :class:`_RuntimeScalarExpr` tile-uniform scalars.
- Position-remapping ops (``flip``, ``transpose``, ``roll``, ``gather``),
  coordinate-dependent ``index_expr`` (``mi.index``, ``ni.index``), RNG ops,
  ``float64`` intermediates, and unsupported auxiliary loads still bail to
  ``None`` so ``fragment_epilogue`` or the loud-failure diagnostic handles
  them.

The classifier is intentionally side-effect-free; the splice site in
``_codegen_cute_store_tcgen05_tile`` is responsible for substituting the
rendered expression in place of the existing
``tRS_rAcc.load().to(target_dtype)`` line. Auxiliary-tensor steps carry
the FX node of their ``load`` call so the splice site can recover the
auxiliary tensor + index expressions and emit the per-thread GMEM read
inline.
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import math
import operator
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast

import sympy
import torch

from ...language import _tracing_ops
from ...language import memory_ops
from ...language import view_ops
from ...language._gelu_tanh_approx import _gelu_erf
from ...language._gelu_tanh_approx import _gelu_tanh_approx
from ...language._gelu_tanh_approx import gelu_erf_epilogue_unary_step_template
from ...language._tracing_ops import _get_symnode
from ...language.creation_ops import full as helion_full
from ..compile_environment import CompileEnvironment
from ..inductor_lowering import PointwiseLowering
from .cute_fx_walk import aux_tensor_load_kind
from .cute_fx_walk import build_inner_outputs_index
from .cute_fx_walk import build_inner_outputs_index_from_graphs
from .cute_fx_walk import walk_carrier_to_tcgen05_matmul
from .dtypes import CUTLASS_POINTER_DTYPE_NAME
from .dtypes import FP8_DTYPES
from .dtypes import narrow_common_dtype
from .dtypes import round_scalar
from .gelu_tanh_approx import FAST_MATH_UNARY_OPS
from .gelu_tanh_approx import fast_math_unary_template
from .gelu_tanh_approx import gelu_tanh_cute_template
from .math_templates import SIGMOID_TEMPLATE
from .math_templates import float_literal
from .tcgen05.pointwise_epilogue import PointwiseInputSpec
from .tcgen05.pointwise_epilogue import is_tensorssa_dtype
from .tcgen05.pointwise_epilogue import lower_pointwise_to_tensorssa
from .tcgen05.pointwise_epilogue import silu_div_step_template
from .tcgen05_constants import Tcgen05RowvecAuxRow

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Sequence

    from ..device_ir import GraphInfo
    from ..inductor_lowering import CodegenState


# Whitelist semantics: every accepted op must (a) have exactly one tensor
# input (the chain's carrier), (b) read no global memory, (c) produce a
# tensor of the same shape and same dtype as the input. This rules out
# broadcast, reductions, and ops that read auxiliary tensors.
# Compile-time scalar arguments (e.g., ``aten.add.Tensor(x, 1.0)``) are
# folded into the rendered Python expression as numeric literals.


@dataclasses.dataclass(frozen=True)
class _UnaryOp:
    """A single accepted op rendered as ``template.format(inner=...)``.

    ``op_name`` is the human-readable op name used in ``__repr__`` for
    test diagnostics (e.g. ``"relu"``). ``template`` contains one or
    more ``{inner}`` placeholders and is the Python source the splice
    substitutes for the prior carrier local. The renderer keeps carriers
    bound at every step, so multi-reference templates can reuse the existing
    local directly without a second alias. ``transcendental`` marks an op a
    math library call (or a polynomial) renders: per element it costs tens of
    instructions, where an add or a cast costs one
    (``Tcgen05UnaryEpilogueChain.transcendental_op_count``). ``erf`` marks
    the ones that evaluate the error function
    (``Tcgen05UnaryEpilogueChain.applies_erf``: of the carrier).
    """

    op_name: str
    template: str
    transcendental: bool = False
    scalar_safe: bool = True
    erf: bool = False


_FLOAT_CAST_TYPES = {
    torch.float16: "cutlass.Float16",
    torch.bfloat16: "cutlass.BFloat16",
    torch.float32: "cutlass.Float32",
}


_INTEGER_OPERAND_DTYPES = frozenset(
    {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}
)


# A final cast is performed after the FP32 accumulator has been read.
# The storage type sizes the shared-memory ring and the TMA descriptor.
# Float64 is valid here even though the pointwise engine cannot compute
# in it. A torch.bool destination uses a byte, not a one-bit predicate.
TCGEN05_STORE_DTYPES = {
    dtype: name
    for dtype, name in CUTLASS_POINTER_DTYPE_NAME.items()
    if dtype in (*_FLOAT_CAST_TYPES, torch.float64, *FP8_DTYPES)
    or (not dtype.is_floating_point and is_tensorssa_dtype(dtype))
}


def _round_epilogue_expression(
    template: str, dtype: torch.dtype | None, *, packed_bf16: bool = False
) -> str:
    """Keep each low-precision FX result's rounding before later FP32 math."""
    if dtype not in (torch.float16, torch.bfloat16):
        return template
    assert dtype is not None
    if packed_bf16 and dtype is torch.bfloat16:
        return f"_cute_bf16_roundtrip_f32x2({template})"
    return f"({template}).to({_FLOAT_CAST_TYPES[dtype]}).to(cutlass.Float32)"


def _unary_step_for(target: object) -> _UnaryOp | None:
    """The accepted zero-arg unary step for ``target``, in the current
    settings' math regime: under ``fast_math`` the DSL math calls and the
    packed epilogue helpers take ``fastmath=True``.

    Both carrier-dependent and auxiliary ``exp`` lower through
    ``_cute_exp_exact_f32x2`` (which dispatches scalar operands to
    ``cute.math.exp`` and tensor fragments to packed ``f32x2``), and
    ``erf`` lowers through ``_cute_erf_exact_f32x2``.
    """
    step = _ZERO_ARG_TARGETS.get(target)
    if step is None:
        return None
    if (
        target is _gelu_tanh_approx
        and not CompileEnvironment.current().settings.fp_contraction
    ):
        # ``_cute_gelu_tanh_exact_f32x2`` emits an explicit ``fma_packed_f32x2``
        # that ``-fma=0`` does not split; fall back to the plain template.
        return dataclasses.replace(step, template=gelu_tanh_cute_template())
    if target is torch.ops.aten.exp.default:
        step = dataclasses.replace(step, template=_EXP_PACKED_TEMPLATE)
    if (
        step.op_name in FAST_MATH_UNARY_OPS
        and CompileEnvironment.current().settings.fast_math
    ):
        return dataclasses.replace(
            step, template=fast_math_unary_template(step.template)
        )
    return step


def _round_unary_step(step: _UnaryOp, node: torch.fx.Node) -> _UnaryOp:
    return dataclasses.replace(
        step,
        template=_round_epilogue_expression(step.template, _node_tensor_dtype(node)),
    )


def _floating_cast_step(
    node: torch.fx.Node,
) -> tuple[_UnaryOp, torch.fx.Node] | None:
    """Return the explicit FP16/BF16/FP32 conversion step and its operand."""
    cast_operand = _auxiliary_cast_operand(node)
    if cast_operand is None:
        return None
    operand, source_dtype, dtype = cast_operand
    # Tensor-core epilogues compute in FP32. A conversion through the requested
    # type retains the explicit rounding without changing subsequent math's
    # compute type. The final store still performs its own target conversion.
    template = (
        "{inner}.to(cutlass.Float32)"
        if dtype is torch.float32
        else _round_epilogue_expression(
            "{inner}", dtype, packed_bf16=source_dtype is torch.float32
        )
    )
    return _UnaryOp(op_name=f"to_{dtype}", template=template), operand


@dataclasses.dataclass(frozen=True)
class Tcgen05GroupedTailEpilogueMatch:
    """Exact grouped preserve-output M/N tail source match."""

    anchor: torch.fx.Node
    store_node: torch.fx.Node
    producer_nodes: tuple[torch.fx.Node, ...]
    n_sizes_tensor: torch.Tensor | None
    safe_group_node: torch.fx.Node
    has_m_tail_mask: bool
    has_n_tail_mask: bool
    store_mask: torch.fx.Node | None = None


@dataclasses.dataclass(frozen=True)
class _RuntimeScalarExpr:
    """A tile-uniform scalar, never a per-lane coordinate.

    ``source`` is the sympy expression of a host scalar lifted into the
    kernel (``alpha * acc`` with a float kernel argument) or the rank-0
    ``helion.language.load`` node of a device scalar (``acc * scale[()]``).
    Either renders inline as one ``cutlass.Float32`` value shared by the
    whole output tile; the splice site never binds or partitions it.
    """

    source: sympy.Expr | torch.fx.Node

    @property
    def is_host_scalar(self) -> bool:
        return isinstance(self.source, sympy.Expr)


@dataclasses.dataclass(frozen=True)
class _CurrentTensorExpr:
    """The current accumulator-derived value at one chain step.

    ``actual_dtype`` is the CuTe ``TensorSSA`` element dtype of the carrier
    entering the step (``torch.float32`` for all FP16/BF16/FP32 steps; native
    ``bool`` / integer / FP8 dtype when a general ``_PointwiseTensorExpr`` step
    produces a non-float-compute fragment).
    """

    actual_dtype: torch.dtype = torch.float32


@dataclasses.dataclass(frozen=True)
class _SecondCarrierTensorExpr:
    """The second accumulator value of a dual-accumulator epilogue (e.g. the up
    branch of ``act(acc_g) * acc_u``)."""


@dataclasses.dataclass(frozen=True, eq=False)
class _AuxiliaryTensorLoadExpr:
    """One identity-keyed aux-load leaf, including scalar/cast wrappers."""

    load_node: torch.fx.Node
    broadcast_axis: int | None
    template: str
    # Static non-negative leading subscripts before ``tile_m`` for a multi-dim
    # row-indexed colvec slice such as ``stats[0, tile_m]``.
    colvec_leading_indices: tuple[int, ...] = ()
    # Optional trailing-axis reduction over a small contiguous 2-D ``[M, P]``
    # FP32 auxiliary tensor (e.g. ``torch.sum(part[tile_m, :], dim=-1)``),
    # stored as ``(op, extent)`` where ``op`` is one of ``"sum"|"amax"|"amin"``.
    colvec_row_reduce: tuple[str, int] | None = None
    # The FX reduction node consumed by ``colvec_row_reduce`` (for deactivating
    # its ``ReductionLowering`` block_index in tcgen05 search/codegen).
    colvec_row_reduce_node: torch.fx.Node | None = None


@dataclasses.dataclass(frozen=True)
class _DeviceColvecExpr:
    """A per-row FP32 column vector computed on device by the matmul's
    side K-reduction over TMA-staged operand A and handed off via SMEM
    (``tcgen05/side_k_reduction.py``)."""

    node: torch.fx.Node
    template: str = "{aux}"


# Scoped set of verified side-K-reduction ``post_terminal`` FX nodes allowed
# to classify as ``_DeviceColvecExpr`` during a single epilogue analysis pass.
_ACTIVE_DEVICE_COLVEC_NODES: contextvars.ContextVar[frozenset[torch.fx.Node]] = (
    contextvars.ContextVar("_ACTIVE_DEVICE_COLVEC_NODES", default=frozenset())
)


# Splice-side bindings of chain leaves to pre-bound locals: every auxiliary
# load leaf (its per-subtile ``aux_loaded`` value), optional rank-0 device
# scalars, and optional side-K-reduction per-row SMEM scalars.
_LeafBindings = dict[
    _AuxiliaryTensorLoadExpr | _RuntimeScalarExpr | _DeviceColvecExpr, str
]


@dataclasses.dataclass(frozen=True)
class _UnaryTensorExpr:
    """A whitelisted elementwise unary operation over an auxiliary expression."""

    step: _UnaryOp
    operand: _TensorExpr

    @functools.cached_property
    def contains_current(self) -> bool:
        """Whether the expression reads the carrier; computed once, so a
        subtree several uses share is visited once."""
        return _tensor_expr_contains_current(self.operand)


@dataclasses.dataclass(frozen=True)
class _BinaryTensorExpr:
    """A binary operation preserving the auxiliary FX tree's association."""

    op_name: str
    op_template: str
    lhs: _TensorExpr
    rhs: _TensorExpr

    @functools.cached_property
    def contains_current(self) -> bool:
        """Whether the expression reads the carrier (``_UnaryTensorExpr``)."""
        return _tensor_expr_contains_current(self.lhs) or (
            self.rhs is not self.lhs and _tensor_expr_contains_current(self.rhs)
        )


@dataclasses.dataclass(frozen=True)
class _SelectTensorExpr:
    """``where(condition, on_true, on_false)``, rendered as ``cute.where``.

    A branch is an expression or a literal already rounded to the select's
    result type (a ``float``, spelled inline)."""

    condition: _TensorExpr
    on_true: _TensorExpr | float
    on_false: _TensorExpr | float

    @property
    def branch_exprs(self) -> tuple[_TensorExpr, ...]:
        return tuple(
            branch
            for branch in (self.on_true, self.on_false)
            if not isinstance(branch, float)
        )

    @functools.cached_property
    def contains_current(self) -> bool:
        """Whether the expression reads the carrier (``_UnaryTensorExpr``)."""
        return any(
            _tensor_expr_contains_current(child)
            for child in (self.condition, *self.branch_exprs)
        )


@dataclasses.dataclass(frozen=True)
class _PointwiseTensorExpr:
    """An arbitrary pure-pointwise FX node lowered over ``cute.TensorSSA``
    fragments via Helion's Inductor :class:`PointwiseLowering` IR."""

    op_name: str
    operands: tuple[_TensorExpr, ...]
    program: tuple[tuple[str, str], ...]
    result_expr: str
    result_dtype: torch.dtype
    actual_dtype: torch.dtype
    is_tensor_ssa: bool
    transcendental_count: int = 0
    uses_tensor_only_ops: bool = False

    @functools.cached_property
    def contains_current(self) -> bool:
        return any(_tensor_expr_contains_current(operand) for operand in self.operands)


_TensorExpr = (
    _CurrentTensorExpr
    | _SecondCarrierTensorExpr
    | _AuxiliaryTensorLoadExpr
    | _UnaryTensorExpr
    | _BinaryTensorExpr
    | _SelectTensorExpr
    | _PointwiseTensorExpr
    | _RuntimeScalarExpr
    | _DeviceColvecExpr
)


# The aux-leaf template of an FP32 conversion of the loaded value
# (``aux.to(torch.float32)``; ``_canonical_aux_load_operand``).
_F32_CAST_AUX_TEMPLATE = "({aux}).to(cutlass.Float32)"
# Leaf templates whose 16-bit operand reaches FP32 epilogue ops unrounded: the
# bare load, which the DSL promotes in unrounded FP32 binary ops, and an
# explicit FP32 conversion (``bias.to(torch.float32)``).
_F32_PROMOTED_LEAF_TEMPLATES = ("{aux}", _F32_CAST_AUX_TEMPLATE)


def _bare_leaf_only_in_unrounded_binary(
    expr: _TensorExpr, leaf: _AuxiliaryTensorLoadExpr
) -> tuple[bool, bool]:
    """Return ``(found, safe)`` for a bare 16-bit ``leaf`` inside ``expr``.

    ``safe`` is True only when every occurrence of ``leaf`` in ``expr`` is a
    direct operand of an unrounded FP32 ``_BinaryTensorExpr`` (no ``.to(``
    in ``op_template``), so pre-widening the staged row to FP32 is
    bit-identical.
    """
    if expr is leaf:
        return True, False
    if isinstance(expr, _BinaryTensorExpr):
        unrounded = ".to(" not in expr.op_template
        found = False
        for child in (expr.lhs, expr.rhs):
            if child is leaf:
                if not unrounded:
                    return True, False
                found = True
            else:
                c_found, c_safe = _bare_leaf_only_in_unrounded_binary(child, leaf)
                if not c_safe:
                    return True, False
                found = found or c_found
        return found, True
    if isinstance(expr, _UnaryTensorExpr):
        return _bare_leaf_only_in_unrounded_binary(expr.operand, leaf)
    if isinstance(expr, _SelectTensorExpr):
        found = False
        for child in (expr.condition, *expr.branch_exprs):
            c_found, c_safe = _bare_leaf_only_in_unrounded_binary(child, leaf)
            if not c_safe:
                return True, False
            found = found or c_found
        return found, True
    return False, True


def aux_leaf_promoted_by_f32_root(
    chain: Tcgen05UnaryEpilogueChain, leaf: _AuxiliaryTensorLoadExpr
) -> bool:
    """Whether ``leaf`` is always read as FP32 by ``chain``.

    True when ``leaf`` carries an explicit FP32 conversion wrapper
    (``_F32_CAST_AUX_TEMPLATE``, e.g. ``bias[tile_n].to(torch.float32)``), or
    when it is a bare 16-bit load consumed only as a direct operand of
    unrounded FP32 binary ops in ``chain``. A 16-bit leaf may then be staged
    already converted: fp16/bf16 -> fp32 is exact, and the explicit FP32 cast
    on a staged FP32 value is the identity.
    """
    if leaf.template not in _F32_PROMOTED_LEAF_TEMPLATES or not chain.steps:
        return False
    if leaf.template == _F32_CAST_AUX_TEMPLATE:
        return True
    saw_use = False
    for step in chain.steps:
        found, safe = _bare_leaf_only_in_unrounded_binary(step.expr, leaf)
        if not safe:
            return False
        saw_use = saw_use or found
    return saw_use


def tcgen05_rowvec_aux_row(
    chain: Tcgen05UnaryEpilogueChain, leaf: _AuxiliaryTensorLoadExpr, itemsize: int
) -> Tcgen05RowvecAuxRow:
    """The row stage an N-broadcast (``bias[tile_n]``) aux leaf of
    ``itemsize`` bytes takes: staged converted to FP32 when it is a 16-bit
    leaf always read as FP32 by ``chain`` (``aux_leaf_promoted_by_f32_root``)."""
    return Tcgen05RowvecAuxRow(
        itemsize=itemsize,
        promoted=itemsize == 2 and aux_leaf_promoted_by_f32_root(chain, leaf),
    )


def tcgen05_rowvec_stage_copy_shape(
    *, epi_warp_count: int, bn: int, aux_extent: int | None
) -> tuple[int, int] | None:
    """``(threads, elems)`` of the one cooperative copy filling a promoted
    FP32 row stage of width ``bn``.

    Rows at least as wide as the epilogue warps' thread count spread one or
    more elements per thread; narrower rows (bn=64 or 32) use whole warps of
    one element each, so every ``bn`` that is a multiple of 32 gets the stage
    instead of the per-subtile GMEM path. ``None`` when the row's static
    extent is unknown or does not split into whole copies.
    """
    max_threads = epi_warp_count * 32
    if aux_extent is None or max_threads <= 0 or bn % 32 != 0:
        return None
    copy_elems = max(1, (bn + max_threads - 1) // max_threads)
    if bn % copy_elems != 0 or aux_extent % copy_elems != 0:
        return None
    threads = bn // copy_elems
    if threads % 32 != 0 or threads > max_threads:
        return None
    return threads, copy_elems


def aux_leaf_takes_promoted_f32_stage(
    chain: Tcgen05UnaryEpilogueChain,
    leaf: _AuxiliaryTensorLoadExpr,
    *,
    aux_dtype_bits: int,
    epi_warp_count: int,
    bn: int,
    aux_extent: int | None,
) -> bool:
    """Whether the store lowering stages ``leaf`` as a promoted FP32 row.

    One predicate for the matmul plan (which picks the (128, 32) subtile for
    such epilogues) and the store lowering (which allocates the stage): a
    16-bit N-broadcast row always read as FP32 by ``chain``
    (:func:`aux_leaf_promoted_by_f32_root`) whose width splits into whole
    cooperative copies (:func:`tcgen05_rowvec_stage_copy_shape`). The
    store-site conditions both sides also require -- ``pre_acc_wait``, a
    full-tile TMA-store epilogue into a row-major output, an epilogue subtile
    at least 128 rows tall and no whole-fragment register hoist -- are
    checked by the callers.
    """
    return (
        aux_dtype_bits == 16
        and leaf.broadcast_axis == 1
        and aux_leaf_promoted_by_f32_root(chain, leaf)
        and tcgen05_rowvec_stage_copy_shape(
            epi_warp_count=epi_warp_count, bn=bn, aux_extent=aux_extent
        )
        is not None
    )


def rowvec_aux_stage_copy_elems(
    aux_dtype_bits: int,
    block_n: int,
    aux_extent: int | None,
    *,
    copy_bits: int = 128,
) -> int | None:
    """Return the vector width when a row-vector aux can be staged safely."""
    if aux_extent is None or aux_dtype_bits <= 0:
        return None
    if copy_bits % aux_dtype_bits != 0:
        return None
    copy_elems = copy_bits // aux_dtype_bits
    if copy_elems <= 0:
        return None
    if block_n % copy_elems != 0 or aux_extent % copy_elems != 0:
        return None
    return copy_elems


def rowvec_aux_takes_per_warp_f32_stage(
    *,
    aux_dtype_bits: int,
    broadcast_axis: int | None,
    epi_warp_count: int,
    bn: int,
    aux_extent: int | None,
) -> bool:
    """Whether a row-vector leaf takes the warp-private FP32 SMEM stage.

    The shape half of the store lowering's ``pre_acc_wait`` decision (its
    site conditions -- full-tile TMA-store epilogue into a row-major output,
    an epilogue tile of at least 128 rows, no whole-fragment register hoist
    -- are the caller's): a 32-bit N-broadcast row whose width splits into
    whole 32-lane copies (``bn % (32 * copy_elems) == 0``), on the B200
    sweep's profitable widths (``bn >= 64``, a stage of at most 4 KiB).
    """
    if aux_dtype_bits != 32 or broadcast_axis != 1:
        return False
    copy_elems = rowvec_aux_stage_copy_elems(aux_dtype_bits, bn, aux_extent)
    if copy_elems is None or bn % (32 * copy_elems) != 0:
        return False
    return bn >= 64 and epi_warp_count * bn * (aux_dtype_bits // 8) <= 4 * 1024


def fanout_pre_wait_stages_rowvec_aux(
    chains: Sequence[Tcgen05UnaryEpilogueChain],
    *,
    bm: int,
    bn: int,
    epi_warp_count: int,
) -> bool:
    """Whether ``pre_acc_wait`` would SMEM-stage a row-vector leaf of a shared
    two-output epilogue.

    The fan-out traversal concatenates both stores' per-tile setups and does
    not compose a per-store stage and barrier, so the splice declines such
    kernels; this is the same decision at config level.  The fan-out's own
    schedule fixes the site conditions: a full-tile TMA-store epilogue into
    row-major outputs (``prove_paired_fanout``), the default epilogue tile of
    ``bm`` rows (the 128-row staging gate is ``bm >= 128``) and no two-CTA
    m128 register hoist (the paired fan-out needs ``bm == 256``).
    """
    if bm < 128:
        return False
    for chain in chains:
        for leaf in chain.auxiliary_tensor_loads:
            if leaf.broadcast_axis != 1:
                continue
            tensor_node = leaf.load_node.args[0]
            assert isinstance(tensor_node, torch.fx.Node)
            tensor = tensor_node.meta["val"]
            assert isinstance(tensor, torch.Tensor)
            bits = tensor.dtype.itemsize * 8
            extent = tensor.shape[0] if isinstance(tensor.shape[0], int) else None
            if rowvec_aux_takes_per_warp_f32_stage(
                aux_dtype_bits=bits,
                broadcast_axis=1,
                epi_warp_count=epi_warp_count,
                bn=bn,
                aux_extent=extent,
            ) or aux_leaf_takes_promoted_f32_stage(
                chain,
                leaf,
                aux_dtype_bits=bits,
                epi_warp_count=epi_warp_count,
                bn=bn,
                aux_extent=extent,
            ):
                return True
    return False


@dataclasses.dataclass(frozen=True)
class _AuxiliaryTensorExprStep:
    """One expression over the current carrier, scalars, and auxiliary loads."""

    expr: _TensorExpr

    @property
    def operands(self) -> tuple[_AuxiliaryTensorLoadExpr, ...]:
        return _auxiliary_tensor_expr_operands(self.expr)

    @property
    def hoistable_aux_expr(self) -> _TensorExpr | None:
        """Return a nontrivial aux-only side of the root carrier binary op
        (not a side that reads the carrier too: ``acc * sigmoid(acc)``), or
        the computed condition of a select between the carrier and a literal
        (ReLU backward's ``x <= 0``)."""
        if isinstance(self.expr, _SelectTensorExpr):
            branches = (self.expr.on_true, self.expr.on_false)
            if (
                all(
                    isinstance(branch, (float, _CurrentTensorExpr))
                    for branch in branches
                )
                and not isinstance(self.expr.condition, _AuxiliaryTensorLoadExpr)
                and not _tensor_expr_contains_current(self.expr.condition)
            ):
                return self.expr.condition
            return None
        if not isinstance(self.expr, _BinaryTensorExpr):
            return None
        for carrier, other in (
            (self.expr.lhs, self.expr.rhs),
            (self.expr.rhs, self.expr.lhs),
        ):
            if (
                isinstance(carrier, _CurrentTensorExpr)
                and not isinstance(other, _AuxiliaryTensorLoadExpr)
                and not _tensor_expr_contains_current(other)
            ):
                return other
        return None

    def render_hoistable_aux_prelude_and_expr(
        self,
        aux_locals_by_expr: _LeafBindings,
        local_name_factory: object,
        prelude_indent: str,
        prebound_subexprs: dict[int, str] | None = None,
    ) -> tuple[str, str]:
        aux_expr = self.hoistable_aux_expr
        assert aux_expr is not None
        assert all(operand in aux_locals_by_expr for operand in self.operands)
        return _render_auxiliary_tensor_expr(
            aux_expr,
            "",
            aux_locals_by_expr,
            local_name_factory,
            prelude_indent,
            dict(prebound_subexprs) if prebound_subexprs else None,
        )

    def render_with_hoisted_aux(self, carrier_name: str, aux_name: str) -> str:
        if isinstance(self.expr, _SelectTensorExpr):
            on_true, on_false = (
                float_literal(branch) if isinstance(branch, float) else carrier_name
                for branch in (self.expr.on_true, self.expr.on_false)
            )
            return f"cute.where({aux_name}, {on_true}, {on_false})"
        assert isinstance(self.expr, _BinaryTensorExpr)
        if isinstance(self.expr.lhs, _CurrentTensorExpr):
            lhs, rhs = carrier_name, aux_name
        else:
            assert isinstance(self.expr.rhs, _CurrentTensorExpr)
            lhs, rhs = aux_name, carrier_name
        return self.expr.op_template.format(lhs=lhs, rhs=rhs)

    def render_prelude_and_expr(
        self,
        carrier_name: str,
        aux_locals_by_expr: _LeafBindings,
        local_name_factory: object,
        prelude_indent: str,
        bound_locals: dict[int, str] | None = None,
        second_carrier_name: str = "",
    ) -> tuple[str, str]:
        """Render this step with an explicit local binding for each load leaf."""
        assert all(operand in aux_locals_by_expr for operand in self.operands)
        return _render_auxiliary_tensor_expr(
            self.expr,
            carrier_name,
            aux_locals_by_expr,
            local_name_factory,
            prelude_indent,
            bound_locals=bound_locals,
            second_carrier_name=second_carrier_name,
        )


# The cute DSL surface for whitelisted unary operations. Renderings are
# inline Python expressions on a TensorSSA value. All renderings
# preserve dtype (we only operate on float accumulators here), so the
# trailing ``.to(target_dtype)`` downcast in the existing splice site
# stays correct.

# `relu` must propagate NaN (`torch.relu(NaN) = NaN`) and zero out
# negative inputs including `-inf` (`torch.relu(-inf) = 0`). Naive
# `where(x > 0, x, 0)` returns 0 for NaN (`NaN > 0` is False), so we
# guard with `x != x` (the canonical NaN-detection idiom on TensorSSA;
# `cute` does not expose a generic `isnan` for it) and feed NaN through
# unchanged. The `(x + abs(x)) * 0.5` shortcut would be one expression
# but produces NaN for `-inf` (`-inf + inf = NaN`), which mismatches
# `torch.relu(-inf) = 0`; the explicit double-where is the only inline
# rendering that matches torch on the full IEEE float input range.
_RELU_TEMPLATE = (
    "cute.where(({inner}) != ({inner}), ({inner}),"
    " cute.where(({inner}) > 0.0, ({inner}), 0.0))"
)
_ABS_TEMPLATE = "cute.math.absf({inner})"
_NEG_TEMPLATE = "(-({inner}))"
_TANH_TEMPLATE = "_cute_tanh_exact_f32x2({inner})"
_EXP_TEMPLATE = "cute.math.exp({inner})"
_EXP_PACKED_TEMPLATE = "_cute_exp_exact_f32x2({inner})"
_GELU_TANH_TEMPLATE = "_cute_gelu_tanh_exact_f32x2({inner})"
_LOG_TEMPLATE = "cute.math.log({inner})"
_LOG1P_TEMPLATE = "_cute_log1p_exact_f32x2({inner})"
_SQRT_TEMPLATE = "cute.math.sqrt({inner})"
_RSQRT_TEMPLATE = "cute.math.rsqrt({inner})"
_ERF_TEMPLATE = "_cute_erf_exact_f32x2({inner})"
# Use the same FP32 expression as the default pointwise sigmoid lowering.
# The chain renderer retains each result's dtype rounding separately.
_SIGMOID_TEMPLATE = SIGMOID_TEMPLATE.format(x="{inner}")

# The two silu decompositions ``_classify_silu`` folds compute what the
# pointwise lowering computes for them, so a fused epilogue and an unfused
# one agree bit for bit (``_silu_step``).  The chain renderer always binds
# ``{inner}`` to a fresh local before formatting, so the repeated ``{inner}``
# resolves to a single SSA name (no source-size blowup).
# ``x * sigmoid(x)``: the sigmoid contract, with or without ``fast_math``.
_SILU_SIGMOID_TEMPLATE = f"(({{inner}}) * {_SIGMOID_TEMPLATE})"


def _add_const_template(scalar: float) -> str:
    return f"(({{inner}}) + {scalar!r})"


def _sub_const_template(scalar: float) -> str:
    return f"(({{inner}}) - {scalar!r})"


def _rsub_const_template(scalar: float) -> str:
    # `scalar - x`. aten.sub.Tensor with a tensor as second arg can
    # appear via `c - acc`; the lambda walks the FX user side and only
    # accepts the form where the carrier is one of the two args.
    return f"({scalar!r} - ({{inner}}))"


def _mul_const_template(scalar: float) -> str:
    return f"(({{inner}}) * {scalar!r})"


def _div_const_template(scalar: float) -> str:
    return f"(({{inner}}) / {scalar!r})"


def _rdiv_const_template(scalar: float) -> str:
    return f"({scalar!r} / ({{inner}}))"


def _scalar_binary_template(
    target: object,
    scalar: float,
    *,
    forward_form: bool,
) -> str | None:
    if target is torch.ops.aten.add.Tensor:
        return _add_const_template(scalar)
    if target is torch.ops.aten.mul.Tensor:
        return _mul_const_template(scalar)
    if target is torch.ops.aten.sub.Tensor:
        return (
            _sub_const_template(scalar)
            if forward_form
            else _rsub_const_template(scalar)
        )
    if target is torch.ops.aten.div.Tensor:
        return (
            _div_const_template(scalar)
            if forward_form
            else _rdiv_const_template(scalar)
        )
    return None


# Mapping of accepted aten/prims targets to ``_UnaryOp`` rows. The
# classifier looks the row up at match time and emits it directly;
# binary scalar ops are handled separately below since their template
# depends on the extracted constant.
#
# ``_gelu_tanh_approx`` is keyed on the helion-API wrapper itself
# (the FX target the ``aten.gelu.default`` decomp materializes for
# the ``approximate="tanh"`` overload), not an aten op. The wrapper
# is the same object every FX traced kernel sees, so identity-keying
# off it is stable across kernels. The template routes through the
# op-major packed f32x2 helper ``_cute_gelu_tanh_exact_f32x2`` using
# PyTorch's exact grouping ``0.5 * x * (1 + tanh(kappa * (x +
# 0.044715 * (x * x * x))))``; see ``helion/language/_gelu_tanh_approx.py``
# for constants and motivation.
_ZERO_ARG_TARGETS: dict[object, _UnaryOp] = {
    torch.ops.aten.relu.default: _UnaryOp(
        op_name="relu",
        template=_RELU_TEMPLATE,
        scalar_safe=False,
    ),
    torch.ops.aten.abs.default: _UnaryOp(op_name="abs", template=_ABS_TEMPLATE),
    torch.ops.aten.neg.default: _UnaryOp(op_name="neg", template=_NEG_TEMPLATE),
    torch.ops.aten.tanh.default: _UnaryOp(
        op_name="tanh", template=_TANH_TEMPLATE, transcendental=True
    ),
    torch.ops.aten.exp.default: _UnaryOp(
        op_name="exp", template=_EXP_TEMPLATE, transcendental=True
    ),
    torch.ops.aten.log.default: _UnaryOp(
        op_name="log", template=_LOG_TEMPLATE, transcendental=True
    ),
    torch.ops.aten.log1p.default: _UnaryOp(
        op_name="log1p", template=_LOG1P_TEMPLATE, transcendental=True
    ),
    torch.ops.aten.sqrt.default: _UnaryOp(
        op_name="sqrt", template=_SQRT_TEMPLATE, transcendental=True
    ),
    torch.ops.aten.rsqrt.default: _UnaryOp(
        op_name="rsqrt", template=_RSQRT_TEMPLATE, transcendental=True
    ),
    torch.ops.aten.erf.default: _UnaryOp(
        op_name="erf", template=_ERF_TEMPLATE, transcendental=True, erf=True
    ),
    # ``aten.sigmoid.default`` is accepted as a standalone unary step so
    # ``out[tile] = sigmoid(acc).to(...)`` fuses end-to-end. Its FP32
    # expression matches the default pointwise sigmoid lowering;
    # low-precision results retain their separate rounding step.
    torch.ops.aten.sigmoid.default: _UnaryOp(
        op_name="sigmoid",
        template=_SIGMOID_TEMPLATE,
        transcendental=True,
    ),
    _gelu_erf: _UnaryOp(
        op_name="gelu_erf",
        template=gelu_erf_epilogue_unary_step_template(),
        transcendental=True,
        erf=True,
    ),
    # ``F.gelu(x, approximate="tanh")`` (mapped to ``_gelu_tanh_approx``
    # by the device_ir decomp) — single FX node routed through the packed
    # f32x2 helper ``_cute_gelu_tanh_exact_f32x2``.
    _gelu_tanh_approx: _UnaryOp(
        op_name="gelu_tanh_approx",
        template=_GELU_TANH_TEMPLATE,
        transcendental=True,
    ),
    # Conversions require their dtype argument and are handled separately by
    # _floating_cast_step so intermediate rounding is retained explicitly.
}


# Binary ops that the chain analyzer accepts. Both scalar (the
# other operand is a compile-time literal int/float) and
# auxiliary-tensor (the other operand is a
# ``helion.language.load`` of a 2-D auxiliary GMEM tensor matching
# the output tile shape) forms are routed through ``_classify_binary``
# below. Both arg positions are checked so ``acc <op> other`` and
# ``other <op> acc`` both fuse; for non-commutative ops
# (``sub``, ``div``) the renderer picks the correct direction. These
# targets are also rejected if any unexpected ``kwargs`` are present
# (e.g. ``aten.add.Tensor`` accepts ``alpha=k`` which would silently
# change the rendered expression — see the kwarg-rejection branch in
# ``_classify_binary``).
_SCALAR_BINARY_TARGETS: frozenset[object] = frozenset(
    {
        torch.ops.aten.add.Tensor,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.div.Tensor,
    }
)


_AUX_EXPR_BINARY_TEMPLATES: dict[object, str] = {
    torch.ops.aten.add.Tensor: "{lhs} + {rhs}",
    torch.ops.aten.mul.Tensor: "{lhs} * {rhs}",
    torch.ops.aten.sub.Tensor: "{lhs} - {rhs}",
    torch.ops.aten.div.Tensor: "{lhs} / {rhs}",
}

_BINARY_OP_NAMES: dict[object, str] = {
    torch.ops.aten.add.Tensor: "add",
    torch.ops.aten.mul.Tensor: "mul",
    torch.ops.aten.sub.Tensor: "sub",
    torch.ops.aten.div.Tensor: "div",
}

# Elementwise comparisons over auxiliary expressions (``acc * (c[tile] > 0)``,
# the relu-backward mask).  Both overloads trace with the scalar second; the
# TensorSSA operators lower to the ordered ``cmpf`` predicates (``UNE`` for
# ``ne``), which is exactly torch's NaN behaviour for every one of these.
_COMPARE_TARGETS: dict[object, tuple[str, str]] = {
    torch.ops.aten.gt.Tensor: ("gt", "({lhs}) > ({rhs})"),
    torch.ops.aten.gt.Scalar: ("gt", "({lhs}) > ({rhs})"),
    torch.ops.aten.ge.Tensor: ("ge", "({lhs}) >= ({rhs})"),
    torch.ops.aten.ge.Scalar: ("ge", "({lhs}) >= ({rhs})"),
    torch.ops.aten.lt.Tensor: ("lt", "({lhs}) < ({rhs})"),
    torch.ops.aten.lt.Scalar: ("lt", "({lhs}) < ({rhs})"),
    torch.ops.aten.le.Tensor: ("le", "({lhs}) <= ({rhs})"),
    torch.ops.aten.le.Scalar: ("le", "({lhs}) <= ({rhs})"),
    torch.ops.aten.eq.Tensor: ("eq", "({lhs}) == ({rhs})"),
    torch.ops.aten.eq.Scalar: ("eq", "({lhs}) == ({rhs})"),
    torch.ops.aten.ne.Tensor: ("ne", "({lhs}) != ({rhs})"),
    torch.ops.aten.ne.Scalar: ("ne", "({lhs}) != ({rhs})"),
}

# torch promotes a boolean operand of floating arithmetic to the floating
# dtype (``True -> 1.0``); a Boolean TensorSSA converts the same way (Boolean
# is an Integer subtype, ``itofp``).  The promoted value is exact in every
# floating dtype, so one FP32 step models the promotion to any of them.
_BOOL_TO_FLOAT_STEP = _UnaryOp(op_name="mask", template="({inner}).to(cutlass.Float32)")
_TO_FLOAT32_STEP = _UnaryOp(
    op_name="to_float32", template="({inner}).to(cutlass.Float32)"
)


def _integer_to_float(source: torch.dtype, target: torch.dtype) -> _UnaryOp:
    """The FP32 values of an integer operand. A 16-bit ``target`` rounds them,
    as torch does."""
    value = "({inner})"
    if source is torch.uint8:
        # One element of a Uint8 tensor converts as a signed byte, 200 to -56.
        value = "(({inner}).to(cutlass.Int32) & cutlass.Int32(255))"
    template = _round_epilogue_expression(f"{value}.to(cutlass.Float32)", target)
    return _UnaryOp(op_name=f"integer_to_{target}", template=template)


def _promote_operand(
    expr: _TensorExpr, node: torch.fx.Node, result_dtype: torch.dtype | None
) -> _TensorExpr | None:
    """Return ``expr`` as the floating operand torch makes of ``node``.

    A boolean or integer operand of a floating-point result is promoted; a
    boolean operand anywhere else (a boolean result, or no dtype) is not
    modelled. Without the conversion, ``acc * rows[tile_m][:, None]`` of a
    uint8 ``rows`` leaves it to CuTe:

        tcgen05_chain_step = tcgen05_acc_loaded * tcgen05_aux_loaded_0

    which reads the one value of a row as a signed byte.
    """
    dtype = _node_tensor_dtype(node)
    if dtype in _INTEGER_OPERAND_DTYPES and result_dtype in _FLOAT_CAST_TYPES:
        return _UnaryTensorExpr(
            step=_integer_to_float(
                cast("torch.dtype", dtype), cast("torch.dtype", result_dtype)
            ),
            operand=expr,
        )
    if dtype != torch.bool:
        return expr
    if result_dtype is None or not result_dtype.is_floating_point:
        return None
    return _UnaryTensorExpr(step=_BOOL_TO_FLOAT_STEP, operand=expr)


def _common_dtype_operand(
    expr: _TensorExpr, node: torch.fx.Node, other: torch.fx.Node
) -> _TensorExpr:
    """``expr``, the tensor operand ``node`` of a binary op beside ``other``,
    converted as torch converts it: rounded to a 16-bit common dtype it does
    not carry (``acc.to(torch.bfloat16) * scale[()]`` rounds the 0-d fp32
    scale to bf16 before the product).  A host scalar is no tensor and keeps
    its value."""
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or not isinstance(
        other.meta.get("val"), torch.Tensor
    ):
        return expr
    common = narrow_common_dtype(node, other)
    # _promote_operand() has rounded a boolean or an integer.
    if common is None or val.dtype == common or not val.dtype.is_floating_point:
        return expr
    return _UnaryTensorExpr(
        step=_UnaryOp(
            op_name=f"to_{common}",
            template=_round_epilogue_expression("{inner}", common),
        ),
        operand=expr,
    )


def _operand_dtype_matches(
    expr: _TensorExpr, node: torch.fx.Node, result_dtype: torch.dtype
) -> bool:
    """Whether an aux operand already carries the binary op's result dtype.

    A host scalar is weakly typed: torch promotes it to the tensor operand's
    dtype like a literal.  A promoted boolean operand was just converted.
    A rank-0 load is a tensor operand and must already carry the result dtype.
    """
    if _is_host_scalar_expr(expr):
        return True
    if _node_tensor_dtype(node) == torch.bool:
        return True
    return _node_tensor_dtype(node) == result_dtype


def _round_literal(
    value: float, dtype: torch.dtype, *, finite: bool = True
) -> float | None:
    """``value`` rounded to ``dtype``; ``None`` when ``finite`` and it rounds
    to a non-finite value (the arithmetic templates splice ``repr(value)``,
    and ``repr(inf)`` is ``inf``; see ``_extract_scalar``). The chain is
    analyzed while lowering, under the tracing mode, which ``round_scalar``
    steps out of."""
    rounded = round_scalar(value, dtype)
    return rounded if math.isfinite(rounded) or not finite else None


def _fold_scalar_literal(arg: object) -> object:
    """A 0-d constant as the literal it holds; any other argument unchanged.

    Inductor lowers a constant operand of a pointwise op to a 0-d FP32
    ``hl.full`` (``x * 0.5`` -> ``x * hl.full([], 0.5, dtype=torch.float32)``,
    ``mask == 0`` -> ``mask == hl.full([], 0, dtype=torch.int64)``),
    and a Python number where torch needs a tensor (``torch.where(m, acc,
    0.0)``) traces to ``aten.scalar_tensor``; the chain treats both like the
    number.
    """
    if not isinstance(arg, torch.fx.Node) or arg.op != "call_function":
        return arg
    val = arg.meta.get("val")
    if (
        arg.target is helion_full
        and not arg.kwargs
        and len(arg.args) >= 2
        and isinstance(val, torch.Tensor)
        and val.ndim == 0
        and (
            val.dtype is torch.float32
            or (type(arg.args[1]) is int and val.dtype in _INTEGER_OPERAND_DTYPES)
        )
    ):
        value = arg.args[1]
    elif (
        # hl.full([], 257, dtype=torch.bfloat16) holds 256.
        arg.target in (helion_full, torch.ops.aten.full.default)
        and len(arg.args) >= 2
        and arg.args[0] == []
        and isinstance(val, torch.Tensor)
        and val.ndim == 0
        and val.dtype in _FLOAT_CAST_TYPES
    ):
        value = arg.args[1]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = _round_literal(value, val.dtype, finite=False)
    elif (
        arg.target is torch.ops.aten.scalar_tensor.default
        and len(arg.args) == 1
        and arg.kwargs.get("dtype") in _FLOAT_CAST_TYPES
    ):
        # The 0-d tensor holds the value rounded to its dtype (Helion traces
        # a select's literal at the select's result dtype).
        value = arg.args[0]
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            value = _round_literal(value, arg.kwargs["dtype"], finite=False)
    else:
        return arg
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return value
    return arg


def _binary_operands(node: torch.fx.Node) -> tuple[object, object]:
    """The two operands of the binary ``node`` (the lowering's
    ``strip_unused_inputs`` keeps a repeated operand, so ``x * x`` reaches the
    chain as ``mul(x, x)``; a ``None`` is a pruned input and declines) with
    0-d ``hl.full`` constants as their literals (``_fold_scalar_literal``).

    Unlike a Python number, a 0-d tensor operand converts to a 16-bit result
    type first: ``bf16_x * hl.full([], 0.1)`` multiplies by
    ``bf16(0.1) = 0.10009765625``, so its literal is rounded to that type (a
    literal that rounds to infinity stays the node, which no template takes).
    """
    args = node.args
    if len(args) < 2 or args[0] is None or args[1] is None:
        return None, None
    result_dtype = _node_tensor_dtype(node)

    def fold(arg: object) -> object:
        value = _fold_scalar_literal(arg)
        if (
            value is arg
            or result_dtype is None
            or result_dtype not in (torch.float16, torch.bfloat16)
        ):
            return value
        assert isinstance(value, (int, float))
        rounded = _round_literal(value, result_dtype)
        return arg if rounded is None else rounded

    return fold(args[0]), fold(args[1])


def _boolean_mask_cast(node: torch.fx.Node) -> torch.fx.Node | None:
    """The boolean operand of ``node`` when it converts a boolean mask to
    ``torch.bool`` (an identity) or to a floating type (the exact 0/1
    promotion), else ``None``."""
    if (
        node.op == "call_function"
        and node.target is torch.ops.prims.convert_element_type.default
        and not node.kwargs
        and len(node.args) == 2
        and isinstance(node.args[0], torch.fx.Node)
        and _node_tensor_dtype(node.args[0]) is torch.bool
        and (node.args[1] is torch.bool or node.args[1] in _FLOAT_CAST_TYPES)
    ):
        return node.args[0]
    return None


def _integer_cast_step(
    node: torch.fx.Node,
) -> tuple[_UnaryOp, torch.fx.Node] | None:
    """The conversion of an integer operand to a floating type, as in
    ``(x @ w) * mask[:, None].to(torch.float32)`` of an int64 padding mask,
    and that operand. A 16-bit type rounds the FP32 value, as torch does."""
    if (
        node.op != "call_function"
        or node.target is not torch.ops.prims.convert_element_type.default
        or node.kwargs
        or len(node.args) != 2
        or node.args[1] not in _FLOAT_CAST_TYPES
        or not isinstance(node.args[0], torch.fx.Node)
        or _node_tensor_dtype(node.args[0]) not in _INTEGER_OPERAND_DTYPES
    ):
        return None
    operand = node.args[0]
    source = cast("torch.dtype", _node_tensor_dtype(operand))
    return _integer_to_float(source, cast("torch.dtype", node.args[1])), operand


def _extract_scalar(arg: object) -> float | None:
    """Return ``float(arg)`` if ``arg`` is a finite Python int/float;
    else ``None``. Booleans intentionally return ``None`` (the scalar
    binary whitelist does not accept boolean arithmetic, which has
    different semantics than the float arithmetic the templates
    render). Non-finite floats (``inf``, ``-inf``, ``nan``) are also
    rejected because they ``repr`` to bare identifiers (``inf``,
    ``nan``) that are not valid Python expressions in the rendered
    cute DSL source — a whitelisted ``acc + float("inf")`` would
    splice into invalid code. Users wanting non-finite arithmetic
    can pass it through an aux-tensor lambda where the value is
    materialized as a tensor element.

    Lifted ``SymFloat`` / ``SymInt`` kernel arguments and rank-0 aux
    loads (``scale[()]``) are not literals: they are classified as
    :class:`_RuntimeScalarExpr` leaves and rendered inline.
    Helion's host-tensor guard (:class:`exc.HostTensorDirectUsage`)
    still rejects ``acc + scalar_t`` against a bare 0-d host tensor
    upstream of this analyzer.
    """
    if isinstance(arg, bool):
        return None  # Boolean scalars are not whitelisted.
    if isinstance(arg, (int, float)):
        val = float(arg)
        if not math.isfinite(val):
            # ``repr(float("inf")) == "inf"`` is a bare identifier
            # in Python; rendering it as a literal in the splice
            # site emits invalid source. Bail to the loud-failure
            # backstop so the user sees a structured error.
            return None
        return val
    return None


def _is_helion_load_node(node: torch.fx.Node) -> bool:
    from ...language.memory_ops import load as helion_load

    return node.op == "call_function" and node.target is helion_load


def _unmasked_helion_load_args(
    node: torch.fx.Node,
) -> tuple[object, object] | None:
    if not _is_helion_load_node(node) or node.kwargs or len(node.args) < 2:
        return None
    if len(node.args) >= 3 and node.args[2] is not None:
        return None
    if len(node.args) >= 4 and node.args[3] is not None:
        return None
    return node.args[0], node.args[1]


def _auxiliary_cast_operand(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, torch.dtype, torch.dtype] | None:
    """Validate a shape-preserving numeric cast using the traced tensor metadata.

    Auxiliary conversions are separate from the accumulator-chain whitelist.
    Integer, boolean, float8/float64, bitcasts and device/layout conversions
    remain outside this narrow floating-point expression contract.
    """
    if (
        node.op != "call_function"
        or node.target is not torch.ops.prims.convert_element_type.default
        or node.kwargs
        or len(node.args) != 2
    ):
        return None
    operand, target_dtype = node.args
    if not isinstance(operand, torch.fx.Node) or not isinstance(
        target_dtype, torch.dtype
    ):
        return None
    source = operand.meta.get("val")
    result = node.meta.get("val")
    if (
        not isinstance(source, torch.Tensor)
        or not isinstance(result, torch.Tensor)
        or source.dtype not in _FLOAT_CAST_TYPES
        or target_dtype not in _FLOAT_CAST_TYPES
        or result.dtype != target_dtype
        or tuple(source.shape) != tuple(result.shape)
    ):
        return None
    return operand, source.dtype, target_dtype


def _column_broadcast_operand(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, str] | None:
    """The operand a column broadcast (``v[:, None]``, ``v.unsqueeze(-1)``,
    ``v.reshape([tile_m, 1])``) makes a column, with its local-value template
    (``_canonical_aux_load_operand``): an fp32 conversion of a load under
    the broadcast is the template, as for a 2-D auxiliary load
    (``b[tile_n].to(torch.float32)[:, None]``). Any other operand comes
    back unchanged with ``"{aux}"``, so callers check that it is a load."""
    column = _mask_base_from_broadcast(node, data_axis=0)
    if column is None:
        return None
    load, template, _ = _canonical_aux_load_operand(column)
    return load, template


def _row_broadcast_operand(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, str] | None:
    """The operand a row broadcast (``v[None, :]``, ``v.unsqueeze(0)``,
    ``v.reshape([1, tile_n])``) makes a row, with its local-value template
    (``_canonical_aux_load_operand``)."""
    row = _mask_base_from_broadcast(node, data_axis=1)
    if row is None:
        return None
    load_node, template, _ = _canonical_aux_load_operand(row)
    return load_node, template


def _static_nonneg_int(item: object) -> int | None:
    if isinstance(item, bool):
        return None
    if isinstance(item, int):
        return item if item >= 0 else None
    if isinstance(item, torch.fx.Node):
        val = item.meta.get("val")
        if isinstance(val, int) and not isinstance(val, bool) and val >= 0:
            return val
    return None


_COLVEC_ROW_REDUCE_MAX_EXTENT = 512
_COLVEC_ROW_REDUCE_TARGETS: dict[object, str] = {
    torch.ops.aten.sum.dim_IntList: "sum",
    torch.ops.aten.amax.default: "amax",
    torch.ops.aten.amin.default: "amin",
}


def _unwrap_row_reduce_input(node: torch.fx.Node) -> torch.fx.Node:
    """Strip an optional ``_mask_to(src, identity)`` wrapper emitted around
    ``amax`` / ``amin`` reduction inputs."""
    if (
        node.op == "call_function"
        and node.target is _tracing_ops._mask_to
        and not node.kwargs
        and len(node.args) >= 1
        and isinstance(node.args[0], torch.fx.Node)
    ):
        return node.args[0]
    return node


def _match_colvec_row_reduce_base(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, str] | None:
    """Shared structural pre-check for trailing-axis ``sum`` / ``amax`` /
    ``amin`` over a 2-D ``part[tile_m, :]`` load."""
    if (
        node.op != "call_function"
        or node.target not in _COLVEC_ROW_REDUCE_TARGETS
        or node.kwargs
        or len(node.args) not in (2, 3)
        or not isinstance(node.args[0], torch.fx.Node)
    ):
        return None
    dims = node.args[1]
    if not (isinstance(dims, (list, tuple)) and len(dims) == 1 and dims[0] in (-1, 1)):
        return None
    if len(node.args) == 3 and bool(node.args[2]):
        # keepdim=True produces rank 2, not a 1-D colvec.
        return None
    inner = _unwrap_row_reduce_input(node.args[0])
    load_node, _, _ = _canonical_aux_load_operand(inner)
    if _unmasked_helion_load_args(load_node) is None:
        return None
    subscripts = load_node.args[1]
    if not (
        isinstance(subscripts, (list, tuple))
        and len(subscripts) == 2
        and subscripts[1] == slice(None, None, None)
    ):
        return None
    return load_node, _COLVEC_ROW_REDUCE_TARGETS[node.target]


def _column_vector_row_reduce(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
) -> tuple[torch.fx.Node, str, int] | None:
    """Match a trailing-axis ``sum`` / ``amax`` / ``amin`` over a small
    contiguous 2-D ``[M, P]`` FP32 auxiliary tensor (e.g.
    ``torch.sum(part[tile_m, :], dim=-1)``) with static
    ``1 <= P <= _COLVEC_ROW_REDUCE_MAX_EXTENT``.

    Returns ``(load_node, op, extent)`` or ``None``.
    """
    base = _match_colvec_row_reduce_base(node)
    if base is None:
        return None
    load_node, op = base
    if (
        carrier_tile_shape is None
        or len(carrier_tile_shape) != 2
        or carrier_tile_index_nodes is None
        or len(carrier_tile_index_nodes) != 2
    ):
        return None
    arg_node = node.args[0]
    assert isinstance(arg_node, torch.fx.Node)
    arg_val = arg_node.meta.get("val")
    out_val = node.meta.get("val")
    if not (
        isinstance(arg_val, torch.Tensor)
        and arg_val.ndim == 2
        and isinstance(out_val, torch.Tensor)
        and out_val.ndim == 1
        and out_val.dtype == torch.float32
    ):
        return None
    source, subscripts = load_node.args[0], load_node.args[1]
    tensor = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim != 2
        or tensor.dtype != torch.float32
        or tensor.stride(1) != 1
        or not isinstance(tensor.shape[1], int)
        or not (1 <= tensor.shape[1] <= _COLVEC_ROW_REDUCE_MAX_EXTENT)
        or not isinstance(subscripts, (list, tuple))
        or subscripts[0] is not carrier_tile_index_nodes[0]
    ):
        return None
    if carrier_global_shape is not None and (
        len(carrier_global_shape) != 2 or tensor.shape[0] != carrier_global_shape[0]
    ):
        return None
    return load_node, op, int(tensor.shape[1])


def _is_colvec_row_reduce_node(node: torch.fx.Node) -> bool:
    """Structural predicate for ``_is_auxiliary_tensor_expr_node``."""
    return _match_colvec_row_reduce_base(node) is not None


def _column_vector_leaf_load(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
) -> tuple[torch.fx.Node, str, tuple[int, ...]] | None:
    """Match a 1-D row-indexed leaf load (bare or fp32-cast) over ``tile_m``:
    ``bias[tile_m]`` (rank 1) or ``stats[0, tile_m]`` (rank >= 2 with static
    non-negative leading subscripts and stride 1 on the last dim).

    Under a column broadcast (``expr[:, None]`` / ``expr.unsqueeze(-1)``) this
    produces the colvec form (``aux_tensor_load_kind``'s ``("broadcast", 2)``):
    the splice reads one scalar per row through a stride-(1, 0) view of the row
    slice (``tcgen05/store_epilogue``), matching the host-expanded
    ``bias.unsqueeze(1).expand(m, n)`` (used by swap-AB biased GEMMs as well as
    per-row normalization epilogues).
    """
    load, template, _ = _canonical_aux_load_operand(node)
    if (
        _unmasked_helion_load_args(load) is None
        or carrier_tile_shape is None
        or len(carrier_tile_shape) != 2
        or carrier_tile_index_nodes is None
        or len(carrier_tile_index_nodes) != 2
    ):
        return None
    source, subscripts = load.args[0], load.args[1]
    tensor = source.meta.get("val") if isinstance(source, torch.fx.Node) else None
    if (
        not isinstance(tensor, torch.Tensor)
        or tensor.ndim < 1
        or tensor.stride(-1) != 1
        or not isinstance(subscripts, (list, tuple))
        or len(subscripts) != tensor.ndim
        or subscripts[-1] is not carrier_tile_index_nodes[0]
    ):
        return None
    leading: list[int] = []
    for dim, sub in enumerate(subscripts[:-1]):
        idx = _static_nonneg_int(sub)
        extent = tensor.shape[dim]
        if idx is None or not isinstance(extent, int) or idx >= extent:
            return None
        leading.append(idx)
    # The vector covers every output row: a shorter one whose length the
    # tile divides would pass the tile check and read past its end.
    if carrier_global_shape is not None and (
        len(carrier_global_shape) != 2 or tensor.shape[-1] != carrier_global_shape[0]
    ):
        return None
    return load, template, tuple(leading)


def _unwrap_broadcast_aux_subscript(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, int | None]:
    """Unwrap a singleton-axis broadcast subscript around an aux operand.

    Recognizes:
    - Rank-2 subscripts on a rank-1 operand: ``x[None, :]`` (insert axis 0:
      row-broadcast of a 1-D row vector ``lw[tile_n]``) and ``x[:, None]``
      (insert axis 1: column-broadcast of a 1-D column vector ``v[tile_m]``).
    - Rank-3 subscripts on a rank-2 operand: ``x[None, :, :]`` (insert axis 0:
      batch-broadcast of a 2-D exact mask ``mask[tile_m, tile_n]``) and
      ``x[:, None, :]`` (insert axis 1: row-broadcast of a per-batch row
      vector ``alibi[tile_l, 0, tile_n]``).
    Every other subscript (non-full slices, gathers, higher-rank inserts) stays
    unstripped so the caller rejects it.
    """
    if (
        node.op == "call_function"
        and node.target is view_ops.subscript
        and not node.kwargs
        and len(node.args) == 2
        and isinstance(node.args[0], torch.fx.Node)
        and isinstance(node.args[1], (list, tuple))
    ):
        inner = node.args[0]
        inner_val = inner.meta.get("val")
        sub = node.args[1]
        full = slice(None, None, None)
        if isinstance(inner_val, torch.Tensor):
            if inner_val.ndim == 1 and len(sub) == 2:
                if sub[0] is None and sub[1] == full:
                    return inner, 0
                if sub[0] == full and sub[1] is None:
                    return inner, 1
            if inner_val.ndim == 2 and len(sub) == 3:
                if sub[0] is None and sub[1] == full and sub[2] == full:
                    return inner, 0
                if sub[0] == full and sub[1] is None and sub[2] == full:
                    return inner, 1
    return node, None


def _canonical_aux_load_operand(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, str, int | None]:
    """Return ``(load_node, aux_template, broadcast_insert_axis)``.

    Preserve the existing raw-load/fp32-load source and hoisting fast paths.
    Other supported conversions are explicit nodes in the auxiliary tree.
    """
    unwrapped, insert_axis = _unwrap_broadcast_aux_subscript(node)
    if _is_helion_load_node(unwrapped):
        return unwrapped, "{aux}", insert_axis
    if (
        unwrapped.op == "call_function"
        and unwrapped.target is torch.ops.prims.convert_element_type.default
        and not unwrapped.kwargs
        and len(unwrapped.args) == 2
        and unwrapped.args[1] is torch.float32
        and isinstance(unwrapped.args[0], torch.fx.Node)
        and _auxiliary_cast_operand(unwrapped) is not None
    ):
        inner = unwrapped.args[0]
        if _is_helion_load_node(inner):
            return inner, _F32_CAST_AUX_TEMPLATE, insert_axis
    return node, "{aux}", None


def _aux_load_operand(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, str, int | None]:
    """Return ``(load_node, aux_template, broadcast_insert_axis)`` for accepted aux operands.

    ``aux_template`` is a ``{aux}``-keyed expression applied to the loaded
    per-thread aux local before the outer binary op. This covers wrapped
    residual terms such as ``0.5 * residual[tile_m, tile_n].to(torch.float32)``
    without broadening the general chain model to arbitrary non-scalar binary
    reuse.
    """
    load_node, aux_template, insert_axis = _canonical_aux_load_operand(node)
    if load_node is not node:
        return load_node, aux_template, insert_axis
    if node.op != "call_function" or node.target is not torch.ops.aten.mul.Tensor:
        return node, "{aux}", None
    if node.kwargs or len(node.args) < 2:
        return node, "{aux}", None
    lhs, rhs = _binary_operands(node)
    if isinstance(lhs, torch.fx.Node):
        scalar = _extract_scalar(rhs)
        inner = lhs
    elif isinstance(rhs, torch.fx.Node):
        scalar = _extract_scalar(lhs)
        inner = rhs
    else:
        return node, "{aux}", None
    if scalar is None:
        return node, "{aux}", None
    load_node, inner_template, insert_axis = _canonical_aux_load_operand(inner)
    if load_node is inner and not _is_helion_load_node(load_node):
        return node, "{aux}", None
    if len(inner.users) > 1 or len(load_node.users) > 1:
        # The load's other uses (GELU backward reads ``x`` bare and as
        # ``x * 0.5``) read the same leaf: one load, the scale a separate step.
        return node, "{aux}", None
    load_dtype = _node_tensor_dtype(load_node)
    if load_dtype is None or not load_dtype.is_floating_point:
        return node, "{aux}", None
    return (
        load_node,
        _round_epilogue_expression(
            f"(({inner_template}) * {scalar!r})", _node_tensor_dtype(node)
        ),
        insert_axis,
    )


def _runtime_scalar(node: torch.fx.Node) -> _RuntimeScalarExpr | None:
    if node.op != "call_function" or node.target is not _get_symnode:
        return None
    value = node.meta.get("val")
    if not isinstance(value, (torch.SymInt, torch.SymFloat)):
        return None
    if not node.meta.get("helion_host_scalar", False):
        return None
    expr = value.node.expr
    if not isinstance(expr, sympy.Expr):
        return None
    return _RuntimeScalarExpr(expr)


def _is_host_scalar_expr(expr: _TensorExpr) -> bool:
    return isinstance(expr, _RuntimeScalarExpr) and expr.is_host_scalar


def _is_auxiliary_tensor_expr_node(node: torch.fx.Node, depth: int = 0) -> bool:
    """Return whether ``node`` is structurally an aux-only expression."""
    if depth >= 32:
        return False
    if _runtime_scalar(node) is not None:
        return True
    load_node, _, _ = _aux_load_operand(node)
    if _is_helion_load_node(load_node):
        return True
    # a column-broadcast 1-D expression (``expr.reshape([tile_m, 1])`` or
    # ``bias[tile_m][:, None]`` or ``torch.rsqrt(ss[tile_m] / d + eps)[:, None]``),
    # a device-computed side-K column vector, a row broadcast, or a small 2-D
    # row reduction (``torch.sum(part[tile_m, :], dim=-1)``), so the carrier
    # walk skips it whichever side of the binary op it is on
    column = _column_broadcast_operand(node)
    if column is not None and column[0] in _ACTIVE_DEVICE_COLVEC_NODES.get():
        return True
    row = _row_broadcast_operand(node)
    if row is not None and _is_helion_load_node(row[0]):
        return True
    if (col_base := _mask_base_from_broadcast(node, data_axis=0)) is not None:
        return _is_auxiliary_tensor_expr_node(col_base, depth + 1)
    if _is_colvec_row_reduce_node(node):
        return True
    if node.op != "call_function" or node.kwargs:
        return False
    if (mask := _boolean_mask_cast(node)) is not None:
        return _is_auxiliary_tensor_expr_node(mask, depth + 1)
    cast_step = _floating_cast_step(node)
    if cast_step is not None:
        return _is_auxiliary_tensor_expr_node(cast_step[1], depth + 1)
    unary_step = _unary_step_for(node.target)
    unary_operand: torch.fx.Node | None = None
    if unary_step is not None:
        if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
            return False
        unary_operand = node.args[0]
    else:
        silu = _classify_silu(node)
        if silu is not None:
            _, unary_operand = silu
    if unary_operand is not None:
        return _is_auxiliary_tensor_expr_node(unary_operand, depth + 1)
    if node.target is torch.ops.aten.where.self and len(node.args) == 3:
        # ``_classify_select``: a condition and expression or literal branches
        cond, *branches = node.args
        if not isinstance(cond, torch.fx.Node) or not _is_auxiliary_tensor_expr_node(
            cond, depth + 1
        ):
            return False
        for branch in branches:
            branch = _fold_scalar_literal(branch)
            if isinstance(branch, torch.fx.Node):
                if not _is_auxiliary_tensor_expr_node(branch, depth + 1):
                    return False
            elif not isinstance(branch, (int, float)) or isinstance(branch, bool):
                return False
        return True
    if (
        node.target not in _SCALAR_BINARY_TARGETS
        and node.target not in _COMPARE_TARGETS
    ) or len(node.args) != 2:
        return False
    lhs, rhs = _binary_operands(node)
    lhs_is_expr = isinstance(lhs, torch.fx.Node) and _is_auxiliary_tensor_expr_node(
        lhs, depth + 1
    )
    rhs_is_expr = (
        lhs_is_expr  # a repeated operand is checked once
        if rhs is lhs
        else isinstance(rhs, torch.fx.Node)
        and _is_auxiliary_tensor_expr_node(rhs, depth + 1)
    )
    if lhs_is_expr and rhs_is_expr:
        return True
    if lhs_is_expr:
        return _extract_scalar(rhs) is not None
    if rhs_is_expr:
        return _extract_scalar(lhs) is not None
    return False


_LeafExpr = TypeVar(
    "_LeafExpr", _AuxiliaryTensorLoadExpr, _RuntimeScalarExpr, _DeviceColvecExpr
)


def _tensor_expr_children(expr: _TensorExpr) -> tuple[_TensorExpr, ...]:
    if isinstance(
        expr,
        (
            _CurrentTensorExpr,
            _SecondCarrierTensorExpr,
            _AuxiliaryTensorLoadExpr,
            _RuntimeScalarExpr,
            _DeviceColvecExpr,
        ),
    ):
        return ()
    if isinstance(expr, _UnaryTensorExpr):
        return (expr.operand,)
    if isinstance(expr, _BinaryTensorExpr):
        return (expr.lhs, expr.rhs)
    if isinstance(expr, _SelectTensorExpr):
        return (expr.condition, *expr.branch_exprs)
    if isinstance(expr, _PointwiseTensorExpr):
        return expr.operands
    raise AssertionError(f"unexpected tensor expression: {type(expr).__name__}")


def _distinct_tensor_expr_nodes(
    exprs: Sequence[_TensorExpr],
) -> Iterator[_TensorExpr]:
    """Every node under ``exprs`` once, in visit order, by identity: a subtree
    several uses share (a repeated operand, ``y * (1 - y)``) is visited once,
    and nodes are never hashed (the frozen expression nodes compare by value,
    so hashing one rehashes its whole subtree)."""
    seen: set[int] = set()
    pending = list(reversed(exprs))
    while pending:
        current = pending.pop()
        if id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        pending.extend(reversed(_tensor_expr_children(current)))


def _tensor_expr_leaves(
    expr: _TensorExpr, kind: type[_LeafExpr]
) -> tuple[_LeafExpr, ...]:
    """The ``kind`` leaves under ``expr``, in visit order: one load per leaf,
    one binding, and one visit (``_distinct_tensor_expr_nodes``)."""
    return tuple(
        dict.fromkeys(
            node
            for node in _distinct_tensor_expr_nodes((expr,))
            if isinstance(node, kind)
        )
    )


def _auxiliary_tensor_expr_operands(
    expr: _TensorExpr,
) -> tuple[_AuxiliaryTensorLoadExpr, ...]:
    return _tensor_expr_leaves(expr, _AuxiliaryTensorLoadExpr)


def _is_float_colvec(leaf: _AuxiliaryTensorLoadExpr) -> bool:
    """Whether ``leaf`` is a column vector (``broadcast_axis == 2``) of
    floating values.

    A select or a general pointwise operation needs one representation of its
    operands for every config. It loads a boolean or integer column, such as
    the padding mask of ``(x @ w).masked_fill(mask[:, None], 0)``, as a
    ``TensorSSA`` fragment (``colvec_leaves_needing_tensor_ssa``)."""
    if leaf.broadcast_axis != 2:
        return False
    dtype = _node_tensor_dtype(leaf.load_node)
    return dtype is None or dtype.is_floating_point


def _contains_colvec_leaf(expr: _TensorExpr) -> bool:
    """Whether ``expr`` reads any floating column-vector leaf.

    ``store_epilogue`` materializes column vectors either as a per-row scalar
    or as a full ``TensorSSA`` fragment depending on the config's epilogue tile
    geometry, so forms that require a fixed scalar-vs-fragment representation
    must decline expressions containing such a leaf (``_is_float_colvec``).
    """
    return any(_is_float_colvec(leaf) for leaf in _auxiliary_tensor_expr_operands(expr))


def _select_has_tensor_branch(expr: _SelectTensorExpr) -> bool:
    """Whether at least one branch of ``expr`` renders as a ``TensorSSA``."""
    return any(
        not isinstance(branch, float)
        and (_tensor_expr_contains_current(branch) or _has_tensor_leaf(branch))
        for branch in (expr.on_true, expr.on_false)
    )


def _tensor_expr_contains_current(expr: _TensorExpr) -> bool:
    """Whether ``expr`` references the accumulator carrier, evaluated
    iteratively so deep epilogue DAGs never hit Python's recursion limit."""
    if isinstance(expr, (_CurrentTensorExpr, _SecondCarrierTensorExpr)):
        return True
    if isinstance(
        expr, (_AuxiliaryTensorLoadExpr, _RuntimeScalarExpr, _DeviceColvecExpr)
    ):
        return False
    if not isinstance(
        expr,
        (
            _UnaryTensorExpr,
            _BinaryTensorExpr,
            _SelectTensorExpr,
            _PointwiseTensorExpr,
        ),
    ):
        raise AssertionError(f"unexpected tensor expression: {type(expr).__name__}")
    cached = expr.__dict__.get("contains_current")
    if cached is not None:
        return bool(cached)
    stack: list[tuple[_TensorExpr, bool]] = [(expr, False)]
    while stack:
        node, expanded = stack.pop()
        if (
            isinstance(
                node,
                (
                    _CurrentTensorExpr,
                    _SecondCarrierTensorExpr,
                    _AuxiliaryTensorLoadExpr,
                    _RuntimeScalarExpr,
                ),
            )
            or "contains_current" in node.__dict__
        ):
            continue
        if expanded:
            val = any(
                True
                if isinstance(c, (_CurrentTensorExpr, _SecondCarrierTensorExpr))
                else (
                    False
                    if isinstance(c, (_AuxiliaryTensorLoadExpr, _RuntimeScalarExpr))
                    else bool(c.__dict__["contains_current"])
                )
                for c in _tensor_expr_children(node)
            )
            object.__setattr__(node, "contains_current", val)
        else:
            stack.append((node, True))
            for child in _tensor_expr_children(node):
                if (
                    not isinstance(
                        child,
                        (
                            _CurrentTensorExpr,
                            _SecondCarrierTensorExpr,
                            _AuxiliaryTensorLoadExpr,
                            _RuntimeScalarExpr,
                        ),
                    )
                    and "contains_current" not in child.__dict__
                ):
                    stack.append((child, False))
    return bool(expr.__dict__["contains_current"])


def _tensor_expr_uses_second_carrier(expr: _TensorExpr) -> bool:
    return any(
        isinstance(node, _SecondCarrierTensorExpr)
        for node in _distinct_tensor_expr_nodes((expr,))
    )


def _render_runtime_scalar(expr: _RuntimeScalarExpr) -> str:
    """Render one tile-uniform scalar as an inline ``cutlass.Float32`` value."""
    from ..device_function import DeviceFunction

    df = DeviceFunction.current()
    if isinstance(expr.source, torch.fx.Node):
        from .emitters.memory_access import _cute_scalar_load_expr

        tensor_node = expr.source.args[0]
        assert isinstance(tensor_node, torch.fx.Node)
        tensor = tensor_node.meta["val"]
        assert isinstance(tensor, torch.Tensor)
        tensor_name = df.tensor_arg(tensor).name
        # The chain is spliced as source text, so the argument pruner never
        # sees this read; pin the tensor like the per-subtile aux operands.
        df.placeholder_args.add(tensor_name)
        value = _cute_scalar_load_expr(tensor_name, [], tensor.dtype)
    else:
        value = df.sympy_expr(expr.source)
    return f"cutlass.Float32({value})"


def _render_auxiliary_tensor_expr(
    expr: _TensorExpr,
    carrier_name: str,
    aux_locals_by_expr: _LeafBindings,
    local_name_factory: object,
    prelude_indent: str,
    bound_locals: dict[int, str] | None = None,
    *,
    second_carrier_name: str = "",
) -> tuple[str, str]:
    """Render an expression tree into bound TensorSSA locals.

    A subtree shared by several uses (a repeated operand, ``y * (1 - y)``)
    binds one local: ``bound_locals`` maps each rendered node to its local.
    """
    if bound_locals is None:
        bound_locals = {}
    if id(expr) in bound_locals:
        return "", bound_locals[id(expr)]
    # Iterative left-to-right DFS post-order matches recursive rendering order
    # while handling arbitrarily deep expression DAGs without RecursionError.
    stack: list[tuple[_TensorExpr, bool]] = [(expr, False)]
    parts: list[str] = []
    while stack:
        current, ready = stack.pop()
        if id(current) in bound_locals:
            continue
        if ready:
            prelude, local = _render_auxiliary_tensor_expr_node(
                current,
                carrier_name,
                aux_locals_by_expr,
                local_name_factory,
                prelude_indent,
                bound_locals,
                second_carrier_name=second_carrier_name,
            )
            bound_locals[id(current)] = local
            parts.append(prelude)
            continue
        stack.append((current, True))
        for child in reversed(_tensor_expr_children(current)):
            if id(child) not in bound_locals:
                stack.append((child, False))
    return "".join(parts), bound_locals[id(expr)]


def _render_auxiliary_tensor_expr_node(
    expr: _TensorExpr,
    carrier_name: str,
    aux_locals_by_expr: _LeafBindings,
    local_name_factory: object,
    prelude_indent: str,
    bound_locals: dict[int, str],
    *,
    second_carrier_name: str = "",
) -> tuple[str, str]:
    if isinstance(expr, _RuntimeScalarExpr):
        # A splice site that bound the scalar once per output tile (ahead of
        # the accumulator wait) names the local; otherwise the leaf renders
        # inline at every use.
        bound = aux_locals_by_expr.get(expr)
        return "", bound if bound is not None else _render_runtime_scalar(expr)
    if isinstance(expr, _CurrentTensorExpr):
        return "", carrier_name
    if isinstance(expr, _SecondCarrierTensorExpr):
        assert second_carrier_name, (
            "dual-accumulator epilogue expression requires second_carrier_name"
        )
        return "", second_carrier_name
    if isinstance(expr, _DeviceColvecExpr):
        assert expr in aux_locals_by_expr, "device colvec leaf has no local binding"
        col_local = aux_locals_by_expr[expr]
        if expr.template == "{aux}":
            return "", col_local
        local = local_name_factory("tcgen05_aux_expr")  # type: ignore[operator]
        assert isinstance(local, str)
        rendered = expr.template.format(aux=col_local)
        return f"{prelude_indent}{local} = {rendered}\n", local
    if isinstance(expr, _AuxiliaryTensorLoadExpr):
        assert expr in aux_locals_by_expr, "auxiliary load leaf has no local binding"
        aux_local = aux_locals_by_expr[expr]
        if expr.template == "{aux}":
            return "", aux_local
        local = local_name_factory("tcgen05_aux_expr")  # type: ignore[operator]
        assert isinstance(local, str)
        rendered = expr.template.format(aux=aux_local)
        return f"{prelude_indent}{local} = {rendered}\n", local
    if isinstance(expr, _UnaryTensorExpr):
        prelude, operand = _render_auxiliary_tensor_expr(
            expr.operand,
            carrier_name,
            aux_locals_by_expr,
            local_name_factory,
            prelude_indent,
            bound_locals,
            second_carrier_name=second_carrier_name,
        )
        local_prefix = (
            "tcgen05_chain_step"
            if _tensor_expr_contains_current(expr)
            else "tcgen05_aux_expr"
        )
        local = local_name_factory(local_prefix)  # type: ignore[operator]
        assert isinstance(local, str)
        rendered = expr.step.template.format(inner=operand)
        return prelude + f"{prelude_indent}{local} = {rendered}\n", local
    if isinstance(expr, _BinaryTensorExpr):
        lhs_prelude, lhs = _render_auxiliary_tensor_expr(
            expr.lhs,
            carrier_name,
            aux_locals_by_expr,
            local_name_factory,
            prelude_indent,
            bound_locals,
            second_carrier_name=second_carrier_name,
        )
        rhs_prelude, rhs = _render_auxiliary_tensor_expr(
            expr.rhs,
            carrier_name,
            aux_locals_by_expr,
            local_name_factory,
            prelude_indent,
            bound_locals,
            second_carrier_name=second_carrier_name,
        )
        if _tensor_expr_contains_current(expr):
            local_prefix = "tcgen05_chain_step"
        elif expr.op_name == "mul":
            local_prefix = "tcgen05_aux_product"
        else:
            local_prefix = "tcgen05_aux_expr"
        local = local_name_factory(local_prefix)  # type: ignore[operator]
        assert isinstance(local, str)
        rendered = expr.op_template.format(lhs=lhs, rhs=rhs)
        return (
            lhs_prelude + rhs_prelude + f"{prelude_indent}{local} = {rendered}\n",
            local,
        )
    if isinstance(expr, _SelectTensorExpr):
        prelude = ""
        operands = []
        for child in (expr.condition, expr.on_true, expr.on_false):
            if isinstance(child, float):
                operands.append(float_literal(child))
                continue
            child_prelude, name = _render_auxiliary_tensor_expr(
                child,
                carrier_name,
                aux_locals_by_expr,
                local_name_factory,
                prelude_indent,
                bound_locals,
                second_carrier_name=second_carrier_name,
            )
            prelude += child_prelude
            operands.append(name)
        local = local_name_factory(  # type: ignore[operator]
            "tcgen05_chain_step"
            if _tensor_expr_contains_current(expr)
            else "tcgen05_aux_expr"
        )
        assert isinstance(local, str)
        condition, on_true, on_false = operands
        if not _select_has_tensor_branch(expr):
            # ``cute.where`` requires at least one tensor branch; broadcast the
            # first scalar branch to match ``condition``'s fragment shape.
            on_true = f"cute.full({condition}.shape, {on_true}, cutlass.Float32)"
        return (
            prelude + f"{prelude_indent}{local} = cute.where({condition}, {on_true}, "
            f"{on_false})\n",
            local,
        )
    if isinstance(expr, _PointwiseTensorExpr):
        prelude = ""
        env_map: dict[str, str] = {}
        for idx, child in enumerate(expr.operands):
            child_prelude, child_name = _render_auxiliary_tensor_expr(
                child,
                carrier_name,
                aux_locals_by_expr,
                local_name_factory,
                prelude_indent,
                bound_locals,
            )
            prelude += child_prelude
            env_map[f"arg{idx}"] = child_name
        prefix = (
            "tcgen05_chain_step"
            if _tensor_expr_contains_current(expr)
            else "tcgen05_aux_expr"
        )
        for stmt_var, template in expr.program:
            local = local_name_factory(prefix)  # type: ignore[operator]
            assert isinstance(local, str)
            rendered = template.format_map(env_map)
            prelude += f"{prelude_indent}{local} = {rendered}\n"
            env_map[stmt_var] = local
        result = expr.result_expr.format_map(env_map)
        if not expr.program:
            local = local_name_factory(prefix)  # type: ignore[operator]
            assert isinstance(local, str)
            prelude += f"{prelude_indent}{local} = {result}\n"
            return prelude, local
        return prelude, result
    raise AssertionError(f"unexpected tensor expression: {type(expr).__name__}")


@dataclasses.dataclass(frozen=True)
class Tcgen05UnaryEpilogueChain:
    """A renderable whitelisted chain rooted at a tcgen05 matmul.

    ``steps`` is in *application order*: ``steps[0]`` is the op closest
    to the matmul; ``steps[-1]`` is the op closest to the optional store cast.
    Every step is an ``_AuxiliaryTensorExprStep`` whose expression can
    reference the current carrier, scalar constants, and auxiliary loads. The
    classname (``Tcgen05UnaryEpilogueChain``) is preserved from the
    earlier unary-only implementation for byte-identity in goldens;
    conceptually the type is now a "tcgen05 epilogue chain" that
    may include auxiliary-tensor steps.

    :meth:`render_prelude_and_expr` emits one bound local per step so
    chain composition uses single-name references at each level. This
    avoids quadratic-or-worse source blowup from templates that
    duplicate ``{inner}`` (the relu template substitutes ``{inner}`` 5
    times, so a 3-deep chain of relus would otherwise be 125x; with
    per-step binding it stays linear). CuTe CSEs identical reads at
    compile time, but the source-side blowup pessimizes Python parse
    time and the cute-DSL JIT IR build, both of which scan the source
    text linearly. Per-step locals keep generated source size O(N) in
    the chain depth without adding a second alias for multi-reference
    templates.

    For auxiliary-tensor steps, the renderer expects the splice site
    to provide pre-bound locals for the auxiliary load leaves. It
    renders any aux-only expression before emitting ``carrier <op>
    aux_expr``. The aux load
    code (cute partition + per-thread read) is the splice site's
    responsibility because it depends on the per-subtile loop layout
    and the partitioned tile, neither of which this module knows about.
    """

    steps: tuple[_AuxiliaryTensorExprStep, ...]
    store_transposed: bool = False

    @property
    def reads_accumulator(self) -> bool:
        """Whether the stored value reads the accumulator: the identity chain
        stores it and every matmul chain's first step reads it; the one-step
        chain of an aux-only store (``analyze_tcgen05_aux_only_store_chain``)
        computes its value from epilogue input loads alone."""
        return not self.steps or any(
            _tensor_expr_contains_current(step.expr) for step in self.steps
        )

    @property
    def auxiliary_tensor_loads(self) -> tuple[_AuxiliaryTensorLoadExpr, ...]:
        """All auxiliary-tensor steps in application order.

        Used by the splice site to request per-step ``aux_local``
        locals before calling :meth:`render_prelude_and_expr` so the
        per-thread aux load setup runs once per output tile (outside
        the per-subtile chain rendering). A leaf two steps read (one input,
        ``_chain_of``) is listed once.
        """
        return tuple(
            dict.fromkeys(operand for step in self.steps for operand in step.operands)
        )

    @property
    def zero_mask_polarity(self) -> bool | None:
        """True for where(mask, +0., acc), False for its inverse, else None."""
        if len(self.steps) != 1 or not isinstance(
            expr := self.steps[0].expr, _SelectTensorExpr
        ):
            return None
        if (
            not isinstance(expr.condition, _AuxiliaryTensorLoadExpr)
            or expr.condition.template != "{aux}"
        ):
            return None
        for literal, carrier, polarity in (
            (expr.on_true, expr.on_false, True),
            (expr.on_false, expr.on_true, False),
        ):
            if (
                isinstance(carrier, _CurrentTensorExpr)
                and isinstance(literal, float)
                and literal == 0.0
                and math.copysign(1.0, literal) > 0
            ):
                return polarity
        return None

    @property
    def transcendental_op_count(self) -> int:
        """The distinct transcendental ops the chain applies per element
        (``exp``, ``erf``, ``tanh``, ...; both fast-path ``_UnaryOp`` steps and
        general ``_PointwiseTensorExpr`` programs), each shared subtree counted
        once (``_distinct_tensor_expr_nodes``)."""
        total = 0
        for node in _distinct_tensor_expr_nodes([step.expr for step in self.steps]):
            if isinstance(node, _UnaryTensorExpr) and node.step.transcendental:
                total += 1
            elif isinstance(node, _PointwiseTensorExpr):
                total += node.transcendental_count
        return total

    @property
    def uses_tensor_only_ops(self) -> bool:
        """Whether any step emits ``cute.TensorSSA``-only syntax (``cute.full``,
        ``.to(...)`` casts, or ``bitcast``) that scalar-element callers
        (``row_resident``, ``cute_warp_mma_gemm``) cannot run via
        ``_scalar_epilogue``."""
        for node in _distinct_tensor_expr_nodes([step.expr for step in self.steps]):
            if isinstance(node, _DeviceColvecExpr):
                return True
            if isinstance(node, _PointwiseTensorExpr) and node.uses_tensor_only_ops:
                return True
            if isinstance(node, _SelectTensorExpr) and not _select_has_tensor_branch(
                node
            ):
                return True
        return False

    @property
    def device_colvec_leaves(self) -> tuple[_DeviceColvecExpr, ...]:
        """All per-row FP32 column vectors produced on device by a side
        K-reduction over TMA-staged operand A."""
        return tuple(
            leaf
            for step in self.steps
            for leaf in _tensor_expr_leaves(step.expr, _DeviceColvecExpr)
        )

    @property
    def applies_erf(self) -> bool:
        """Whether the chain applies the error function to its carrier (a
        GELU's, or a bare ``erf``; ``_UnaryOp.erf``): an ``erf`` whose
        operand reads the accumulator. The ``erf`` of an operand alone does
        not count (``acc * torch.erf(scale[()])``, a tile-uniform scalar's)."""
        return any(
            isinstance(node, _UnaryTensorExpr)
            and node.step.erf
            and node.contains_current
            for node in _distinct_tensor_expr_nodes([step.expr for step in self.steps])
        )

    @property
    def runtime_scalars(self) -> tuple[_RuntimeScalarExpr, ...]:
        """All tile-uniform scalar leaves in application order.

        Each renders inline from the current device function, so epilogue
        layouts that emit the chain into a separate helper module must reject
        chains that have any. Planners that enumerate memory operands (TMA aux
        descriptors, fanout aliasing, SMEM staging) use
        :attr:`auxiliary_tensor_loads`, which never includes these leaves.
        """
        return tuple(
            leaf
            for step in self.steps
            for leaf in _tensor_expr_leaves(step.expr, _RuntimeScalarExpr)
        )

    def render_runtime_scalar_bindings(
        self, local_name_factory: object, prelude_indent: str
    ) -> tuple[str, _LeafBindings]:
        """Bind every rank-0 device-scalar leaf to a local, once.

        Returns ``(prelude, bindings)``: one ``<local> = cutlass.Float32(<load>)``
        line per distinct ``scale[()]`` leaf and the map the chain renderers
        consult. The splice site emits the prelude once per output tile,
        ahead of the accumulator wait, so the scalar's global read is issued
        while the MMA drains instead of inside every subtile iteration after
        the TMEM load (where the ``fence`` / named-barrier sequence keeps the
        compiler from hoisting it and its latency lands on the critical path:
        a 2x scalar epilogue cost 7% of a 1024^3 fp8 GEMM). Host scalars are
        kernel arguments and stay inline.
        """
        bindings: _LeafBindings = {}
        lines: list[str] = []
        for leaf in self.runtime_scalars:
            if leaf.is_host_scalar or leaf in bindings:
                continue
            local = local_name_factory("tcgen05_scalar")  # type: ignore[operator]
            assert isinstance(local, str)
            lines.append(f"{prelude_indent}{local} = {_render_runtime_scalar(leaf)}\n")
            bindings[leaf] = local
        return "".join(lines), bindings

    @property
    def uses_second_carrier(self) -> bool:
        """Whether any step references the second accumulator of a dual-B pair."""
        return any(_tensor_expr_uses_second_carrier(step.expr) for step in self.steps)

    def _pure_colvec_compound_roots(
        self, colvec_leaves: set[_AuxiliaryTensorLoadExpr]
    ) -> list[_TensorExpr]:
        """Maximal scalar-safe compound arithmetic/math subtrees whose only
        tensor leaves are non-boolean leaves in ``colvec_leaves`` (and which
        do not read the accumulator carrier)."""
        excluded = self.colvec_leaves_needing_tensor_ssa()
        float_colvec_leaves = {
            leaf
            for leaf in colvec_leaves
            if leaf not in excluded
            and isinstance(leaf.load_node.args[0], torch.fx.Node)
            and isinstance((t := leaf.load_node.args[0].meta.get("val")), torch.Tensor)
            and t.dtype.is_floating_point
        }
        if not float_colvec_leaves:
            return []

        def _is_pure_colvec(expr: _TensorExpr) -> bool:
            if _tensor_expr_contains_current(expr):
                return False
            aux_leaves = _auxiliary_tensor_expr_operands(expr)
            return bool(aux_leaves) and all(
                leaf in float_colvec_leaves for leaf in aux_leaves
            )

        roots: list[_TensorExpr] = []
        seen_ids: set[int] = set()

        def _collect(expr: _TensorExpr) -> None:
            if id(expr) in seen_ids:
                return
            if (
                isinstance(expr, (_UnaryTensorExpr, _BinaryTensorExpr))
                and not (
                    isinstance(expr, _UnaryTensorExpr)
                    and (expr.step is _BOOL_TO_FLOAT_STEP or not expr.step.scalar_safe)
                )
                and _is_pure_colvec(expr)
            ):
                seen_ids.add(id(expr))
                roots.append(expr)
                return
            for child in _tensor_expr_children(expr):
                _collect(child)

        for step in self.steps:
            _collect(step.expr)
        return roots

    def colvec_leaves_needing_tensor_ssa(self) -> frozenset[_AuxiliaryTensorLoadExpr]:
        """Column-vector leaves that feed a non-scalar-safe unary op (e.g.
        ``relu``), and boolean or integer ones that a select or a general
        pointwise operation reads: ``where(mask[:, None], 0, acc)``.

        ``cute.where`` requires at least one ``TensorSSA`` value operand, so
        ``store_epilogue`` materializes these leaves onto the carrier's layout
        even on single-row fragments rather than binding them as scalars.
        (``_classify_select`` already declines selects without a non-colvec
        tensor branch.)
        """
        needed: set[_AuxiliaryTensorLoadExpr] = set()
        seen: set[int] = set()

        def _mark_colvec(expr: _TensorExpr) -> None:
            for leaf in _auxiliary_tensor_expr_operands(expr):
                if leaf.broadcast_axis == 2:
                    needed.add(leaf)

        def _visit(expr: _TensorExpr) -> None:
            if id(expr) in seen:
                return
            seen.add(id(expr))
            if isinstance(expr, _UnaryTensorExpr):
                if not expr.step.scalar_safe and _expr_may_render_as_scalar(
                    expr.operand
                ):
                    _mark_colvec(expr.operand)
                _visit(expr.operand)
                return
            if isinstance(expr, (_SelectTensorExpr, _PointwiseTensorExpr)):
                needed.update(
                    leaf
                    for leaf in _auxiliary_tensor_expr_operands(expr)
                    if leaf.broadcast_axis == 2 and not _is_float_colvec(leaf)
                )
            for child in _tensor_expr_children(expr):
                _visit(child)

        for step in self.steps:
            _visit(step.expr)
        return frozenset(needed)

    @property
    def has_hoistable_colvec_subtree(self) -> bool:
        """Whether this chain contains any compound pure-colvec subexpression
        (e.g. ``rsqrt(ss[tile_m] / d + eps)``) worth hoisting once per row."""
        colvec_leaves = {
            leaf for leaf in self.auxiliary_tensor_loads if leaf.broadcast_axis == 2
        }
        return bool(self._pure_colvec_compound_roots(colvec_leaves))

    def leaf_is_in_compound_colvec_subtree(
        self, leaf: _AuxiliaryTensorLoadExpr
    ) -> bool:
        """Whether ``leaf`` participates in a compound pure-colvec subtree."""
        if leaf.broadcast_axis != 2:
            return False
        colvec_leaves = {
            item for item in self.auxiliary_tensor_loads if item.broadcast_axis == 2
        }
        return any(
            leaf in _auxiliary_tensor_expr_operands(root)
            for root in self._pure_colvec_compound_roots(colvec_leaves)
        )

    def render_hoisted_colvec_subtrees(
        self,
        colvec_bindings: _LeafBindings,
        local_name_factory: object,
        prelude_indent: str,
    ) -> tuple[str, dict[int, str]]:
        """Render maximal pure-colvec compound subtrees once per row before
        the N-subtile loop so per-row math (e.g. ``rsqrt(s1 / d - mu*mu + eps)``)
        runs once per row rather than once per N subtile."""
        if not colvec_bindings:
            return "", {}
        colvec_leaves = {
            k for k in colvec_bindings if isinstance(k, _AuxiliaryTensorLoadExpr)
        }
        hoisted_roots = self._pure_colvec_compound_roots(colvec_leaves)
        if not hoisted_roots:
            return "", {}
        bound_locals: dict[int, str] = {}
        prelude_parts: list[str] = []
        for root in hoisted_roots:
            part, _ = _render_auxiliary_tensor_expr(
                root,
                "",
                colvec_bindings,
                local_name_factory,
                prelude_indent,
                bound_locals,
            )
            prelude_parts.append(part)
        return "".join(prelude_parts), bound_locals

    def render_prelude_and_expr(
        self,
        carrier_name: str,
        local_name_factory: object,
        prelude_indent: str,
        aux_locals_by_expr: _LeafBindings | None = None,
        hoisted_expr_locals: dict[int, str] | None = None,
        *,
        second_carrier_name: str = "",
    ) -> tuple[str, str]:
        """Return ``(prelude, final_expr)``.

        - ``prelude`` is one-or-more ``<local> = <step_expr>\\n`` lines
          (each indented with ``prelude_indent``).
        - ``final_expr`` is the carrier-name reference for the last
          step.

        ``local_name_factory`` must be a callable taking a single
        prefix string and returning a fresh AST variable name; in
        practice the splice site passes ``df.new_var`` so each chain
        step gets a unique name even across multiple kernels.

        ``aux_locals_by_expr`` is required when the chain has auxiliary-load
        leaves and maps each identity-keyed leaf to the splice-side pre-bound
        local carrying its per-thread value. Pure unary chains pass ``None``.

        ``hoisted_expr_locals`` optionally maps ``id(expr)`` of any subtree
        inside a step's expression tree that was precomputed once per tile
        (e.g. a pure 1D row-vector subexpression staged into SMEM) to the
        pre-bound per-subtile local carrying its value.

        Identity epilogues do not reach this method: the analyzer returns an
        empty chain for that case, and the splice site leaves it to the
        existing ``ast.Name`` fast path. Empty chains here would indicate a
        caller bug.
        """
        assert self.steps, (
            "render_prelude_and_expr is only valid for chains with at "
            "least one step; identity epilogues should never reach the "
            "splice site (the ast.Name fast path handles them)"
        )
        aux_steps = self.auxiliary_tensor_loads
        local_bindings: _LeafBindings = aux_locals_by_expr or {}
        aux_bindings = [
            key for key in local_bindings if isinstance(key, _AuxiliaryTensorLoadExpr)
        ]
        if aux_steps:
            assert len(aux_bindings) == len(aux_steps), (
                "auxiliary-tensor chains require one local binding per load leaf; "
                f"got {len(aux_bindings)} bindings for {len(aux_steps)} leaves"
            )
            assert all(step in local_bindings for step in aux_steps)
        else:
            assert not aux_bindings, (
                "non-auxiliary chains must not be passed aux_locals_by_expr"
            )
        prelude_lines: list[str] = []
        cur_expr = carrier_name
        local = carrier_name
        for step in self.steps:
            bound_locals = dict(hoisted_expr_locals) if hoisted_expr_locals else None
            step_prelude, local = step.render_prelude_and_expr(
                cur_expr,
                local_bindings,
                local_name_factory,
                prelude_indent,
                bound_locals=bound_locals,
                second_carrier_name=second_carrier_name,
            )
            prelude_lines.append(step_prelude)
            cur_expr = local
        return ("".join(prelude_lines), local)


# Single-op polynomial / library transcendentals whose per-element expansion
# overflows the SM L1 instruction cache when replicated across fully unrolled
# epilogue subtiles. Chains with >= 2 transcendentals (e.g. softplus, mish,
# multi-exp2) or >= _ROLLED_SUBTILE_MIN_STEPS steps (e.g. deep FMA chains) are
# also kept rolled; lighter single-op chains (relu, bias, silu) stay unrolled.
_HEAVY_SINGLE_UNARY_OPS = frozenset({"gelu_erf", "gelu_tanh_approx", "erf"})
_ROLLED_SUBTILE_MIN_STEPS = 8
_ROWVEC_HOIST_FLOAT_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32})
_COMPARISON_BINARY_OPS = frozenset({"gt", "ge", "lt", "le", "eq", "ne"})


def epilogue_chain_prefers_rolled_subtile_loop(
    chain: Tcgen05UnaryEpilogueChain | None,
) -> bool:
    """Whether a tcgen05 TMA-store subtile loop should use ``unroll=1`` instead
    of ``unroll_full=True`` to avoid instruction-cache thrashing on heavy
    epilogue chains."""
    if chain is None or not chain.steps:
        return False
    if (
        chain.transcendental_op_count >= 2
        or len(chain.steps) >= _ROLLED_SUBTILE_MIN_STEPS
    ):
        return True
    return any(
        isinstance(node, _UnaryTensorExpr)
        and node.step.op_name in _HEAVY_SINGLE_UNARY_OPS
        for node in _distinct_tensor_expr_nodes([step.expr for step in chain.steps])
    )


def _expr_is_float_valued(expr: _TensorExpr) -> bool:
    """Whether ``expr`` produces a floating-point value (safe to stage in FP32 SMEM)."""
    if isinstance(expr, _UnaryTensorExpr):
        return expr.step.op_name not in _COMPARISON_BINARY_OPS
    if isinstance(expr, _BinaryTensorExpr):
        return expr.op_name not in _COMPARISON_BINARY_OPS
    if isinstance(expr, _PointwiseTensorExpr):
        return expr.result_dtype in _ROWVEC_HOIST_FLOAT_DTYPES
    if isinstance(expr, _SelectTensorExpr):
        return (
            not isinstance(expr.on_true, bool)
            and not isinstance(expr.on_false, bool)
            and (
                not isinstance(expr.on_true, _TensorExpr)
                or _expr_is_float_valued(expr.on_true)
            )
            and (
                not isinstance(expr.on_false, _TensorExpr)
                or _expr_is_float_valued(expr.on_false)
            )
        )
    return True


def _is_hoistable_pure_rowvec_expr(expr: _TensorExpr) -> bool:
    """Whether ``expr`` is a nontrivial pure-1D-rowvec float subexpression."""
    if isinstance(
        expr, (_CurrentTensorExpr, _AuxiliaryTensorLoadExpr, _RuntimeScalarExpr)
    ):
        return False
    if _tensor_expr_contains_current(expr):
        return False
    if not _expr_is_float_valued(expr):
        return False
    leaves = _auxiliary_tensor_expr_operands(expr)
    if not leaves:
        return False
    for leaf in leaves:
        if leaf.broadcast_axis != 1:
            return False
        src_node = leaf.load_node.args[0]
        tensor = (
            src_node.meta.get("val") if isinstance(src_node, torch.fx.Node) else None
        )
        if (
            not isinstance(tensor, torch.Tensor)
            or tensor.ndim != 1
            or tensor.dtype not in _ROWVEC_HOIST_FLOAT_DTYPES
            or type(tensor.shape[0]) is not int
        ):
            return False
    has_transcendental = any(
        isinstance(node, _UnaryTensorExpr) and node.step.transcendental
        for node in _distinct_tensor_expr_nodes([expr])
    )
    return has_transcendental or len(leaves) >= 2


def hoistable_rowvec_subexprs(
    chain: Tcgen05UnaryEpilogueChain,
) -> tuple[_TensorExpr, ...]:
    """Maximal pure 1D row-vector subexpressions in ``chain`` (deduplicated by
    node identity) that can be evaluated once per column per tile into
    CTA-shared FP32 SMEM."""
    found: list[_TensorExpr] = []
    visited: set[int] = set()
    stack: list[_TensorExpr] = [step.expr for step in reversed(chain.steps)]
    while stack:
        node = stack.pop()
        nid = id(node)
        if nid in visited:
            continue
        visited.add(nid)
        if _is_hoistable_pure_rowvec_expr(node):
            found.append(node)
            continue
        stack.extend(reversed(_tensor_expr_children(node)))
    return tuple(found)


def hoisted_transcendental_op_count(
    chain: Tcgen05UnaryEpilogueChain, hoisted: Sequence[_TensorExpr]
) -> int:
    """How many of ``chain.transcendental_op_count`` sit under ``hoisted``
    (``hoistable_rowvec_subexprs``) alone: those run once per column of a
    tile, ahead of the store's subtile loop, and no element computes them.
    A subtree the chain also reads outside the hoisted expressions stays
    counted for the loop."""
    hoisted_ids = {id(expr) for expr in hoisted}
    in_loop = 0
    seen: set[int] = set()
    pending: list[_TensorExpr] = [step.expr for step in reversed(chain.steps)]
    while pending:
        node = pending.pop()
        if id(node) in seen or id(node) in hoisted_ids:
            continue
        seen.add(id(node))
        if isinstance(node, _UnaryTensorExpr) and node.step.transcendental:
            in_loop += 1
        elif isinstance(node, _PointwiseTensorExpr):
            in_loop += node.transcendental_count
        pending.extend(reversed(_tensor_expr_children(node)))
    return chain.transcendental_op_count - in_loop


def hoistable_rowvec_exclusive_leaves(
    chain: Tcgen05UnaryEpilogueChain,
    *,
    hoisted: tuple[_TensorExpr, ...] | None = None,
) -> frozenset[_AuxiliaryTensorLoadExpr]:
    """Row-vector leaves referenced solely inside :func:`hoistable_rowvec_subexprs`."""
    if hoisted is None:
        hoisted = hoistable_rowvec_subexprs(chain)
    if not hoisted:
        return frozenset()
    hoisted_ids = {id(expr) for expr in hoisted}
    hoisted_leaves: set[_AuxiliaryTensorLoadExpr] = set()
    for expr in hoisted:
        hoisted_leaves.update(_auxiliary_tensor_expr_operands(expr))
    outside_leaves: set[_AuxiliaryTensorLoadExpr] = set()
    visited: set[int] = set()
    stack: list[_TensorExpr] = [step.expr for step in reversed(chain.steps)]
    while stack:
        node = stack.pop()
        nid = id(node)
        if nid in hoisted_ids or nid in visited:
            continue
        visited.add(nid)
        if isinstance(node, _AuxiliaryTensorLoadExpr):
            outside_leaves.add(node)
            continue
        stack.extend(reversed(_tensor_expr_children(node)))
    return frozenset(hoisted_leaves - outside_leaves)


def _is_sigmoid_of(node: object, carrier: torch.fx.Node) -> bool:
    """Return True if ``node`` is ``aten.sigmoid.default(carrier)``.

    Identity-keying on ``args[0]`` is sound because Helion's FX graph
    deduplicates equal-expression nodes: any ``sigmoid(x)`` and
    ``x * sigmoid(x)`` traced from the same ``x`` proxy share the same
    underlying FX node for ``x``.
    """
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is torch.ops.aten.sigmoid.default
        and not node.kwargs
        and len(node.args) == 1
        and node.args[0] is carrier
    )


def _is_one_plus_exp_neg_of(node: object, carrier: torch.fx.Node) -> bool:
    """Return True if ``node`` is ``add(exp(neg(carrier)), 1)`` (with the
    scalar ``1`` on either side of the ``add``).

    Matches the inductor-specific silu decomposition (see
    ``torch/_inductor/decomposition.py``::``silu``) which expands
    ``aten.silu.default`` as ``x / (1 + x.neg().exp())`` for exact eager
    matching. That decomposition expands the silu denominator into
    ``add(exp(neg(carrier)), 1)`` where the literal ``1`` is the Python
    int ``1`` after the FX ``1 + tensor`` desugars to
    ``tensor.__radd__(1)``. ``_classify_silu`` consumes this helper to
    confirm a ``div`` node has the silu shape.
    """
    if not isinstance(node, torch.fx.Node):
        return False
    if node.op != "call_function" or node.kwargs:
        return False
    if node.target is not torch.ops.aten.add.Tensor:
        return False
    if len(node.args) != 2:
        return False
    a0, a1 = node.args
    # ``1`` literal on either side. ``isinstance(True, int)`` is True in
    # Python; explicitly reject booleans so an unlikely
    # ``add(exp_node, True)`` is not misread as silu.
    if (
        isinstance(a0, torch.fx.Node)
        and isinstance(a1, int)
        and not isinstance(a1, bool)
    ):
        exp_node, scalar = a0, a1
    elif (
        isinstance(a1, torch.fx.Node)
        and isinstance(a0, int)
        and not isinstance(a0, bool)
    ):
        exp_node, scalar = a1, a0
    else:
        return False
    if scalar != 1:
        return False
    if (
        exp_node.op != "call_function"
        or exp_node.target is not torch.ops.aten.exp.default
        or exp_node.kwargs
        or len(exp_node.args) != 1
    ):
        return False
    neg_node = exp_node.args[0]
    if not isinstance(neg_node, torch.fx.Node):
        return False
    return (
        neg_node.op == "call_function"
        and neg_node.target is torch.ops.aten.neg.default
        and not neg_node.kwargs
        and len(neg_node.args) == 1
        and neg_node.args[0] is carrier
    )


def _silu_step(*, division: bool) -> _UnaryOp:
    """The silu chain step, rendered as the pointwise lowering computes the
    matched form (``x / (1 + exp(-x))`` when ``division``, else
    ``x * sigmoid(x)``) in the current settings.

    Under ``fast_math`` the pointwise quotient is ``div.approx.ftz``, which
    multiplies by ``rcp.approx.ftz``, of ``exp2(-x * log2(e))`` on
    ``ex2.approx.ftz``: the product with the bare flushing reciprocal, which
    is 0 where the sigmoid is subnormal (the sigmoid form keeps those).  The
    scalar-only ``div.approx`` intrinsic cannot take the chain's TensorSSA;
    the two differ only where the quotient flushes a denormal product
    (``|x|`` below ``2**-125``).
    """
    settings = CompileEnvironment.current().settings
    if not division:
        template = _SILU_SIGMOID_TEMPLATE
    else:
        template = silu_div_step_template(
            fast_math=settings.fast_math,
            exact_division=settings.cute_exact_division,
            fp_contraction=settings.fp_contraction,
        ).replace("{x}", "{inner}")
    return _UnaryOp(op_name="silu", template=template, transcendental=True)


def _classify_silu(
    cur: torch.fx.Node,
) -> tuple[_UnaryOp, torch.fx.Node] | None:
    """Fold a decomposed silu activation into one chain step.

    Two FX shapes are accepted:

    - ``mul(carrier, sigmoid(carrier))`` / ``mul(sigmoid(carrier), carrier)``
      — the core ``torch._decomp`` decomposition for ``aten.silu``
      (``torch/_decomp/decompositions.py``::``silu``) is
      ``self * torch.sigmoid(self)``. That FX shape is a non-scalar
      binary multiply whose two operands point at the same carrier
      node, so ``_classify_binary`` rejects it.

    - ``div(carrier, add(exp(neg(carrier)), 1))`` — the
      inductor-specific decomposition
      (``torch/_inductor/decomposition.py``::``silu``) uses
      ``x / (1 + x.neg().exp())`` for exact eager matching. The
      ``aten.silu`` decomp registered into Helion's FX trace comes
      from this inductor-specific entry (it shadows the core
      decomposition because ``select_decomp_table`` is built from the
      inductor lowering tables in ``helion._compiler.device_ir``).
      This is the shape T13 / T17 / T26 hit in practice.

    Each form renders the pointwise lowering's math for it
    (``_silu_step``): the mul form ``x * sigmoid(x)`` with the sigmoid
    contract, the div form the quotient of the exact ``exp`` (under
    ``fast_math`` the product with the flushing reciprocal, as the
    pointwise ``div.approx.ftz``). The pattern only matches when the
    inner references point at the *same* carrier FX node — divergent
    operands fall through to the generic binary classifier.

    Returns ``None`` if ``cur`` is not a silu shape so the caller can
    fall through to ``_classify_binary`` for ordinary scalar /
    aux-tensor binaries.
    """
    if cur.kwargs or _node_tensor_dtype(cur) in (torch.float16, torch.bfloat16):
        return None
    if len(cur.args) < 2:
        return None
    target = cur.target
    lhs = cur.args[0]
    rhs = cur.args[1]
    # ``mul(carrier, sigmoid(carrier))`` form — core decomposition.
    if target is torch.ops.aten.mul.Tensor:
        if not (isinstance(lhs, torch.fx.Node) and isinstance(rhs, torch.fx.Node)):
            return None
        if _is_sigmoid_of(rhs, lhs):
            return _silu_step(division=False), lhs
        if _is_sigmoid_of(lhs, rhs):
            return _silu_step(division=False), rhs
        return None
    # ``div(carrier, add(exp(neg(carrier)), 1))`` form — inductor decomp.
    if target is torch.ops.aten.div.Tensor:
        if not isinstance(lhs, torch.fx.Node):
            return None
        if _is_one_plus_exp_neg_of(rhs, lhs):
            return _silu_step(division=True), lhs
        return None
    return None


def _classify_binary(
    cur: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None = None,
    carrier_global_shape: tuple[object, ...] | None = None,
) -> tuple[_AuxiliaryTensorExprStep, torch.fx.Node] | None:
    """Classify ``cur`` (a ``call_function`` node whose target is on the
    binary whitelist) as a single chain step plus its FX carrier node.

    Returns ``None`` if the node cannot be folded — unexpected
    kwargs, multiple chain inputs, both args are scalars, both args
    are tensors but neither is a recognized auxiliary load, etc. The
    ``_AuxiliaryTensorLoadExpr`` branch is gated on ``carrier_tile_shape``
    being available *and* matching the auxiliary load's tile shape;
    pass ``None`` when no carrier tile shape is known (e.g. the
    chain entry point) and the auxiliary branch will be skipped.

    Reject any non-empty kwargs (e.g. ``aten.add.Tensor(..., alpha=k)``) and
    non-floating carrier/result dtypes here so those forms fall through to the
    general :class:`PointwiseLowering` DAG classifier instead of emitting
    ``carrier + other`` with dropped kwargs or wrong integer promotion.
    """
    if cur.kwargs:
        return None
    if len(cur.args) < 2:
        return None
    cur_dtype = _node_tensor_dtype(cur)
    if cur_dtype is not None and cur_dtype not in _FLOAT_CAST_TYPES:
        return None
    target = cur.target
    lhs, rhs = _binary_operands(cur)
    # Determine which arg is the chain carrier. The carrier is the
    # FX node that walks back to the matmul anchor; the other is
    # either a Python scalar literal or a recognized aux load FX
    # node. We branch on the arg shapes here and let the caller's
    # subsequent ``walk_carrier_to_tcgen05_matmul`` confirm the
    # chosen carrier reaches the matmul.
    lhs_is_node = isinstance(lhs, torch.fx.Node)
    rhs_is_node = isinstance(rhs, torch.fx.Node)
    if lhs_is_node and rhs_is_node:
        assert isinstance(lhs, torch.fx.Node) and isinstance(rhs, torch.fx.Node)
        lhs_expr = _classify_auxiliary_tensor_expr(
            lhs,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
        )
        rhs_expr = _classify_auxiliary_tensor_expr(
            rhs,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
        )
        aux_expr: _TensorExpr | None
        carrier: torch.fx.Node
        forward_form: bool
        if lhs_expr is not None and rhs_expr is None:
            aux_expr = _promote_operand(lhs_expr, lhs, _node_tensor_dtype(cur))
            carrier = rhs
            forward_form = False  # carrier is the right operand
        elif rhs_expr is not None and lhs_expr is None:
            aux_expr = _promote_operand(rhs_expr, rhs, _node_tensor_dtype(cur))
            carrier = lhs
            forward_form = True  # carrier is the left operand
        else:
            return None
        if aux_expr is None:
            return None
        carrier_dtype = _node_tensor_dtype(carrier)
        if carrier_dtype is not None and carrier_dtype not in _FLOAT_CAST_TYPES:
            return None
        aux_expr = _common_dtype_operand(
            aux_expr, rhs if forward_form else lhs, carrier
        )
        op_name = _BINARY_OP_NAMES[target]
        current_expr = _CurrentTensorExpr()
        return (
            _AuxiliaryTensorExprStep(
                expr=_BinaryTensorExpr(
                    op_name=op_name,
                    op_template=_round_epilogue_expression(
                        _AUX_EXPR_BINARY_TEMPLATES[target], _node_tensor_dtype(cur)
                    ),
                    lhs=current_expr if forward_form else aux_expr,
                    rhs=aux_expr if forward_form else current_expr,
                )
            ),
            carrier,
        )
    # One arg is a tensor and the other a scalar literal. Extract
    # the scalar and render a unary expression over the current carrier.
    scalar: float | None
    forward_form_scalar: bool  # True => `carrier <op> scalar`
    scalar_carrier: torch.fx.Node
    if lhs_is_node and not rhs_is_node:
        assert isinstance(lhs, torch.fx.Node)
        scalar = _extract_scalar(rhs)
        scalar_carrier = lhs
        forward_form_scalar = True
    elif rhs_is_node and not lhs_is_node:
        assert isinstance(rhs, torch.fx.Node)
        scalar = _extract_scalar(lhs)
        scalar_carrier = rhs
        forward_form_scalar = False
    else:
        # Neither is an FX node — would mean a constant binary op
        # that should have been folded upstream. Bail.
        return None
    if scalar is None:
        return None
    scalar_carrier_dtype = _node_tensor_dtype(scalar_carrier)
    if (
        scalar_carrier_dtype is not None
        and scalar_carrier_dtype not in _FLOAT_CAST_TYPES
    ):
        return None
    template = _scalar_binary_template(
        target,
        scalar,
        forward_form=forward_form_scalar,
    )
    if template is None:
        return None
    return (
        _AuxiliaryTensorExprStep(
            expr=_UnaryTensorExpr(
                step=_UnaryOp(
                    op_name=_BINARY_OP_NAMES[target],
                    template=_round_epilogue_expression(
                        template, _node_tensor_dtype(cur)
                    ),
                ),
                operand=_CurrentTensorExpr(),
            )
        ),
        scalar_carrier,
    )


def _has_tensor_leaf(expr: _TensorExpr) -> bool:
    """Whether the auxiliary ``expr`` renders as a tensor: a tile-uniform
    scalar or a per-row value read once per thread (``scale[()]``, a column
    broadcast on one M row) renders as a scalar, so it needs an exact-shape
    or row-broadcast leaf. A select also loads a boolean or integer column
    as a tensor."""
    return any(
        not _is_float_colvec(leaf) for leaf in _auxiliary_tensor_expr_operands(expr)
    )


def _expr_may_render_as_scalar(expr: _TensorExpr) -> bool:
    """Whether ``expr`` can bind to a scalar (non-TensorSSA) value on a
    single-row epilogue fragment: it reads no accumulator carrier and every
    auxiliary tensor leaf it reads is a column vector (``broadcast_axis == 2``)."""
    if _tensor_expr_contains_current(expr):
        return False
    return all(
        leaf.broadcast_axis == 2 for leaf in _auxiliary_tensor_expr_operands(expr)
    )


def _is_tensor_condition(expr: _TensorExpr) -> bool:
    """Whether ``expr`` is a condition ``cute.where`` can select on: any
    boolean expression carrying a ``TensorSSA`` (either the accumulator carrier
    or a tensor-valued auxiliary leaf)."""
    return _tensor_expr_contains_current(expr) or _has_tensor_leaf(expr)


def _classify_select(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
    depth: int,
    memo: dict[tuple[torch.fx.Node, bool], _TensorExpr | None],
    max_depth: int | None = 32,
    allow_colvec_pointwise: bool = False,
    colvec_mode: bool = False,
) -> _TensorExpr | None:
    """``where(cond, a, b)`` inside an expression: ``cond`` a boolean tensor
    condition (``_is_tensor_condition``), each branch an expression of the
    select's floating result type or a literal, rounded to that type and
    spelled inline (``float_literal``: a select does no arithmetic on it)."""
    if len(node.args) != 3:
        return None
    cond = node.args[0]
    result_dtype = _node_tensor_dtype(node)
    if (
        not isinstance(cond, torch.fx.Node)
        or _node_tensor_dtype(cond) is not torch.bool
        or result_dtype not in _FLOAT_CAST_TYPES
    ):
        return None

    def classify(arg: torch.fx.Node) -> _TensorExpr | None:
        return _classify_auxiliary_tensor_expr_impl(
            arg,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth + 1,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )

    cond_expr = classify(cond)
    if cond_expr is None or not _is_tensor_condition(cond_expr):
        return None
    branches: list[_TensorExpr | float] = []
    for arg in node.args[1:]:
        arg = _fold_scalar_literal(arg)
        if isinstance(arg, torch.fx.Node):
            expr = classify(arg)
            if (
                expr is None
                or _node_tensor_dtype(arg) is torch.bool
                or not _operand_dtype_matches(expr, arg, result_dtype)
            ):
                return None
            if (
                isinstance(expr, _AuxiliaryTensorLoadExpr)
                and expr.template == "{aux}"
                and _node_tensor_dtype(arg) in (torch.float16, torch.bfloat16)
            ):
                # ``cute.where`` takes branches of one type, and every other
                # value renders as FP32: the exact widening of a bare 16-bit
                # load (a select does no arithmetic on it).
                expr = _UnaryTensorExpr(step=_TO_FLOAT32_STEP, operand=expr)
            branches.append(expr)
        elif isinstance(arg, (int, float)) and not isinstance(arg, bool):
            literal = _round_literal(arg, result_dtype, finite=False)
            assert literal is not None
            branches.append(literal)
        else:
            return None
    on_true, on_false = branches
    select = _SelectTensorExpr(condition=cond_expr, on_true=on_true, on_false=on_false)
    if not _select_has_tensor_branch(select) and any(
        not isinstance(branch, float) and _contains_colvec_leaf(branch)
        for branch in (on_true, on_false)
    ):
        # Broadcasting a column-vector branch via ``cute.full`` fails when the
        # config loads that column vector as a TensorSSA fragment.
        return None
    return select


def _carrier_join_and_nodes(
    node: torch.fx.Node,
    target_fx_nodes: set[torch.fx.Node],
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]],
) -> tuple[torch.fx.Node, set[torch.fx.Node]] | None:
    """Return ``(join, carrier_nodes)`` where ``join`` is the nearest node
    every path from ``node`` to the carrier passes through and
    ``carrier_nodes`` is the set of carrier-dependent nodes between ``join``
    and ``node``.

    The operands of ``node`` that depend on the matmul result form a DAG ending
    at the carrier (the accumulator, reached by
    ``walk_carrier_to_tcgen05_matmul``); its nearest dominator below ``node``
    is the value the step's expression reads as the current carrier: GELU
    backward ``acc * a + acc * b`` joins at ``acc``, Hardswish backward
    ``where(c, g * k, g)`` at ``g``. Returns ``None`` when ``node`` does not
    depend on the carrier or no node lies on all of its carrier paths (a join
    above two carriers, ``t = acc1 + acc2``, is refused by the walk from it)."""
    depends: dict[torch.fx.Node, bool] = {}
    roots: set[torch.fx.Node] = set()

    # Iterative post-order traversal so arbitrarily deep graphs never hit
    # Python's recursion limit.
    stack: list[tuple[torch.fx.Node, bool]] = [(node, False)]
    while stack:
        current, expanded = stack.pop()
        if current in depends:
            continue
        if expanded:
            depends[current] = any(
                depends.get(arg, False) for arg in current.all_input_nodes
            )
            continue
        if (
            current.target is not _tracing_ops._new_var
            and walk_carrier_to_tcgen05_matmul(
                current, target_fx_nodes, inner_outputs_by_graph_id
            )
            is not None
        ):
            roots.add(current)
            depends[current] = True
            continue
        if current.op != "call_function":
            depends[current] = False
            continue
        stack.append((current, True))
        for arg in current.all_input_nodes:
            if arg not in depends:
                stack.append((arg, False))

    if not depends.get(node) or node in roots:
        return None
    edges: dict[torch.fx.Node, tuple[torch.fx.Node, ...]] = {}
    pending = [node]
    while pending:
        current = pending.pop()
        if current in edges:
            continue
        edges[current] = (
            ()
            if current in roots
            else tuple(arg for arg in current.all_input_nodes if depends[arg])
        )
        pending.extend(edges[current])

    def reachable(
        start: torch.fx.Node, blocked: torch.fx.Node | None
    ) -> set[torch.fx.Node]:
        seen = {start}
        pending = [start]
        while pending:
            for arg in edges[pending.pop()]:
                if arg is not blocked and arg not in seen:
                    seen.add(arg)
                    pending.append(arg)
        return seen

    dominators = [
        candidate
        for candidate in edges
        if candidate is not node and not (reachable(node, candidate) & roots)
    ]
    if not dominators:
        return None
    # The dominators lie on every path, one below the other: the nearest one
    # reaches all the others.
    join = max(dominators, key=lambda candidate: len(reachable(candidate, None)))
    return join, reachable(node, join)


def _classify_carrier_dag(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
    target_fx_nodes: set[torch.fx.Node],
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]],
) -> tuple[_AuxiliaryTensorExprStep, torch.fx.Node] | None:
    """One chain step whose expression reads the carrier more than once.

    GELU (tanh) backward stores ``acc * f(x) + acc * g(x)``, SELU backward
    ``where(x <= 0, acc * k1 * exp(x), acc * k2)``: both operands depend on
    the carrier, so no single one continues the chain. The expression from
    ``node`` down to the carriers' join (``_carrier_join_and_nodes``) is one
    step over the join, which the walk continues from; the renderer reads the
    carrier at each use."""
    joined = _carrier_join_and_nodes(node, target_fx_nodes, inner_outputs_by_graph_id)
    if joined is None:
        return None
    join, carrier_nodes = joined
    join_dtype = _node_tensor_dtype(join)
    carrier_actual_dtype = (
        torch.float32
        if (join_dtype is None or join_dtype in _FLOAT_CAST_TYPES)
        else join_dtype
    )
    memo: dict[tuple[torch.fx.Node, bool], _TensorExpr | None] = {
        (join, False): _CurrentTensorExpr(actual_dtype=carrier_actual_dtype)
    }
    # Classify only carrier-dependent nodes strictly bottom-up (children before
    # parents) using an explicit stack so arbitrarily deep carrier DAGs never
    # hit Python's recursion limit, while aux-only operands classify on demand
    # (keeping folded leaves like ``load.to(f32)`` unvisited and their
    # ``max_depth=32`` guard intact).
    topo_order: list[torch.fx.Node] = []
    seen_topo: set[torch.fx.Node] = set()
    walk_stack: list[tuple[torch.fx.Node, bool]] = [(node, False)]
    while walk_stack:
        cur_node, ready = walk_stack.pop()
        if (cur_node, False) in memo or cur_node in seen_topo:
            continue
        if ready:
            seen_topo.add(cur_node)
            topo_order.append(cur_node)
            continue
        walk_stack.append((cur_node, True))
        for arg in reversed(cur_node.all_input_nodes):
            if (
                arg in carrier_nodes
                and (arg, False) not in memo
                and arg not in seen_topo
            ):
                walk_stack.append((arg, False))

    for fx_node in topo_order:
        if (fx_node, False) in memo:
            continue
        memo[(fx_node, False)] = None
        classified = _classify_auxiliary_tensor_expr_node(
            fx_node,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=0,
            memo=memo,
            max_depth=32,
        )
        if classified is not None:
            # Populate ``contains_current`` bottom-up so later queries stay O(1).
            _tensor_expr_contains_current(classified)
        memo[(fx_node, False)] = classified

    expr = memo.get((node, False))
    if expr is None or not _tensor_expr_contains_current(expr):
        return None
    return _AuxiliaryTensorExprStep(expr=expr), join


def _classify_auxiliary_tensor_expr(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
) -> _TensorExpr | None:
    """Recognize a whitelisted elementwise tree rooted in auxiliary loads."""
    return _classify_auxiliary_tensor_expr_impl(
        node,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        carrier_global_shape=carrier_global_shape,
        depth=0,
        max_depth=32,
    )


def _node_tensor_dtype(node: torch.fx.Node) -> torch.dtype | None:
    val = node.meta.get("val")
    return val.dtype if isinstance(val, torch.Tensor) else None


def _expr_runtime_dtype(
    expr: _TensorExpr,
    node: torch.fx.Node,
    *,
    allow_colvec_pointwise: bool = False,
) -> tuple[torch.dtype, bool] | None:
    """Return ``(actual_cute_dtype, is_tensor_ssa)`` for a classified child
    ``expr`` of FX ``node``, or ``None`` if its dtype or scalar/fragment form
    cannot be statically fixed at bind time."""
    if not allow_colvec_pointwise and _contains_colvec_leaf(expr):
        # ``store_epilogue`` materializes column vectors either as a per-row
        # scalar or as a full TensorSSA fragment depending on the config's
        # epilogue tile geometry, so general PointwiseLowering declines any
        # expression containing a column-vector leaf unless the caller always
        # materializes colvecs as TensorSSA fragments (e.g. ``dual_b_epilogue``).
        return None
    if isinstance(expr, _CurrentTensorExpr):
        return expr.actual_dtype, True
    if isinstance(expr, _SecondCarrierTensorExpr):
        return torch.float32, True
    if isinstance(expr, (_RuntimeScalarExpr, _DeviceColvecExpr)):
        return torch.float32, False
    if isinstance(expr, _AuxiliaryTensorLoadExpr):
        if expr.template != "{aux}":
            return torch.float32, True
        dtype = _node_tensor_dtype(node)
        return (dtype, True) if dtype is not None else None
    if isinstance(expr, _PointwiseTensorExpr):
        return expr.actual_dtype, expr.is_tensor_ssa
    fx_dtype = _node_tensor_dtype(node)
    if fx_dtype is None:
        return None
    is_tensor = _tensor_expr_contains_current(expr) or _has_tensor_leaf(expr)
    return (torch.bool if fx_dtype is torch.bool else torch.float32), is_tensor


def _shape_broadcasts_to(shape: tuple[object, ...], target: tuple[object, ...]) -> bool:
    """Whether ``shape`` is right-aligned broadcast-compatible with ``target``."""
    if len(shape) > len(target):
        return False
    offset = len(target) - len(shape)
    return all(dim == 1 or dim == target[offset + i] for i, dim in enumerate(shape))


def _classify_pointwise_lowering_node(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
    depth: int,
    memo: dict[tuple[torch.fx.Node, bool], _TensorExpr | None],
    max_depth: int | None,
    allow_colvec_pointwise: bool = False,
    colvec_mode: bool = False,
) -> _TensorExpr | None:
    """General fallback: lower any pure-pointwise FX node carrying an Inductor
    :class:`PointwiseLowering` directly to a :class:`_PointwiseTensorExpr`."""
    lowering = node.meta.get("lowering")
    if not isinstance(lowering, PointwiseLowering):
        return None
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return None
    if carrier_tile_shape is not None:
        if colvec_mode:
            if len(carrier_tile_shape) != 2 or tuple(val.shape) not in (
                (carrier_tile_shape[0],),
                (1,),
                (),
            ):
                return None
        elif not _shape_broadcasts_to(tuple(val.shape), carrier_tile_shape):
            return None
    inp_nodes = lowering.input_nodes(node)
    if len(inp_nodes) != len(lowering.input_names):
        return None
    operands: list[_TensorExpr] = []
    input_specs: list[PointwiseInputSpec] = []
    for inp_name, inp_node in zip(lowering.input_names, inp_nodes, strict=True):
        folded = _fold_scalar_literal(inp_node)
        inp_dtype = _node_tensor_dtype(inp_node)
        if isinstance(folded, (int, float, bool)):
            dt = inp_dtype or (
                torch.bool
                if isinstance(folded, bool)
                else (torch.int32 if isinstance(folded, int) else torch.float32)
            )
            input_specs.append(
                PointwiseInputSpec(
                    name=inp_name,
                    fx_dtype=dt,
                    actual_dtype=dt,
                    is_tensor=False,
                    constant_value=folded,
                )
            )
            continue
        if inp_dtype is None:
            return None
        child_expr = _classify_auxiliary_tensor_expr_impl(
            inp_node,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth + 1,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
        if child_expr is None:
            return None
        rt = _expr_runtime_dtype(
            child_expr, inp_node, allow_colvec_pointwise=allow_colvec_pointwise
        )
        if rt is None:
            return None
        actual_dtype, is_tensor = rt
        op_idx = len(operands)
        operands.append(child_expr)
        input_specs.append(
            PointwiseInputSpec(
                name=inp_name,
                fx_dtype=inp_dtype,
                actual_dtype=actual_dtype,
                is_tensor=is_tensor,
                operand_index=op_idx,
            )
        )
    lowered = lower_pointwise_to_tensorssa(node, input_specs)
    if lowered is None:
        return None
    return _PointwiseTensorExpr(
        op_name=lowered.op_name,
        operands=tuple(operands),
        program=lowered.program,
        result_expr=lowered.result_expr,
        result_dtype=lowered.result_dtype,
        actual_dtype=lowered.actual_dtype,
        is_tensor_ssa=lowered.is_tensor_ssa,
        transcendental_count=lowered.transcendental_count,
        uses_tensor_only_ops=lowered.uses_tensor_only_ops,
    )


def _classify_auxiliary_tensor_expr_impl(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
    depth: int,
    memo: dict[tuple[torch.fx.Node, bool], _TensorExpr | None] | None = None,
    max_depth: int | None = 32,
    allow_colvec_pointwise: bool = False,
    colvec_mode: bool = False,
) -> _TensorExpr | None:
    """``_classify_auxiliary_tensor_expr_node`` once per FX node: every use of
    a node within one expression (``y * y``, ``y * (1 - y)``) is the same
    subtree, so its loads are one leaf each and the renderer binds it once."""
    if memo is None:
        memo = {}
    key = (node, colvec_mode)
    if key not in memo:
        # Sentinel guards against cyclic graphs; ``max_depth`` bounds pure-aux
        # trees while carrier DAGs allow arbitrary depth.
        memo[key] = None
        memo[key] = _classify_auxiliary_tensor_expr_node(
            node,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
    return memo[key]


def _classify_auxiliary_tensor_expr_node(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
    depth: int,
    memo: dict[tuple[torch.fx.Node, bool], _TensorExpr | None],
    max_depth: int | None,
    allow_colvec_pointwise: bool = False,
    colvec_mode: bool = False,
) -> _TensorExpr | None:
    if max_depth is not None and depth >= max_depth:
        return None
    if (scalar := _runtime_scalar(node)) is not None:
        return scalar

    if colvec_mode:
        if node in _ACTIVE_DEVICE_COLVEC_NODES.get():
            return _DeviceColvecExpr(node=node, template="{aux}")
        leaf = _column_vector_leaf_load(
            node,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
        )
        if leaf is not None:
            colvec_load, colvec_template, colvec_leading = leaf
            return _AuxiliaryTensorLoadExpr(
                load_node=colvec_load,
                broadcast_axis=2,
                template=colvec_template,
                colvec_leading_indices=colvec_leading,
            )
        rr_leaf = _column_vector_row_reduce(
            node,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
        )
        if rr_leaf is not None:
            rr_load, rr_op, rr_extent = rr_leaf
            return _AuxiliaryTensorLoadExpr(
                load_node=rr_load,
                broadcast_axis=2,
                template="{aux}",
                colvec_row_reduce=(rr_op, rr_extent),
                colvec_row_reduce_node=node,
            )
        load_node, _, _ = _aux_load_operand(node)
        if (
            load_node is node
            and aux_tensor_load_kind(
                load_node,
                carrier_tile_shape=carrier_tile_shape,
                carrier_tile_index_nodes=carrier_tile_index_nodes,
                carrier_global_shape=carrier_global_shape,
            )
            == ("scalar", None)
            and _node_tensor_dtype(node) in _FLOAT_CAST_TYPES
        ):
            return _RuntimeScalarExpr(node)
    else:
        col_op = _column_broadcast_operand(node)
        if (
            col_op is not None
            and carrier_tile_shape is not None
            and len(carrier_tile_shape) == 2
            and col_op[0] in _ACTIVE_DEVICE_COLVEC_NODES.get()
        ):
            return _DeviceColvecExpr(node=col_op[0], template=col_op[1])
        row_op = _row_broadcast_operand(node)
        if (
            row_op is not None
            and carrier_tile_shape is not None
            and len(carrier_tile_shape) == 2
        ):
            # ``bias[tile_n]`` of a vector, or ``bias[0, tile_n]`` of a (1, N) tensor.
            kind = aux_tensor_load_kind(
                row_op[0],
                carrier_tile_shape=carrier_tile_shape,
                carrier_tile_index_nodes=carrier_tile_index_nodes,
                carrier_global_shape=carrier_global_shape,
            )
            if kind is not None and kind in (("broadcast", 0), ("broadcast", 1)):
                return _AuxiliaryTensorLoadExpr(
                    load_node=row_op[0], broadcast_axis=kind[1], template=row_op[1]
                )
        if (column_base := _mask_base_from_broadcast(node, data_axis=0)) is not None:
            return _classify_auxiliary_tensor_expr_impl(
                column_base,
                carrier_tile_shape=carrier_tile_shape,
                carrier_tile_index_nodes=carrier_tile_index_nodes,
                carrier_global_shape=carrier_global_shape,
                depth=depth + 1,
                memo=memo,
                max_depth=max_depth,
                allow_colvec_pointwise=allow_colvec_pointwise,
                colvec_mode=True,
            )
        load_node, aux_template, broadcast_insert_axis = _aux_load_operand(node)
        kind = aux_tensor_load_kind(
            load_node,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            broadcast_insert_axis=broadcast_insert_axis,
        )
        if kind == ("scalar", None):
            # Rank-0 aux (``scale[()]``) is one tile-uniform device scalar. Only
            # the bare load is a leaf; casts and literal factors around it stay
            # ordinary chain steps, so the dtype must be one whose rounding the
            # chain models.
            if load_node is node and _node_tensor_dtype(node) in _FLOAT_CAST_TYPES:
                return _RuntimeScalarExpr(node)
        elif kind is not None:
            broadcast_axis = kind[1] if kind[0] == "broadcast" else None
            if broadcast_axis is None and _node_tensor_dtype(node) == torch.int64:
                # The staged copies of a whole matrix have no 8-byte form.
                return None
            return _AuxiliaryTensorLoadExpr(
                load_node=load_node,
                broadcast_axis=broadcast_axis,
                template=aux_template,
            )

    if node.op != "call_function":
        return None
    if not node.kwargs:
        fast = _classify_auxiliary_tensor_expr_fast(
            node,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
        if fast is not None:
            return fast
    return _classify_pointwise_lowering_node(
        node,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        carrier_global_shape=carrier_global_shape,
        depth=depth,
        memo=memo,
        max_depth=max_depth,
        allow_colvec_pointwise=allow_colvec_pointwise,
        colvec_mode=colvec_mode,
    )


def _classify_auxiliary_tensor_expr_fast(
    node: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    carrier_global_shape: tuple[object, ...] | None,
    depth: int,
    memo: dict[tuple[torch.fx.Node, bool], _TensorExpr | None],
    max_depth: int | None,
    allow_colvec_pointwise: bool = False,
    colvec_mode: bool = False,
) -> _TensorExpr | None:
    if (
        node.target is _tracing_ops._new_var
        and len(node.args) == 1
        and isinstance(node.args[0], torch.fx.Node)
    ):
        return _classify_auxiliary_tensor_expr_impl(
            node.args[0],
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth + 1,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
    if (mask := _boolean_mask_cast(node)) is not None:
        # A boolean mask (dropout): ``mask.to(torch.bool)`` is the mask, and
        # its floating conversion the exact 0/1 promotion.
        operand_expr = _classify_auxiliary_tensor_expr_impl(
            mask,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth + 1,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
        if operand_expr is None or node.args[1] is torch.bool:
            return operand_expr
        return _UnaryTensorExpr(step=_BOOL_TO_FLOAT_STEP, operand=operand_expr)
    if (integer_cast := _integer_cast_step(node)) is not None:
        unary_step, unary_operand = integer_cast
        operand_expr = _classify_auxiliary_tensor_expr_impl(
            unary_operand,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth + 1,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
        if operand_expr is None:
            return None
        return _UnaryTensorExpr(step=unary_step, operand=operand_expr)
    cast_step = _floating_cast_step(node)
    if cast_step is not None:
        unary_step, unary_operand = cast_step
        operand_expr = _classify_auxiliary_tensor_expr_impl(
            unary_operand,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth + 1,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
        if operand_expr is None:
            return None
        return _UnaryTensorExpr(step=unary_step, operand=operand_expr)
    unary_step = _unary_step_for(node.target)
    unary_operand: torch.fx.Node | None = None
    if unary_step is not None:
        if len(node.args) != 1 or not isinstance(node.args[0], torch.fx.Node):
            return None
        unary_operand = node.args[0]
    else:
        silu = _classify_silu(node)
        if silu is not None:
            unary_step, unary_operand = silu
    if unary_step is not None and unary_operand is not None:
        operand_dtype = _node_tensor_dtype(unary_operand)
        if (
            operand_dtype not in _FLOAT_CAST_TYPES
            or _node_tensor_dtype(node) != operand_dtype
        ):
            return None
        operand_expr = _classify_auxiliary_tensor_expr_impl(
            unary_operand,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth + 1,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
        if operand_expr is None:
            return None
        if (
            not unary_step.scalar_safe
            and not _tensor_expr_contains_current(operand_expr)
            and not _auxiliary_tensor_expr_operands(operand_expr)
        ):
            return None
        return _UnaryTensorExpr(
            step=_round_unary_step(unary_step, node), operand=operand_expr
        )

    if node.target is torch.ops.aten.where.self:
        if colvec_mode:
            # ``cute.where`` rejects all-scalar branches on single-row fragments.
            return None
        return _classify_select(
            node,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
    if (
        node.target not in _SCALAR_BINARY_TARGETS
        and (colvec_mode or node.target not in _COMPARE_TARGETS)
    ) or len(node.args) != 2:
        return None
    lhs, rhs = _binary_operands(node)
    lhs_expr = (
        _classify_auxiliary_tensor_expr_impl(
            lhs,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth + 1,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
        if isinstance(lhs, torch.fx.Node)
        else None
    )
    rhs_expr = (
        lhs_expr  # a repeated operand shares its leaves
        if rhs is lhs
        else _classify_auxiliary_tensor_expr_impl(
            rhs,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=carrier_global_shape,
            depth=depth + 1,
            memo=memo,
            max_depth=max_depth,
            allow_colvec_pointwise=allow_colvec_pointwise,
            colvec_mode=colvec_mode,
        )
        if isinstance(rhs, torch.fx.Node)
        else None
    )
    compare = _COMPARE_TARGETS.get(node.target)
    if compare is not None:
        return _classify_comparison(
            node, compare, lhs, rhs, lhs_expr=lhs_expr, rhs_expr=rhs_expr
        )
    if lhs_expr is not None and rhs_expr is not None:
        assert isinstance(lhs, torch.fx.Node) and isinstance(rhs, torch.fx.Node)
        result_dtype = _node_tensor_dtype(node)
        if result_dtype not in _FLOAT_CAST_TYPES:
            return None
        lhs_expr = _promote_operand(lhs_expr, lhs, result_dtype)
        rhs_expr = _promote_operand(rhs_expr, rhs, result_dtype)
        if (
            lhs_expr is None
            or rhs_expr is None
            or not _operand_dtype_matches(lhs_expr, lhs, result_dtype)
            or not _operand_dtype_matches(rhs_expr, rhs, result_dtype)
        ):
            return None
        return _BinaryTensorExpr(
            op_name=_BINARY_OP_NAMES[node.target],
            op_template=_round_epilogue_expression(
                _AUX_EXPR_BINARY_TEMPLATES[node.target], result_dtype
            ),
            lhs=lhs_expr,
            rhs=rhs_expr,
        )
    if lhs_expr is not None:
        assert isinstance(lhs, torch.fx.Node)
        scalar = _extract_scalar(rhs)
        result_dtype = _node_tensor_dtype(node)
        lhs_expr = _promote_operand(lhs_expr, lhs, result_dtype)
        if (
            scalar is None
            or lhs_expr is None
            or result_dtype not in _FLOAT_CAST_TYPES
            or not _operand_dtype_matches(lhs_expr, lhs, result_dtype)
        ):
            return None
        template = _scalar_binary_template(node.target, scalar, forward_form=True)
        assert template is not None
        return _UnaryTensorExpr(
            step=_UnaryOp(
                op_name=_BINARY_OP_NAMES[node.target],
                template=_round_epilogue_expression(template, result_dtype),
            ),
            operand=lhs_expr,
        )
    if rhs_expr is not None:
        assert isinstance(rhs, torch.fx.Node)
        scalar = _extract_scalar(lhs)
        result_dtype = _node_tensor_dtype(node)
        rhs_expr = _promote_operand(rhs_expr, rhs, result_dtype)
        if (
            scalar is None
            or rhs_expr is None
            or result_dtype not in _FLOAT_CAST_TYPES
            or not _operand_dtype_matches(rhs_expr, rhs, result_dtype)
        ):
            return None
        template = _scalar_binary_template(node.target, scalar, forward_form=False)
        assert template is not None
        return _UnaryTensorExpr(
            step=_UnaryOp(
                op_name=_BINARY_OP_NAMES[node.target],
                template=_round_epilogue_expression(template, result_dtype),
            ),
            operand=rhs_expr,
        )
    return None


def _classify_comparison(
    node: torch.fx.Node,
    compare: tuple[str, str],
    lhs: object,
    rhs: object,
    *,
    lhs_expr: _TensorExpr | None,
    rhs_expr: _TensorExpr | None,
) -> _TensorExpr | None:
    """Classify an elementwise comparison of floating auxiliary expressions.

    The result is boolean; the consumer's promotion (``_promote_operand``)
    turns it back into a floating mask.  Boolean operands of a comparison and
    comparisons of non-floating operands are not modelled.

    A Python scalar operand is compared the way torch compares it: in the
    tensor operand's dtype.  ``fp16_tensor > 0.3`` tests against
    ``fp16(0.3) = 0.300048828125`` (the SIMT and Triton lowerings agree), so
    the literal is rounded to that dtype before it is rendered; the rounded
    value is exact in any wider type the TensorSSA comparison evaluates in.
    A scalar the dtype cannot hold (``fp16_tensor > 1e5`` rounds to ``inf``)
    is not modelled.
    """
    op_name, template = compare
    if _node_tensor_dtype(node) != torch.bool:
        return None

    def floating(operand: object) -> bool:
        return (
            isinstance(operand, torch.fx.Node)
            and _node_tensor_dtype(operand) in _FLOAT_CAST_TYPES
        )

    def rounded(scalar: float, operand: torch.fx.Node) -> float | None:
        dtype = _node_tensor_dtype(operand)
        assert dtype is not None
        return _round_literal(scalar, dtype)

    if lhs_expr is not None and rhs_expr is not None:
        if not (
            isinstance(lhs, torch.fx.Node)
            and isinstance(rhs, torch.fx.Node)
            and floating(lhs)
            and _node_tensor_dtype(lhs) == _node_tensor_dtype(rhs)
        ):
            return None
        return _BinaryTensorExpr(
            op_name=op_name, op_template=template, lhs=lhs_expr, rhs=rhs_expr
        )
    if lhs_expr is not None:
        scalar = _extract_scalar(rhs)
        if scalar is None or not floating(lhs):
            return None
        assert isinstance(lhs, torch.fx.Node)
        scalar = rounded(scalar, lhs)
        if scalar is None:
            return None
        return _UnaryTensorExpr(
            step=_UnaryOp(
                op_name=op_name, template=template.format(lhs="{inner}", rhs=scalar)
            ),
            operand=lhs_expr,
        )
    if rhs_expr is not None:
        scalar = _extract_scalar(lhs)
        if scalar is None or not floating(rhs):
            return None
        assert isinstance(rhs, torch.fx.Node)
        scalar = rounded(scalar, rhs)
        if scalar is None:
            return None
        return _UnaryTensorExpr(
            step=_UnaryOp(
                op_name=op_name, template=template.format(lhs=scalar, rhs="{inner}")
            ),
            operand=rhs_expr,
        )
    return None


def _carrier_tile_shape(node: torch.fx.Node) -> tuple[object, ...] | None:
    """Extract the carrier's tile shape from ``meta['val'].shape``.

    Returns ``None`` for missing or non-tensor metadata, including scalar
    SSA values. The classifier uses this shape to decide whether an
    auxiliary-tensor load matches the carrier's rank/extents — only exact-shape
    aux loads are accepted; broadcast / rank mismatches drop to the loud-failure
    backstop.
    """
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor):
        return None
    return tuple(val.shape)


def _carrier_tile_index_nodes(
    cast_input: torch.fx.Node,
    *,
    target_fx_nodes: set[torch.fx.Node] | None = None,
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]]
    | None = None,
) -> tuple[torch.fx.Node, ...] | None:
    """Extract the tile-id symbol FX nodes that index the chain carrier.

    Walks back from the post-matmul chain entry to the ``hl.zeros``
    initial-value node and reads its tile-shape list. Returns the
    tuple of FX symint nodes (one per tile axis), or ``None`` when
    the walk cannot recover them — the classifier then falls back
    to the looser shape-only check.

    When ``target_fx_nodes`` and ``inner_outputs_by_graph_id`` are supplied,
    the search traverses every non-load input edge in DFS order until it finds
    the ``_phi`` carrying ``target_fx_nodes`` — making tile-index recovery
    independent of epilogue op types or operand ordering.
    """
    if target_fx_nodes is not None and inner_outputs_by_graph_id is not None:
        seen: set[torch.fx.Node] = set()
        pending: list[torch.fx.Node] = [cast_input]
        while pending:
            cur = pending.pop()
            if cur in seen or cur.op != "call_function":
                continue
            seen.add(cur)
            if cur.target is memory_ops.load:
                continue
            if cur.target is _tracing_ops._phi:
                if (
                    walk_carrier_to_tcgen05_matmul(
                        cur, target_fx_nodes, inner_outputs_by_graph_id
                    )
                    is None
                ):
                    continue
                init = cur.args[0] if cur.args else None
                while (
                    isinstance(init, torch.fx.Node)
                    and init.op == "call_function"
                    and init.target is _tracing_ops._phi
                    and init.args
                ):
                    init = init.args[0]
                if not isinstance(init, torch.fx.Node):
                    continue
                shape_arg = init.args[0] if init.args else None
                if not isinstance(shape_arg, (list, tuple)):
                    continue
                nodes = tuple(e for e in shape_arg if isinstance(e, torch.fx.Node))
                if len(nodes) == len(shape_arg):
                    return nodes
                continue
            pending.extend(reversed(cur.all_input_nodes))
        return None

    cur_opt: torch.fx.Node | None = cast_input
    visited: set[torch.fx.Node] = set()
    # Fallback walk when callers do not pass matmul anchor targets.
    while cur_opt is not None and cur_opt not in visited:
        visited.add(cur_opt)
        if cur_opt.op != "call_function":
            return None
        target = cur_opt.target
        if target is _tracing_ops._phi:
            init = cur_opt.args[0] if cur_opt.args else None
            while (
                isinstance(init, torch.fx.Node)
                and init.op == "call_function"
                and init.target is _tracing_ops._phi
                and init.args
            ):
                init = init.args[0]
            if not isinstance(init, torch.fx.Node):
                return None
            shape_arg = init.args[0] if init.args else None
            if not isinstance(shape_arg, (list, tuple)):
                return None
            nodes = tuple(e for e in shape_arg if isinstance(e, torch.fx.Node))
            return nodes if len(nodes) == len(shape_arg) else None
        if target is _tracing_ops._new_var or target is operator.getitem:
            arg = cur_opt.args[0] if cur_opt.args else None
            if not isinstance(arg, torch.fx.Node):
                return None
            cur_opt = arg
            continue
        chosen: torch.fx.Node | None = None
        for inp in cur_opt.all_input_nodes:
            if _is_auxiliary_tensor_expr_node(inp) or not isinstance(
                _fold_scalar_literal(inp), torch.fx.Node
            ):
                continue
            chosen = inp
            break
        if chosen is None:
            return None
        cur_opt = chosen
    return None


def _chain_of(steps: list[_AuxiliaryTensorExprStep]) -> Tcgen05UnaryEpilogueChain:
    """The chain of ``steps`` (walked from the store down), carrier first.

    Each step classifies its own operands, so two steps reading one input
    (Hardswish backward tests ``x`` in both selects) build separate leaves for
    it; they become one leaf, and the input one load."""
    leaves: dict[tuple[object, ...], _AuxiliaryTensorLoadExpr] = {}
    rebuilt: dict[int, _TensorExpr] = {}

    def canonical(root: _TensorExpr) -> _TensorExpr:
        # Iterative bottom-up canonicalization avoids RecursionError on deep DAGs.
        stack: list[tuple[_TensorExpr, bool]] = [(root, False)]
        while stack:
            expr, ready = stack.pop()
            if id(expr) in rebuilt:
                continue
            if not ready:
                stack.append((expr, True))
                for child in reversed(_tensor_expr_children(expr)):
                    if id(child) not in rebuilt:
                        stack.append((child, False))
                continue
            result: _TensorExpr
            if isinstance(expr, _AuxiliaryTensorLoadExpr):
                result = leaves.setdefault(
                    (expr.load_node, expr.broadcast_axis, expr.template), expr
                )
            elif isinstance(expr, _UnaryTensorExpr):
                result = dataclasses.replace(expr, operand=rebuilt[id(expr.operand)])
            elif isinstance(expr, _BinaryTensorExpr):
                result = dataclasses.replace(
                    expr, lhs=rebuilt[id(expr.lhs)], rhs=rebuilt[id(expr.rhs)]
                )
            elif isinstance(expr, _SelectTensorExpr):
                result = dataclasses.replace(
                    expr,
                    condition=rebuilt[id(expr.condition)],
                    on_true=expr.on_true
                    if isinstance(expr.on_true, float)
                    else rebuilt[id(expr.on_true)],
                    on_false=expr.on_false
                    if isinstance(expr.on_false, float)
                    else rebuilt[id(expr.on_false)],
                )
            elif isinstance(expr, _PointwiseTensorExpr):
                result = dataclasses.replace(
                    expr,
                    operands=tuple(rebuilt[id(operand)] for operand in expr.operands),
                )
            else:
                result = expr
            # Populate ``contains_current`` bottom-up so later queries stay O(1).
            _tensor_expr_contains_current(result)
            rebuilt[id(expr)] = result
        return rebuilt[id(root)]

    return Tcgen05UnaryEpilogueChain(
        steps=tuple(
            _AuxiliaryTensorExprStep(expr=canonical(step.expr))
            for step in reversed(steps)
        )
    )


def analyze_tcgen05_unary_epilogue_chain(
    state: CodegenState | None,
    value_node: torch.fx.Node,
    *,
    output_global_shape: tuple[object, ...] | None = None,
    store_index_nodes: tuple[torch.fx.Node, ...] | None = None,
    target_fx_nodes: set[torch.fx.Node] | None = None,
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]]
    | None = None,
    allowed_device_colvec_nodes: frozenset[torch.fx.Node] | None = None,
) -> tuple[Tcgen05UnaryEpilogueChain, torch.fx.Node] | None:
    """Classify ``value_node``'s producer DAG as a fused epilogue chain rooted
    at a tcgen05 matmul."""
    if allowed_device_colvec_nodes is None:
        if state is not None:
            handles = state.device_function.cute_state.tcgen05.side_k_reduction_epilogue
            allowed_device_colvec_nodes = (
                frozenset(handles.post_terminals)
                if handles is not None
                else frozenset()
            )
        else:
            allowed_device_colvec_nodes = frozenset()
    token = _ACTIVE_DEVICE_COLVEC_NODES.set(allowed_device_colvec_nodes)
    try:
        return _analyze_tcgen05_unary_epilogue_chain_impl(
            state,
            value_node,
            output_global_shape=output_global_shape,
            store_index_nodes=store_index_nodes,
            target_fx_nodes=target_fx_nodes,
            inner_outputs_by_graph_id=inner_outputs_by_graph_id,
        )
    finally:
        _ACTIVE_DEVICE_COLVEC_NODES.reset(token)


def _analyze_tcgen05_unary_epilogue_chain_impl(
    state: CodegenState | None,
    value_node: torch.fx.Node,
    *,
    output_global_shape: tuple[object, ...] | None = None,
    store_index_nodes: tuple[torch.fx.Node, ...] | None = None,
    target_fx_nodes: set[torch.fx.Node] | None = None,
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]]
    | None = None,
) -> tuple[Tcgen05UnaryEpilogueChain, torch.fx.Node] | None:
    """Classify ``value_node``'s producer DAG as a fused epilogue chain rooted
    at a tcgen05 matmul.

    ``value_node`` is the user-side store value. Helion normally wraps it in an
    implicit ``convert_element_type`` to the store-target dtype, but elides that
    no-op when the value already has the target dtype. Walking upstream from
    ``value_node``:

        [convert_element_type (optional terminal cast)] ->
        [fast-path peephole steps or general PointwiseLowering DAG steps]* ->
        accumulator carrier (phi / getitem on for_loop output ->
        registered tcgen05 matmul fx_node).

    Fast-path matchers run first for common floating unary, scalar-binary,
    auxiliary-binary, ``silu``, and ``where`` forms (preserving packed
    ``f32x2`` math templates, promoted rowvec staging, and fanout prefix
    sharing). Any other pure-pointwise acyclic subgraph carrying Inductor's
    :class:`PointwiseLowering` — including kwarg-bearing ops such as
    ``add(..., alpha=k)``, multi-use carrier diamonds, and intermediate
    integer/bool/FP8 casts — lowers through :func:`_classify_carrier_dag` and
    :mod:`tcgen05.pointwise_epilogue`. Unsupported aux load shapes (3-D
    collapsed loads, mismatched indices, leading-axis rank-1 ``bias[tile_m]``),
    index-remapping ops, coordinate-dependent ops, and ``float64`` intermediates
    return ``None`` so ``fragment_epilogue`` or the loud-failure backstop handles
    them.

    Intermediate FP16/BF16/FP32 casts remain explicit steps whose rendered value
    converts through the requested type and back to FP32 so every rounding
    boundary is preserved; intermediate integer/bool/FP8 casts retain their
    native ``TensorSSA`` dtype on the carrier and force subsequent steps
    through the typed general lowerer.

    Returns ``(chain, matmul_anchor)`` on success — the rendered chain
    excludes the optional trailing ``convert_element_type`` (the splice site
    emits ``.to(target_dtype)`` where ``target_dtype`` is the store-target
    tensor's dtype), and the anchor is the unique tcgen05 matmul fx_node whose
    ``result_var`` the splice should target. Returns ``None`` if the epilogue
    is unsupported or multiple matmul anchors are reachable along the carrier
    path (multi-input epilogues are deferred).

    The chain may have ``steps == ()`` — i.e. ``out[tile] = acc`` or
    ``out[tile] = acc.to(x.dtype)`` — in which case the splice site emits the
    existing identity ``.to(target_dtype)`` line unchanged.

    ``output_global_shape`` is the user-side store target tensor's
    full (non-tile) shape, threaded into the rank-1 broadcast aux
    classifier so an aux whose extent only happens to match the
    tile but not the global axis is rejected at classify time.
    """
    if target_fx_nodes is None:
        if state is None:
            return None
        df = state.device_function
        target_fx_nodes = df.cute_state.tcgen05.matmul_fx_nodes
    if not target_fx_nodes:
        return None

    value_dtype = _node_tensor_dtype(value_node)
    chain_input: object = value_node
    stripped_terminal_cast = False
    if (
        value_node.op == "call_function"
        and value_node.target is torch.ops.prims.convert_element_type.default
    ):
        if value_node.kwargs:
            # ``convert_element_type`` takes ``(input, dtype)`` positionally in
            # the FX forms we trace; reject anything unexpected.
            return None
        chain_input = value_node.args[0] if value_node.args else None
        stripped_terminal_cast = True
    if not isinstance(chain_input, torch.fx.Node):
        return None

    if value_dtype is not None and value_dtype not in TCGEN05_STORE_DTYPES:
        return None
    # Bool stores stage predicates as 0 or 1 and test floating values
    # for nonzero, e.g. out[tm, tn] = x <= 0 or x.to(torch.bool).
    if value_dtype is not None and not value_dtype.is_floating_point:
        if value_dtype is not torch.bool and not stripped_terminal_cast:
            return None
        if stripped_terminal_cast and value_dtype is torch.bool:
            src = _node_tensor_dtype(chain_input)
            if src is None or not src.is_floating_point:
                return None

    if inner_outputs_by_graph_id is None:
        if state is None:
            return None
        inner_outputs_by_graph_id = build_inner_outputs_index(state)

    matmul_anchor = walk_carrier_to_tcgen05_matmul(
        chain_input, target_fx_nodes, inner_outputs_by_graph_id
    )
    if matmul_anchor is not None:
        # Preserve the distinction between a valid identity store and an
        # unsupported chain. Store codegen has a fast path for the name of the
        # matmul and splices a conversion or a second name of it; preflight
        # callers can admit the empty chain.
        return Tcgen05UnaryEpilogueChain(steps=()), matmul_anchor

    # The chain carrier's expected tile shape and tile-id symbol
    # nodes, used to validate auxiliary-tensor loads. Read once at
    # the top — both are invariant along the chain because every
    # accepted op preserves shape.
    carrier_tile_shape = _carrier_tile_shape(chain_input)
    carrier_tile_index_nodes = _carrier_tile_index_nodes(
        chain_input,
        target_fx_nodes=target_fx_nodes,
        inner_outputs_by_graph_id=inner_outputs_by_graph_id,
    )
    if (
        carrier_tile_shape is not None
        and len(carrier_tile_shape) == 2
        and carrier_tile_index_nodes is not None
        and len(carrier_tile_index_nodes) == 2
        and output_global_shape is not None
        and len(output_global_shape) == 3
        and store_index_nodes is not None
        and len(store_index_nodes) == 3
        and store_index_nodes[1:] == carrier_tile_index_nodes
    ):
        # Slice-tiled rank-3 output store (e.g. ``out[tile_l.begin, tile_m, tile_n]``):
        # keep the 2-D carrier tile shape while passing the leading scalar index
        # node at position 0 so ``aux_tensor_load_kind`` validates both shared
        # 1-D biases (``b[tile_n]``) and per-batch rowvec biases
        # (``b3[tile_l.begin, tile_n]``).
        carrier_tile_index_nodes = store_index_nodes

    steps: list[_AuxiliaryTensorExprStep] = []
    # Convert predicates and FP8 values through Float32 before the
    # final store, including FP8 converted to a narrow integer.
    chain_input_dtype = _node_tensor_dtype(chain_input)
    # An integer cast to a different integer or to FP64 must not widen
    # through FP32. int32(16777217).double() must preserve the low bit.
    if chain_input_dtype is not None and (
        chain_input_dtype is torch.bool
        or (
            stripped_terminal_cast
            and chain_input_dtype not in _FLOAT_CAST_TYPES
            and (
                chain_input_dtype.is_floating_point
                or value_dtype in (*_FLOAT_CAST_TYPES, *FP8_DTYPES)
            )
        )
    ):
        widen_step = (
            _BOOL_TO_FLOAT_STEP if chain_input_dtype is torch.bool else _TO_FLOAT32_STEP
        )
        if value_dtype in FP8_DTYPES and not chain_input_dtype.is_floating_point:
            # As in dtypes._integer_as_float32_text, keep MLIR from
            # folding i8 -> f32 -> fp8 into a bit reinterpretation.
            # The plus zero is exact: int8(49) goes to 48, not 0.5625.
            widen_step = dataclasses.replace(
                widen_step, template=f"({widen_step.template} + cutlass.Float32(0.0))"
            )
        steps.append(
            _AuxiliaryTensorExprStep(
                expr=_UnaryTensorExpr(
                    step=widen_step,
                    operand=_CurrentTensorExpr(actual_dtype=chain_input_dtype),
                )
            )
        )

    cur: torch.fx.Node = chain_input
    visited_chain: set[torch.fx.Node] = set()
    while cur not in visited_chain:
        visited_chain.add(cur)
        if cur.op != "call_function":
            return None
        target = cur.target
        if (
            target is _tracing_ops._new_var
            and not cur.kwargs
            and len(cur.args) == 1
            and isinstance(cur.args[0], torch.fx.Node)
        ):
            arg = cur.args[0]
            anchor = walk_carrier_to_tcgen05_matmul(
                arg, target_fx_nodes, inner_outputs_by_graph_id
            )
            if anchor is not None:
                return _chain_of(steps), anchor
            cur = arg
            continue
        cast_step = _floating_cast_step(cur)
        if cast_step is not None:
            step, arg = cast_step
            steps.append(
                _AuxiliaryTensorExprStep(
                    expr=_UnaryTensorExpr(step=step, operand=_CurrentTensorExpr())
                )
            )
            anchor = walk_carrier_to_tcgen05_matmul(
                arg, target_fx_nodes, inner_outputs_by_graph_id
            )
            if anchor is not None:
                return _chain_of(steps), anchor
            cur = arg
            continue
        # Zero-arg unary fast-path ops (preserving packed f32x2 peepholes).
        # Require a float-compute carrier input so integer/bool/FP8 carriers
        # route through the typed general lowerer instead.
        zero_arg_step = _unary_step_for(target)
        if zero_arg_step is not None and not cur.kwargs:
            arg = cur.args[0] if cur.args else None
            if not isinstance(arg, torch.fx.Node):
                return None
            arg_dtype = _node_tensor_dtype(arg)
            cur_dtype = _node_tensor_dtype(cur)
            if (arg_dtype is None or arg_dtype in _FLOAT_CAST_TYPES) and (
                cur_dtype is None or cur_dtype in _FLOAT_CAST_TYPES
            ):
                steps.append(
                    _AuxiliaryTensorExprStep(
                        expr=_UnaryTensorExpr(
                            step=_round_unary_step(zero_arg_step, cur),
                            operand=_CurrentTensorExpr(),
                        )
                    )
                )
                anchor = walk_carrier_to_tcgen05_matmul(
                    arg, target_fx_nodes, inner_outputs_by_graph_id
                )
                if anchor is not None:
                    return _chain_of(steps), anchor
                cur = arg
                continue
        # Decomposed silu fast-path peephole.
        silu = _classify_silu(cur)
        if silu is not None:
            unary_op, carrier = silu
            carrier_dtype = _node_tensor_dtype(carrier)
            if carrier_dtype is None or carrier_dtype in _FLOAT_CAST_TYPES:
                steps.append(
                    _AuxiliaryTensorExprStep(
                        expr=_UnaryTensorExpr(
                            step=unary_op,
                            operand=_CurrentTensorExpr(),
                        )
                    )
                )
                anchor = walk_carrier_to_tcgen05_matmul(
                    carrier, target_fx_nodes, inner_outputs_by_graph_id
                )
                if anchor is not None:
                    return _chain_of(steps), anchor
                cur = carrier
                continue
        # Binary fast path (for promoted rowvec staging & pre-acc-wait aux
        # hoisting), followed by general pure-pointwise carrier-DAG lowering
        # over any acyclic FX subgraph (arbitrary ops, diamonds, multi-use acc).
        classified = (
            _classify_binary(
                cur,
                carrier_tile_shape=carrier_tile_shape,
                carrier_tile_index_nodes=carrier_tile_index_nodes,
                carrier_global_shape=output_global_shape,
            )
            if target in _SCALAR_BINARY_TARGETS
            else None
        ) or _classify_carrier_dag(
            cur,
            carrier_tile_shape=carrier_tile_shape,
            carrier_tile_index_nodes=carrier_tile_index_nodes,
            carrier_global_shape=output_global_shape,
            target_fx_nodes=target_fx_nodes,
            inner_outputs_by_graph_id=inner_outputs_by_graph_id,
        )
        if classified is None:
            return None
        step, carrier = classified
        steps.append(step)
        anchor = walk_carrier_to_tcgen05_matmul(
            carrier, target_fx_nodes, inner_outputs_by_graph_id
        )
        if anchor is not None:
            return _chain_of(steps), anchor
        cur = carrier
    return None


def analyze_tcgen05_dual_acc_epilogue_chain(
    value_node: torch.fx.Node,
    *,
    primary_anchor: torch.fx.Node,
    secondary_anchor: torch.fx.Node,
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]],
    output_global_shape: tuple[object, ...] | None = None,
) -> Tcgen05UnaryEpilogueChain | None:
    """Classify an elementwise epilogue expression rooted at TWO tcgen05
    accumulators ``(primary_anchor, secondary_anchor)`` of a dual-B pair
    (e.g. ``act(acc_g) * acc_u``).

    Returns a ``Tcgen05UnaryEpilogueChain`` whose steps read ``_CurrentTensorExpr``
    for ``primary_anchor`` and ``_SecondCarrierTensorExpr`` for
    ``secondary_anchor``, or ``None`` if any op is unsupported or neither
    accumulator is read.
    """
    chain_input: object = value_node
    if (
        value_node.op == "call_function"
        and value_node.target is torch.ops.prims.convert_element_type.default
    ):
        if value_node.kwargs:
            return None
        chain_input = value_node.args[0] if value_node.args else None
    if not isinstance(chain_input, torch.fx.Node):
        return None

    # Identify every carrier node (``_phi`` / ``getitem``) in ``chain_input``'s
    # graph that directly resolves to primary_anchor or secondary_anchor.
    primary_set = {primary_anchor}
    secondary_set = {secondary_anchor}
    memo: dict[tuple[torch.fx.Node, bool], _TensorExpr | None] = {}
    visited: set[torch.fx.Node] = set()
    stack: list[torch.fx.Node] = [chain_input]
    while stack:
        node = stack.pop()
        if node in visited:
            continue
        visited.add(node)
        if (
            walk_carrier_to_tcgen05_matmul(node, primary_set, inner_outputs_by_graph_id)
            is not None
        ):
            memo[(node, False)] = _CurrentTensorExpr()
            continue
        if (
            walk_carrier_to_tcgen05_matmul(
                node, secondary_set, inner_outputs_by_graph_id
            )
            is not None
        ):
            memo[(node, False)] = _SecondCarrierTensorExpr()
            continue
        for inp in node.all_input_nodes:
            if inp not in visited:
                stack.append(inp)

    if (chain_input, False) in memo:
        leaf = memo[(chain_input, False)]
        if isinstance(leaf, _CurrentTensorExpr):
            return Tcgen05UnaryEpilogueChain(steps=())
        if isinstance(leaf, _SecondCarrierTensorExpr):
            return Tcgen05UnaryEpilogueChain(
                steps=(_AuxiliaryTensorExprStep(expr=leaf),)
            )
        return None

    carrier_tile_shape = _carrier_tile_shape(chain_input)
    carrier_tile_index_nodes = _carrier_tile_index_nodes(chain_input)
    expr = _classify_auxiliary_tensor_expr_impl(
        chain_input,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        carrier_global_shape=output_global_shape,
        depth=0,
        memo=memo,
        allow_colvec_pointwise=True,
    )
    if expr is None or not _tensor_expr_contains_current(expr):
        return None
    return _chain_of([_AuxiliaryTensorExprStep(expr=expr)])


def store_tile_index_nodes(
    store_node: torch.fx.Node,
) -> tuple[torch.fx.Node, ...] | None:
    """The index nodes of a store's subscript, when every index is a node:
    the stores of one output tile share them."""
    subscripts = store_node.args[1] if len(store_node.args) > 1 else None
    if not isinstance(subscripts, (list, tuple)) or not all(
        isinstance(index, torch.fx.Node) for index in subscripts
    ):
        return None
    return tuple(cast("list[torch.fx.Node]", subscripts))


def analyze_tcgen05_aux_only_store_chain(
    store_node: torch.fx.Node,
) -> Tcgen05UnaryEpilogueChain | None:
    """The one-step chain of a store whose value never reads the accumulator.

    ``out1[tile] = in2[tile].to(torch.float32)`` beside the stores of a
    collective matmul's accumulator stores an epilogue input itself. The
    collective matmul runs the rest of the tile body once per thread, so the
    load has no per-element coordinates outside the matmul's epilogue
    (``memory_ops._cute_load_has_placeholder_value``); the epilogue reads it
    per subtile through the accumulator's partition like any auxiliary leaf.
    The value must classify as an auxiliary expression
    (``_classify_auxiliary_tensor_expr``: loads at the store's own tile
    coordinates, scalars and whitelisted elementwise ops) whose loads are all
    exact-shape: a broadcast row would take a shared-memory row stage the
    SMEM model prices only for the accumulator's chains. A trailing
    conversion to the output dtype is the splice site's ``.to(target_dtype)``,
    as for every chain. The single step holds no ``_CurrentTensorExpr``, so
    each subtile renders ::

        tcgen05_aux_loaded = tcgen05_aux_rmem.load()
        tcgen05_acc_vec = tcgen05_aux_loaded.to(cutlass.Float32)

    Which matmul's epilogue stores it is
    ``aux_tensor.tcgen05_aux_only_epilogue_stores``'s decision.
    """
    if (
        store_node.op != "call_function"
        or store_node.target is not memory_ops.store
        or store_node.kwargs
        or len(store_node.args) != 4
        or store_node.args[3] is not None
    ):
        return None
    tensor_node, _subscripts, value = store_node.args[:3]
    output = (
        tensor_node.meta.get("val") if isinstance(tensor_node, torch.fx.Node) else None
    )
    index_nodes = store_tile_index_nodes(store_node)
    if (
        not isinstance(output, torch.Tensor)
        or not isinstance(value, torch.fx.Node)
        or index_nodes is None
    ):
        return None
    chain_input = value
    converted = _convert_input_and_dtype(value)
    if converted is not None and converted[1] == output.dtype:
        # the store conversion itself, which the splice site renders
        chain_input = converted[0]
    tile_shape = _carrier_tile_shape(chain_input)
    if tile_shape is None or len(tile_shape) != len(index_nodes):
        return None
    expr = _classify_auxiliary_tensor_expr(
        chain_input,
        carrier_tile_shape=tile_shape,
        carrier_tile_index_nodes=index_nodes,
        carrier_global_shape=tuple(output.shape),
    )
    if expr is None:
        return None
    leaves = _tensor_expr_leaves(expr, _AuxiliaryTensorLoadExpr)
    if not leaves or any(leaf.broadcast_axis is not None for leaf in leaves):
        return None
    return _chain_of([_AuxiliaryTensorExprStep(expr=expr)])


def _convert_input_and_dtype(
    node: torch.fx.Node,
) -> tuple[torch.fx.Node, torch.dtype] | None:
    if (
        node.op != "call_function"
        or node.target is not torch.ops.prims.convert_element_type.default
        or node.kwargs
        or len(node.args) != 2
        or not isinstance(node.args[0], torch.fx.Node)
        or not isinstance(node.args[1], torch.dtype)
    ):
        return None
    return node.args[0], node.args[1]


def _mask_base_from_broadcast(
    condition: torch.fx.Node,
    *,
    data_axis: int,
) -> torch.fx.Node | None:
    """Return the rank-1 operand broadcast along the other 2-D axis."""
    from ...language import view_ops

    if condition.op != "call_function" or condition.kwargs or len(condition.args) != 2:
        return None
    base, index = condition.args
    if not isinstance(base, torch.fx.Node):
        return None
    if condition.target is view_ops.subscript:
        if (
            isinstance(index, (list, tuple))
            and len(index) == 2
            and isinstance(index[data_axis], slice)
            and index[data_axis] == slice(None)
            and index[1 - data_axis] is None
        ):
            return base
    elif condition.target is torch.ops.aten.unsqueeze.default:
        if index in (1 - data_axis, -1 - data_axis):
            return base
    elif condition.target in (
        torch.ops.aten.view.default,
        torch.ops.aten.reshape.default,
    ):
        # Inductor emits scale[tm].reshape([tm, 1]) for scale[tm][:, None]
        # and scale[tn].reshape([1, tn]) for scale[tn][None, :]. FX can
        # record either spelling as aten.view or aten.reshape.
        vector = base.meta.get("val")
        if (
            isinstance(vector, torch.Tensor)
            and vector.ndim == 1
            and isinstance(index, (list, tuple))
            and len(index) == 2
            and _static_nonneg_int(index[1 - data_axis]) == 1
        ):
            return base
    return None


def _rank1_mask_from_broadcast(
    condition: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    data_axis: int,
) -> tuple[torch.fx.Node, torch.Tensor] | None:
    cond_val = condition.meta.get("val")
    if (
        not isinstance(cond_val, torch.Tensor)
        or cond_val.dtype is not torch.bool
        or cond_val.ndim != 2
        or cond_val.shape[1 - data_axis] != 1
    ):
        return None
    mask = _mask_base_from_broadcast(condition, data_axis=data_axis)
    if mask is None:
        return None
    mask_val = mask.meta.get("val")
    if (
        not isinstance(mask_val, torch.Tensor)
        or mask_val.dtype is not torch.bool
        or mask_val.ndim != 1
        or carrier_tile_shape is None
        or len(carrier_tile_shape) != 2
        or mask_val.shape[0] != carrier_tile_shape[data_axis]
        or cond_val.shape[data_axis] != carrier_tile_shape[data_axis]
    ):
        return None
    return mask, mask_val


def _argument_sequence_matches_nodes(
    candidate: object,
    expected: tuple[torch.fx.Node, ...],
) -> bool:
    return (
        isinstance(candidate, (list, tuple))
        and len(candidate) == len(expected)
        and all(candidate[index] is expected[index] for index in range(len(expected)))
    )


def _argument_sequence_indices_of(
    candidate: object,
    target: torch.fx.Node,
) -> list[int] | None:
    if not isinstance(candidate, (list, tuple)):
        return None
    return [index for index in range(len(candidate)) if candidate[index] is target]


def _matches_grouped_n_col_mask(
    condition: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    safe_group_node: torch.fx.Node,
) -> (
    tuple[
        torch.Tensor,
        torch.fx.Node,
        torch.fx.Node,
        torch.fx.Node,
        torch.fx.Node,
    ]
    | None
):
    """Return exact ``(n_sizes, n_load, col_mask, broadcast, tile_n.index)``."""

    mask_info = _rank1_mask_from_broadcast(
        condition,
        carrier_tile_shape=carrier_tile_shape,
        data_axis=1,
    )
    if mask_info is None:
        return None
    col_mask, col_mask_val = mask_info
    if (
        col_mask.op != "call_function"
        or col_mask.target is not torch.ops.aten.lt.Tensor
        or col_mask.kwargs
        or len(col_mask.args) != 2
        or not isinstance(col_mask.args[0], torch.fx.Node)
        or not isinstance(col_mask.args[1], torch.fx.Node)
    ):
        return None
    tile_index, n_load = col_mask.args
    assert isinstance(tile_index, torch.fx.Node)
    assert isinstance(n_load, torch.fx.Node)
    tile_index_val = tile_index.meta.get("val")
    if (
        not isinstance(tile_index_val, torch.Tensor)
        or tile_index_val.ndim != 1
        or tuple(tile_index_val.shape) != tuple(col_mask_val.shape)
    ):
        return None
    from ...language import tile_ops

    if (
        carrier_tile_index_nodes is None
        or len(carrier_tile_index_nodes) != 2
        or tile_index.op != "call_function"
        or tile_index.target is not tile_ops.tile_index
        or tile_index.kwargs
        or len(tile_index.args) != 1
        or tile_index.args[0] is not carrier_tile_index_nodes[1]
    ):
        return None
    load_args = _unmasked_helion_load_args(n_load)
    if load_args is None:
        return None
    tensor_node, index_list = load_args
    if (
        not isinstance(tensor_node, torch.fx.Node)
        or not isinstance(index_list, (list, tuple))
        or len(index_list) != 1
        or not isinstance(index_list[0], torch.fx.Node)
    ):
        return None
    if index_list[0] is not safe_group_node:
        return None
    n_sizes = tensor_node.meta.get("val")
    loaded_n = n_load.meta.get("val")
    if (
        not isinstance(n_sizes, torch.Tensor)
        or n_sizes.ndim != 1
        or n_sizes.dtype not in (torch.int32, torch.int64)
        or not isinstance(loaded_n, torch.Tensor)
        or loaded_n.ndim != 0
    ):
        return None
    return n_sizes, n_load, col_mask, condition, tile_index


def _matches_grouped_m_row_mask(
    condition: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    safe_group_node: torch.fx.Node,
    safe_group_layout_load_node: torch.fx.Node,
) -> tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node] | None:
    """Return exact ``(row_load, row_eq, row_mask)`` metadata."""

    mask_info = _rank1_mask_from_broadcast(
        condition,
        carrier_tile_shape=carrier_tile_shape,
        data_axis=0,
    )
    if mask_info is None:
        return None
    row_mask, row_mask_val = mask_info
    if (
        row_mask.op != "call_function"
        or row_mask.target is not torch.ops.aten.eq.Tensor
        or row_mask.kwargs
        or len(row_mask.args) != 2
    ):
        return None
    lhs, rhs = row_mask.args
    if lhs is safe_group_node and isinstance(rhs, torch.fx.Node):
        row_load = rhs
    elif rhs is safe_group_node and isinstance(lhs, torch.fx.Node):
        row_load = lhs
    else:
        return None
    load_args = _unmasked_helion_load_args(row_load)
    if load_args is None:
        return None
    row_tensor_node, index_list = load_args
    safe_tensor_node = (
        safe_group_layout_load_node.args[0]
        if safe_group_layout_load_node.args
        else None
    )
    load_val = row_load.meta.get("val")
    if (
        row_tensor_node is not safe_tensor_node
        or not isinstance(load_val, torch.Tensor)
        or load_val.ndim != 1
        or tuple(load_val.shape) != tuple(row_mask_val.shape)
        or not isinstance(index_list, (list, tuple))
        or len(index_list) != 1
        or not isinstance(index_list[0], torch.fx.Node)
    ):
        return None
    if carrier_tile_index_nodes is None or len(carrier_tile_index_nodes) != 2:
        return None
    if index_list[0] is not carrier_tile_index_nodes[0]:
        return None
    return row_load, row_mask, condition


def _split_grouped_tail_condition(
    condition: torch.fx.Node,
    *,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_tile_index_nodes: tuple[torch.fx.Node, ...] | None,
    safe_group_node: torch.fx.Node,
    safe_group_layout_load_node: torch.fx.Node,
) -> (
    tuple[
        tuple[torch.fx.Node, torch.fx.Node, torch.fx.Node] | None,
        tuple[
            torch.Tensor,
            torch.fx.Node,
            torch.fx.Node,
            torch.fx.Node,
            torch.fx.Node,
        ]
        | None,
        tuple[torch.fx.Node, ...],
    ]
    | None
):
    """Classify row-only, column-only, or row-and-column preserve masks."""

    row_info = _matches_grouped_m_row_mask(
        condition,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        safe_group_node=safe_group_node,
        safe_group_layout_load_node=safe_group_layout_load_node,
    )
    if row_info is not None:
        return row_info, None, ()
    col_info = _matches_grouped_n_col_mask(
        condition,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        safe_group_node=safe_group_node,
    )
    if col_info is not None:
        return None, col_info, ()
    if (
        condition.op != "call_function"
        or condition.target
        not in (
            operator.and_,
            torch.ops.aten.bitwise_and.Tensor,
            torch.ops.aten.logical_and.default,
        )
        or condition.kwargs
        or len(condition.args) != 2
        or not isinstance(condition.args[0], torch.fx.Node)
        or not isinstance(condition.args[1], torch.fx.Node)
    ):
        return None
    cond_val = condition.meta.get("val")
    if (
        not isinstance(cond_val, torch.Tensor)
        or cond_val.dtype is not torch.bool
        or carrier_tile_shape is None
        or tuple(cond_val.shape) != tuple(carrier_tile_shape)
    ):
        return None
    left = condition.args[0]
    right = condition.args[1]
    assert isinstance(left, torch.fx.Node)
    assert isinstance(right, torch.fx.Node)
    left_row = _matches_grouped_m_row_mask(
        left,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        safe_group_node=safe_group_node,
        safe_group_layout_load_node=safe_group_layout_load_node,
    )
    left_col = _matches_grouped_n_col_mask(
        left,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        safe_group_node=safe_group_node,
    )
    right_row = _matches_grouped_m_row_mask(
        right,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        safe_group_node=safe_group_node,
        safe_group_layout_load_node=safe_group_layout_load_node,
    )
    right_col = _matches_grouped_n_col_mask(
        right,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_tile_index_nodes,
        safe_group_node=safe_group_node,
    )
    if left_row is not None and right_col is not None:
        return left_row, right_col, (condition,)
    if left_col is not None and right_row is not None:
        return right_row, left_col, (condition,)
    return None


def _matches_output_tile_load(
    candidate: torch.fx.Node,
    *,
    store_node: torch.fx.Node,
    output_dtype: torch.dtype,
    carrier_tile_shape: tuple[object, ...] | None,
    carrier_index_nodes: tuple[torch.fx.Node, ...] | None,
) -> bool:
    load_args = _unmasked_helion_load_args(candidate)
    if load_args is None:
        return False
    false_tensor_node, false_index = load_args
    if not isinstance(false_tensor_node, torch.fx.Node):
        return False
    store_tensor_node = store_node.args[0] if store_node.args else None
    if not isinstance(store_tensor_node, torch.fx.Node):
        return False
    if false_tensor_node is not store_tensor_node:
        return False
    false_tensor = false_tensor_node.meta.get("val")
    false_val = candidate.meta.get("val")
    if (
        not isinstance(false_tensor, torch.Tensor)
        or not isinstance(false_val, torch.Tensor)
        or carrier_tile_shape is None
        or tuple(false_val.shape) != tuple(carrier_tile_shape)
    ):
        return False
    if false_tensor.dtype is not output_dtype:
        return False
    return carrier_index_nodes is not None and _argument_sequence_matches_nodes(
        false_index,
        carrier_index_nodes,
    )


def analyze_tcgen05_grouped_tail_epilogue(
    value_node: torch.fx.Node,
    *,
    safe_group_node: torch.fx.Node,
    safe_group_layout_load_node: torch.fx.Node,
    store_node: torch.fx.Node,
    target_fx_node: torch.fx.Node,
    inner_outputs_by_graph_id: dict[int, tuple[torch.fx.Node | None, ...]],
) -> Tcgen05GroupedTailEpilogueMatch | None:
    """Classify grouped preserve-output tails before or after store folding."""

    # fold_noop_stores replaces the old-output where branch with an explicit
    # store mask. Prove that exact mask here; the store renderer may consume
    # only the mask attached to this matched store node.
    store_mask = store_node.args[3] if len(store_node.args) == 4 else None
    if store_mask is not None:
        if (
            store_node.kwargs
            or not isinstance(store_mask, torch.fx.Node)
            or store_node.args[2] is not value_node
        ):
            return None
        condition, true_branch, false_branch = store_mask, value_node, None
    else:
        if (
            value_node.op != "call_function"
            or value_node.target is not torch.ops.aten.where.self
            or value_node.kwargs
            or len(value_node.args) != 3
        ):
            return None
        condition, true_branch, false_branch = value_node.args
        if not (
            isinstance(condition, torch.fx.Node)
            and isinstance(true_branch, torch.fx.Node)
            and isinstance(false_branch, torch.fx.Node)
        ):
            return None

    true_convert = _convert_input_and_dtype(true_branch)
    if true_convert is None:
        return None
    carrier, true_dtype = true_convert
    carrier_tile_shape = _carrier_tile_shape(carrier)
    carrier_index_nodes = _carrier_tile_index_nodes(carrier)
    grouped_tail_info = _split_grouped_tail_condition(
        condition,
        carrier_tile_shape=carrier_tile_shape,
        carrier_tile_index_nodes=carrier_index_nodes,
        safe_group_node=safe_group_node,
        safe_group_layout_load_node=safe_group_layout_load_node,
    )
    if grouped_tail_info is None:
        return None
    row_info, grouped_n_info, and_nodes = grouped_tail_info
    if false_branch is not None:
        if not _matches_output_tile_load(
            false_branch,
            store_node=store_node,
            output_dtype=true_dtype,
            carrier_tile_shape=carrier_tile_shape,
            carrier_index_nodes=carrier_index_nodes,
        ):
            return None
    else:
        target = store_node.args[0]
        target_val = (
            target.meta.get("val") if isinstance(target, torch.fx.Node) else None
        )
        value_val = value_node.meta.get("val")
        if (
            not isinstance(target_val, torch.Tensor)
            or target_val.ndim != 2
            or target_val.dtype is not true_dtype
            or not isinstance(value_val, torch.Tensor)
            or value_val.dtype is not true_dtype
            or carrier_tile_shape is None
            or tuple(value_val.shape) != tuple(carrier_tile_shape)
        ):
            return None
    if carrier_index_nodes is None:
        return None
    store_index = store_node.args[1] if len(store_node.args) >= 2 else None
    if not _argument_sequence_matches_nodes(store_index, carrier_index_nodes):
        return None

    anchor = walk_carrier_to_tcgen05_matmul(
        carrier,
        {target_fx_node},
        inner_outputs_by_graph_id,
    )
    if anchor is None:
        return None

    expected_users: list[tuple[torch.fx.Node, set[torch.fx.Node]]] = []
    producer_nodes: list[torch.fx.Node] = []
    mask_user = store_node if store_mask is not None else value_node
    if row_info is not None:
        row_load, row_mask, row_broadcast = row_info
        row_mask_user = and_nodes[0] if and_nodes else mask_user
        expected_users.extend(
            [
                (row_load, {row_mask}),
                (row_mask, {row_broadcast}),
                (row_broadcast, {row_mask_user}),
            ]
        )
        producer_nodes.extend([row_load, row_mask, row_broadcast])
    n_sizes: torch.Tensor | None = None
    n_load: torch.fx.Node | None = None
    tile_index: torch.fx.Node | None = None
    if grouped_n_info is not None:
        n_sizes, n_load, col_mask, col_broadcast, tile_index = grouped_n_info
        expected_users.extend(
            [
                (tile_index, {col_mask}),
                (n_load, {col_mask}),
                (col_mask, {col_broadcast}),
                (
                    col_broadcast,
                    {and_nodes[0]} if and_nodes else {mask_user},
                ),
            ]
        )
        producer_nodes.extend([tile_index, n_load, col_mask, col_broadcast])
    if and_nodes:
        expected_users.append((and_nodes[0], {mask_user}))
        producer_nodes.extend(and_nodes)
    else:
        expected_users.append((condition, {mask_user}))
        if condition not in producer_nodes:
            producer_nodes.append(condition)
    if false_branch is not None:
        expected_users.append((false_branch, {value_node}))
    expected_users.append((value_node, {store_node}))
    for node, users in expected_users:
        if set(node.users) != users:
            return None
    if false_branch is not None:
        producer_nodes.append(false_branch)
    producer_nodes.append(value_node)
    return Tcgen05GroupedTailEpilogueMatch(
        anchor=anchor,
        store_node=store_node,
        producer_nodes=tuple(producer_nodes),
        n_sizes_tensor=n_sizes,
        safe_group_node=safe_group_node,
        has_m_tail_mask=row_info is not None,
        has_n_tail_mask=grouped_n_info is not None,
        store_mask=store_mask,
    )


def find_tcgen05_grouped_tail_epilogue_for_mma(
    mma_node: torch.fx.Node,
    graphs: Iterable[GraphInfo],
    *,
    safe_group_node: torch.fx.Node,
    safe_group_layout_load_node: torch.fx.Node,
) -> Tcgen05GroupedTailEpilogueMatch | None:
    """Find the unique semantic grouped tail preserve-output store."""

    from ...language import memory_ops

    graph_infos = list(graphs)
    graph_id_of: dict[torch.fx.Graph, int] = {}
    for_loop_calls_by_graph_id: dict[int, list[torch.fx.Node]] = {}
    for graph_info in graph_infos:
        graph_id_of[graph_info.graph] = graph_info.graph_id
        for node in graph_info.graph.nodes:
            if (
                node.op == "call_function"
                and _tracing_ops.is_for_loop_target(node.target)
                and node.args
                and isinstance(node.args[0], int)
            ):
                for_loop_calls_by_graph_id.setdefault(node.args[0], []).append(node)

    inner_outputs_by_graph_id = build_inner_outputs_index_from_graphs(graph_infos)
    found: list[Tcgen05GroupedTailEpilogueMatch] = []
    visited: set[torch.fx.Node] = set()
    stack: list[torch.fx.Node] = [mma_node]
    while stack:
        cur = stack.pop()
        if cur in visited:
            continue
        visited.add(cur)
        for user in cur.users:
            if user.op == "output":
                graph_id = graph_id_of.get(cur.graph)
                if graph_id is None:
                    return None
                output_args = user.args[0] if user.args else None
                out_indices = _argument_sequence_indices_of(output_args, cur)
                if out_indices is None:
                    return None
                if not out_indices:
                    return None
                for outer_call in for_loop_calls_by_graph_id.get(graph_id, []):
                    for outer_user in outer_call.users:
                        if (
                            outer_user.op == "call_function"
                            and outer_user.target is operator.getitem
                            and len(outer_user.args) >= 2
                            and outer_user.args[1] in out_indices
                            and outer_user not in visited
                        ):
                            stack.append(outer_user)
                continue
            if user.op != "call_function":
                return None
            if user.target is memory_ops.store:
                value = user.args[2] if len(user.args) > 2 else None
                if not isinstance(value, torch.fx.Node):
                    return None
                grouped_tail = analyze_tcgen05_grouped_tail_epilogue(
                    value,
                    safe_group_node=safe_group_node,
                    safe_group_layout_load_node=safe_group_layout_load_node,
                    store_node=user,
                    target_fx_node=mma_node,
                    inner_outputs_by_graph_id=inner_outputs_by_graph_id,
                )
                if grouped_tail is None:
                    return None
                found.append(grouped_tail)
                continue
            if user.target in (
                _tracing_ops._phi,
                _tracing_ops._new_var,
                operator.getitem,
                torch.ops.prims.convert_element_type.default,
                torch.ops.aten.where.self,
            ):
                stack.append(user)
                continue
            return None

    if len(found) != 1:
        return None
    return found[0]
